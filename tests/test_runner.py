"""Offline mocked tests for prompt parsing, all four provider adapters, and resumability."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from trial_extract_bench.compare import build_benchmark_report
from trial_extract_bench.metrics import (
    LEGACY_SNAPSHOT_CUTOFF_UTC,
    evaluate_against_gold,
    evaluate_against_silver,
    prediction_matches_trial,
)
from trial_extract_bench.prompts import (
    PROMPT_VERSION,
    compute_input_sha256,
    parse_extraction_json,
)
from trial_extract_bench.runner import (
    MODEL_PRESETS,
    ModelSpec,
    estimate_dry_run_cost,
    invoke_model_once,
    load_dotenv_if_present,
    prediction_file_for,
    run_model_benchmark,
)
from trial_extract_bench.schema import (
    AbstractSection,
    GoldAuditRecord,
    GoldFieldAudit,
    RegistryLabels,
    TrialLinkageRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

SAMPLE_PAYLOAD = {
    "enrollment_n": {"value": 240, "quote": "240 patients", "confidence": 0.93},
    "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.96},
    "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.98},
    "masking_level": {"value": "DOUBLE_BLIND", "quote": "double-blind", "confidence": 0.91},
    "arm_count": {"value": 2, "quote": "1:1 ratio", "confidence": 0.87},
    "intervention_type": {"value": "DRUG", "quote": "oral drug", "confidence": 0.89},
}


def _sample_trial(nct_id: str = "NCT00000101", pmid: str = "99990001") -> TrialRecord:
    abstract = (
        "METHODS: This randomized, double-blind phase 3 trial enrolled 240 patients "
        "in a 1:1 ratio to oral drug or placebo. " * 4
    )
    return TrialRecord(
        nct_id=nct_id,
        pmid=pmid,
        pub_year=2025,
        journal="Mock Med J",
        article_title="Mock Phase 3 RCT",
        abstract_text=abstract,
        abstract_sections=[AbstractSection(label="METHODS", text=abstract)],
        abstract_sha256=compute_abstract_sha256(abstract),
        registry_labels=RegistryLabels(
            enrollment_n=240,
            enrollment_type="ACTUAL",
            study_phase="PHASE3",
            is_randomized=True,
            allocation_raw="RANDOMIZED",
            masking_level="DOUBLE_BLIND",
            masking_raw="DOUBLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-02T00:00:00Z",
    )


def test_parse_extraction_json_handles_fences_and_errors() -> None:
    fenced = f"Here is the JSON:\n```json\n{json.dumps(SAMPLE_PAYLOAD)}\n```"
    ext, err = parse_extraction_json(fenced)
    assert err is None and ext is not None
    assert ext.enrollment_n.value == 240

    bad_ext, bad_err = parse_extraction_json("not valid json")
    assert bad_ext is None and bad_err and "json_decode_error" in bad_err


def test_all_four_provider_adapters_with_mock_transport() -> None:
    trial = _sample_trial()

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 200},
                },
            )
        if host == "openrouter.ai":
            assert request.headers.get("HTTP-Referer") == "https://sortacatcompany.com"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 200, "cost": 0.00025},
                },
            )
        if host == "api.anthropic.com":
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "submit_trial_extraction",
                            "input": SAMPLE_PAYLOAD,
                        }
                    ],
                    "usage": {"input_tokens": 520, "output_tokens": 210},
                },
            )
        if host == "generativelanguage.googleapis.com":
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": json.dumps(SAMPLE_PAYLOAD)}]}}],
                    "usageMetadata": {"promptTokenCount": 490, "candidatesTokenCount": 195},
                },
            )
        return httpx.Response(404)

    direct_openai = ModelSpec(
        alias="openai-direct",
        model_id="gpt-4.1-mini",
        provider="openai",
        tier="frontier",
        env_var="OPENAI_API_KEY",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for spec in (
            direct_openai,
            MODEL_PRESETS["gpt-4.1-mini"],
            MODEL_PRESETS["qwen-2.5-72b"],
            MODEL_PRESETS["claude-sonnet"],
            MODEL_PRESETS["gemini-3.5-flash"],
        ):
            rec = invoke_model_once(client, spec, "test-key", trial)
            assert rec.schema_valid is True
            assert rec.extraction is not None
            assert rec.extraction.enrollment_n.value == 240
            assert rec.cost_usd is not None and rec.cost_usd > 0
            if spec.alias == "qwen-2.5-72b":
                assert rec.cost_usd == 0.00025


def test_resumable_runner_skips_already_pinned_trials(tmp_path: Path) -> None:
    trials = [
        _sample_trial("NCT00000101", "99990001"),
        _sample_trial("NCT00000102", "99990002"),
        _sample_trial("NCT00000103", "99990003"),
    ]
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 180},
            },
        )

    spec = MODEL_PRESETS["llama-3.3-70b"]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = run_model_benchmark(
            spec, trials, tmp_path, api_key="k", limit=2, sleep_s=0, client=client
        )
        assert len(first) == 2 and calls == 2

        resumed = run_model_benchmark(
            spec, trials, tmp_path, api_key="k", limit=3, sleep_s=0, client=client
        )
        assert len(resumed) == 3 and calls == 3
        assert all(r.input_sha256 is not None for r in resumed)


def test_resume_and_scoring_agree_on_missing_replacement_digest_and_title_change(
    tmp_path: Path,
) -> None:
    trial = _sample_trial("NCT00205179", "26401779")
    spec = MODEL_PRESETS["llama-3.3-70b"]
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 180, "cost": 0.0002},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = run_model_benchmark(
            spec,
            [trial],
            tmp_path,
            api_key="k",
            sleep_s=0,
            require_digest_ncts={"NCT00205179"},
            client=client,
        )
        assert calls == 1
        assert first[0].input_sha256 == compute_input_sha256(trial, PROMPT_VERSION)

        # Strip digests from cached prediction: strict scoring AND resume must BOTH reject it!
        out_path = tmp_path / "llama-3.3-70b_predictions.jsonl"
        legacy_missing = first[0].model_copy(update={"abstract_sha256": None, "input_sha256": None})
        out_path.write_text(legacy_missing.model_dump_json() + "\n", encoding="utf-8")
        assert prediction_matches_trial(legacy_missing, trial, require_digest=True) is False

        rerun = run_model_benchmark(
            spec,
            [trial],
            tmp_path,
            api_key="k",
            sleep_s=0,
            require_digest_ncts={"NCT00205179"},
            client=client,
        )
        assert calls == 2
        assert prediction_matches_trial(rerun[0], trial, require_digest=True) is True

        # Title-only change invalidates cached input_sha256 in both scoring and resume!
        renamed_trial = trial.model_copy(update={"article_title": "Changed Title Only"})
        assert prediction_matches_trial(rerun[0], renamed_trial, require_digest=True) is False
        rerun_title = run_model_benchmark(
            spec,
            [renamed_trial],
            tmp_path,
            api_key="k",
            sleep_s=0,
            require_digest_ncts={"NCT00205179"},
            client=client,
        )
        assert calls == 3
        assert rerun_title[0].input_sha256 == compute_input_sha256(renamed_trial, PROMPT_VERSION)

        # Tampered abstract bytes with stale stored hash raises ValueError in invoke_model_once
        tampered = trial.model_copy(update={"abstract_text": "Tampered text! " * 20})
        with pytest.raises(ValueError, match="live abstract_text bytes"):
            invoke_model_once(client, spec, "k", tampered)

        # Explicit legacy snapshot compatibility boundary:
        # - Fails closed without explicit legacy_snapshot_digests
        legacy_pre_cutoff = first[0].model_copy(
            update={"input_sha256": None, "timestamp_utc": "2026-12-02T22:15:00Z"}
        )
        assert prediction_matches_trial(legacy_pre_cutoff, trial, require_digest=True) is False
        # - Accepted ONLY when bound to matching live (abstract_sha256, article_title_sha256) snapshot
        snap = {
            (trial.nct_id, trial.pmid): (
                trial.actual_abstract_sha256(),
                trial.actual_title_sha256(),
            )
        }
        assert (
            prediction_matches_trial(
                legacy_pre_cutoff, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is True
        )
        # - Title-only tamper STILL fails closed even under legacy snapshot bindings!
        assert (
            prediction_matches_trial(
                legacy_pre_cutoff,
                renamed_trial,
                require_digest=True,
                legacy_snapshot_digests=snap,
            )
            is False
        )
        # - Post-cutoff predictions lacking input_sha256 fail closed even under snapshot bindings!
        post_cutoff_missing = legacy_pre_cutoff.model_copy(
            update={"timestamp_utc": "2026-12-02T22:25:00Z"}
        )
        assert post_cutoff_missing.timestamp_utc > LEGACY_SNAPSHOT_CUTOFF_UTC
        assert (
            prediction_matches_trial(
                post_cutoff_missing, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is False
        )

        # P0 #3 regressions: empty timestamp, timezone-offset timestamp after/before UTC cutoff,
        # alternate prompt_version, and model override identity checks!
        empty_ts = legacy_pre_cutoff.model_copy(update={"timestamp_utc": ""})
        assert (
            prediction_matches_trial(
                empty_ts, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is False
        )
        # 18:00-05:00 == 23:00Z (> 22:20Z cutoff), despite lexicographically sorting < "2026-12-02T22:20:00Z"!
        offset_after_cutoff = legacy_pre_cutoff.model_copy(
            update={"timestamp_utc": "2026-12-02T18:00:00-05:00"}
        )
        assert (
            prediction_matches_trial(
                offset_after_cutoff, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is False
        )
        # 17:00-05:00 == 22:00Z (<= 22:20Z cutoff) and exact cutoff 22:20:00Z succeed;
        # P2 #2: offset conversion overflow (0001-01-01T00:00:00+01:00) cleanly fails closed!
        offset_before_cutoff = legacy_pre_cutoff.model_copy(
            update={"timestamp_utc": "2026-12-02T17:00:00-05:00"}
        )
        at_cutoff = legacy_pre_cutoff.model_copy(
            update={"timestamp_utc": LEGACY_SNAPSHOT_CUTOFF_UTC}
        )
        overflow_ts = legacy_pre_cutoff.model_copy(
            update={"timestamp_utc": "0001-01-01T00:00:00+01:00"}
        )
        assert (
            prediction_matches_trial(
                offset_before_cutoff, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is True
        )
        assert (
            prediction_matches_trial(
                at_cutoff, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is True
        )
        assert (
            prediction_matches_trial(
                overflow_ts, trial, require_digest=True, legacy_snapshot_digests=snap
            )
            is False
        )

        # Alternate prompt_version with valid fingerprint fails default scoring & resume unless explicitly expected
        alt_pv_pred = first[0].model_copy(
            update={
                "prompt_version": "extract-v2",
                "input_sha256": compute_input_sha256(trial, "extract-v2"),
            }
        )
        assert prediction_matches_trial(alt_pv_pred, trial, require_digest=True) is False
        assert (
            evaluate_against_silver([trial], [alt_pv_pred], require_digest_ncts={"NCT00205179"})[
                "n_matched_predictions"
            ]
            == 0
        )
        assert (
            prediction_matches_trial(
                alt_pv_pred,
                trial,
                require_digest=True,
                expected_prompt_version="extract-v2",
            )
            is True
        )

        # P0 #3 end-to-end partial model override:
        # Original model caches [trial, trial2] in the canonical alias file; a partial override (limit=1)
        # MUST isolate its cache file, leave the original file untouched, and report BOTH models in compare!
        trial2 = trial.model_copy(
            update={
                "nct_id": "NCT00205180",
                "pmid": "26401780",
                "article_title": "Second Randomized Trial of Oral Drug",
            }
        )
        out_path.unlink(missing_ok=True)
        orig_two = run_model_benchmark(
            spec,
            [trial, trial2],
            tmp_path,
            api_key="k",
            sleep_s=0,
            require_digest_ncts={"NCT00205179"},
            client=client,
        )
        assert len(orig_two) == 2
        orig_bytes_before_override = out_path.read_bytes()

        override_spec = replace(spec, model_id="vendor/regex-override-70b")
        assert (
            prediction_matches_trial(
                first[0],
                trial,
                require_digest=True,
                expected_model_id=override_spec.model_id,
                expected_provider=override_spec.provider,
            )
            is False
        )
        calls_before_override = calls
        override_res = run_model_benchmark(
            override_spec,
            [trial, trial2],
            tmp_path,
            api_key="k",
            limit=1,
            sleep_s=0,
            require_digest_ncts={"NCT00205179"},
            client=client,
        )
        assert calls == calls_before_override + 1
        assert len(override_res) == 1
        assert override_res[0].model_id == override_spec.model_id
        assert override_res[0].prompt_version == PROMPT_VERSION
        assert out_path.read_bytes() == orig_bytes_before_override
        iso_path = prediction_file_for(tmp_path, override_spec.alias, spec=override_spec)
        assert iso_path != out_path and iso_path.exists()

        # Run build_benchmark_report end-to-end on the directory containing BOTH original & partial override!
        report_data_dir = tmp_path / "e2e_data"
        report_data_dir.mkdir()
        (report_data_dir / "silver_trials_200.jsonl").write_text(
            trial.model_dump_json() + "\n" + trial2.model_dump_json() + "\n", encoding="utf-8"
        )
        (report_data_dir / "silver_manifest_200.jsonl").write_text(
            trial.to_manifest().model_dump_json()
            + "\n"
            + trial2.to_manifest().model_dump_json()
            + "\n",
            encoding="utf-8",
        )
        adj1 = TrialLinkageRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            abstract_sha256=compute_abstract_sha256(trial.abstract_text),
            article_title_sha256=compute_title_sha256(trial.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=True,
            reason="Verified primary report 1.",
        )
        adj2 = TrialLinkageRecord(
            nct_id=trial2.nct_id,
            pmid=trial2.pmid,
            abstract_sha256=compute_abstract_sha256(trial2.abstract_text),
            article_title_sha256=compute_title_sha256(trial2.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=False,
            reason="Verified primary report 2.",
        )
        (report_data_dir / "linkage_adjudication_200.jsonl").write_text(
            adj1.model_dump_json() + "\n" + adj2.model_dump_json() + "\n", encoding="utf-8"
        )
        e2e_summary = build_benchmark_report(report_data_dir, tmp_path)
        reported_by_mid = {row["model_id"]: row for row in e2e_summary["leaderboard"]}
        assert set(reported_by_mid.keys()) == {spec.model_id, override_spec.model_id}
        assert reported_by_mid[spec.model_id]["n_matched_predictions"] == 2
        assert reported_by_mid[override_spec.model_id]["n_matched_predictions"] == 1
        assert reported_by_mid[override_spec.model_id]["tier"] == "open_weight"

        # P1 #1 regressions: rejected inputs (tampered abstract, modified registry label vs manifest,
        # title-only adjudication failure, or duplicate valid cache rows) leave cache intact & send 0 requests!
        out_path.write_text(first[0].model_dump_json() + "\n", encoding="utf-8")
        cached_bytes_before = out_path.read_bytes()
        calls_before_preflight = calls
        with pytest.raises(ValueError, match="live abstract_text bytes"):
            run_model_benchmark(
                spec,
                [tampered],
                tmp_path,
                api_key="k",
                sleep_s=0,
                require_digest_ncts={"NCT00205179"},
                client=client,
            )
        assert calls == calls_before_preflight
        assert out_path.read_bytes() == cached_bytes_before

        tampered_label = trial.model_copy(
            update={
                "registry_labels": trial.registry_labels.model_copy(
                    update={"enrollment_n": (trial.registry_labels.enrollment_n or 0) + 3000}
                )
            }
        )
        with pytest.raises(ValueError, match="disagrees with committed silver manifest"):
            run_model_benchmark(
                spec,
                [tampered_label],
                tmp_path,
                api_key="k",
                sleep_s=0,
                require_digest_ncts={"NCT00205179"},
                silver_manifest=[trial.to_manifest()],
                client=client,
            )
        assert calls == calls_before_preflight
        assert out_path.read_bytes() == cached_bytes_before

        with pytest.raises(ValueError, match="failed linkage adjudication"):
            run_model_benchmark(
                spec,
                [renamed_trial],
                tmp_path,
                api_key="k",
                sleep_s=0,
                require_digest_ncts={"NCT00205179"},
                adjudications=[adj1],
                client=client,
            )
        assert calls == calls_before_preflight
        assert out_path.read_bytes() == cached_bytes_before

        # P1 #2 regression: duplicate lineage-valid rows in BOTH orders fail closed identically across
        # resume, silver scoring, and gold scoring without mutating cache or sending requests!
        dup_b = first[0].model_copy(
            update={
                "extraction": first[0].extraction.model_copy(
                    update={
                        "enrollment_n": first[0].extraction.enrollment_n.model_copy(
                            update={"value": 999}
                        )
                    }
                )
            }
        )
        gold_rec = GoldAuditRecord(
            nct_id=trial.nct_id,
            pmid=trial.pmid,
            abstract_sha256=compute_abstract_sha256(trial.abstract_text),
            article_title_sha256=compute_title_sha256(trial.article_title),
            auditor="tester",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=240,
                    stated_in_abstract=True,
                    registry_drift=False,
                    evidence_quote="240 patients",
                ),
                "study_phase": GoldFieldAudit(
                    field_status="unreported",
                    gold_value=None,
                    stated_in_abstract=False,
                    registry_drift=False,
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported",
                    gold_value=None,
                    stated_in_abstract=False,
                    registry_drift=False,
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported",
                    gold_value=None,
                    stated_in_abstract=False,
                    registry_drift=False,
                ),
                "arm_count": GoldFieldAudit(
                    field_status="unreported",
                    gold_value=None,
                    stated_in_abstract=False,
                    registry_drift=False,
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported",
                    gold_value=None,
                    stated_in_abstract=False,
                    registry_drift=False,
                ),
            },
        )
        for pair_order in ([first[0], dup_b], [dup_b, first[0]]):
            dup_text = "\n".join(r.model_dump_json() for r in pair_order) + "\n"
            out_path.write_text(dup_text, encoding="utf-8")
            with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
                run_model_benchmark(
                    spec,
                    [trial],
                    tmp_path,
                    api_key="k",
                    sleep_s=0,
                    require_digest_ncts={"NCT00205179"},
                    client=client,
                )
            assert calls == calls_before_preflight
            assert out_path.read_text(encoding="utf-8") == dup_text
            with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
                evaluate_against_silver([trial], pair_order, require_digest_ncts={"NCT00205179"})
            with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
                evaluate_against_gold(
                    [trial], [gold_rec], pair_order, require_digest_ncts={"NCT00205179"}
                )


def test_sixth_pass_context_filenames_alternate_prompt_and_multi_provider_compare(
    tmp_path: Path,
) -> None:
    # P2 #2: Canonical six filenames preserved identically
    for alias, spec in MODEL_PRESETS.items():
        assert prediction_file_for(tmp_path, alias, spec=spec).name == f"{alias}_predictions.jsonl"
    assert (
        prediction_file_for(tmp_path, "regex_baseline").name == "regex_baseline_predictions.jsonl"
    )

    # P2 #2: Context-scoped filenames are collision-resistant for audit/a vs audit_a across
    # alias, model_id, and prompt_version
    base_spec = MODEL_PRESETS["llama-3.3-70b"]
    p_alias_slash = prediction_file_for(tmp_path, "audit/a")
    p_alias_under = prediction_file_for(tmp_path, "audit_a")
    assert p_alias_slash != p_alias_under

    p_model_slash = prediction_file_for(
        tmp_path, base_spec.alias, spec=replace(base_spec, model_id="audit/a")
    )
    p_model_under = prediction_file_for(
        tmp_path, base_spec.alias, spec=replace(base_spec, model_id="audit_a")
    )
    assert p_model_slash != p_model_under

    p_pv_slash = prediction_file_for(
        tmp_path, base_spec.alias, spec=base_spec, prompt_version="audit/a"
    )
    p_pv_under = prediction_file_for(
        tmp_path, base_spec.alias, spec=base_spec, prompt_version="audit_a"
    )
    assert p_pv_slash != p_pv_under

    # P0 #2: Alternate prompt_version ("extract-audit-v2") end-to-end run, resume, and compare,
    # PLUS same model_id across two different providers ("openai" and "openrouter")!
    trial = _sample_trial("NCT00300001", "99991001")
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()
    (data_dir / "silver_trials_200.jsonl").write_text(
        trial.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    adj = TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=compute_abstract_sha256(trial.abstract_text),
        article_title_sha256=compute_title_sha256(trial.article_title),
        linkage_status="verified_nct_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Verified primary report.",
    )
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        adj.model_dump_json() + "\n", encoding="utf-8"
    )

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 180, "cost": 0.0002},
            },
        )

    alt_prompt_spec = replace(MODEL_PRESETS["gpt-4.1-mini"], model_id="gpt-4.1-mini")
    openai_spec = ModelSpec(
        alias="gpt-4.1-mini",
        model_id="gpt-4.1-mini",
        provider="openai",
        tier="frontier",
        env_var="OPENAI_API_KEY",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
    )
    openrouter_spec = ModelSpec(
        alias="gpt-4.1-mini",
        model_id="gpt-4.1-mini",
        provider="openrouter",
        tier="frontier",
        env_var="OPENROUTER_API_KEY",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Run with alternate prompt_version="extract-audit-v2" and verify resume reuses cache
        r1 = run_model_benchmark(
            alt_prompt_spec,
            [trial],
            art_dir,
            api_key="k",
            sleep_s=0,
            expected_prompt_version="extract-audit-v2",
            client=client,
        )
        assert calls == 1 and len(r1) == 1
        assert r1[0].prompt_version == "extract-audit-v2"
        assert r1[0].input_sha256 == compute_input_sha256(trial, "extract-audit-v2")

        r1_resume = run_model_benchmark(
            alt_prompt_spec,
            [trial],
            art_dir,
            api_key="k",
            sleep_s=0,
            expected_prompt_version="extract-audit-v2",
            client=client,
        )
        assert calls == 1 and len(r1_resume) == 1

        # Compare single alternate-prompt file end-to-end: must match 1/1 and score 1.0!
        alt_summary = build_benchmark_report(data_dir, art_dir)
        assert alt_summary["models_evaluated"] == 1
        row = alt_summary["leaderboard"][0]
        assert row["model_id"] == "gpt-4.1-mini"
        assert row["provider"] == "openrouter"
        assert row["prompt_version"] == "extract-audit-v2"
        assert row["n_predicted_trials_raw"] == 1
        assert row["n_matched_predictions"] == 1
        assert row["overall_exact_accuracy"] == 1.0

        # 2. Add SAME model_id ("gpt-4.1-mini") across TWO different providers (openai + openrouter)
        run_model_benchmark(openai_spec, [trial], art_dir, api_key="k", sleep_s=0, client=client)
        run_model_benchmark(
            openrouter_spec, [trial], art_dir, api_key="k", sleep_s=0, client=client
        )
        assert calls == 3

        multi_summary = build_benchmark_report(data_dir, art_dir)
        assert multi_summary["models_evaluated"] == 3
        ctxs = {
            (r["model_id"], r["provider"], r["prompt_version"])
            for r in multi_summary["leaderboard"]
        }
        assert ctxs == {
            ("gpt-4.1-mini", "openrouter", "extract-audit-v2"),
            ("gpt-4.1-mini", "openai", PROMPT_VERSION),
            ("gpt-4.1-mini", "openrouter", PROMPT_VERSION),
        }
        report_keys = [r["report_key"] for r in multi_summary["leaderboard"]]
        assert len(set(report_keys)) == 3
        assert all(r["n_matched_predictions"] == 1 for r in multi_summary["leaderboard"])
        assert all(r["overall_exact_accuracy"] == 1.0 for r in multi_summary["leaderboard"])
        assert len(multi_summary["pairwise_comparisons"]) == 3
        case_keys = set(multi_summary["inspectable_cases"][0]["model_outputs"].keys())
        assert case_keys == set(report_keys)

        # 3. Duplicate IDENTICAL (model_id, provider, prompt_version) across two files fails closed
        dup_copy = art_dir / "duplicate_copy_predictions.jsonl"
        orig_iso = prediction_file_for(
            art_dir,
            alt_prompt_spec.alias,
            spec=alt_prompt_spec,
            prompt_version="extract-audit-v2",
        )
        dup_copy.write_text(orig_iso.read_text(encoding="utf-8"), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate prediction files found for context"):
            build_benchmark_report(data_dir, art_dir)
        dup_copy.unlink()

        # 4. Unsupported contexts rejected explicitly before computing metrics
        bad_rules = r1[0].model_copy(update={"prompt_version": "rules-v1"})
        bad_path = art_dir / "unsupported_rules_predictions.jsonl"
        bad_path.write_text(bad_rules.model_dump_json() + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported prompt_version 'rules-v1'"):
            build_benchmark_report(data_dir, art_dir)
        bad_path.unlink()

        bad_alt_no_digest = r1[0].model_copy(update={"input_sha256": None})
        bad_alt_path = art_dir / "unsupported_alt_nodigest_predictions.jsonl"
        bad_alt_path.write_text(bad_alt_no_digest.model_dump_json() + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported alternate prompt_version"):
            build_benchmark_report(data_dir, art_dir)
        bad_alt_path.unlink()


def test_seventh_pass_collision_free_context_ids_and_runner_preflight_rejection(
    tmp_path: Path,
) -> None:
    trial = _sample_trial()
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()

    (data_dir / "silver_trials_200.jsonl").write_text(
        trial.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        trial.to_manifest().model_dump_json() + "\n", encoding="utf-8"
    )
    adj = TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=compute_abstract_sha256(trial.abstract_text),
        article_title_sha256=compute_title_sha256(trial.article_title),
        linkage_status="verified_nct_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Verified primary report.",
    )
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        adj.model_dump_json() + "\n", encoding="utf-8"
    )

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(SAMPLE_PAYLOAD)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0005},
            },
        )

    # P1 #3: Hosted rules-v1 request MUST be rejected pre-flight BEFORE any HTTP call or cache write
    bad_hosted_spec = ModelSpec(
        alias="hosted-bad-rules",
        model_id="openai/gpt-4.1-mini",
        provider="openrouter",
        tier="frontier",
        env_var="OPENROUTER_API_KEY",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
    )
    bad_cache_path = prediction_file_for(
        art_dir, bad_hosted_spec.alias, spec=bad_hosted_spec, prompt_version="rules-v1"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="Unsupported prompt_version 'rules-v1'"):
            run_model_benchmark(
                bad_hosted_spec,
                [trial],
                art_dir,
                api_key="k",
                sleep_s=0,
                expected_prompt_version="rules-v1",
                client=client,
            )
        with pytest.raises(ValueError, match="Unsupported prompt_version 'rules-v1'"):
            invoke_model_once(
                client,
                bad_hosted_spec,
                "k",
                trial,
                prompt_version="rules-v1",
            )
        assert calls == 0
        assert not bad_cache_path.exists()

        # P0 #2: Seven-context comparison including two tuples whose naive display labels collide:
        #   ("audit-x", "openrouter", "x (openai, y")
        #   ("audit-x (openrouter, x", "openai", "y")
        seven_contexts: list[tuple[str, str, str, str]] = [
            ("colliding-a", "audit-x", "openrouter", "x (openai, y"),
            ("colliding-b", "audit-x (openrouter, x", "openai", "y"),
            ("ctx-3", "model-alpha", "openai", PROMPT_VERSION),
            ("ctx-4", "model-beta", "openrouter", PROMPT_VERSION),
            ("ctx-5", "model-beta", "openai", PROMPT_VERSION),
            ("ctx-6", "model-gamma", "openrouter", "extract-audit-v2"),
            ("ctx-7", "model-delta", "openai", PROMPT_VERSION),
        ]
        for alias, mid, prov, pv in seven_contexts:
            spec = ModelSpec(
                alias=alias,
                model_id=mid,
                provider=prov,  # type: ignore[arg-type]
                tier="frontier",
                env_var="OPENROUTER_API_KEY" if prov == "openrouter" else "OPENAI_API_KEY",
                input_usd_per_1m=0.40,
                output_usd_per_1m=1.60,
            )
            res = run_model_benchmark(
                spec,
                [trial],
                art_dir,
                api_key="k",
                sleep_s=0,
                expected_prompt_version=pv,
                client=client,
            )
            assert len(res) == 1

        assert calls == 7

    summary = build_benchmark_report(data_dir, art_dir)
    assert summary["models_evaluated"] == 7
    assert len(summary["leaderboard"]) == 7

    # Every context has a distinct unambiguous context_id AND distinct report_key
    context_ids = [row["context_id"] for row in summary["leaderboard"]]
    report_keys = [row["report_key"] for row in summary["leaderboard"]]
    display_labels = [row["display_label"] for row in summary["leaderboard"]]
    assert len(set(context_ids)) == 7
    assert len(set(report_keys)) == 7
    # Display labels remain separate from identity (the two colliding tuples share their raw display label)
    assert display_labels.count("audit-x (openrouter, x (openai, y)") == 2

    # All C(7, 2) = 21 pairwise comparisons must be emitted with 21 unique context-ID pairs
    pairwise = summary["pairwise_comparisons"]
    assert len(pairwise) == 21
    pair_ids = {(row["model_a_id"], row["model_b_id"]) for row in pairwise}
    pair_keys = {(row["model_a"], row["model_b"]) for row in pairwise}
    assert len(pair_ids) == 21
    assert len(pair_keys) == 21

    # Inspectable cases retain all 7 distinct contexts in both model_outputs and model_outputs_by_context_id
    case0 = summary["inspectable_cases"][0]
    assert set(case0["model_outputs"].keys()) == set(report_keys)
    assert set(case0["model_outputs_by_context_id"].keys()) == set(context_ids)

    # Markdown report reflects all 21 pairs and distinct unambiguous labels
    md = (art_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "21 Pairs" in md


def test_dry_run_estimator_and_dotenv_loader(tmp_path: Path, monkeypatch) -> None:
    est = estimate_dry_run_cost(MODEL_PRESETS["claude-sonnet"], [_sample_trial()])
    assert est["n_trials"] == 1 and est["est_total_cost_usd"] > 0

    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTEST_BENCH_KEY=abc123\n", encoding="utf-8")
    monkeypatch.delenv("TEST_BENCH_KEY", raising=False)
    load_dotenv_if_present(env_file)
    assert env_file.exists()
    import os

    assert os.environ["TEST_BENCH_KEY"] == "abc123"
