"""Tests for cross-model comparison, fail-closed linkage, row-level cost provenance, and Holm tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from trial_extract_bench.cli import cmd_baseline, cmd_run
from trial_extract_bench.compare import (
    build_benchmark_report,
    compute_pairwise_comparisons,
    compute_slot_dispositions_and_quote_flags,
    infer_tier,
)
from trial_extract_bench.metrics import (
    default_expected_prompt_version,
    evaluate_against_silver,
)
from trial_extract_bench.prompts import PROMPT_VERSION, compute_input_sha256
from trial_extract_bench.schema import (
    AbstractSection,
    ModelPredictionRecord,
    RegistryLabels,
    TrialExtraction,
    TrialLinkageRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)


def _trial() -> TrialRecord:
    abstract = (
        "A randomized, double-blind, phase 3 study enrolled 205 patients into 2 arms "
        "comparing oral drug against placebo. " * 4
    )
    return TrialRecord(
        nct_id="NCT00000201",
        pmid="88880001",
        pub_year=2025,
        journal="Eval J",
        article_title="Eval Trial",
        abstract_text=abstract,
        abstract_sections=[AbstractSection(label=None, text=abstract)],
        abstract_sha256=compute_abstract_sha256(abstract),
        registry_labels=RegistryLabels(
            enrollment_n=200,
            enrollment_type="ACTUAL",
            study_phase="PHASE3",
            is_randomized=True,
            allocation_raw="RANDOMIZED",
            masking_level="TRIPLE_OR_QUADRUPLE_BLIND",
            masking_raw="TRIPLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-02T00:00:00Z",
    )


def _pred(
    trial: TrialRecord, model_id: str, provider: str, payload: dict, **extra: object
) -> ModelPredictionRecord:
    return ModelPredictionRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=compute_abstract_sha256(trial.abstract_text),
        input_sha256=compute_input_sha256(trial, "extract-v1"),
        model_id=model_id,
        provider=provider,
        prompt_version="extract-v1",
        extraction=TrialExtraction.model_validate(payload),
        schema_valid=True,
        latency_ms=420.0,
        input_tokens=450,
        output_tokens=190,
        cost_usd=0.001,
        raw_response="{}",
        timestamp_utc="2026-12-02T00:00:00Z",
        **extra,
    )


def _valid_adjudication(trial: TrialRecord, **overrides: object) -> TrialLinkageRecord:
    data: dict[str, object] = {
        "nct_id": trial.nct_id,
        "pmid": trial.pmid,
        "abstract_sha256": compute_abstract_sha256(trial.abstract_text),
        "article_title_sha256": compute_title_sha256(trial.article_title),
        "ctgov_start_year": 2020,
        "pub_year": 2025,
        "pubmed_databank_ncts": [trial.nct_id],
        "abstract_mentioned_ncts": [],
        "pubmed_publication_types": ["Randomized Controlled Trial"],
        "linkage_status": "verified_nct_primary",
        "article_class": "primary_report",
        "eligible_for_silver": True,
        "eligible_for_gold": True,
        "reason": "Verified primary report.",
    }
    data.update(overrides)
    return TrialLinkageRecord.model_validate(data)


def test_mutually_exclusive_dispositions_orthogonal_quote_flags_and_row_cost_provenance(
    tmp_path: Path,
) -> None:
    trial = _trial()
    payload_a = {
        "enrollment_n": {"value": 205, "quote": "205 patients", "confidence": 0.9},
        "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
        "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
        "masking_level": {"value": "DOUBLE_BLIND", "quote": "double-blind", "confidence": 0.9},
        "arm_count": {"value": None, "quote": None, "confidence": 0.2},
        "intervention_type": {
            "value": "BIOLOGICAL",
            "quote": "fabricated quote",
            "confidence": 0.6,
        },
    }
    payload_b = {
        "enrollment_n": {"value": 200, "quote": "205 patients", "confidence": 0.9},
        "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
        "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
        "masking_level": {
            "value": "TRIPLE_OR_QUADRUPLE_BLIND",
            "quote": "double-blind",
            "confidence": 0.9,
        },
        "arm_count": {"value": 2, "quote": "2 arms", "confidence": 0.9},
        "intervention_type": {"value": "DRUG", "quote": "oral drug", "confidence": 0.9},
    }
    # OpenRouter row that fell back to rate_card_estimate must NOT count as provider_reported!
    pred_openrouter_fallback = _pred(
        trial, "model-a", "openrouter", payload_a, cost_source="rate_card_estimate"
    )
    # Legacy row with cost_source=None must be aggregated under legacy_untagged!
    pred_legacy = _pred(trial, "model-b", "anthropic", payload_b, cost_source=None)

    disp, qflags = compute_slot_dispositions_and_quote_flags([trial], [pred_openrouter_fallback])
    assert sum(disp.values()) == 6
    assert disp["exact_match"] == 2
    assert disp["enrollment_within_5pct_drift"] == 1
    assert disp["masking_granularity_drift"] == 1
    assert disp["explicit_abstention"] == 1
    assert disp["wrong_category"] == 1
    assert sum(qflags.values()) == 5
    assert qflags["ungrounded_quote"] == 1

    pair = compute_pairwise_comparisons(
        [trial], {"model-a": [pred_openrouter_fallback], "model-b": [pred_legacy]}
    )
    assert len(pair) == 1
    assert pair[0]["a_only_correct"] == 0
    assert pair[0]["b_only_correct"] == 4
    assert pair[0]["verdict"] == "No difference detected"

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
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        _valid_adjudication(trial).model_dump_json() + "\n", encoding="utf-8"
    )
    (art_dir / "a_predictions.jsonl").write_text(
        pred_openrouter_fallback.model_dump_json() + "\n", encoding="utf-8"
    )
    (art_dir / "b_predictions.jsonl").write_text(
        pred_legacy.model_dump_json() + "\n", encoding="utf-8"
    )

    summary = build_benchmark_report(data_dir, art_dir)
    assert summary["models_evaluated"] == 2
    assert summary["leaderboard"][0]["model_id"] == "model-b"
    cs = summary["cost_summary"]
    assert cs["provider_reported_eligible_usd"] == 0.0
    assert cs["provider_reported_rows_eligible"] == 0
    assert cs["rate_card_estimated_eligible_usd"] == 0.001
    assert cs["rate_card_estimated_rows_eligible"] == 1
    assert cs["legacy_untagged_eligible_usd"] == 0.001
    assert cs["legacy_untagged_rows_eligible"] == 1
    assert cs["combined_eligible_usd"] == 0.002


def test_build_benchmark_report_fails_closed_when_adjudication_missing_or_stale(
    tmp_path: Path,
) -> None:
    trial = _trial()
    pred = _pred(
        trial,
        "model-a",
        "openrouter",
        {
            "enrollment_n": {"value": 200, "quote": "205 patients", "confidence": 0.9},
            "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
            "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
            "masking_level": {"value": "DOUBLE_BLIND", "quote": "double-blind", "confidence": 0.9},
            "arm_count": {"value": 2, "quote": "2 arms", "confidence": 0.9},
            "intervention_type": {"value": "DRUG", "quote": "oral drug", "confidence": 0.9},
        },
    )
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
    (art_dir / "a_predictions.jsonl").write_text(pred.model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="No eligible trials remain"):
        build_benchmark_report(data_dir, art_dir)

    stale = _valid_adjudication(trial, pmid="77770000")
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        stale.model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="No eligible trials remain"):
        build_benchmark_report(data_dir, art_dir)


def test_fifth_pass_manifest_consumption_mixed_identity_hosted_regex_and_duplicate_predictions(
    tmp_path: Path,
) -> None:
    trial = _trial()
    payload_good = {
        "enrollment_n": {"value": 200, "quote": "205 patients", "confidence": 0.9},
        "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
        "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
        "masking_level": {
            "value": "TRIPLE_OR_QUADRUPLE_BLIND",
            "quote": "double-blind",
            "confidence": 0.9,
        },
        "arm_count": {"value": 2, "quote": "2 arms", "confidence": 0.9},
        "intervention_type": {"value": "DRUG", "quote": "oral drug", "confidence": 0.9},
    }
    payload_bad = {
        **payload_good,
        "enrollment_n": {"value": 999, "quote": "205 patients", "confidence": 0.9},
    }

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
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        _valid_adjudication(trial).model_dump_json() + "\n", encoding="utf-8"
    )

    # P0 #3: Hosted model whose ID contains "regex" still uses hosted PROMPT_VERSION & open_weight tier!
    hosted_regex_mid = "vendor/regex-coder-70b"
    assert default_expected_prompt_version("openrouter", hosted_regex_mid) == PROMPT_VERSION
    assert infer_tier(hosted_regex_mid, "openrouter") == "open_weight"
    pred_hosted_regex = _pred(trial, hosted_regex_mid, "openrouter", payload_good)
    pred_other = _pred(trial, "model-other", "anthropic", payload_bad)

    (art_dir / "hosted_regex_predictions.jsonl").write_text(
        pred_hosted_regex.model_dump_json() + "\n", encoding="utf-8"
    )
    summary_ok = build_benchmark_report(data_dir, art_dir)
    assert summary_ok["leaderboard"][0]["model_id"] == hosted_regex_mid
    assert summary_ok["leaderboard"][0]["tier"] == "open_weight"
    assert summary_ok["leaderboard"][0]["overall_exact_accuracy"] == 1.0

    # P0 #3: Mixed-identity prediction file is rejected cleanly by compare
    (art_dir / "hosted_regex_predictions.jsonl").write_text(
        pred_hosted_regex.model_dump_json() + "\n" + pred_other.model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Mixed model/provider/prompt_version identities"):
        build_benchmark_report(data_dir, art_dir)

    # P1 #2: Duplicate lineage-valid rows for the same trial fail closed identically in BOTH orders
    pred_dup_a = _pred(trial, hosted_regex_mid, "openrouter", payload_good)
    pred_dup_b = _pred(trial, hosted_regex_mid, "openrouter", payload_bad)
    for ordered_dups in ([pred_dup_a, pred_dup_b], [pred_dup_b, pred_dup_a]):
        with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
            evaluate_against_silver([trial], ordered_dups)
        with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
            compute_slot_dispositions_and_quote_flags([trial], ordered_dups)
        with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
            compute_pairwise_comparisons([trial], {hosted_regex_mid: ordered_dups})
        (art_dir / "hosted_regex_predictions.jsonl").write_text(
            "\n".join(p.model_dump_json() for p in ordered_dups) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Duplicate lineage-valid prediction"):
            build_benchmark_report(data_dir, art_dir)

    # Restore clean prediction file, then tamper ONLY registry_labels.enrollment_n by +3000 while keeping
    # prose hashes untouched: compare, baseline, and run MUST ALL fail closed!
    (art_dir / "hosted_regex_predictions.jsonl").write_text(
        pred_hosted_regex.model_dump_json() + "\n", encoding="utf-8"
    )
    tampered_label_trial = trial.model_copy(
        update={
            "registry_labels": trial.registry_labels.model_copy(
                update={"enrollment_n": (trial.registry_labels.enrollment_n or 0) + 3000}
            )
        }
    )
    assert tampered_label_trial.has_valid_abstract_digest() is True
    (data_dir / "silver_trials_200.jsonl").write_text(
        tampered_label_trial.model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="disagrees with committed silver manifest"):
        build_benchmark_report(data_dir, art_dir)
    with pytest.raises(ValueError, match="disagrees with committed silver manifest"):
        cmd_baseline(
            argparse.Namespace(data_dir=str(data_dir), artifacts_dir=str(art_dir), check=True)
        )
    with pytest.raises(ValueError, match="disagrees with committed silver manifest"):
        cmd_run(
            argparse.Namespace(
                data_dir=str(data_dir),
                artifacts_dir=str(art_dir),
                preset="llama-3.3-70b",
                all=False,
                model_id=None,
                limit=1,
                sleep=0.0,
                workers=1,
                dry_run=True,
            )
        )


def test_ninth_pass_provenance_audit_count_derived_for_partial_complete_and_empty_runs(
    tmp_path: Path,
) -> None:
    import json

    from trial_extract_bench.audit_cli import load_jsonl_models
    from trial_extract_bench.regex_baseline import run_regex_baseline
    from trial_extract_bench.schema import GoldAuditRecord, GoldFieldAudit

    repo_root = Path(__file__).resolve().parents[1]
    committed_summary = json.loads(
        (repo_root / "artifacts" / "benchmark_summary.json").read_text(encoding="utf-8")
    )
    assert committed_summary["n_gold_audited_trials"] == 36
    assert (
        "The 36-trial reference audit is an AI-assisted reference audit under codebook-v2."
        in committed_summary["methodology"]["audit_provenance_scope"]
    )

    # Synthetic 2-trial run: verify complete (2), partial (1), and empty (0) provenance strings
    base = _trial()
    t1 = base.model_copy(update={"nct_id": "NCT00009001", "pmid": "99000001"})
    t2 = base.model_copy(update={"nct_id": "NCT00009002", "pmid": "99000002"})

    def _mk_adj(t: TrialRecord) -> TrialLinkageRecord:
        return TrialLinkageRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=compute_title_sha256(t.article_title),
            linkage_status="verified_nct_primary",
            article_class="primary_report",
            eligible_for_silver=True,
            eligible_for_gold=True,
            reason="Verified primary trial.",
        )

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()
    (data_dir / "silver_trials_200.jsonl").write_text(
        t1.model_dump_json() + "\n" + t2.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "silver_manifest_200.jsonl").write_text(
        t1.to_manifest().model_dump_json() + "\n" + t2.to_manifest().model_dump_json() + "\n",
        encoding="utf-8",
    )
    (data_dir / "gold_audit_queue_40.jsonl").write_text(
        t1.model_dump_json() + "\n" + t2.model_dump_json() + "\n", encoding="utf-8"
    )
    (data_dir / "gold_audit_queue_manifest_40.jsonl").write_text(
        t1.to_manifest().model_dump_json() + "\n" + t2.to_manifest().model_dump_json() + "\n",
        encoding="utf-8",
    )
    (data_dir / "linkage_adjudication_200.jsonl").write_text(
        _mk_adj(t1).model_dump_json() + "\n" + _mk_adj(t2).model_dump_json() + "\n",
        encoding="utf-8",
    )
    preds = run_regex_baseline([t1, t2])
    (art_dir / "regex_baseline_predictions.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n", encoding="utf-8"
    )

    def _gold_for(t: TrialRecord) -> GoldAuditRecord:
        return GoldAuditRecord(
            nct_id=t.nct_id,
            pmid=t.pmid,
            abstract_sha256=t.abstract_sha256,
            article_title_sha256=compute_title_sha256(t.article_title),
            auditor="Dr. Test",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=205,
                    stated_in_abstract=True,
                    registry_drift=True,
                    evidence_quote="205 patients",
                ),
                "study_phase": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "is_randomized": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "masking_level": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "arm_count": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
                "intervention_type": GoldFieldAudit(
                    field_status="unreported", gold_value=None, stated_in_abstract=False
                ),
            },
            revision_history=[
                {
                    "reviewer": "Dr. Test",
                    "timestamp_utc": "2026-12-02T00:00:00Z",
                    "codebook_version": "codebook-v2",
                    "summary": "Initial pass.",
                }
            ],
        )

    g1 = _gold_for(t1)
    g2 = _gold_for(t2)

    # Complete run (2/2)
    (data_dir / "gold_audit_40.jsonl").write_text(
        g1.model_dump_json() + "\n" + g2.model_dump_json() + "\n", encoding="utf-8"
    )
    complete = build_benchmark_report(data_dir, art_dir)
    assert complete["n_gold_audited_trials"] == 2
    assert complete["methodology"]["audit_provenance_scope"].startswith(
        "The 2-trial reference audit is an AI-assisted reference audit under codebook-v2."
    )

    # Partial run (1/2)
    (data_dir / "gold_audit_40.jsonl").write_text(g1.model_dump_json() + "\n", encoding="utf-8")
    partial = build_benchmark_report(data_dir, art_dir)
    assert partial["n_gold_audited_trials"] == 1
    assert partial["methodology"]["audit_provenance_scope"].startswith(
        "The 1-trial reference audit is an AI-assisted reference audit under codebook-v2."
    )
    assert "36-trial" not in partial["methodology"]["audit_provenance_scope"]

    # Empty gold audit (0/2)
    (data_dir / "gold_audit_40.jsonl").unlink()
    empty = build_benchmark_report(data_dir, art_dir)
    assert empty["n_gold_audited_trials"] == 0
    assert (
        empty["methodology"]["audit_provenance_scope"]
        == "No completed reference audit records were scored in this run."
    )

    # When hydrated locally, verify removing 1 of 36 committed audits yields "The 35-trial reference audit..."
    real_data = repo_root / "data"
    if (real_data / "silver_trials_200.jsonl").exists():
        import shutil

        scratch_data = tmp_path / "real_35_data"
        scratch_art = tmp_path / "real_35_art"
        scratch_data.mkdir()
        scratch_art.mkdir()
        for fname in (
            "silver_trials_200.jsonl",
            "silver_manifest_200.jsonl",
            "gold_audit_queue_40.jsonl",
            "gold_audit_queue_manifest_40.jsonl",
            "linkage_adjudication_200.jsonl",
        ):
            shutil.copy2(real_data / fname, scratch_data / fname)
        real_audits = load_jsonl_models(real_data / "gold_audit_40.jsonl", GoldAuditRecord)
        assert len(real_audits) == 36
        (scratch_data / "gold_audit_40.jsonl").write_text(
            "\n".join(a.model_dump_json() for a in real_audits[:35]) + "\n", encoding="utf-8"
        )
        shutil.copy2(
            repo_root / "artifacts" / "regex_baseline_predictions.jsonl",
            scratch_art / "regex_baseline_predictions.jsonl",
        )
        partial_35 = build_benchmark_report(scratch_data, scratch_art)
        assert partial_35["n_gold_audited_trials"] == 35
        assert partial_35["methodology"]["audit_provenance_scope"].startswith(
            "The 35-trial reference audit is an AI-assisted reference audit under codebook-v2."
        )
        assert "36-trial" not in partial_35["methodology"]["audit_provenance_scope"]
