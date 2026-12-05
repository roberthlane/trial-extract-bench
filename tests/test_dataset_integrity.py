"""Integrity checks over pinned ClinicalTrials.gov + PubMed manifests, hydrated abstracts, predictions, and audit."""

from __future__ import annotations

import json
from pathlib import Path

from trial_extract_bench.audit_cli import load_jsonl_models
from trial_extract_bench.linkage import (
    extract_nct_ids,
    filter_eligible_gold_audits,
    filter_eligible_trials,
    load_linkage_adjudications,
)
from trial_extract_bench.metrics import (
    build_legacy_snapshot_digests,
    evaluate_against_silver,
    verify_gold_field_evidence,
)
from trial_extract_bench.schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    ModelPredictionRecord,
    TrialManifestRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

EXPECTED_PREDICTION_FILES = [
    "claude-sonnet_predictions.jsonl",
    "gemini-3.5-flash_predictions.jsonl",
    "gpt-4.1-mini_predictions.jsonl",
    "llama-3.3-70b_predictions.jsonl",
    "qwen-2.5-72b_predictions.jsonl",
    "regex_baseline_predictions.jsonl",
]


def test_pinned_silver_manifests_and_optional_hydrated_corpus_integrity() -> None:
    silver_manifest_path = DATA_DIR / "silver_manifest_200.jsonl"
    queue_manifest_path = DATA_DIR / "gold_audit_queue_manifest_40.jsonl"
    assert silver_manifest_path.exists(), "silver_manifest_200.jsonl must be committed"
    assert queue_manifest_path.exists(), "gold_audit_queue_manifest_40.jsonl must be committed"

    # Committed manifests must contain zero publisher abstract prose
    for mpath in (silver_manifest_path, queue_manifest_path):
        raw = mpath.read_text(encoding="utf-8")
        assert '"abstract_text"' not in raw
        assert '"abstract_sections"' not in raw

    silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
        silver_manifest_path, TrialManifestRecord
    )
    queue_manifest: list[TrialManifestRecord] = load_jsonl_models(
        queue_manifest_path, TrialManifestRecord
    )
    assert len(silver_manifest) == 200
    assert len(queue_manifest) == 40

    ncts = [r.nct_id for r in silver_manifest]
    pmids = [r.pmid for r in silver_manifest]
    assert len(set(ncts)) == 200, "duplicate NCTId in silver manifest"
    assert len(set(pmids)) == 200, "duplicate PMID in silver manifest"
    for rec in silver_manifest:
        assert rec.has_valid_title_digest()

    silver_by_nct = {r.nct_id: r for r in silver_manifest}
    queue_ncts = [r.nct_id for r in queue_manifest]
    assert len(set(queue_ncts)) == 40
    assert set(queue_ncts).issubset(set(ncts))
    for qrec in queue_manifest:
        assert qrec == silver_by_nct[qrec.nct_id]

    # When hydrated local abstracts are present, verify exact live-byte parity with manifests
    silver_path = DATA_DIR / "silver_trials_200.jsonl"
    queue_path = DATA_DIR / "gold_audit_queue_40.jsonl"
    if silver_path.exists() and queue_path.exists():
        silver: list[TrialRecord] = load_jsonl_models(silver_path, TrialRecord)
        queue: list[TrialRecord] = load_jsonl_models(queue_path, TrialRecord)
        assert len(silver) == 200 and len(queue) == 40
        for rec, man in zip(silver, silver_manifest, strict=True):
            assert len(rec.abstract_text) >= 450
            assert rec.nct_id == man.nct_id and rec.pmid == man.pmid
            assert rec.actual_abstract_sha256() == rec.abstract_sha256 == man.abstract_sha256
            assert rec.actual_title_sha256() == man.article_title_sha256


def test_pinned_model_predictions_and_eligible_summary_integrity() -> None:
    silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
        DATA_DIR / "silver_manifest_200.jsonl", TrialManifestRecord
    )
    manifest_by_nct = {r.nct_id: r for r in silver_manifest}
    adjudications = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    assert len(adjudications) == 200

    # Every adjudication row must bind exact manifest (nct_id, pmid, abstract_sha256, article_title_sha256)
    for adj in adjudications:
        man = manifest_by_nct[adj.nct_id]
        assert adj.pmid == man.pmid
        assert adj.abstract_sha256 == man.abstract_sha256
        assert adj.article_title_sha256 == man.article_title_sha256

    raw_keys = {(r.nct_id, r.pmid) for r in silver_manifest}
    excluded_nct_set = {a.nct_id for a in adjudications if not a.eligible_for_silver}
    eligible_nct_set = {a.nct_id for a in adjudications if a.eligible_for_silver}
    replaced_ncts = {r.nct_id for r in adjudications if r.replaced_from_pmid is not None}
    legacy_digests = build_legacy_snapshot_digests(adjudications)

    assert len(eligible_nct_set) == 182
    assert len(excluded_nct_set) == 18
    assert replaced_ncts == {
        "NCT00205179",
        "NCT01653587",
        "NCT01672892",
        "NCT03015220",
        "NCT03519412",
        "NCT04343261",
    }

    summary_path = ARTIFACTS_DIR / "benchmark_summary.json"
    report_path = ARTIFACTS_DIR / "BENCHMARK_REPORT.md"
    assert summary_path.exists()
    assert report_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_raw_fetched_trials"] == 200
    assert summary["n_quarantined_trials"] == 18
    assert summary["n_silver_trials"] == 182
    assert summary["n_primary_report_trials"] == 143
    assert summary["n_pooled_report_trials"] == 15
    assert summary["n_substudy_trials"] == 24
    adj_by_nct = {a.nct_id: a for a in adjudications}
    assert adj_by_nct["NCT01927861"].article_class == "substudy_or_extension"
    assert adj_by_nct["NCT00834093"].article_class == "pooled_report"
    assert adj_by_nct["NCT02978326"].article_class == "primary_report"
    assert "no Part A efficacy analysis" in adj_by_nct["NCT02978326"].reason
    assert "276" in adj_by_nct["NCT02978326"].reason
    assert "153" in adj_by_nct["NCT02978326"].reason
    assert "zero analyses" not in adj_by_nct["NCT02978326"].reason
    assert adj_by_nct["NCT01107717"].article_class == "primary_report"
    assert summary["pending_replacement_candidates"] == []
    assert summary["models_evaluated"] == len(EXPECTED_PREDICTION_FILES)
    by_file = {row["prediction_file"]: row for row in summary["leaderboard"]}
    assert set(by_file.keys()) == set(EXPECTED_PREDICTION_FILES)

    # Row-level cost provenance integrity
    cs = summary["cost_summary"]
    assert cs["provider_reported_rows_raw"] == 18
    assert cs["provider_reported_rows_eligible"] == 18
    assert cs["rate_card_estimated_rows_raw"] == 12
    assert cs["rate_card_estimated_rows_eligible"] == 12
    assert cs["legacy_untagged_rows_raw"] == 970
    assert cs["legacy_untagged_rows_eligible"] == 880
    assert cs["zero_cost_local_rows_raw"] == 200
    assert cs["zero_cost_local_rows_eligible"] == 182
    assert (
        round(
            cs["provider_reported_raw_usd"]
            + cs["rate_card_estimated_raw_usd"]
            + cs["legacy_untagged_raw_usd"],
            6,
        )
        == cs["combined_raw_usd"]
    )
    assert (
        round(
            cs["provider_reported_eligible_usd"]
            + cs["rate_card_estimated_eligible_usd"]
            + cs["legacy_untagged_eligible_usd"],
            6,
        )
        == cs["combined_eligible_usd"]
    )

    # Replacement lineage vs schema validity vs quote quality integrity
    rq = summary["replacement_lineage_and_quality"]
    assert rq["replaced_trials_n"] == 6
    assert rq["expected_prediction_rows_n"] == 36
    assert rq["input_lineage_verified_rows_n"] == 36
    assert rq["schema_valid_rows_n"] == 35
    assert rq["schema_invalid_rows_n"] == 1
    assert rq["schema_invalid_details"][0]["nct_id"] == "NCT01672892"
    assert rq["non_null_fields_on_valid_rows_n"] == 145
    assert rq["quote_exact_n"] == 137
    assert rq["quote_normalized_only_n"] == 6
    assert rq["quote_ungrounded_n"] == 2
    assert rq["quote_missing_n"] == 0

    # Zero quarantined trials and zero abstract_excerpt prose in inspectable cases (Option B)
    assert len(summary["inspectable_cases"]) == 12
    case_ncts = {c["nct_id"] for c in summary["inspectable_cases"]}
    assert case_ncts.isdisjoint(excluded_nct_set)
    for case in summary["inspectable_cases"]:
        assert "abstract_excerpt" not in case
        assert case["abstract_sha256"] == manifest_by_nct[case["nct_id"]].abstract_sha256
        assert case["ctgov_url"] == f"https://clinicaltrials.gov/study/{case['nct_id']}"
        assert case["pubmed_url"] == f"https://pubmed.ncbi.nlm.nih.gov/{case['pmid']}/"

    # Full-text hydrated recomputation when local silver_trials_200.jsonl is hydrated
    silver_path = DATA_DIR / "silver_trials_200.jsonl"
    hydrated_silver: list[TrialRecord] | None = (
        load_jsonl_models(silver_path, TrialRecord) if silver_path.exists() else None
    )
    eligible_trials: list[TrialRecord] | None = None
    eligible_keys: set[tuple[str, str]] | None = None
    if hydrated_silver is not None:
        hydrated_by_nct = {r.nct_id: r for r in hydrated_silver}
        for adj in adjudications:
            trial = hydrated_by_nct[adj.nct_id]
            assert adj.abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
            assert adj.article_title_sha256 == compute_title_sha256(trial.article_title)
            expected_ncts = extract_nct_ids(f"{trial.article_title}\n{trial.abstract_text}")
            assert adj.abstract_mentioned_ncts == expected_ncts, (
                f"abstract_mentioned_ncts drift on {adj.nct_id}"
            )
        eligible_trials, excluded_records = filter_eligible_trials(hydrated_silver, adjudications)
        assert len(eligible_trials) == 182 and len(excluded_records) == 18
        eligible_keys = {(r.nct_id, r.pmid) for r in eligible_trials}

    for fname in EXPECTED_PREDICTION_FILES:
        pred_path = ARTIFACTS_DIR / fname
        assert pred_path.exists(), f"Missing pinned prediction file: {fname}"
        preds: list[ModelPredictionRecord] = load_jsonl_models(pred_path, ModelPredictionRecord)
        assert len(preds) == 200, f"{fname} must retain all 200 pinned raw predictions"
        assert {(p.nct_id, p.pmid) for p in preds} == raw_keys, (
            f"{fname} contains a prediction whose PMID does not match silver_manifest_200.jsonl"
        )
        by_nct = {p.nct_id: p for p in preds}
        for rnct in replaced_ncts:
            assert by_nct[rnct].abstract_sha256 == manifest_by_nct[rnct].abstract_sha256, (
                f"{fname} missing verified abstract_sha256 lineage on replaced trial {rnct}"
            )

        committed = by_file[fname]
        assert committed["n_trials"] == 182
        assert sum(committed["slot_dispositions"].values()) == committed["total_evaluatable_slots"]
        if eligible_trials is not None and eligible_keys is not None:
            eligible_preds = [p for p in preds if (p.nct_id, p.pmid) in eligible_keys]
            recomputed = evaluate_against_silver(
                eligible_trials,
                eligible_preds,
                require_digest_ncts=replaced_ncts,
                legacy_snapshot_digests=legacy_digests,
            )
            assert committed["model_id"] == recomputed["model_id"]
            assert committed["overall_exact_accuracy"] == recomputed["overall_exact_accuracy"]
            assert committed["overall_coverage"] == recomputed["overall_coverage"]
            assert committed["schema_valid_rate"] == recomputed["schema_valid_rate"]
            assert (
                committed["quote_substring_match_rate"] == recomputed["quote_substring_match_rate"]
            )


def test_pinned_gold_audit_verbatim_grounding_and_codebook_integrity() -> None:
    queue_manifest: list[TrialManifestRecord] = load_jsonl_models(
        DATA_DIR / "gold_audit_queue_manifest_40.jsonl", TrialManifestRecord
    )
    adjudications = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    audits: list[GoldAuditRecord] = load_jsonl_models(
        DATA_DIR / "gold_audit_40.jsonl", GoldAuditRecord
    )
    assert len(audits) == 36

    manifest_by_nct = {m.nct_id: m for m in queue_manifest}
    audits_by_nct = {a.nct_id: a for a in audits}

    # Verify the three second-pass re-adjudications and strict drift separation
    assert audits_by_nct["NCT01709695"].fields["enrollment_n"].field_status == "ambiguous"
    assert audits_by_nct["NCT01709695"].fields["enrollment_n"].registry_drift is False
    assert audits_by_nct["NCT01548768"].fields["intervention_type"].field_status == "ambiguous"
    assert audits_by_nct["NCT01548768"].fields["intervention_type"].registry_drift is False
    assert audits_by_nct["NCT04145531"].fields["is_randomized"].field_status == "unreported"
    assert audits_by_nct["NCT04145531"].article_class == "substudy_or_extension"

    queue_path = DATA_DIR / "gold_audit_queue_40.jsonl"
    hydrated_by_nct: dict[str, TrialRecord] | None = None
    if queue_path.exists():
        queue: list[TrialRecord] = load_jsonl_models(queue_path, TrialRecord)
        eligible_gold_trials, eligible_gold_audits = filter_eligible_gold_audits(
            queue,
            audits,
            adjudications,
            gold_queue_ncts=set(manifest_by_nct.keys()),
            strict=True,
        )
        assert len(eligible_gold_trials) == len(eligible_gold_audits) == len(audits) == 36
        hydrated_by_nct = {t.nct_id: t for t in queue}

    strict_drift = 0
    ambiguous_n = 0
    stated_n = 0
    unreported_n = 0
    for audit in audits:
        man = manifest_by_nct[audit.nct_id]
        assert audit.pmid == man.pmid
        assert audit.abstract_sha256 == man.abstract_sha256
        assert audit.article_title_sha256 == man.article_title_sha256
        assert audit.codebook_version == "codebook-v2"
        assert audit.audit_kind == "ai_assisted_reference"
        assert len(audit.revision_history) >= 2
        assert set(audit.fields.keys()) == set(EXTRACTION_FIELDS)
        trial: TrialRecord | None = None
        if hydrated_by_nct is not None:
            trial = hydrated_by_nct[audit.nct_id]
            assert audit.abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
            assert audit.article_title_sha256 == compute_title_sha256(trial.article_title)
        for fname in EXTRACTION_FIELDS:
            ga = audit.fields[fname]
            if ga.field_status == "stated":
                stated_n += 1
                if ga.registry_drift:
                    strict_drift += 1
                assert ga.gold_value is not None
                assert ga.evidence_quote and ga.evidence_quote.strip()
                if trial is not None:
                    ev_res = verify_gold_field_evidence(
                        trial, fname, ga.gold_value, ga.evidence_quote
                    )
                    assert ev_res.ok, (
                        f"{audit.nct_id}.{fname} audit evidence must pass verbatim and field-aware "
                        f"checks (status={ev_res.status}): {ev_res.detail}"
                    )
            elif ga.field_status == "unreported":
                unreported_n += 1
                assert ga.gold_value is None
                assert ga.evidence_quote is None
                assert ga.registry_drift is False
            elif ga.field_status == "ambiguous":
                ambiguous_n += 1
                assert ga.notes and ga.notes.strip()
                assert ga.registry_drift is False

    assert stated_n == 156
    assert unreported_n == 40
    assert ambiguous_n == 20
    assert strict_drift == 27

    summary = json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["n_gold_audited_trials"] == 36
    assert all("gold_audit" in row for row in summary["leaderboard"])
    for row in summary["leaderboard"]:
        ga = row["gold_audit"]
        assert ga["stated_fields_n"] == 156
        assert ga["unreported_fields_n"] == 40
        assert ga["ambiguous_fields_n"] == 20
        assert ga["registry_drift_slots_n"] == 27
