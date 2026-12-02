"""Integrity checks over pinned ClinicalTrials.gov + PubMed dataset, linkage, predictions, and audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trial_extract_bench.audit_cli import load_jsonl_models
from trial_extract_bench.grounding import verify_quote
from trial_extract_bench.linkage import (
    extract_nct_ids,
    filter_eligible_gold_audits,
    filter_eligible_trials,
    load_linkage_adjudications,
)
from trial_extract_bench.metrics import build_legacy_snapshot_digests, evaluate_against_silver
from trial_extract_bench.schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    ModelPredictionRecord,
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


def test_pinned_silver_dataset_and_gold_queue_integrity() -> None:
    silver_path = DATA_DIR / "silver_trials_200.jsonl"
    queue_path = DATA_DIR / "gold_audit_queue_40.jsonl"
    assert silver_path.exists(), "silver_trials_200.jsonl must be committed"
    assert queue_path.exists(), "gold_audit_queue_40.jsonl must be committed"

    silver: list[TrialRecord] = load_jsonl_models(silver_path, TrialRecord)
    queue: list[TrialRecord] = load_jsonl_models(queue_path, TrialRecord)

    assert len(silver) == 200
    assert len(queue) == 40

    ncts = [r.nct_id for r in silver]
    pmids = [r.pmid for r in silver]
    assert len(set(ncts)) == 200, "duplicate NCTId in silver dataset"
    assert len(set(pmids)) == 200, "duplicate PMID in silver dataset"

    for rec in silver:
        assert len(rec.abstract_text) >= 450
        digest = hashlib.sha256(rec.abstract_text.encode("utf-8")).hexdigest()
        assert rec.abstract_sha256 == digest

    silver_nct_set = set(ncts)
    queue_ncts = [r.nct_id for r in queue]
    assert len(set(queue_ncts)) == 40
    assert set(queue_ncts).issubset(silver_nct_set)


def test_pinned_model_predictions_and_eligible_summary_integrity() -> None:
    raw_silver: list[TrialRecord] = load_jsonl_models(
        DATA_DIR / "silver_trials_200.jsonl", TrialRecord
    )
    silver_by_nct = {r.nct_id: r for r in raw_silver}
    adjudications = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    assert len(adjudications) == 200

    # Every adjudication row must bind exact live (nct_id, pmid, abstract_sha256, article_title_sha256)
    for adj in adjudications:
        trial = silver_by_nct[adj.nct_id]
        assert adj.pmid == trial.pmid
        assert adj.abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
        assert adj.article_title_sha256 == compute_title_sha256(trial.article_title)
        expected_ncts = extract_nct_ids(f"{trial.article_title}\n{trial.abstract_text}")
        assert adj.abstract_mentioned_ncts == expected_ncts, (
            f"abstract_mentioned_ncts drift on {adj.nct_id}"
        )

    eligible_trials, excluded_records = filter_eligible_trials(raw_silver, adjudications)
    raw_keys = {(r.nct_id, r.pmid) for r in raw_silver}
    eligible_keys = {(r.nct_id, r.pmid) for r in eligible_trials}
    excluded_nct_set = {r.nct_id for r in excluded_records}
    replaced_ncts = {r.nct_id for r in adjudications if r.replaced_from_pmid is not None}
    legacy_digests = build_legacy_snapshot_digests(adjudications)

    assert len(eligible_trials) == 182
    assert len(excluded_records) == 18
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
    assert summary["n_primary_report_trials"] == 145
    assert summary["n_pooled_report_trials"] == 14
    assert summary["n_substudy_trials"] == 23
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

    # Zero quarantined trials may appear in inspectable cases
    case_ncts = {c["nct_id"] for c in summary["inspectable_cases"]}
    assert case_ncts.isdisjoint(excluded_nct_set)

    for fname in EXPECTED_PREDICTION_FILES:
        pred_path = ARTIFACTS_DIR / fname
        assert pred_path.exists(), f"Missing pinned prediction file: {fname}"
        preds: list[ModelPredictionRecord] = load_jsonl_models(pred_path, ModelPredictionRecord)
        assert len(preds) == 200, f"{fname} must retain all 200 pinned raw predictions"
        assert {(p.nct_id, p.pmid) for p in preds} == raw_keys, (
            f"{fname} contains a prediction whose PMID does not match silver_trials_200.jsonl"
        )
        # All 6 replaced trials must carry exact abstract_sha256 prediction lineage
        by_nct = {p.nct_id: p for p in preds}
        for rnct in replaced_ncts:
            assert by_nct[rnct].abstract_sha256 == silver_by_nct[rnct].abstract_sha256, (
                f"{fname} missing verified abstract_sha256 lineage on replaced trial {rnct}"
            )

        eligible_preds = [p for p in preds if (p.nct_id, p.pmid) in eligible_keys]
        recomputed = evaluate_against_silver(
            eligible_trials,
            eligible_preds,
            require_digest_ncts=replaced_ncts,
            legacy_snapshot_digests=legacy_digests,
        )
        committed = by_file[fname]
        assert committed["model_id"] == recomputed["model_id"]
        assert committed["n_trials"] == 182
        assert committed["overall_exact_accuracy"] == recomputed["overall_exact_accuracy"]
        assert committed["overall_coverage"] == recomputed["overall_coverage"]
        assert committed["schema_valid_rate"] == recomputed["schema_valid_rate"]
        assert committed["quote_substring_match_rate"] == recomputed["quote_substring_match_rate"]
        assert sum(committed["slot_dispositions"].values()) == committed["total_evaluatable_slots"]


def test_pinned_gold_audit_verbatim_grounding_and_codebook_integrity() -> None:
    queue: list[TrialRecord] = load_jsonl_models(
        DATA_DIR / "gold_audit_queue_40.jsonl", TrialRecord
    )
    adjudications = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    audits: list[GoldAuditRecord] = load_jsonl_models(
        DATA_DIR / "gold_audit_40.jsonl", GoldAuditRecord
    )
    eligible_gold_trials, eligible_gold_audits = filter_eligible_gold_audits(
        queue, audits, adjudications
    )
    assert len(eligible_gold_trials) == len(eligible_gold_audits) == len(audits) == 36

    by_nct = {t.nct_id: t for t in queue}
    audits_by_nct = {a.nct_id: a for a in audits}

    # Verify the three second-pass re-adjudications and strict drift separation
    assert audits_by_nct["NCT01709695"].fields["enrollment_n"].field_status == "ambiguous"
    assert audits_by_nct["NCT01709695"].fields["enrollment_n"].registry_drift is False
    assert audits_by_nct["NCT01548768"].fields["intervention_type"].field_status == "ambiguous"
    assert audits_by_nct["NCT01548768"].fields["intervention_type"].registry_drift is False
    assert audits_by_nct["NCT04145531"].fields["is_randomized"].field_status == "unreported"
    assert audits_by_nct["NCT04145531"].article_class == "substudy_or_extension"

    strict_drift = 0
    ambiguous_n = 0
    stated_n = 0
    unreported_n = 0
    for audit in audits:
        trial = by_nct[audit.nct_id]
        assert audit.pmid == trial.pmid
        assert audit.abstract_sha256 == compute_abstract_sha256(trial.abstract_text)
        assert audit.article_title_sha256 == compute_title_sha256(trial.article_title)
        assert audit.codebook_version == "codebook-v2"
        assert audit.audit_kind == "ai_assisted_reference"
        assert len(audit.revision_history) >= 2
        assert set(audit.fields.keys()) == set(EXTRACTION_FIELDS)
        source_text = f"{trial.article_title}\n{trial.abstract_text}"
        for fname in EXTRACTION_FIELDS:
            ga = audit.fields[fname]
            if ga.field_status == "stated":
                stated_n += 1
                if ga.registry_drift:
                    strict_drift += 1
                assert ga.gold_value is not None
                gres = verify_quote(source_text, ga.gold_value, ga.evidence_quote)
                assert gres.status == "exact", (
                    f"{audit.nct_id}.{fname} audit quote must be exact verbatim substring in title or abstract"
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
