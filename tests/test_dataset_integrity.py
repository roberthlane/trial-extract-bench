"""Integrity checks over the pinned real ClinicalTrials.gov + PubMed benchmark dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trial_extract_bench.audit_cli import load_jsonl_models
from trial_extract_bench.metrics import evaluate_against_silver
from trial_extract_bench.schema import ModelPredictionRecord, TrialRecord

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

    # Every record must have matching SHA-256 and substantial abstract text
    for rec in silver:
        assert len(rec.abstract_text) >= 450
        digest = hashlib.sha256(rec.abstract_text.encode("utf-8")).hexdigest()
        assert rec.abstract_sha256 == digest

    # Gold audit queue must be a strict 40-trial subset of silver
    silver_nct_set = set(ncts)
    queue_ncts = [r.nct_id for r in queue]
    assert len(set(queue_ncts)) == 40
    assert set(queue_ncts).issubset(silver_nct_set)


def test_pinned_model_predictions_and_summary_integrity() -> None:
    silver: list[TrialRecord] = load_jsonl_models(DATA_DIR / "silver_trials_200.jsonl", TrialRecord)
    silver_nct_set = {r.nct_id for r in silver}

    summary_path = ARTIFACTS_DIR / "benchmark_summary.json"
    report_path = ARTIFACTS_DIR / "BENCHMARK_REPORT.md"
    assert summary_path.exists(), "benchmark_summary.json must be committed"
    assert report_path.exists(), "BENCHMARK_REPORT.md must be committed"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_silver_trials"] == 200
    assert summary["models_evaluated"] == len(EXPECTED_PREDICTION_FILES)
    by_file = {row["prediction_file"]: row for row in summary["leaderboard"]}
    assert set(by_file.keys()) == set(EXPECTED_PREDICTION_FILES)

    for fname in EXPECTED_PREDICTION_FILES:
        pred_path = ARTIFACTS_DIR / fname
        assert pred_path.exists(), f"Missing pinned prediction file: {fname}"
        preds: list[ModelPredictionRecord] = load_jsonl_models(pred_path, ModelPredictionRecord)
        assert len(preds) == 200, f"{fname} must have exactly 200 predictions"
        pred_ncts = {p.nct_id for p in preds}
        assert pred_ncts == silver_nct_set, f"{fname} NCTIds must match silver_trials_200.jsonl"

        recomputed = evaluate_against_silver(silver, preds)
        committed = by_file[fname]
        assert committed["model_id"] == recomputed["model_id"]
        assert committed["overall_exact_accuracy"] == recomputed["overall_exact_accuracy"]
        assert committed["overall_coverage"] == recomputed["overall_coverage"]
        assert committed["schema_valid_rate"] == recomputed["schema_valid_rate"]
        assert committed["quote_grounded_rate"] == recomputed["quote_grounded_rate"]
