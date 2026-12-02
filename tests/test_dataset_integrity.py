"""Integrity checks over the pinned real ClinicalTrials.gov + PubMed benchmark dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

from trial_extract_bench.audit_cli import load_jsonl_models
from trial_extract_bench.schema import TrialRecord

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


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
