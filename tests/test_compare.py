"""Tests for cross-model comparison, pairwise McNemar tests, and error taxonomy."""

from __future__ import annotations

from pathlib import Path

from trial_extract_bench.compare import (
    build_benchmark_report,
    compute_error_taxonomy,
    compute_pairwise_mcnemar,
)
from trial_extract_bench.schema import (
    AbstractSection,
    ModelPredictionRecord,
    RegistryLabels,
    TrialExtraction,
    TrialRecord,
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
        abstract_sha256="c" * 64,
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


def _pred(model_id: str, provider: str, payload: dict) -> ModelPredictionRecord:
    return ModelPredictionRecord(
        nct_id="NCT00000201",
        pmid="88880001",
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
    )


def test_error_taxonomy_and_pairwise_mcnemar(tmp_path: Path) -> None:
    trial = _trial()
    pred_a = _pred(
        "model-a",
        "openrouter",
        {
            "enrollment_n": {
                "value": 205,
                "quote": "205 patients",
                "confidence": 0.9,
            },  # within 5% drift
            "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
            "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
            "masking_level": {
                "value": "DOUBLE_BLIND",
                "quote": "double-blind",
                "confidence": 0.9,
            },  # granularity drift
            "arm_count": {"value": None, "quote": None, "confidence": 0.2},  # abstention
            "intervention_type": {
                "value": "BIOLOGICAL",
                "quote": "fabricated quote",
                "confidence": 0.6,
            },  # wrong + ungrounded
        },
    )
    pred_b = _pred(
        "model-b",
        "anthropic",
        {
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
        },
    )

    tax = compute_error_taxonomy([trial], [pred_a])
    assert tax["enrollment_within_5pct_drift"] == 1
    assert tax["masking_granularity_drift"] == 1
    assert tax["abstention"] == 1
    assert tax["wrong_category"] == 1
    assert tax["ungrounded_quote"] == 1

    pair = compute_pairwise_mcnemar([trial], {"model-a": [pred_a], "model-b": [pred_b]})
    assert len(pair) == 1
    assert pair[0]["a_only_correct"] == 0
    assert pair[0]["b_only_correct"] == 4

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    art_dir.mkdir()
    (data_dir / "silver_trials_200.jsonl").write_text(
        trial.model_dump_json() + "\n", encoding="utf-8"
    )
    (art_dir / "a_predictions.jsonl").write_text(pred_a.model_dump_json() + "\n", encoding="utf-8")
    (art_dir / "b_predictions.jsonl").write_text(pred_b.model_dump_json() + "\n", encoding="utf-8")

    summary = build_benchmark_report(data_dir, art_dir)
    assert summary["models_evaluated"] == 2
    assert summary["leaderboard"][0]["model_id"] == "model-b"
    assert (art_dir / "benchmark_summary.json").exists()
    assert (art_dir / "BENCHMARK_REPORT.md").exists()
