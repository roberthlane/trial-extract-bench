"""Tests for statistical evaluation, calibration, abstention curves, and gold audit metrics."""

from __future__ import annotations

from trial_extract_bench.metrics import (
    brier_score,
    cohens_kappa,
    evaluate_against_gold,
    expected_calibration_error,
    field_matches,
    macro_f1,
    mcnemar_exact_p,
    risk_coverage_curve,
    wilson_ci,
)
from trial_extract_bench.schema import (
    AbstractSection,
    GoldAuditRecord,
    GoldFieldAudit,
    ModelPredictionRecord,
    RegistryLabels,
    TrialExtraction,
    TrialRecord,
)


def test_statistical_primitives() -> None:
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.72 and 0.86 < hi < 0.88

    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert macro_f1(["A", "A", "B", "B"], ["A", "A", "B", "A"]) == 0.7333

    # Exact McNemar two-sided p for discordant (12, 2): 2 * (C(14,0)+C(14,1)+C(14,2)) / 2^14
    assert mcnemar_exact_p(12, 2) == round(2 * (1 + 14 + 91) / (2**14), 6)
    assert mcnemar_exact_p(0, 0) == 1.0

    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert expected_calibration_error([0.9, 0.9, 0.2, 0.2], [1, 1, 0, 0]) == 0.15

    curve = risk_coverage_curve([0.95, 0.85, 0.40], [1, 1, 0], total_slots=4, thresholds=(0.0, 0.8))
    assert curve[0]["coverage"] == 0.75 and curve[0]["error_rate"] == 0.3333
    assert curve[1]["coverage"] == 0.50 and curve[1]["error_rate"] == 0.0


def test_field_matching_tolerances_and_gold_null_discipline() -> None:
    assert field_matches("enrollment_n", 200, 208, enrollment_tol=0.05) is True
    assert field_matches("enrollment_n", 200, 208, enrollment_tol=0.0) is False
    assert (
        field_matches(
            "masking_level", "TRIPLE_OR_QUADRUPLE_BLIND", "DOUBLE_BLIND", clinical_masking=True
        )
        is True
    )

    abstract = "A randomized phase 3 trial enrolled 200 patients to drug vs placebo. " * 6
    trial = TrialRecord(
        nct_id="NCT00000001",
        pmid="12345678",
        pub_year=2024,
        journal="Test J",
        article_title="Test RCT",
        abstract_text=abstract,
        abstract_sections=[AbstractSection(label=None, text=abstract)],
        abstract_sha256="a" * 64,
        registry_labels=RegistryLabels(
            enrollment_n=200,
            enrollment_type="ACTUAL",
            study_phase="PHASE3",
            is_randomized=True,
            allocation_raw="RANDOMIZED",
            masking_level="DOUBLE_BLIND",
            masking_raw="DOUBLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-01T00:00:00Z",
    )
    gold = GoldAuditRecord(
        nct_id="NCT00000001",
        pmid="12345678",
        audited_at_utc="2026-12-01T00:00:00Z",
        fields={
            "enrollment_n": GoldFieldAudit(
                gold_value=200, stated_in_abstract=True, registry_drift=False
            ),
            "study_phase": GoldFieldAudit(
                gold_value="PHASE3", stated_in_abstract=True, registry_drift=False
            ),
            "is_randomized": GoldFieldAudit(
                gold_value=True, stated_in_abstract=True, registry_drift=False
            ),
            "masking_level": GoldFieldAudit(
                gold_value=None, stated_in_abstract=False, registry_drift=False
            ),
            "arm_count": GoldFieldAudit(
                gold_value=2, stated_in_abstract=True, registry_drift=False
            ),
            "intervention_type": GoldFieldAudit(
                gold_value="DRUG", stated_in_abstract=True, registry_drift=True
            ),
        },
    )
    pred = ModelPredictionRecord(
        nct_id="NCT00000001",
        pmid="12345678",
        model_id="test-model",
        provider="test",
        prompt_version="v1",
        schema_valid=True,
        latency_ms=10.0,
        raw_response="{}",
        timestamp_utc="2026-12-01T00:00:00Z",
        extraction=TrialExtraction.model_validate(
            {
                "enrollment_n": {"value": 200, "quote": "200 patients", "confidence": 0.9},
                "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.9},
                "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.9},
                "masking_level": {
                    "value": "DOUBLE_BLIND",
                    "quote": "hallucinated",
                    "confidence": 0.8,
                },
                "arm_count": {"value": 2, "quote": "drug vs placebo", "confidence": 0.9},
                "intervention_type": {"value": "DRUG", "quote": "drug", "confidence": 0.9},
            }
        ),
    )
    summary = evaluate_against_gold([trial], [gold], [pred])
    assert summary["stated_exact_accuracy"] == 1.0
    assert summary["unreported_fields_n"] == 1
    assert summary["hallucination_rate_on_unreported"] == 1.0
    assert summary["registry_abstract_drift_rate"] == round(1 / 6, 4)
