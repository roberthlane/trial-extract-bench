"""Tests for statistical evaluation, trial-clustered inference, abstention, and gold audit."""

from __future__ import annotations

import math

import pytest

from trial_extract_bench.metrics import (
    brier_score,
    cohens_kappa,
    evaluate_against_gold,
    expected_calibration_error,
    field_matches,
    holm_bonferroni_adjust,
    macro_f1,
    mcnemar_exact_p,
    risk_coverage_curve,
    trial_cluster_bootstrap_ci,
    trial_cluster_bootstrap_ci_with_method,
    trial_cluster_paired_permutation_p,
    wilson_ci,
)
from trial_extract_bench.prompts import compute_input_sha256
from trial_extract_bench.schema import (
    AbstractSection,
    GoldAuditRecord,
    GoldFieldAudit,
    ModelPredictionRecord,
    RegistryLabels,
    TrialExtraction,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)


def test_statistical_primitives_and_clustered_inference() -> None:
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.72 and 0.86 < hi < 0.88

    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert math.isclose(
        macro_f1(["A", "A", "B", "B"], ["A", "A", "B", "A"]) or 0.0, 11 / 15, abs_tol=1e-5
    )

    # Full-precision exact McNemar two-sided p for discordant (12, 2)
    expected_p = 2 * (1 + 14 + 91) / (2**14)
    assert math.isclose(mcnemar_exact_p(12, 2), expected_p, rel_tol=1e-9)
    assert mcnemar_exact_p(0, 0) == 1.0
    # Extreme discordant count stays strictly positive (no premature rounding to 0.0)
    assert 0.0 < mcnemar_exact_p(200, 5) < 1e-40

    # Trial-clustered bootstrap CI avoids degenerate [0, 0] when all clusters have 0 events
    # and labels the fallback method explicitly
    z_ci, z_method = trial_cluster_bootstrap_ci_with_method([(0, 2)] * 20)
    assert z_ci is not None and z_ci[0] == 0.0 and z_ci[1] > 0.10
    assert z_method == "wilson_zero_event_fallback"

    a_ci, a_method = trial_cluster_bootstrap_ci_with_method([(2, 2)] * 20)
    assert a_ci is not None and a_ci[1] == 1.0 and a_ci[0] < 0.90
    assert a_method == "wilson_all_event_fallback"

    b_ci, b_method = trial_cluster_bootstrap_ci_with_method([(1, 2), (2, 2), (0, 2), (1, 2)])
    assert b_ci is not None and b_method == "trial_cluster_bootstrap"
    assert trial_cluster_bootstrap_ci([(0, 2)] * 20) == z_ci

    # Paired sign-flip permutation test + Holm-Bonferroni adjustment
    p_perm, is_exact = trial_cluster_paired_permutation_p([2, 1, 2, 1, 3, 1, 2, 1])
    assert is_exact is True
    assert math.isclose(p_perm, 2 / (2**8), rel_tol=1e-9)
    holm = holm_bonferroni_adjust([0.001, 0.02, 0.50])
    assert math.isclose(holm[0], 0.003, rel_tol=1e-9)
    assert math.isclose(holm[1], 0.04, rel_tol=1e-9)
    assert holm[2] == 0.50

    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert expected_calibration_error([0.9, 0.9, 0.2, 0.2], [1, 1, 0, 0]) == 0.15

    curve = risk_coverage_curve(
        [0.95, 0.85, 0.40],
        [1, 1, 0],
        total_slots=5,
        explicit_abstention_slots=1,
        schema_invalid_slots=1,
        thresholds=(0.0, 0.8, 0.99),
    )
    assert curve[0]["coverage"] == 0.6 and math.isclose(curve[0]["error_rate"], 1 / 3, abs_tol=1e-5)
    assert curve[1]["threshold_routed_slots"] == 1
    assert curve[1]["explicit_abstention_slots"] == 1
    assert curve[1]["schema_invalid_slots"] == 1
    assert curve[2]["answered"] == 0 and curve[2]["error_rate"] is None


def test_field_matching_tolerances_and_gold_null_discipline_and_tradeoff() -> None:
    assert field_matches("enrollment_n", 200, 208, enrollment_tol=0.05) is True
    assert field_matches("enrollment_n", 200, 208, enrollment_tol=0.0) is False
    assert (
        field_matches(
            "masking_level", "TRIPLE_OR_QUADRUPLE_BLIND", "DOUBLE_BLIND", clinical_masking=True
        )
        is True
    )

    abstract = "A randomized phase 3 trial enrolled 200 patients to drug vs placebo. " * 6
    title = "Test RCT"
    abs_sha = compute_abstract_sha256(abstract)
    title_sha = compute_title_sha256(title)
    trial = TrialRecord(
        nct_id="NCT00000001",
        pmid="12345678",
        pub_year=2024,
        journal="Test J",
        article_title=title,
        abstract_text=abstract,
        abstract_sections=[AbstractSection(label=None, text=abstract)],
        abstract_sha256=abs_sha,
        registry_labels=RegistryLabels(
            enrollment_n=205,  # Registry drift vs abstract 200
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
        abstract_sha256=abs_sha,
        article_title_sha256=title_sha,
        auditor="Test Auditor",
        audited_at_utc="2026-12-01T00:00:00Z",
        fields={
            "enrollment_n": GoldFieldAudit(
                field_status="stated",
                gold_value=200,
                stated_in_abstract=True,
                registry_drift=True,
                evidence_quote="200 patients",
            ),
            "study_phase": GoldFieldAudit(
                field_status="stated",
                gold_value="PHASE3",
                stated_in_abstract=True,
                registry_drift=False,
                evidence_quote="phase 3",
            ),
            "is_randomized": GoldFieldAudit(
                field_status="stated",
                gold_value=True,
                stated_in_abstract=True,
                registry_drift=False,
                evidence_quote="randomized",
            ),
            "masking_level": GoldFieldAudit(
                field_status="unreported",
                gold_value=None,
                stated_in_abstract=False,
                registry_drift=False,
            ),
            "arm_count": GoldFieldAudit(
                field_status="stated",
                gold_value=2,
                stated_in_abstract=True,
                registry_drift=False,
                evidence_quote="drug vs placebo",
            ),
            "intervention_type": GoldFieldAudit(
                field_status="ambiguous",
                gold_value=None,
                acceptable_values=["DRUG", "BIOLOGICAL"],
                stated_in_abstract=False,
                registry_drift=False,
                notes="Ontology boundary test case.",
            ),
        },
    )
    pred = ModelPredictionRecord(
        nct_id="NCT00000001",
        pmid="12345678",
        abstract_sha256=abs_sha,
        input_sha256=compute_input_sha256(trial, "extract-v1"),
        model_id="test-model",
        provider="test",
        prompt_version="extract-v1",
        schema_valid=True,
        latency_ms=10.0,
        raw_response="{}",
        timestamp_utc="2026-12-01T00:00:00Z",
        extraction=TrialExtraction.model_validate(
            {
                "enrollment_n": {"value": 200, "quote": "200 patients", "confidence": 0.90},
                "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.75},
                "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
                "masking_level": {
                    "value": "DOUBLE_BLIND",
                    "quote": "hallucinated",
                    "confidence": 0.80,
                },
                "arm_count": {"value": 2, "quote": "drug vs placebo", "confidence": 0.92},
                "intervention_type": {"value": "DRUG", "quote": "drug", "confidence": 0.90},
            }
        ),
    )
    summary = evaluate_against_gold([trial], [gold], [pred])
    assert summary["stated_fields_n"] == 4
    assert summary["unreported_fields_n"] == 1
    assert summary["ambiguous_fields_n"] == 1
    assert summary["stated_exact_accuracy"] == 1.0
    assert summary["hallucination_rate_on_unreported"] == 1.0
    assert summary["paired_common_stated_slots_n"] == 4
    assert summary["paired_silver_exact_on_common_stated"] == 0.75
    assert summary["paired_gold_exact_on_common_stated"] == 1.0
    assert summary["paired_drift_lift_pp"] == 25.0

    # At tau=0.85, the unsupported masking guess (0.80) is removed AND 1 correct phase answer (0.75) is filtered out
    pt85 = next(p for p in summary["gold_risk_coverage_curve"] if p["threshold"] == 0.85)
    assert pt85["unreported_false_extractions_removed"] == 1
    assert pt85["stated_correct_filtered_out"] == 1

    # P1 #3 regressions: direct gold evaluation rejects duplicate, abstract-digestless, and title-digestless audits
    with pytest.raises(ValueError, match="Duplicate gold audit"):
        evaluate_against_gold([trial], [gold, gold], [pred])
    with pytest.raises(ValueError, match="abstract_sha256"):
        evaluate_against_gold([trial], [gold.model_copy(update={"abstract_sha256": None})], [pred])
    with pytest.raises(ValueError, match="article_title_sha256"):
        evaluate_against_gold(
            [trial], [gold.model_copy(update={"article_title_sha256": None})], [pred]
        )
