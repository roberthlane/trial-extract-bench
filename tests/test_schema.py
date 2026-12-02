"""Tests for strict Pydantic extraction, registry, and audit schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trial_extract_bench.schema import (
    ExtractedField,
    TrialExtraction,
    collapse_masking_clinical,
)


def _valid_extraction() -> dict:
    return {
        "enrollment_n": {"value": 458, "quote": "458 patients", "confidence": 0.9},
        "study_phase": {"value": "PHASE3", "quote": "phase 3", "confidence": 0.95},
        "is_randomized": {"value": True, "quote": "randomized", "confidence": 0.95},
        "masking_level": {"value": "DOUBLE_BLIND", "quote": "double-blind", "confidence": 0.9},
        "arm_count": {"value": 2, "quote": "1:1 ratio", "confidence": 0.85},
        "intervention_type": {"value": "DRUG", "quote": "10 mg tablet", "confidence": 0.8},
    }


def test_valid_extraction_parses_and_rejects_extra_keys() -> None:
    ext = TrialExtraction.model_validate(_valid_extraction())
    assert ext.enrollment_n.value == 458
    assert ext.get_field("study_phase").value == "PHASE3"

    bad = _valid_extraction()
    bad["unexpected_field"] = 123
    with pytest.raises(ValidationError):
        TrialExtraction.model_validate(bad)


def test_invalid_counts_and_confidence_rejected() -> None:
    bad_n = _valid_extraction()
    bad_n["enrollment_n"]["value"] = 0
    with pytest.raises(ValidationError):
        TrialExtraction.model_validate(bad_n)

    bad_arms = _valid_extraction()
    bad_arms["arm_count"]["value"] = 50
    with pytest.raises(ValidationError):
        TrialExtraction.model_validate(bad_arms)

    with pytest.raises(ValidationError):
        ExtractedField[int](value=100, quote="100", confidence=1.2)


def test_null_value_clears_orphan_quote_and_masking_collapse() -> None:
    ef = ExtractedField[int](value=None, quote="should be cleared", confidence=0.2)
    assert ef.value is None
    assert ef.quote is None

    assert collapse_masking_clinical("DOUBLE_BLIND") == "DOUBLE_PLUS_BLIND"
    assert collapse_masking_clinical("TRIPLE_OR_QUADRUPLE_BLIND") == "DOUBLE_PLUS_BLIND"
    assert collapse_masking_clinical("SINGLE_BLIND") == "SINGLE_BLIND"
    assert collapse_masking_clinical("OPEN_LABEL") == "OPEN_LABEL"
    assert collapse_masking_clinical(None) is None
