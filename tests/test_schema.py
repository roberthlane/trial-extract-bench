"""Tests for strict Pydantic extraction, registry, linkage, and audit schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trial_extract_bench.schema import (
    ExtractedField,
    GoldAuditRecord,
    GoldFieldAudit,
    TrialExtraction,
    TrialLinkageRecord,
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


def test_gold_audit_and_linkage_schema_invariants() -> None:
    # Stated field requires non-empty evidence_quote
    with pytest.raises(ValidationError):
        GoldFieldAudit(field_status="stated", gold_value=100, stated_in_abstract=True)

    # Ambiguous field requires explanatory notes
    with pytest.raises(ValidationError):
        GoldFieldAudit(field_status="ambiguous", gold_value=None, stated_in_abstract=False)

    # Wrong domain type for study_phase is rejected on GoldAuditRecord
    with pytest.raises(ValidationError):
        GoldAuditRecord(
            nct_id="NCT00000001",
            pmid="12345678",
            auditor="Test Reviewer",
            audited_at_utc="2026-12-02T00:00:00Z",
            fields={
                "enrollment_n": GoldFieldAudit(
                    field_status="stated",
                    gold_value=100,
                    stated_in_abstract=True,
                    evidence_quote="100 patients",
                ),
                "study_phase": GoldFieldAudit(
                    field_status="stated",
                    gold_value="PHASE1",
                    stated_in_abstract=True,
                    evidence_quote="phase 1",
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
        )

    # Ambiguous and unreported fields cannot set registry_drift=True
    with pytest.raises(ValidationError):
        GoldFieldAudit(
            field_status="ambiguous",
            gold_value=None,
            stated_in_abstract=False,
            registry_drift=True,
            notes="Must not conflate ambiguity with strict registry drift.",
        )

    with pytest.raises(ValidationError):
        GoldFieldAudit(
            field_status="unreported",
            gold_value=None,
            stated_in_abstract=False,
            registry_drift=True,
        )

    # Quarantined linkage record cannot be marked eligible (conflict or protocol)
    with pytest.raises(ValidationError):
        TrialLinkageRecord(
            nct_id="NCT02553915",
            pmid="25272149",
            abstract_sha256="a" * 64,
            linkage_status="quarantined_conflict",
            article_class="conflicting_trial",
            eligible_for_silver=True,
            eligible_for_gold=False,
            reason="Conflicting NCT ID must never be eligible.",
        )

    with pytest.raises(ValidationError):
        TrialLinkageRecord(
            nct_id="NCT01653587",
            pmid="24345099",
            abstract_sha256="b" * 64,
            linkage_status="quarantined_protocol",
            article_class="protocol_only",
            eligible_for_silver=True,
            eligible_for_gold=False,
            reason="Protocol-only article must never be eligible.",
        )
