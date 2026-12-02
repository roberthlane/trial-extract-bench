"""Tests for deterministic regex clinical abstract extraction baseline."""

from __future__ import annotations

from trial_extract_bench.grounding import verify_quote
from trial_extract_bench.regex_baseline import extract_with_regex


def test_regex_extracts_standard_phase3_rct_with_grounded_quotes() -> None:
    abstract = (
        "BACKGROUND: We conducted a randomized, double-blind, placebo-controlled phase 3 trial. "
        "METHODS: A total of 1,240 patients were randomly assigned in a 2:1:1 ratio to receive "
        "oral drug 50 mg, 100 mg, or placebo once daily for 24 weeks."
    )
    ext = extract_with_regex(abstract)
    assert ext.enrollment_n.value == 1240
    assert ext.study_phase.value == "PHASE3"
    assert ext.is_randomized.value is True
    assert ext.masking_level.value == "DOUBLE_BLIND"
    assert ext.arm_count.value == 3
    assert ext.intervention_type.value == "DRUG"

    # Every extracted regex quote must ground verbatim in the abstract
    for name in (
        "enrollment_n",
        "study_phase",
        "is_randomized",
        "masking_level",
        "arm_count",
        "intervention_type",
    ):
        field = ext.get_field(name)
        assert verify_quote(abstract, field.value, field.quote).grounded is True


def test_regex_abstains_cleanly_and_detects_non_randomized_single_arm() -> None:
    abstract = (
        "This open-label, non-randomized, single-arm phase 2/3 study evaluated a novel "
        "monoclonal antibody immunotherapy in 64 adults with refractory disease."
    )
    ext = extract_with_regex(abstract)
    assert ext.study_phase.value == "PHASE2_3"
    assert ext.is_randomized.value is False
    assert ext.masking_level.value == "OPEN_LABEL"
    assert ext.arm_count.value == 1
    assert ext.intervention_type.value == "BIOLOGICAL"
    assert (
        ext.enrollment_n.value is None
    )  # 'in 64 adults' does not match strict enrollment verb rule
