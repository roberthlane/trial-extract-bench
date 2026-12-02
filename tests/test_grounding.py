"""Tests for verbatim and normalized abstract quote-grounding verification."""

from __future__ import annotations

from trial_extract_bench.grounding import verify_quote

SAMPLE_ABSTRACT = (
    "METHODS: In this randomized, double\u2010blind, phase 3 trial, a total of 458 patients "
    "were assigned in a 2:1 ratio to receive active drug (10 mg daily) or placebo."
)


def test_exact_and_normalized_grounding() -> None:
    exact = verify_quote(SAMPLE_ABSTRACT, 458, "a total of 458 patients")
    assert exact.status == "exact"
    assert exact.grounded is True

    # ASCII hyphen should normalize cleanly against unicode hyphen (\u2010) and case differences
    norm = verify_quote(SAMPLE_ABSTRACT, "DOUBLE_BLIND", "Double-Blind, Phase 3")
    assert norm.status == "normalized"
    assert norm.grounded is True


def test_ungrounded_missing_and_abstention() -> None:
    hallucinated = verify_quote(SAMPLE_ABSTRACT, 500, "500 patients enrolled across 12 centers")
    assert hallucinated.status == "ungrounded"
    assert hallucinated.grounded is False

    missing = verify_quote(SAMPLE_ABSTRACT, "PHASE3", "   ")
    assert missing.status == "missing_quote"
    assert missing.grounded is False

    abstain = verify_quote(SAMPLE_ABSTRACT, None, None)
    assert abstain.status == "not_applicable"
    assert abstain.grounded is None
