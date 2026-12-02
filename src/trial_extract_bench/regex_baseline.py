"""Deterministic regex and rule-based clinical trial extractor baseline."""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime

from .prompts import compute_input_sha256
from .schema import (
    ExtractedField,
    InterventionType,
    MaskingLevel,
    ModelPredictionRecord,
    StudyPhase,
    TrialExtraction,
    TrialRecord,
    compute_abstract_sha256,
)

# Phase patterns ordered from combined phase 2/3 down to individual phases.
_PHASE_PATTERNS: tuple[tuple[re.Pattern[str], StudyPhase, float], ...] = (
    (
        re.compile(r"\bphase\s*(?:2\s*/\s*3|ii\s*/\s*iii|2b\s*/\s*3|iib\s*/\s*iii)\b", re.I),
        "PHASE2_3",
        0.92,
    ),
    (re.compile(r"\bphase\s*(?:3|iii)[ab]?\b", re.I), "PHASE3", 0.90),
    (re.compile(r"\bphase\s*(?:2|ii)[ab]?\b", re.I), "PHASE2", 0.88),
    (re.compile(r"\bphase\s*(?:4|iv)\b", re.I), "PHASE4", 0.90),
)

# Enrollment N patterns targeting sample size expressions commonly used in clinical abstracts.
_ENROLLMENT_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"\b(?:a\s+total\s+of|total\s+of|enrolled|randomized|randomly\s+assigned|included|recruited)\s+"
            r"(?P<n>\d{1,3}(?:,\d{3})+|\d{2,5})\s+"
            r"(?:patients?|participants?|subjects?|adults?|children|infants?|women|men|individuals?|eyes?)\b",
            re.I,
        ),
        0.85,
    ),
    (
        re.compile(
            r"\b(?P<n>\d{1,3}(?:,\d{3})+|\d{2,5})\s+"
            r"(?:patients?|participants?|subjects?|adults?|children|women|men|individuals?)\s+"
            r"(?:were\s+)?(?:enrolled|randomized|randomly\s+assigned|assigned|recruited|included|treated)\b",
            re.I,
        ),
        0.84,
    ),
    (
        re.compile(r"\(\s*[nN]\s*=\s*(?P<n>\d{1,3}(?:,\d{3})+|\d{2,5})\s*\)"),
        0.72,
    ),
)

_RANDOMIZED_TRUE_RE = re.compile(
    r"(?<!non-)(?<!non )(?<!un)\b(randomi[sz]ed|randomly\s+assigned|randomly\s+allocated|random\s+allocation)\b",
    re.I,
)
_RANDOMIZED_FALSE_RE = re.compile(r"\b(non-?randomi[sz]ed|single-?arm|unrandomi[sz]ed)\b", re.I)

_MASKING_PATTERNS: tuple[tuple[re.Pattern[str], MaskingLevel, float], ...] = (
    (
        re.compile(
            r"\b(quadruple-?blind(?:ed)?|triple-?blind(?:ed)?|triple-?masked|quadruple-?masked)\b",
            re.I,
        ),
        "TRIPLE_OR_QUADRUPLE_BLIND",
        0.90,
    ),
    (
        re.compile(r"\b(double-?blind(?:ed)?|double-?masked|double-?dummy)\b", re.I),
        "DOUBLE_BLIND",
        0.88,
    ),
    (
        re.compile(
            r"\b(single-?blind(?:ed)?|single-?masked|assessor-?blind(?:ed)?|investigator-?blind(?:ed)?|observer-?blind(?:ed)?)\b",
            re.I,
        ),
        "SINGLE_BLIND",
        0.82,
    ),
    (re.compile(r"\b(open-?label|unblinded|unmasked)\b", re.I), "OPEN_LABEL", 0.90),
)

_WORD_TO_INT: dict[str, int] = {
    "single": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}

_ARM_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"\b(?P<k>single|one|two|three|four|five|six|[1-9])[- ](?:arm|group|cohort)\b", re.I
        ),
        0.84,
    ),
    (
        re.compile(
            r"\b(?:randomly\s+assigned|randomi[sz]ed|allocated)\s+(?:in\s+a\s+)?(?P<ratio>\d+(?::\d+){1,5})\s+ratio\b",
            re.I,
        ),
        0.82,
    ),
)

_INTERVENTION_KEYWORDS: tuple[tuple[re.Pattern[str], InterventionType, float], ...] = (
    (
        re.compile(
            r"\b(vaccine|monoclonal\s+antibod(?:y|ies)|mab\b|biologic(?:al)?|immunotherapy|car-?t|cell\s+therapy|gene\s+therapy)\b",
            re.I,
        ),
        "BIOLOGICAL",
        0.78,
    ),
    (
        re.compile(
            r"\b(stent|catheter|implant(?:able)?|prosthes(?:is|es)|pacemaker|defibrillator|medical\s+device|transcutaneous|stimulation\s+device|wearable\s+device)\b",
            re.I,
        ),
        "DEVICE",
        0.78,
    ),
    (
        re.compile(
            r"\b(surgery|surgical|resection|arthroplasty|ablation|endoscop(?:y|ic)|laparoscop(?:y|ic)|radiation\s+therapy|radiotherapy)\b",
            re.I,
        ),
        "PROCEDURE",
        0.75,
    ),
    (
        re.compile(
            r"\b(cognitive\s+behavioral\s+therapy|psychotherapy|counseling|behavioral\s+intervention|lifestyle\s+intervention|exercise\s+program|mindfulness)\b",
            re.I,
        ),
        "BEHAVIORAL",
        0.80,
    ),
    (
        re.compile(
            r"\b(mg\b|mcg\b|tablet|capsule|placebo|oral\s+dose|intravenous|subcutaneous|infusion|chemotherapy|inhibitor|agonist|antagonist|mg/kg|mg/m2)\b",
            re.I,
        ),
        "DRUG",
        0.74,
    ),
)


def _extract_enrollment(text: str) -> ExtractedField[int]:
    for pattern, conf in _ENROLLMENT_PATTERNS:
        match = pattern.search(text)
        if match:
            n_val = int(match.group("n").replace(",", ""))
            if 5 <= n_val <= 500_000:
                return ExtractedField(value=n_val, quote=match.group(0), confidence=conf)
    return ExtractedField(value=None, quote=None, confidence=0.25)


def _extract_phase(text: str) -> ExtractedField[StudyPhase]:
    for pattern, phase, conf in _PHASE_PATTERNS:
        match = pattern.search(text)
        if match:
            return ExtractedField(value=phase, quote=match.group(0), confidence=conf)
    return ExtractedField(value=None, quote=None, confidence=0.20)


def _extract_randomized(text: str) -> ExtractedField[bool]:
    false_match = _RANDOMIZED_FALSE_RE.search(text)
    true_match = _RANDOMIZED_TRUE_RE.search(text)
    if false_match and not true_match:
        return ExtractedField(value=False, quote=false_match.group(0), confidence=0.86)
    if true_match:
        return ExtractedField(value=True, quote=true_match.group(0), confidence=0.92)
    return ExtractedField(value=None, quote=None, confidence=0.25)


def _extract_masking(text: str) -> ExtractedField[MaskingLevel]:
    for pattern, level, conf in _MASKING_PATTERNS:
        match = pattern.search(text)
        if match:
            return ExtractedField(value=level, quote=match.group(0), confidence=conf)
    return ExtractedField(value=None, quote=None, confidence=0.22)


def _extract_arms(text: str) -> ExtractedField[int]:
    for pattern, conf in _ARM_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        if "ratio" in match.groupdict() and match.group("ratio"):
            parts = match.group("ratio").split(":")
            if 2 <= len(parts) <= 10:
                return ExtractedField(value=len(parts), quote=match.group(0), confidence=conf)
        if "k" in match.groupdict() and match.group("k"):
            raw = match.group("k").lower()
            val = _WORD_TO_INT.get(raw) or (int(raw) if raw.isdigit() else None)
            if val is not None and 1 <= val <= 15:
                return ExtractedField(value=val, quote=match.group(0), confidence=conf)
    return ExtractedField(value=None, quote=None, confidence=0.20)


def _extract_intervention(text: str) -> ExtractedField[InterventionType]:
    for pattern, category, conf in _INTERVENTION_KEYWORDS:
        match = pattern.search(text)
        if match:
            return ExtractedField(value=category, quote=match.group(0), confidence=conf)
    return ExtractedField(value=None, quote=None, confidence=0.20)


def extract_with_regex(abstract_text: str) -> TrialExtraction:
    """Run deterministic regex extraction over a PubMed abstract."""
    return TrialExtraction(
        enrollment_n=_extract_enrollment(abstract_text),
        study_phase=_extract_phase(abstract_text),
        is_randomized=_extract_randomized(abstract_text),
        masking_level=_extract_masking(abstract_text),
        arm_count=_extract_arms(abstract_text),
        intervention_type=_extract_intervention(abstract_text),
    )


def run_regex_baseline(trials: list[TrialRecord]) -> list[ModelPredictionRecord]:
    """Run the deterministic regex baseline across all pinned trials."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    predictions: list[ModelPredictionRecord] = []
    for trial in trials:
        actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
        if trial.abstract_sha256 != actual_abs_sha:
            raise ValueError(
                f"TrialRecord {trial.nct_id} abstract_sha256 does not match live abstract_text bytes."
            )
        t0 = time.perf_counter()
        extraction = extract_with_regex(trial.abstract_text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        predictions.append(
            ModelPredictionRecord(
                nct_id=trial.nct_id,
                pmid=trial.pmid,
                abstract_sha256=actual_abs_sha,
                input_sha256=compute_input_sha256(trial, "rules-v1"),
                model_id="regex-baseline-v1",
                provider="deterministic-python",
                prompt_version="rules-v1",
                extraction=extraction,
                schema_valid=True,
                schema_error=None,
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                cost_source="zero_cost_local",
                raw_response=extraction.model_dump_json(),
                timestamp_utc=now,
            )
        )
    return predictions
