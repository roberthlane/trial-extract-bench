"""Statistical evaluation metrics, trial-clustered inference, calibration, and abstention curves."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .grounding import verify_quote
from .prompts import PROMPT_VERSION, compute_input_sha256
from .schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    GoldFieldAudit,
    ModelPredictionRecord,
    TrialLinkageRecord,
    TrialRecord,
    collapse_masking_clinical,
    compute_abstract_sha256,
    compute_title_sha256,
)

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
BOOTSTRAP_RESAMPLES = 2000
PERMUTATION_RESAMPLES = 20000
STAT_SEED = 20261202

# Explicit boundary for legacy pre-input-v1 pinned snapshot predictions (no backfilled digests).
LEGACY_SNAPSHOT_CUTOFF_UTC = "2026-12-02T22:20:00Z"
LEGACY_SNAPSHOT_CUTOFF_DT = datetime(2026, 12, 2, 22, 20, 0, tzinfo=UTC)
LEGACY_SNAPSHOT_PROMPT_VERSIONS: frozenset[str] = frozenset({"extract-v1", "rules-v1"})


PredictionContext = tuple[str, str, str]  # (model_id, provider, prompt_version)


def format_context_id(ctx: PredictionContext) -> str:
    """Return a mathematically injective string identifier for ``(model_id, provider, prompt_version)``."""
    return json.dumps([ctx[0], ctx[1], ctx[2]], separators=(",", ":"), ensure_ascii=False)


def validate_supported_prediction_context(
    model_id: str,
    provider: str,
    prompt_version: str,
    *,
    source_label: str,
    predictions: list[ModelPredictionRecord] | None = None,
) -> PredictionContext:
    """Shared context validation rejecting empty or unsupported ``(model_id, provider, prompt_version)`` tuples.

    Used identically by both inference runners (pre-flight before any API request or cache write)
    and comparison/scoring pipelines.
    """
    if not model_id.strip() or not provider.strip() or not prompt_version.strip():
        raise ValueError(
            f"Empty model_id, provider, or prompt_version in {source_label}: "
            f"({model_id!r}, {provider!r}, {prompt_version!r})"
        )
    if provider == "deterministic-python" and prompt_version != "rules-v1":
        raise ValueError(
            f"Unsupported prompt_version '{prompt_version}' for deterministic-python in "
            f"{source_label}; expected 'rules-v1'."
        )
    if provider != "deterministic-python" and prompt_version == "rules-v1":
        raise ValueError(
            f"Unsupported prompt_version 'rules-v1' for hosted provider '{provider}' in {source_label}."
        )
    if (
        predictions is not None
        and prompt_version not in LEGACY_SNAPSHOT_PROMPT_VERSIONS
        and any(p.input_sha256 is None for p in predictions)
    ):
        raise ValueError(
            f"Unsupported alternate prompt_version '{prompt_version}' without input_sha256 in "
            f"{source_label}; non-legacy prompt contexts require full input-v1 fingerprints."
        )
    return (model_id, provider, prompt_version)


_NUM_WORD_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_NUM_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUM_WORD_SCALES: dict[str, int] = {"hundred": 100, "thousand": 1000}
_NUM_WORD_ALL: frozenset[str] = (
    frozenset(_NUM_WORD_UNITS) | frozenset(_NUM_WORD_TENS) | frozenset(_NUM_WORD_SCALES) | {"and"}
)

_CARDINAL_WORD_PATTERN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
)

_NON_PARTICIPANT_UNIT_WORDS = (
    r"(?:sites?|cent(?:er|re)s?|hospitals?|clinics?|institutions?|practices?|"
    r"departments?|wards?|countries|nations?|regions?|states?|cities|locations?|facilities|"
    r"arms?|groups?|cohorts?|regimens?|therapies|periods?|cycles?|courses?|"
    r"doses?|actuations?|injections?|infusions?|tablets?|capsules?|pills?|puffs?|"
    r"visits?|trials?|studies|deaths?|events?|episodes?|exacerbations?|infections?|"
    r"lesions?|eyes?|limbs?|samples?|specimens?|biopsies|scans?|lines?|grades?|"
    r"stages?|scores?|points?|times?|steps?|folds?|mmhg|bpm|kg|cm|mm|dl|units?)"
)

_NON_ENROLLMENT_CLEANUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d+(?::\d+)+\b"),  # allocation/other ratios like 1:1, 2:1
    re.compile(r"\b\d+\.\d+\s*%?"),  # decimals like 58.0, 79.3%
    re.compile(r"\b\d+(?:,\d{3})*\s*%"),  # percentages like 86%
    re.compile(r"\baged?\s*\d+\s*[-–to]+\s*\d+\b", re.IGNORECASE),  # aged 39-49
    re.compile(
        r"\b(?:aged?\s*)?(?:[<>≥≤]=?\s*)?\d+\s*(?:[-–]\s*\d+\s*)?years?\s+of\s+age\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:[<>≥≤]=?\s*)?(?:\d+(?:,\d{3})*|"
        + _CARDINAL_WORD_PATTERN
        + r")\s*[-–]?\s*(?:years?|months?|weeks?|days?|hours?|minutes?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d+(?:,\d{3})*(?:/\d+)?\s*"
        r"(?:mg|mcg|ug|µg|μg|g/d|g/day|mg/day|mg/m2|g|ml|iu|q\d+h)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bphase\s+(?:[1-4](?:/[1-4])?|i{1,3}v?)\b", re.IGNORECASE),
    re.compile(r"\b\d+-[a-z]{3,}\b", re.IGNORECASE),  # chemical isotopes like 18-fluorodeoxyglucose
    re.compile(r"\b(?:cohort|group|arm)\s+\d+[a-z]?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:[<>≥≤]=?\s*)?(?:\d+(?:,\d{3})*|"
        + _CARDINAL_WORD_PATTERN
        + r")\s*[-–]?\s*"
        + _NON_PARTICIPANT_UNIT_WORDS
        + r"\b",
        re.IGNORECASE,
    ),
)

_ENROLLMENT_PARTICIPANT_CONTEXT_RE = re.compile(
    r"(?:\b(?:patients?|participants?|subjects?|people|persons?|adults?|children|men|women|"
    r"individuals?|veterans?|responders?|youth|infants?|neonates?|adolescents?|asthmatics?|"
    r"cases?|controls?|volunteers?|enrol(?:l|led|ling|ment|ed)|randomi[sz](?:ed|ing|ation)|"
    r"randomly\s+(?:assigned|allocated|divided))\b|\bn\s*=\s*\d+)",
    re.IGNORECASE,
)

# Population-flow / subset / analysis-set cues indicating numbers may represent overlapping
# participant subsets (e.g. randomized vs analyzed/completed/screened) that must NEVER be summed.
_OVERLAPPING_POPULATION_CUE_RE = re.compile(
    r"\b(?:screened|eligible|ineligible|excluded|analy[sz]ed|"
    r"(?:primary|final|full|efficacy|safety|per[- ]protocol|intention[- ]to[- ]treat|m?itt)\s+"
    r"(?:analysis\s+)?(?:population|set|cohort)|analysis\s+(?:population|set|cohort)|"
    r"per[- ]protocol|intention[- ]to[- ]treat|m?itt|evaluable|evaluated\s+for|assessed\s+for|"
    r"completed|completers?|finished|discontinued|withdr(?:ew|awn)|dropped\s+out|"
    r"lost\s+to\s+follow|remained|remaining|followed\s+up|"
    r"of\s+(?:the|whom|these|those)|out\s+of|among\s+(?:the|whom|these|those)|"
    r"subset|subsample|subcohort|included\s+in\s+(?:the\s+)?(?:[\w-]+\s+)?analysis)\b",
    re.IGNORECASE,
)

# Demonstrably disjoint group/arm/control cues required before summing multiple enrollment numbers.
_DISJOINT_GROUP_SUM_CUE_RE = re.compile(
    r"\b(?:either\b[^.;\n]{0,80}\bor\b|"
    r"placebo|healthy\s+controls?|controls?|versus|vs\.?|"
    r"arm\s+[a-z0-9]|group\s+[a-z0-9]|cohort\s+[a-z0-9]|"
    r"(?:in\s+the\s+[\w-]+\s+(?:group|arm|cohort))|"
    r"assigned\s+to|allocated\s+to|randomi[sz]ed\s+to)\b",
    re.IGNORECASE,
)

_ARABIC_INT_RE = re.compile(r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+)(?![A-Za-z0-9.])")
_EXPLICIT_N_EQ_RE = re.compile(r"\bn\s*=\s*(\d{1,3}(?:,\d{3})+|\d+)\b", re.IGNORECASE)
_DISJOINT_N_EQ_SEP_RE = re.compile(
    r"\bn\s*=\s*\d+(?:,\d{3})*[^.;\n]{0,80}(?:,?\s*(?:or|and)\b|;)\s*[^.;\n]{0,80}\bn\s*=\s*\d+",
    re.IGNORECASE,
)
_PER_GROUP_N_RE = re.compile(
    r"(?:\bn\s*=\s*)?(\d{1,3}(?:,\d{3})+|\d+)\s+(?:per|in\s+each)\s+"
    r"(?:[\w-]+\s+){0,2}(?:group|arm|cohort)\b",
    re.IGNORECASE,
)
_SINGLE_ARM_RE = re.compile(r"\b(?:single|one|1)[- ]arm\b", re.IGNORECASE)
_ALLOC_RATIO_RE = re.compile(r"\b(\d+(?::\d+)+)\b")
_ALLOCATION_RATIO_CONTEXT_RE = re.compile(
    r"\b(?:randomi[sz](?:ed|ing|ation)|randomly\s+(?:assigned|allocated|divided)|"
    r"allocat(?:ed|ion)|assigned|assigning|arms?|groups?|cohorts?|regimens?|therapies|"
    r"treatments?|placebo|versus|vs\.?|to\s+receive)\b",
    re.IGNORECASE,
)
_NON_ALLOCATION_RATIO_CONTEXT_RE = re.compile(
    r"\b(?:screen(?:ed|ing)(?:[- ]to[- ]|[:/])eligib(?:le|ility)|"
    r"eligib(?:le|ility)(?:[- ]to[- ]|[:/])screen(?:ed|ing)|"
    r"screen(?:ed|ing)\s+(?:to|versus|vs\.?|/)\s+eligib(?:le|ility)|"
    r"(?:screen(?:ed|ing)|eligib(?:le|ility)|screen[- ]fail|male|female|men|women|sex|gender|"
    r"hazard|odds|risk|rate|incidence|prevalence|mortality|response|benefit|cost|aspect|"
    r"contrast|signal|noise|dilution|molar|mass|weight|volume|albumin|creatinine|protein|"
    r"lipid|cholesterol|staff|nurse|physician|doctor|patient[- ]to[- ][\w-]+|"
    r"case[- ]to[- ][\w-]+|control[- ]to[- ][\w-]+)\s*(?:[- ]to[- ][\w-]+\s*)?ratio|"
    r"ratio\s+of\s+(?:screen(?:ed|ing)|eligib(?:le|ility)|males?|females?|men|women|sex|"
    r"events?|deaths?|cases?|albumin|creatinine)|"
    r"(?:male|female|sex|gender)\s*:\s*(?:female|male))\b",
    re.IGNORECASE,
)
_ARM_ENUMERATION_CONTEXT_RE = re.compile(
    r"(?:\b(?:arms?|groups?|cohorts?|regimens?|therapies|placebo|versus|vs\.?|crossover|"
    r"intervention|control|either|or|capsules?|cycles?|side)\b|\bn\s*=\s*\d+)",
    re.IGNORECASE,
)
_NON_ARM_SITE_UNIT_RE = re.compile(
    r"\b(?:\d+(?:,\d{3})*|"
    + _CARDINAL_WORD_PATTERN
    + r")\s*[-–]?\s*(?:sites?|cent(?:er|re)s?|hospitals?|clinics?|institutions?|countries|nations?)\b",
    re.IGNORECASE,
)
_EXPLICIT_ARM_COUNT_RE = re.compile(
    r"\b([a-z0-9-]+)\s+(?:(?:different|treatment|study|dose|active|experimental|"
    r"intervention|parallel)\s+){0,2}(?:arms?|groups?|regimens?|therapies|cohorts?|periods?)\b",
    re.IGNORECASE,
)
_HYPHEN_ARM_COUNT_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)[- ](?:arm|group|period)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GoldEvidenceCheckResult:
    """Result of shared verbatim + field-aware evidence validation for one stated gold field."""

    ok: bool
    status: str
    needs_human_review: bool = False
    detail: str | None = None


def _strip_non_enrollment_numbers(text: str) -> str:
    cleaned = text
    for pat in _NON_ENROLLMENT_CLEANUP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def _extract_english_number_words(text: str) -> list[int]:
    """Parse contiguous English cardinal number phrases (e.g., ``One hundred thirteen`` -> ``113``)."""
    tokens = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    results: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] not in _NUM_WORD_ALL or tokens[i] == "and":
            i += 1
            continue
        j = i
        total = 0
        current = 0
        consumed = False
        while j < n and tokens[j] in _NUM_WORD_ALL:
            w = tokens[j]
            if w == "and":
                if (
                    not consumed
                    or j + 1 >= n
                    or tokens[j + 1] not in (_NUM_WORD_UNITS.keys() | _NUM_WORD_TENS.keys())
                ):
                    break
                j += 1
                continue
            if w in _NUM_WORD_UNITS:
                current += _NUM_WORD_UNITS[w]
                consumed = True
            elif w in _NUM_WORD_TENS:
                current += _NUM_WORD_TENS[w]
                consumed = True
            elif w == "hundred":
                current = (current or 1) * 100
                consumed = True
            elif w == "thousand":
                total += (current or 1) * 1000
                current = 0
                consumed = True
            j += 1
        if consumed:
            results.append(total + current)
        i = max(i + 1, j)
    return results


def _extract_arabic_integers(text: str) -> list[int]:
    return [int(m.group(1).replace(",", "")) for m in _ARABIC_INT_RE.finditer(text)]


def verify_gold_evidence_quote(
    trial: TrialRecord,
    gold_value: int | bool | str | None,
    evidence_quote: str | None,
) -> tuple[bool, str]:
    """Verify one stated gold-audit quote as an exact verbatim substring of ``article_title`` or ``abstract_text``."""
    if evidence_quote is None or not evidence_quote.strip():
        return False, "missing_quote"
    abs_res = verify_quote(trial.abstract_text, gold_value, evidence_quote)
    if abs_res.status == "exact":
        return True, "exact"
    title_res = verify_quote(trial.article_title, gold_value, evidence_quote)
    if title_res.status == "exact":
        return True, "exact"
    if abs_res.status == "normalized" or title_res.status == "normalized":
        return False, "normalized"
    return False, abs_res.status


def verify_gold_field_evidence(
    trial: TrialRecord,
    field_name: str,
    gold_value: int | bool | str | None,
    evidence_quote: str | None,
) -> GoldEvidenceCheckResult:
    """Run shared verbatim substring AND field-aware numeric evidence checks for one stated gold field.

    - Enforces exact verbatim substring presence in ``article_title`` or ``abstract_text``.
    - For ``enrollment_n`` (int), requires participant-count or enrollment context, strips
      non-participant units (sites, centers, hospitals, dosages, percentages, decimals, ratios,
      age ranges, isotopes, and durations), and verifies that ``gold_value`` is supported by
      Arabic integers, spelled-out English cardinals, demonstrably disjoint group sums (never
      summing overlapping screened/randomized/analysis/completed populations), or
      ``per group/arm/cohort`` multiples; routes ambiguous multi-number or disjoint-cohort sums
      to human review.
    - For ``arm_count`` (int), requires treatment-allocation context for ratios (rejecting
      non-allocation ratios such as screening-to-eligibility or sex/risk ratios and site counts),
      rejects contradictions against unambiguous ``single-arm``, ``N arms/groups/regimens/periods``,
      or allocation-ratio cues (e.g. ``1:1``, ``1:1:1``), and routes prose-enumerated treatment
      lists without an explicit count/ratio to human review.
    - For categorical/boolean fields, verifies exact verbatim substring presence; semantic
      entailment remains a human judgment under ``docs/AUDIT_CODEBOOK.md``.
    """
    quote_ok, quote_status = verify_gold_evidence_quote(trial, gold_value, evidence_quote)
    if not quote_ok:
        return GoldEvidenceCheckResult(
            ok=False,
            status=quote_status,
            needs_human_review=True,
            detail=f"evidence_quote failed exact title-or-abstract verification (status={quote_status})",
        )
    assert evidence_quote is not None

    if (
        field_name == "enrollment_n"
        and isinstance(gold_value, int)
        and not isinstance(gold_value, bool)
    ):
        if not _ENROLLMENT_PARTICIPANT_CONTEXT_RE.search(evidence_quote):
            return GoldEvidenceCheckResult(
                ok=False,
                status="enrollment_context_missing",
                needs_human_review=True,
                detail=(
                    f"enrollment_n={gold_value} quote lacks participant-count or enrollment context "
                    "(e.g. patients/participants/enrolled/randomized/n=); copy a verbatim quote "
                    "stating participant enrollment rather than site, center, or non-participant counts."
                ),
            )
        cleaned = _strip_non_enrollment_numbers(evidence_quote)
        for m in _PER_GROUP_N_RE.finditer(cleaned):
            per_n = int(m.group(1).replace(",", ""))
            if (
                per_n > 0
                and gold_value > per_n
                and gold_value % per_n == 0
                and 2 <= gold_value // per_n <= 10
            ):
                return GoldEvidenceCheckResult(
                    ok=True,
                    status="numeric_ambiguous_per_group",
                    needs_human_review=True,
                    detail=(
                        f"Quote states {per_n} per group/arm/cohort ({gold_value // per_n}x = {gold_value}); "
                        "confirm group multiplier by human review under codebook-v2 Rule 3.1."
                    ),
                )
        all_nums = _extract_arabic_integers(cleaned) + _extract_english_number_words(cleaned)
        if not all_nums:
            return GoldEvidenceCheckResult(
                ok=False,
                status="numeric_unverified",
                needs_human_review=True,
                detail=(
                    f"enrollment_n={gold_value} quote contains no participant-count numeric evidence "
                    "after removing non-participant units (sites, centers, durations, dosages, ratios, "
                    "percentages); copy a verbatim quote stating the participant count."
                ),
            )
        distinct = sorted(set(all_nums))
        if gold_value in distinct:
            if len(distinct) == 1:
                return GoldEvidenceCheckResult(
                    ok=True, status="unambiguous_numeric", needs_human_review=False
                )
            return GoldEvidenceCheckResult(
                ok=True,
                status="numeric_ambiguous_multi",
                needs_human_review=True,
                detail=(
                    f"Quote contains multiple candidate enrollment numbers {distinct}; "
                    f"confirm enrollment_n={gold_value} represents total enrollment under codebook-v2 Rule 3.1."
                ),
            )
        explicit_ns = [
            int(m.group(1).replace(",", "")) for m in _EXPLICIT_N_EQ_RE.finditer(cleaned)
        ]
        has_overlap_cue = bool(_OVERLAPPING_POPULATION_CUE_RE.search(evidence_quote))
        has_disjoint_cue = bool(
            _DISJOINT_GROUP_SUM_CUE_RE.search(evidence_quote)
            or _DISJOINT_N_EQ_SEP_RE.search(evidence_quote)
        )
        if len(explicit_ns) >= 2 and sum(explicit_ns) == gold_value:
            if has_overlap_cue:
                return GoldEvidenceCheckResult(
                    ok=False,
                    status="overlapping_population_sum",
                    needs_human_review=True,
                    detail=(
                        f"enrollment_n={gold_value} sums potentially overlapping populations "
                        f"({explicit_ns}) in a quote mentioning screening, analysis, or completion "
                        "subsets; sum only demonstrably disjoint groups under codebook-v2 Rule 3.1."
                    ),
                )
            if has_disjoint_cue:
                return GoldEvidenceCheckResult(
                    ok=True, status="unambiguous_numeric_sum", needs_human_review=False
                )
        if len(all_nums) >= 2 and sum(all_nums) == gold_value:
            if has_overlap_cue:
                return GoldEvidenceCheckResult(
                    ok=False,
                    status="overlapping_population_sum",
                    needs_human_review=True,
                    detail=(
                        f"enrollment_n={gold_value} sums potentially overlapping populations "
                        f"({all_nums}) in a quote mentioning screening, analysis, or completion "
                        "subsets; sum only demonstrably disjoint groups under codebook-v2 Rule 3.1."
                    ),
                )
            if has_disjoint_cue:
                return GoldEvidenceCheckResult(
                    ok=True,
                    status="numeric_ambiguous_sum",
                    needs_human_review=True,
                    detail=(
                        f"enrollment_n={gold_value} equals the sum of disjoint cohort counts {all_nums}; "
                        "confirm additive cohort counts by human review under codebook-v2 Rule 3.1."
                    ),
                )
        return GoldEvidenceCheckResult(
            ok=False,
            status="numeric_mismatch",
            needs_human_review=True,
            detail=(
                f"enrollment_n={gold_value} contradicts unambiguous numeric quote evidence "
                f"(extracted numbers: {distinct})."
            ),
        )

    if (
        field_name == "arm_count"
        and isinstance(gold_value, int)
        and not isinstance(gold_value, bool)
    ):
        explicit_counts: set[int] = set()
        if _SINGLE_ARM_RE.search(evidence_quote):
            explicit_counts.add(1)
        has_non_allocation_ratio = False
        has_unqualified_ratio = False
        has_alloc_quote_context = bool(_ALLOCATION_RATIO_CONTEXT_RE.search(evidence_quote))
        for m in _ALLOC_RATIO_RE.finditer(evidence_quote):
            parts = m.group(1).split(":")
            if not all(int(p) <= 10 for p in parts):
                continue
            local_window = evidence_quote[
                max(0, m.start() - 75) : min(len(evidence_quote), m.end() + 45)
            ]
            if _NON_ALLOCATION_RATIO_CONTEXT_RE.search(local_window):
                has_non_allocation_ratio = True
                continue
            if has_alloc_quote_context:
                explicit_counts.add(len(parts))
            else:
                has_unqualified_ratio = True
        for m in _EXPLICIT_ARM_COUNT_RE.finditer(evidence_quote):
            tok = m.group(1).lower()
            if tok.isdigit():
                explicit_counts.add(int(tok))
            elif tok in _NUM_WORD_UNITS:
                explicit_counts.add(_NUM_WORD_UNITS[tok])
        for m in _HYPHEN_ARM_COUNT_RE.finditer(evidence_quote):
            tok = m.group(1).lower()
            explicit_counts.add(int(tok) if tok.isdigit() else _NUM_WORD_UNITS[tok])
        if explicit_counts:
            if gold_value in explicit_counts:
                if len(explicit_counts) == 1:
                    return GoldEvidenceCheckResult(
                        ok=True, status="unambiguous_numeric", needs_human_review=False
                    )
                return GoldEvidenceCheckResult(
                    ok=True,
                    status="numeric_ambiguous_multi",
                    needs_human_review=True,
                    detail=(
                        f"Quote contains multiple explicit arm-count cues {sorted(explicit_counts)}; "
                        f"confirm arm_count={gold_value} by human review under codebook-v2 Rule 3.5."
                    ),
                )
            return GoldEvidenceCheckResult(
                ok=False,
                status="numeric_mismatch",
                needs_human_review=True,
                detail=(
                    f"arm_count={gold_value} contradicts unambiguous arm-count/ratio evidence "
                    f"in quote (extracted counts: {sorted(explicit_counts)})."
                ),
            )
        if has_non_allocation_ratio and not _ARM_ENUMERATION_CONTEXT_RE.search(evidence_quote):
            return GoldEvidenceCheckResult(
                ok=False,
                status="non_allocation_ratio",
                needs_human_review=True,
                detail=(
                    f"arm_count={gold_value} quote cites a non-allocation ratio (e.g. screening, "
                    "eligibility, sex, or risk ratio) rather than a treatment allocation ratio; "
                    "copy a verbatim quote describing trial arms or randomization allocation."
                ),
            )
        if has_unqualified_ratio and not _ARM_ENUMERATION_CONTEXT_RE.search(evidence_quote):
            return GoldEvidenceCheckResult(
                ok=False,
                status="arm_count_unverified",
                needs_human_review=True,
                detail=(
                    f"arm_count={gold_value} quote contains a ratio without treatment-allocation "
                    "or arm context; copy a verbatim quote stating randomization allocation or arms."
                ),
            )
        if _NON_ARM_SITE_UNIT_RE.search(evidence_quote) and not _ARM_ENUMERATION_CONTEXT_RE.search(
            evidence_quote
        ):
            return GoldEvidenceCheckResult(
                ok=False,
                status="arm_count_unverified",
                needs_human_review=True,
                detail=(
                    f"arm_count={gold_value} quote cites site/center counts rather than trial arms; "
                    "copy a verbatim quote stating treatment arms or allocation."
                ),
            )
        return GoldEvidenceCheckResult(
            ok=True,
            status="arm_count_prose_review",
            needs_human_review=True,
            detail=(
                f"arm_count={gold_value} quote enumerates arms in prose without an explicit count or "
                "allocation ratio; confirm arm count by human review under codebook-v2 Rule 3.5."
            ),
        )

    return GoldEvidenceCheckResult(ok=True, status="exact", needs_human_review=False)


def find_gold_audit_evidence_mismatches(
    audit: GoldAuditRecord,
    trial: TrialRecord,
) -> list[str]:
    """Return mismatch descriptions for any stated gold field failing verbatim or numeric evidence checks."""
    mismatches: list[str] = []
    for fname in EXTRACTION_FIELDS:
        ga = audit.fields.get(fname)
        if ga is None or ga.field_status != "stated":
            continue
        res = verify_gold_field_evidence(trial, fname, ga.gold_value, ga.evidence_quote)
        if not res.ok:
            mismatches.append(
                f"Gold audit {audit.nct_id}.{fname} stated evidence check failed "
                f"(status={res.status}, gold_value={ga.gold_value!r}, quote={ga.evidence_quote!r}): "
                f"{res.detail}"
            )
    return mismatches


def find_gold_audit_evidence_review_items(
    audit: GoldAuditRecord,
    trial: TrialRecord,
) -> list[tuple[str, GoldEvidenceCheckResult]]:
    """Return ``(field_name, result)`` pairs for stated fields whose verbatim evidence requires human review."""
    items: list[tuple[str, GoldEvidenceCheckResult]] = []
    for fname in EXTRACTION_FIELDS:
        ga = audit.fields.get(fname)
        if ga is None or ga.field_status != "stated":
            continue
        res = verify_gold_field_evidence(trial, fname, ga.gold_value, ga.evidence_quote)
        if res.ok and res.needs_human_review:
            items.append((fname, res))
    return items


def find_gold_audit_quote_mismatches(
    audit: GoldAuditRecord,
    trial: TrialRecord,
) -> list[str]:
    """Backwards-compatible alias running full verbatim + field-aware gold evidence checks."""
    return find_gold_audit_evidence_mismatches(audit, trial)


def expected_gold_field_registry_drift(
    field_name: str,
    ga: GoldFieldAudit,
    trial: TrialRecord,
) -> bool:
    """Return the canonical expected ``registry_drift`` flag for one audited field against verified silver labels."""
    reg_truth = getattr(trial.registry_labels, field_name)
    return (
        ga.field_status == "stated"
        and reg_truth is not None
        and not field_matches(field_name, reg_truth, ga.gold_value)
    )


def find_gold_audit_drift_mismatches(
    audit: GoldAuditRecord,
    trial: TrialRecord,
) -> list[str]:
    """Return human-readable mismatch descriptions for any stored ``registry_drift`` flag that disagrees with verified silver labels."""
    mismatches: list[str] = []
    for fname in EXTRACTION_FIELDS:
        ga = audit.fields.get(fname)
        if ga is None:
            continue
        expected_drift = expected_gold_field_registry_drift(fname, ga, trial)
        if ga.registry_drift != expected_drift:
            reg_truth = getattr(trial.registry_labels, fname)
            mismatches.append(
                f"Gold audit {audit.nct_id}.{fname} stored registry_drift={ga.registry_drift} "
                f"disagrees with verified silver label ({reg_truth!r} vs gold {ga.gold_value!r})"
            )
    return mismatches


def default_expected_prompt_version(provider: str, model_id: str) -> str:
    """Return the canonical active prompt/rule version for the configured execution context.

    Selects ``rules-v1`` strictly for the local deterministic Python provider so hosted models
    whose IDs happen to contain ``regex`` still enforce the hosted LLM prompt version.
    """
    _ = model_id
    if provider == "deterministic-python":
        return "rules-v1"
    return PROMPT_VERSION


def _parse_utc_timestamp(raw: str) -> datetime | None:
    """Parse a timezone-aware ISO-8601 timestamp and normalize it to UTC; return None if invalid."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    try:
        return dt.astimezone(UTC)
    except OverflowError:
        return None


def build_legacy_snapshot_digests(
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> dict[tuple[str, str], tuple[str, str]]:
    """Build ``(nct_id, pmid) -> (abstract_sha256, article_title_sha256)`` bindings for the
    verified legacy pre-``input-v1`` snapshot."""
    items = adjudications.values() if isinstance(adjudications, dict) else adjudications
    bindings: dict[tuple[str, str], tuple[str, str]] = {}
    for adj in items:
        if adj.abstract_sha256 and adj.article_title_sha256:
            bindings[(adj.nct_id, adj.pmid)] = (adj.abstract_sha256, adj.article_title_sha256)
    return bindings


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return (round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6))


def trial_cluster_bootstrap_ci_with_method(
    trial_pairs: list[tuple[int, int]],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = STAT_SEED,
    alpha: float = 0.05,
) -> tuple[tuple[float, float] | None, str]:
    """Compute trial-clustered percentile bootstrap CI and explicitly label any Wilson fallback.

    Each tuple ``(num_i, den_i)`` summarizes one trial cluster. Resampling whole trials preserves
    within-trial correlation across the six extracted fields. When all clusters have 0 events or
    100% events (where percentile bootstrap collapses to a degenerate point), falls back to a
    cluster-count Wilson interval and labels the method explicitly.
    """
    non_empty = [pair for pair in trial_pairs if pair[1] > 0]
    n_clusters = len(non_empty)
    if n_clusters == 0:
        return None, "unavailable"
    if n_clusters == 1:
        num, den = non_empty[0]
        p = num / den
        return (round(p, 6), round(p, 6)), "single_cluster_point"

    if all(num == 0 for num, _ in non_empty):
        return wilson_ci(0, n_clusters), "wilson_zero_event_fallback"
    if all(num == den for num, den in non_empty):
        return wilson_ci(n_clusters, n_clusters), "wilson_all_event_fallback"

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        num_sum = 0
        den_sum = 0
        for _ in range(n_clusters):
            num_i, den_i = non_empty[rng.randrange(n_clusters)]
            num_sum += num_i
            den_sum += den_i
        if den_sum > 0:
            samples.append(num_sum / den_sum)
    if not samples:
        return None, "unavailable"
    samples.sort()
    lo_idx = max(0, min(len(samples) - 1, int(math.floor((alpha / 2.0) * len(samples)))))
    hi_idx = max(0, min(len(samples) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(samples))) - 1))
    return (round(samples[lo_idx], 6), round(samples[hi_idx], 6)), "trial_cluster_bootstrap"


def trial_cluster_bootstrap_ci(
    trial_pairs: list[tuple[int, int]],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = STAT_SEED,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Compute deterministic trial-clustered percentile bootstrap CI for ratio sum(num)/sum(den)."""
    ci, _ = trial_cluster_bootstrap_ci_with_method(
        trial_pairs, n_boot=n_boot, seed=seed, alpha=alpha
    )
    return ci


def prediction_matches_trial(
    pred: ModelPredictionRecord,
    trial: TrialRecord,
    *,
    require_digest: bool = False,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    expected_model_id: str | None = None,
    expected_provider: str | None = None,
    expected_prompt_version: str | None = None,
) -> bool:
    """Verify prediction lineage against live input bytes, model/provider/prompt identity, and UTC cutoff.

    - Always recomputes ``abstract_sha256`` from ``trial.abstract_text`` and rejects any
      ``TrialRecord`` whose stored digest disagrees with its live bytes.
    - Enforces model identity (``expected_model_id``), provider identity (``expected_provider``),
      and prompt version (``expected_prompt_version``, defaulting to the active version for the
      record's provider/model context so resume and scoring apply identical prompt expectations).
    - Parses ``pred.timestamp_utc`` as a timezone-aware ISO-8601 timestamp normalized to UTC,
      rejecting empty, naive, or malformed timestamps.
    - When ``pred.input_sha256`` is present, verifies the full ``input-v1`` fingerprint
      (live title + live abstract + serialized prompt + prompt version).
    - When ``pred.input_sha256`` is missing, fails closed by default. Legacy pre-``input-v1``
      predictions are accepted ONLY when ``legacy_snapshot_digests`` is explicitly supplied,
      the trial's live abstract and title hashes match that verified snapshot,
      ``pred.prompt_version`` is in ``LEGACY_SNAPSHOT_PROMPT_VERSIONS``, and the normalized UTC
      timestamp is ``<= LEGACY_SNAPSHOT_CUTOFF_DT`` (with ``pred.abstract_sha256`` still mandatory
      whenever ``require_digest=True``).
    """
    actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
    if trial.abstract_sha256 != actual_abs_sha:
        return False
    if pred.nct_id != trial.nct_id or pred.pmid != trial.pmid:
        return False
    if expected_model_id is not None and pred.model_id != expected_model_id:
        return False
    if expected_provider is not None and pred.provider != expected_provider:
        return False
    req_prompt_version = (
        expected_prompt_version
        if expected_prompt_version is not None
        else default_expected_prompt_version(pred.provider, pred.model_id)
    )
    if pred.prompt_version != req_prompt_version:
        return False
    pred_dt = _parse_utc_timestamp(pred.timestamp_utc)
    if pred_dt is None:
        return False

    if pred.input_sha256 is not None:
        if pred.input_sha256 != compute_input_sha256(trial, req_prompt_version):
            return False
        if pred.abstract_sha256 is not None and pred.abstract_sha256 != actual_abs_sha:
            return False
        if require_digest and pred.abstract_sha256 is None:
            return False
        return True

    # Legacy pre-input-v1 compatibility: explicit, snapshot-bound, and UTC-timestamp-bounded.
    if legacy_snapshot_digests is None:
        return False
    snap = legacy_snapshot_digests.get((trial.nct_id, trial.pmid))
    if snap is None:
        return False
    snap_abs_sha, snap_title_sha = snap
    actual_title_sha = compute_title_sha256(trial.article_title)
    if actual_abs_sha != snap_abs_sha or actual_title_sha != snap_title_sha:
        return False
    if pred.prompt_version not in LEGACY_SNAPSHOT_PROMPT_VERSIONS:
        return False
    if pred_dt > LEGACY_SNAPSHOT_CUTOFF_DT:
        return False
    if pred.abstract_sha256 is not None:
        return pred.abstract_sha256 == actual_abs_sha
    return not require_digest


def validate_single_prediction_identity(
    predictions: list[ModelPredictionRecord],
    source_label: str = "predictions",
) -> tuple[str, str, str]:
    """Ensure every row in a prediction collection shares one ``(model_id, provider, prompt_version)``."""
    if not predictions:
        raise ValueError(f"{source_label} must be non-empty")
    identities = sorted({(p.model_id, p.provider, p.prompt_version) for p in predictions})
    if len(identities) > 1:
        formatted = ", ".join(f"{mid} ({prov}, {pv})" for mid, prov, pv in identities)
        raise ValueError(
            f"Mixed model/provider/prompt_version identities in {source_label}: {formatted}"
        )
    return identities[0]


def index_matched_predictions(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
    *,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    expected_model_id: str | None = None,
    expected_provider: str | None = None,
    expected_prompt_version: str | None = None,
) -> dict[str, ModelPredictionRecord]:
    """Index lineage-valid predictions by ``nct_id`` with one fail-closed duplicate policy.

    Shared across resume, silver scoring, gold scoring, and comparison: rejects any trial with
    two or more lineage-valid prediction rows regardless of row order.
    """
    req_digests = require_digest_ncts or set()
    trial_by_nct = {t.nct_id: t for t in trials}
    matched: dict[str, ModelPredictionRecord] = {}
    duplicates: set[str] = set()
    for pred in predictions:
        trial = trial_by_nct.get(pred.nct_id)
        if trial is None:
            continue
        if prediction_matches_trial(
            pred,
            trial,
            require_digest=(trial.nct_id in req_digests),
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=expected_model_id,
            expected_provider=expected_provider,
            expected_prompt_version=expected_prompt_version,
        ):
            if pred.nct_id in matched:
                duplicates.add(pred.nct_id)
            else:
                matched[pred.nct_id] = pred
    if duplicates:
        raise ValueError(
            "Duplicate lineage-valid prediction records found for trial(s): "
            + ", ".join(sorted(duplicates))
        )
    return matched


def trial_cluster_bootstrap_diff_ci(
    trial_diffs: list[tuple[int, int, int]],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = STAT_SEED,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Trial-clustered bootstrap CI for paired difference sum(num_a - num_b) / sum(den)."""
    non_empty = [row for row in trial_diffs if row[2] > 0]
    n_clusters = len(non_empty)
    if n_clusters == 0:
        return None
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        diff_sum = 0
        den_sum = 0
        for _ in range(n_clusters):
            na, nb, den = non_empty[rng.randrange(n_clusters)]
            diff_sum += na - nb
            den_sum += den
        if den_sum > 0:
            samples.append(diff_sum / den_sum)
    if not samples:
        return None
    samples.sort()
    lo_idx = max(0, min(len(samples) - 1, int(math.floor((alpha / 2.0) * len(samples)))))
    hi_idx = max(0, min(len(samples) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(samples))) - 1))
    return (round(samples[lo_idx], 6), round(samples[hi_idx], 6))


def trial_cluster_paired_permutation_p(
    trial_diffs: list[int],
    *,
    n_perm: int = PERMUTATION_RESAMPLES,
    seed: int = STAT_SEED,
) -> tuple[float, bool]:
    """Two-sided paired sign-flip permutation test over trial-level discordant sums.

    Returns ``(p_value, exact)``. Uses exact enumeration when the number of non-zero trial
    differences is <= 18, and deterministic Monte Carlo sign-flips with Phipson-Smyth (+1)/(B+1)
    correction otherwise so p-values are strictly positive and never understate resolution.
    """
    nonzero = [d for d in trial_diffs if d != 0]
    m = len(nonzero)
    if m == 0:
        return (1.0, True)
    obs = abs(sum(nonzero))

    if m <= 18:
        total = 1 << m
        extreme = 0
        for mask in range(total):
            s = 0
            for idx, val in enumerate(nonzero):
                s += val if ((mask >> idx) & 1) else -val
            if abs(s) >= obs:
                extreme += 1
        return (min(1.0, extreme / total), True)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = 0
        for val in nonzero:
            s += val if rng.getrandbits(1) else -val
        if abs(s) >= obs:
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)
    return (min(1.0, p_val), False)


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment across a family of tests."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, p_val * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa across paired categorical labels."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        return None
    observed = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    labels = set(true_counts) | set(pred_counts)
    expected = sum((true_counts[lbl] / n) * (pred_counts[lbl] / n) for lbl in labels)
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return round((observed - expected) / (1.0 - expected), 6)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    """Compute macro-averaged F1 across classes observed in y_true."""
    if not y_true or len(y_true) != len(y_pred):
        return None
    classes = sorted(set(y_true))
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(math.fsum(f1s) / len(f1s), 6)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test p-value with full floating-point precision."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space / exact comb ratio to avoid precision loss on large n
    log2_denom = n
    tail = 0.0
    for i in range(k + 1):
        # math.comb(n, i) * 2^(-n) computed cleanly via log2 to prevent overflow/underflow
        log2_term = (
            math.lgamma(n + 1) / math.log(2)
            - (math.lgamma(i + 1) / math.log(2) + math.lgamma(n - i + 1) / math.log(2))
            - log2_denom
        )
        tail += 2.0**log2_term
    return min(1.0, 2.0 * tail)


def brier_score(confidences: list[float], outcomes: list[int]) -> float | None:
    """Compute Brier score on answered predictions with binary correctness outcomes."""
    if not confidences or len(confidences) != len(outcomes):
        return None
    val = math.fsum((c - y) ** 2 for c, y in zip(confidences, outcomes, strict=True)) / len(
        confidences
    )
    return round(val, 6)


def expected_calibration_error(
    confidences: list[float],
    outcomes: list[int],
    n_bins: int = 10,
) -> float | None:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    n = len(confidences)
    if n == 0 or n != len(outcomes):
        return None
    ece = 0.0
    for idx in range(n_bins):
        low = idx / n_bins
        high = (idx + 1) / n_bins
        items = [
            (c, y)
            for c, y in zip(confidences, outcomes, strict=True)
            if (low <= c <= high if idx == n_bins - 1 else low <= c < high)
        ]
        if not items:
            continue
        avg_conf = math.fsum(c for c, _ in items) / len(items)
        avg_acc = math.fsum(y for _, y in items) / len(items)
        ece += (len(items) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def risk_coverage_curve(
    confidences: list[float],
    outcomes: list[int],
    total_slots: int,
    *,
    explicit_abstention_slots: int = 0,
    schema_invalid_slots: int = 0,
    missing_prediction_slots: int = 0,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Compute selective abstention coverage, error rate, and explicit review-queue breakdown."""
    total_answered = len(confidences)
    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        kept = [y for c, y in zip(confidences, outcomes, strict=True) if c >= tau]
        n_kept = len(kept)
        threshold_routed = total_answered - n_kept
        cov = round(n_kept / total_slots, 6) if total_slots > 0 else 0.0
        err = round(1.0 - (sum(kept) / n_kept), 6) if n_kept > 0 else None
        total_review = total_slots - n_kept
        curve.append(
            {
                "threshold": tau,
                "answered": n_kept,
                "coverage": cov,
                "error_rate": err,
                "explicit_abstention_slots": explicit_abstention_slots,
                "schema_invalid_slots": schema_invalid_slots,
                "missing_prediction_slots": missing_prediction_slots,
                "threshold_routed_slots": threshold_routed,
                "total_human_review_slots": total_review,
                "human_review_rate": round(total_review / total_slots, 6) if total_slots else 0.0,
            }
        )
    return curve


def field_matches(
    field_name: str,
    truth: object | None,
    pred: object | None,
    *,
    enrollment_tol: float = 0.0,
    clinical_masking: bool = False,
) -> bool:
    """Compare one predicted field value against a ground-truth value."""
    if truth is None or pred is None:
        return truth is None and pred is None
    if field_name == "enrollment_n":
        if type(truth) is not int or type(pred) is not int:
            return False
        if enrollment_tol <= 0.0:
            return truth == pred
        return abs(pred - truth) / max(1, truth) <= enrollment_tol
    if field_name == "masking_level" and clinical_masking:
        return collapse_masking_clinical(truth) == collapse_masking_clinical(pred)  # type: ignore[arg-type]
    return truth == pred


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(sorted_vals[lo], 3)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo), 3)


def evaluate_against_silver(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
    *,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    expected_model_id: str | None = None,
    expected_provider: str | None = None,
    expected_prompt_version: str | None = None,
) -> dict[str, Any]:
    """Evaluate one model's pinned predictions against eligible ClinicalTrials.gov silver labels."""
    if not predictions and (expected_model_id is None or expected_provider is None):
        raise ValueError("predictions must be non-empty")

    model_id = expected_model_id or predictions[0].model_id
    provider = expected_provider or predictions[0].provider
    eff_prompt_version = expected_prompt_version or default_expected_prompt_version(
        provider, model_id
    )

    matched_by_nct = index_matched_predictions(
        trials,
        predictions,
        require_digest_ncts=require_digest_ncts,
        legacy_snapshot_digests=legacy_snapshot_digests,
        expected_model_id=model_id,
        expected_provider=provider,
        expected_prompt_version=eff_prompt_version,
    )

    matched_preds = [matched_by_nct[t.nct_id] for t in trials if t.nct_id in matched_by_nct]
    latencies = sorted(p.latency_ms for p in matched_preds)
    schema_valid_count = sum(
        1 for p in matched_preds if p.schema_valid and p.extraction is not None
    )
    missing_trial_count = len(trials) - len(matched_preds)
    total_cost = round(math.fsum(p.cost_usd or 0.0 for p in matched_preds), 6)

    field_reports: dict[str, Any] = {}
    all_conf: list[float] = []
    all_outcomes: list[int] = []
    total_evaluatable_slots = 0
    total_strict_correct = 0
    total_answered = 0
    total_explicit_abstention = 0
    total_schema_invalid_slots = 0
    total_missing_prediction_slots = 0
    total_grounded = 0
    total_grounding_checked = 0

    trial_exact_clusters: dict[str, list[int]] = {t.nct_id: [0, 0] for t in trials}
    trial_prec_clusters: dict[str, list[int]] = {t.nct_id: [0, 0] for t in trials}

    for fname in EXTRACTION_FIELDS:
        evaluatable = 0
        answered = 0
        explicit_abstention = 0
        schema_invalid_slots = 0
        missing_pred_slots = 0
        exact_correct = 0
        relaxed_correct = 0
        grounded_ok = 0
        grounding_checked = 0
        y_true_ans: list[str] = []
        y_pred_ans: list[str] = []

        for trial in trials:
            truth = getattr(trial.registry_labels, fname)
            if truth is None:
                continue
            evaluatable += 1
            total_evaluatable_slots += 1
            trial_exact_clusters[trial.nct_id][1] += 1

            pred_rec = matched_by_nct.get(trial.nct_id)
            if pred_rec is None:
                missing_pred_slots += 1
                total_missing_prediction_slots += 1
                continue
            if not pred_rec.schema_valid or pred_rec.extraction is None:
                schema_invalid_slots += 1
                total_schema_invalid_slots += 1
                continue

            ef = pred_rec.extraction.get_field(fname)
            if ef.value is None:
                explicit_abstention += 1
                total_explicit_abstention += 1
                continue

            answered += 1
            total_answered += 1
            trial_prec_clusters[trial.nct_id][1] += 1

            is_exact = field_matches(fname, truth, ef.value)
            is_relaxed = (
                field_matches(fname, truth, ef.value, enrollment_tol=0.05)
                if fname == "enrollment_n"
                else (
                    field_matches(fname, truth, ef.value, clinical_masking=True)
                    if fname == "masking_level"
                    else is_exact
                )
            )
            if is_exact:
                exact_correct += 1
                total_strict_correct += 1
                trial_exact_clusters[trial.nct_id][0] += 1
                trial_prec_clusters[trial.nct_id][0] += 1
            if is_relaxed:
                relaxed_correct += 1

            all_conf.append(ef.confidence)
            all_outcomes.append(1 if is_exact else 0)

            y_true_ans.append(str(truth))
            y_pred_ans.append(str(ef.value))

            gres = verify_quote(trial.abstract_text, ef.value, ef.quote)
            if gres.verbatim_text_found is not None:
                grounding_checked += 1
                total_grounding_checked += 1
                if gres.verbatim_text_found:
                    grounded_ok += 1
                    total_grounded += 1

        acc_overall = round(exact_correct / evaluatable, 6) if evaluatable else 0.0
        acc_answered = round(exact_correct / answered, 6) if answered else None
        relaxed_overall = round(relaxed_correct / evaluatable, 6) if evaluatable else 0.0
        relaxed_answered = round(relaxed_correct / answered, 6) if answered else None
        cov = round(answered / evaluatable, 6) if evaluatable else 0.0

        report: dict[str, Any] = {
            "evaluatable_n": evaluatable,
            "answered_n": answered,
            "explicit_abstention_n": explicit_abstention,
            "schema_invalid_n": schema_invalid_slots,
            "missing_prediction_n": missing_pred_slots,
            "coverage": cov,
            "exact_correct_n": exact_correct,
            "overall_accuracy": acc_overall,
            "overall_accuracy_ci95": list(wilson_ci(exact_correct, evaluatable)),
            "precision_when_answered": acc_answered,
            "precision_when_answered_ci95": list(wilson_ci(exact_correct, answered))
            if answered
            else None,
            "quote_substring_match_rate": round(grounded_ok / grounding_checked, 6)
            if grounding_checked
            else None,
            "quote_grounded_rate": round(grounded_ok / grounding_checked, 6)
            if grounding_checked
            else None,
        }
        if fname in ("study_phase", "is_randomized", "masking_level", "intervention_type"):
            report["cohens_kappa_answered"] = cohens_kappa(y_true_ans, y_pred_ans)
            report["macro_f1_answered"] = macro_f1(y_true_ans, y_pred_ans)
        if fname == "enrollment_n":
            report["within_5pct_overall"] = relaxed_overall
            report["within_5pct_when_answered"] = relaxed_answered
        if fname == "masking_level":
            report["clinical_collapsed_overall"] = relaxed_overall
            report["clinical_collapsed_when_answered"] = relaxed_answered
        field_reports[fname] = report

    exact_cluster_ci, exact_ci_method = trial_cluster_bootstrap_ci_with_method(
        [(v[0], v[1]) for v in trial_exact_clusters.values()]
    )
    prec_cluster_ci, prec_ci_method = trial_cluster_bootstrap_ci_with_method(
        [(v[0], v[1]) for v in trial_prec_clusters.values()]
    )
    sub_rate = (
        round(total_grounded / total_grounding_checked, 6) if total_grounding_checked else None
    )

    return {
        "model_id": model_id,
        "provider": provider,
        "prompt_version": eff_prompt_version,
        "n_trials": len(trials),
        "n_matched_predictions": len(matched_preds),
        "n_missing_predictions": missing_trial_count,
        "total_evaluatable_slots": total_evaluatable_slots,
        "total_answered_slots": total_answered,
        "total_explicit_abstention_slots": total_explicit_abstention,
        "total_schema_invalid_slots": total_schema_invalid_slots,
        "total_missing_prediction_slots": total_missing_prediction_slots,
        "schema_valid_rate": round(schema_valid_count / len(matched_preds), 6)
        if matched_preds
        else 0.0,
        "overall_coverage": round(total_answered / total_evaluatable_slots, 6)
        if total_evaluatable_slots
        else 0.0,
        "overall_exact_accuracy": round(total_strict_correct / total_evaluatable_slots, 6)
        if total_evaluatable_slots
        else 0.0,
        "overall_exact_accuracy_ci95_cluster": list(exact_cluster_ci) if exact_cluster_ci else None,
        "overall_exact_accuracy_ci95": list(exact_cluster_ci)
        if exact_cluster_ci
        else list(wilson_ci(total_strict_correct, total_evaluatable_slots)),
        "overall_exact_accuracy_ci95_method": exact_ci_method,
        "overall_exact_accuracy_ci95_wilson_slot": list(
            wilson_ci(total_strict_correct, total_evaluatable_slots)
        ),
        "precision_when_answered": round(total_strict_correct / total_answered, 6)
        if total_answered
        else None,
        "precision_when_answered_ci95_cluster": list(prec_cluster_ci) if prec_cluster_ci else None,
        "precision_when_answered_ci95": list(prec_cluster_ci)
        if prec_cluster_ci
        else (list(wilson_ci(total_strict_correct, total_answered)) if total_answered else None),
        "precision_when_answered_ci95_method": prec_ci_method,
        "quote_substring_match_rate": sub_rate,
        "quote_grounded_rate": sub_rate,
        "brier_score": brier_score(all_conf, all_outcomes),
        "ece_10bin": expected_calibration_error(all_conf, all_outcomes),
        "risk_coverage_curve": risk_coverage_curve(
            all_conf,
            all_outcomes,
            total_evaluatable_slots,
            explicit_abstention_slots=total_explicit_abstention,
            schema_invalid_slots=total_schema_invalid_slots,
            missing_prediction_slots=total_missing_prediction_slots,
        ),
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "total_cost_usd": total_cost,
        "fields": field_reports,
    }


def evaluate_against_gold(
    trials: list[TrialRecord],
    gold_audits: list[GoldAuditRecord],
    predictions: list[ModelPredictionRecord],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    expected_model_id: str | None = None,
    expected_provider: str | None = None,
    expected_prompt_version: str | None = None,
    gold_queue_ncts: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate predictions on the codebook-governed reference audit with paired silver delta & τ curve."""
    eff_model_id = expected_model_id or (predictions[0].model_id if predictions else None)
    eff_provider = expected_provider or (predictions[0].provider if predictions else None)
    eff_prompt_version = expected_prompt_version or (
        default_expected_prompt_version(eff_provider, eff_model_id)
        if eff_model_id and eff_provider
        else None
    )
    trial_by_nct = {t.nct_id: t for t in trials}
    matched_by_nct = index_matched_predictions(
        trials,
        predictions,
        require_digest_ncts=require_digest_ncts,
        legacy_snapshot_digests=legacy_snapshot_digests,
        expected_model_id=eff_model_id,
        expected_provider=eff_provider,
        expected_prompt_version=eff_prompt_version,
    )

    stated_total = 0
    stated_correct = 0
    stated_explicit_abstention = 0
    stated_schema_invalid = 0
    stated_missing_pred = 0
    unreported_total = 0
    unreported_false_extractions = 0
    unreported_schema_invalid = 0
    unreported_missing_pred = 0
    ambiguous_total = 0
    drift_total = 0
    total_fields = 0

    # Paired same-slot comparison where BOTH registry_labels != None AND audit field_status == 'stated'
    common_stated_total = 0
    common_silver_correct = 0
    common_gold_correct = 0

    stated_trial_clusters: list[tuple[int, int]] = []
    unrep_trial_clusters: list[tuple[int, int]] = []
    paired_diff_clusters: list[tuple[int, int, int]] = []

    # Collect per-slot records for thresholded gold risk-coverage curve
    stated_slot_events: list[tuple[float | None, bool, str]] = []
    unrep_slot_events: list[tuple[float | None, bool, str]] = []

    used_audits = 0
    seen_audit_ncts: set[str] = set()
    for audit in gold_audits:
        if audit.nct_id in seen_audit_ncts:
            raise ValueError(f"Duplicate gold audit record for {audit.nct_id}")
        seen_audit_ncts.add(audit.nct_id)
        if gold_queue_ncts is not None and audit.nct_id not in gold_queue_ncts:
            raise ValueError(
                f"Off-queue gold audit record {audit.nct_id} is not present in the committed gold queue manifest."
            )
        trial = trial_by_nct.get(audit.nct_id)
        if not trial:
            raise ValueError(
                f"Gold audit record {audit.nct_id} has no matching verified trial in scoring inputs."
            )
        if audit.pmid != trial.pmid:
            raise ValueError(
                f"Gold audit PMID mismatch for {audit.nct_id}: audit={audit.pmid} != trial={trial.pmid}"
            )
        actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
        actual_title_sha = compute_title_sha256(trial.article_title)
        if trial.abstract_sha256 != actual_abs_sha:
            raise ValueError(
                f"TrialRecord {trial.nct_id} abstract_sha256 disagrees with live abstract bytes"
            )
        if audit.abstract_sha256 is None or audit.abstract_sha256 != actual_abs_sha:
            raise ValueError(
                f"Gold audit missing or mismatched abstract_sha256 for {audit.nct_id} / PMID {audit.pmid}"
            )
        if audit.article_title_sha256 is None or audit.article_title_sha256 != actual_title_sha:
            raise ValueError(
                f"Gold audit missing or mismatched article_title_sha256 for {audit.nct_id} / PMID {audit.pmid}"
            )
        used_audits += 1
        pred_rec = matched_by_nct.get(trial.nct_id)

        t_stated_ok = 0
        t_stated_n = 0
        t_unrep_bad = 0
        t_unrep_n = 0
        t_pair_gold = 0
        t_pair_silver = 0
        t_pair_n = 0

        quote_mismatches = find_gold_audit_quote_mismatches(audit, trial)
        if quote_mismatches:
            raise ValueError(quote_mismatches[0])
        drift_mismatches = find_gold_audit_drift_mismatches(audit, trial)
        if drift_mismatches:
            raise ValueError(drift_mismatches[0])

        for fname in EXTRACTION_FIELDS:
            ga = audit.fields.get(fname)
            if not ga:
                continue
            total_fields += 1
            reg_truth = getattr(trial.registry_labels, fname)
            if expected_gold_field_registry_drift(fname, ga, trial):
                drift_total += 1

            if pred_rec is None:
                pred_state = "missing_prediction"
                pred_val = None
                pred_conf: float | None = None
            elif not pred_rec.schema_valid or pred_rec.extraction is None:
                pred_state = "schema_invalid"
                pred_val = None
                pred_conf = None
            else:
                ef = pred_rec.extraction.get_field(fname)
                pred_val = ef.value
                pred_conf = ef.confidence
                pred_state = "answered" if pred_val is not None else "explicit_abstention"

            if ga.field_status == "ambiguous":
                ambiguous_total += 1
                continue

            if ga.field_status == "stated":
                stated_total += 1
                t_stated_n += 1
                is_gold_ok = pred_state == "answered" and field_matches(
                    fname, ga.gold_value, pred_val
                )
                if pred_state == "explicit_abstention":
                    stated_explicit_abstention += 1
                elif pred_state == "schema_invalid":
                    stated_schema_invalid += 1
                elif pred_state == "missing_prediction":
                    stated_missing_pred += 1
                if is_gold_ok:
                    stated_correct += 1
                    t_stated_ok += 1
                stated_slot_events.append((pred_conf, is_gold_ok, pred_state))

                reg_truth = getattr(trial.registry_labels, fname)
                if reg_truth is not None:
                    common_stated_total += 1
                    t_pair_n += 1
                    is_silver_ok = pred_state == "answered" and field_matches(
                        fname, reg_truth, pred_val
                    )
                    if is_silver_ok:
                        common_silver_correct += 1
                        t_pair_silver += 1
                    if is_gold_ok:
                        common_gold_correct += 1
                        t_pair_gold += 1
            else:
                # field_status == "unreported"
                unreported_total += 1
                t_unrep_n += 1
                is_false_ext = pred_state == "answered"
                if pred_state == "schema_invalid":
                    unreported_schema_invalid += 1
                elif pred_state == "missing_prediction":
                    unreported_missing_pred += 1
                if is_false_ext:
                    unreported_false_extractions += 1
                    t_unrep_bad += 1
                unrep_slot_events.append((pred_conf, is_false_ext, pred_state))

        stated_trial_clusters.append((t_stated_ok, t_stated_n))
        unrep_trial_clusters.append((t_unrep_bad, t_unrep_n))
        paired_diff_clusters.append((t_pair_gold, t_pair_silver, t_pair_n))

    stated_acc = round(stated_correct / stated_total, 6) if stated_total else None
    halluc_rate = (
        round(unreported_false_extractions / unreported_total, 6) if unreported_total else None
    )
    stated_cluster_ci, stated_ci_method = trial_cluster_bootstrap_ci_with_method(
        stated_trial_clusters
    )
    unrep_cluster_ci, unrep_ci_method = trial_cluster_bootstrap_ci_with_method(unrep_trial_clusters)

    common_silver_acc = (
        round(common_silver_correct / common_stated_total, 6) if common_stated_total else None
    )
    common_gold_acc = (
        round(common_gold_correct / common_stated_total, 6) if common_stated_total else None
    )
    # Retain full 6-decimal precision from underlying counts so display layers round only once.
    paired_lift_pp = (
        round(((common_gold_correct - common_silver_correct) / common_stated_total) * 100.0, 6)
        if common_stated_total
        else None
    )
    paired_diff_ci = trial_cluster_bootstrap_diff_ci(paired_diff_clusters)

    # Thresholded reference-audit trade-off curve (reporting BOTH unsupported removed AND correct answers lost!)
    gold_rc_curve: list[dict[str, Any]] = []
    for tau in thresholds:
        s_answered_kept = sum(
            1
            for conf, _, st in stated_slot_events
            if st == "answered" and conf is not None and conf >= tau
        )
        s_correct_kept = sum(
            1
            for conf, ok, st in stated_slot_events
            if st == "answered" and ok and conf is not None and conf >= tau
        )
        s_correct_filtered_out = stated_correct - s_correct_kept

        u_false_kept = sum(
            1
            for conf, is_bad, st in unrep_slot_events
            if st == "answered" and is_bad and conf is not None and conf >= tau
        )
        u_false_removed = unreported_false_extractions - u_false_kept

        gold_rc_curve.append(
            {
                "threshold": tau,
                "stated_answered_kept": s_answered_kept,
                "stated_correct_kept": s_correct_kept,
                "stated_correct_filtered_out": s_correct_filtered_out,
                "stated_accuracy_kept": round(s_correct_kept / stated_total, 6)
                if stated_total
                else None,
                "stated_precision_kept": round(s_correct_kept / s_answered_kept, 6)
                if s_answered_kept
                else None,
                "unreported_false_extractions_kept": u_false_kept,
                "unreported_false_extractions_removed": u_false_removed,
                "hallucination_rate_kept": round(u_false_kept / unreported_total, 6)
                if unreported_total
                else None,
            }
        )

    return {
        "n_gold_trials": used_audits,
        "total_audited_slots": total_fields,
        "stated_fields_n": stated_total,
        "stated_correct_n": stated_correct,
        "stated_explicit_abstention_n": stated_explicit_abstention,
        "stated_schema_invalid_n": stated_schema_invalid,
        "stated_missing_prediction_n": stated_missing_pred,
        "stated_exact_accuracy": stated_acc,
        "stated_exact_accuracy_ci95_cluster": list(stated_cluster_ci)
        if stated_cluster_ci
        else None,
        "stated_exact_accuracy_ci95": list(stated_cluster_ci)
        if stated_cluster_ci
        else (list(wilson_ci(stated_correct, stated_total)) if stated_total else None),
        "stated_exact_accuracy_ci95_method": stated_ci_method,
        "stated_exact_accuracy_ci95_wilson_slot": list(wilson_ci(stated_correct, stated_total))
        if stated_total
        else None,
        "unreported_fields_n": unreported_total,
        "unreported_false_extractions_n": unreported_false_extractions,
        "unreported_schema_invalid_n": unreported_schema_invalid,
        "unreported_missing_prediction_n": unreported_missing_pred,
        "hallucination_rate_on_unreported": halluc_rate,
        "hallucination_rate_ci95_cluster": list(unrep_cluster_ci) if unrep_cluster_ci else None,
        "hallucination_rate_ci95": list(unrep_cluster_ci)
        if unrep_cluster_ci
        else (
            list(wilson_ci(unreported_false_extractions, unreported_total))
            if unreported_total
            else None
        ),
        "hallucination_rate_ci95_method": unrep_ci_method,
        "hallucination_rate_ci95_wilson_slot": list(
            wilson_ci(unreported_false_extractions, unreported_total)
        )
        if unreported_total
        else None,
        "ambiguous_fields_n": ambiguous_total,
        "registry_drift_slots_n": drift_total,
        "stated_registry_drift_rate": round(drift_total / stated_total, 6)
        if stated_total
        else None,
        "registry_abstract_drift_rate": round(drift_total / total_fields, 6)
        if total_fields
        else None,
        "paired_common_stated_slots_n": common_stated_total,
        "paired_common_silver_correct_n": common_silver_correct,
        "paired_common_gold_correct_n": common_gold_correct,
        "paired_silver_exact_on_common_stated": common_silver_acc,
        "paired_gold_exact_on_common_stated": common_gold_acc,
        "paired_drift_lift_pp": paired_lift_pp,
        "paired_drift_lift_ci95_pp": [
            round(paired_diff_ci[0] * 100.0, 6),
            round(paired_diff_ci[1] * 100.0, 6),
        ]
        if paired_diff_ci
        else None,
        "gold_risk_coverage_curve": gold_rc_curve,
    }
