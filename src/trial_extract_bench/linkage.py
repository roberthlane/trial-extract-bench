"""Fail-closed trial-to-article linkage verification, live-byte digest binding, and quarantine helpers."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .audit_cli import load_jsonl_models
from .schema import (
    ArticleClass,
    GoldAuditRecord,
    LinkageStatus,
    TrialLinkageRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)

# Explicit registration/identifier context in abstract prose (distinguished from prior/historical/comparison citations)
# Allow dots inside tokens (e.g. "ClinicalTrials.gov") without terminating the clause prematurely.
_CLAUSE_CHAR = r"(?:[^.;\n]|\.(?=\S))"
_CLAUSE_CHAR_NO_NCT = r"(?:(?!NCT\d{8})(?:[^.;\n]|\.(?=\S)))"
_REGISTRATION_CLAUSE_RE = re.compile(
    r"(?:clinicaltrials\.gov|trial\s+registration|registered(?:\s+at|\s+with|\s+as|\s+under|\s+on)?|"
    r"registration\s*(?:number|id|identifier)?|identifier|study\s+number|trial\s+number)"
    + _CLAUSE_CHAR
    + r"{0,90}",
    re.IGNORECASE,
)

# Study/cohort referent nouns tying prior/historical/comparator cues to ANOTHER study
# (deliberately excluding patient clinical history like "previously untreated" or arm-level "compared with placebo").
_OTHER_STUDY_NOUN_RE = (
    r"(?:phase\s+[1234iv]+\s+)?"
    r"(?:(?:randomi[sz]ed|clinical|observational|open[- ]label|double[- ]blind|"
    r"pilot|feasibility|prospective|retrospective|published|pivotal|parent|"
    r"external|historical|comparator|reference|benchmark)\s+){0,3}"
    r"(?:trial|study|studies|cohort|controls?|control\s+(?:arm|arms|group|groups|cohort|data|trial|study)|"
    r"arm|arms|report|publication|analysis|data|dataset)"
)

_PRIOR_STUDY_PHRASE_PATTERN = (
    r"(?:\b(?:prior|previous|earlier|preceding|parent|original|separate|external|"
    r"other|another|companion|comparator|reference|historical)\s+" + _OTHER_STUDY_NOUN_RE + r"\b"
    r"|\b(?:historical|external)\s+controls?\b"
    r"|\bpreviously\s+(?:published|reported|completed|conducted|described|registered)\b"
    r"|\b(?:unlike|compared\s+(?:with|to)|in\s+contrast\s+(?:with|to)|"
    r"building\s+on|companion\s+to)\s+"
    r"(?:(?:our|the|a|an|those\s+(?:in|from)\s+(?:the\s+)?)\s+)?"
    r"(?:(?:prior|previous|earlier|preceding|parent|original|historical|external|"
    r"other|another|separate|published|benchmark|reference)\s+){0,2}"
    + _OTHER_STUDY_NOUN_RE
    + r"\b)"
)

_PRIOR_STUDY_CONTEXT_RE = re.compile(
    r"(?:"
    + _PRIOR_STUDY_PHRASE_PATTERN
    + r"|\b(?:unlike|compared\s+(?:with|to)|in\s+contrast\s+(?:with|to)|"
    r"building\s+on|companion\s+to)\s+(?:the\s+)?NCT\d{8}\b)",
    re.IGNORECASE,
)

_CURRENT_STUDY_SHIFT_RE = re.compile(
    r"\b(?:this\s+(?:randomized|randomised|phase|clinical|double-blind|open-label|trial|study|report)|"
    r"the\s+(?:present|current)\s+(?:trial|study|report|analysis)|"
    r"our\s+(?!prior\b|previous\b|earlier\b|preceding\b|parent\b|original\b|"
    r"historical\b|external\b|comparator\b|reference\b)"
    r"(?:(?:current|present|randomized|randomised|phase\s+[1234iv]+|clinical|"
    r"double[- ]blind|open[- ]label)\s+){0,2}(?:trial|study|report)|"
    r"here(?:in)?\s+we\s+(?:report|present|describe|conducted|evaluated))\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"\n+|;\s*|(?<!\bvs)(?<!\bno)(?<!\bfig)(?<!\bdr)\.\s+")

# Affirmative current-study self-identification when a trial prints its NCT directly in apposition
# (e.g., "In this phase 3 trial (NCT03830333)..." or "patients were enrolled (NCT00879437)")
# rather than in a formal "ClinicalTrials.gov" registration clause.
_SELF_ID_NCT_RE = re.compile(
    r"(?:\b(?:this|the\s+(?:present|current)|our)\s+"
    r"(?!prior\b|previous\b|earlier\b|preceding\b|parent\b|original\b|"
    r"historical\b|external\b|comparator\b|reference\b)"
    r"(?:[\w.,/-]+\s+){0,8}(?:trial|study|analysis|extension|substudy)"
    r"|\b(?:here(?:in)?\s+we\s+(?:report|present|describe|evaluated|conducted))"
    r"\s+(?:a|an|the)\s+(?:[\w.,/-]+\s+){0,8}(?:trial|study|analysis|extension|substudy)"
    r"|\b(?:patients|participants|subjects)\s+were\s+(?:enrolled|randomi[sz]ed|assigned|allocated))"
    r"\s*\((?:[^()\n]{0,40};\s*)?(NCT\d{8})\)",
    re.IGNORECASE,
)

_BACKGROUND_NCT_RE = re.compile(
    r"(?:" + _PRIOR_STUDY_PHRASE_PATTERN + _CLAUSE_CHAR_NO_NCT + r"{0,80}\b(NCT\d{8})\b"
    r"|\b(?:unlike|compared\s+(?:with|to)|in\s+contrast\s+(?:with|to)|building\s+on|companion\s+to|"
    r"(?:versus|vs\.?)\s+(?:the\s+)?(?:[\w-]+\s+){0,2}(?:trial|study|cohort|controls?)?)\s*(?:the\s+)?\(?(NCT\d{8})\b)",
    re.IGNORECASE,
)

NON_TRIAL_PUB_TYPES: frozenset[str] = frozenset(
    {
        "Review",
        "Systematic Review",
        "Meta-Analysis",
        "Editorial",
        "Comment",
        "Letter",
        "Case Reports",
        "Guideline",
        "Practice Guideline",
    }
)

PROTOCOL_PUB_TYPES: frozenset[str] = frozenset({"Clinical Trial Protocol"})

# Strictly trial-specific PubMed PublicationTypes (excludes generic 'Journal Article' / 'Comparative Study')
TRIAL_SPECIFIC_PUB_TYPES: frozenset[str] = frozenset(
    {
        "Clinical Trial",
        "Clinical Trial, Phase I",
        "Clinical Trial, Phase II",
        "Clinical Trial, Phase III",
        "Clinical Trial, Phase IV",
        "Controlled Clinical Trial",
        "Randomized Controlled Trial",
        "Pragmatic Clinical Trial",
        "Equivalence Trial",
    }
)

_TRIAL_DESIGN_CUE_RE = re.compile(
    r"\b(randomi[sz]ed|randomly\s+(?:assigned|allocated)|phase\s*(?:ii|iii|iv|[234])|"
    r"placebo[- ]controlled|double[- ]blind|open[- ]label|single[- ]arm|"
    r"clinical\s+trial|treatment\s+arms?|randomly\s+divided)\b",
    re.IGNORECASE,
)

_PROTOCOL_TITLE_RE = re.compile(
    r"\b(design and rationale|rationale and design|study protocol|protocol for|protocol of|"
    r"methods and design|statistical analysis plan)\b",
    re.IGNORECASE,
)

# Modifiers commonly preceding "extension" in extension-study titles/purpose statements
_EXTENSION_MODIFIER_RE = (
    r"(?:(?:\d+[- ]?(?:week|month|year)|long[- ]term|open[- ]label|double[- ]blind|"
    r"randomi[sz]ed|placebo[- ]controlled|active[- ]treatment|safety|trial)\s+){1,3}"
)

# Primary-purpose interim/extension/substudy titles (avoids flagging passing mentions in primary reports)
_SUBSTUDY_TITLE_RE = re.compile(
    r"\b((?:an?\s+|pre[- ]?specified\s+|planned\s+)?interim\s+(?:analysis|results|report|efficacy)|"
    + _EXTENSION_MODIFIER_RE
    + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"extension\s+(?:study|trial)|"
    r"secondary\s+analysis|post[- ]hoc\s+analysis|substudy|sub-study|ancillary\s+study|"
    r"predictors\s+of\s+long-term\s+outcomes|diabetes-related\s+quality\s+of\s+life|"
    r"quality\s+of\s+life\s+in\s+\w+\s+\d+|"
    r"(?:five[- ]year|5[- ]year)\s+follow[- ]up)\b",
    re.IGNORECASE,
)

# Primary-purpose statements in abstract body (distinguishes the paper's main analysis from
# background mentions of earlier interim cutoffs or future/subsequent rollover into an extension).
_SUBSTUDY_PURPOSE_RE = re.compile(
    r"\b((?:this|the\s+(?:present|current)|our)\s+(?:study|trial|report|analysis)\s+"
    r"(?:was|is|characteri[sz]es?|evaluates?|reports?|presents?)\s+(?:the\s+|an?\s+)?"
    r"(?:" + _EXTENSION_MODIFIER_RE + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"extension\s+(?:study|trial)|"
    r"(?:pre[- ]?specified\s+|planned\s+)?interim\s+(?:analysis|report)|"
    r"substudy|sub-study|secondary\s+analysis|post[- ]hoc\s+analysis|"
    r"(?:five[- ]year|5[- ]year|long[- ]term)\s+follow[- ]up)|"
    r"in\s+(?:this|the\s+(?:present|current))\s+"
    + _EXTENSION_MODIFIER_RE
    + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"in\s+this\s+(?:extension\s+(?:study|trial)|substudy|sub-study|secondary\s+analysis|"
    r"post[- ]hoc\s+analysis|(?:pre[- ]?specified\s+|planned\s+)?interim\s+analysis)|"
    r"enrolled\s+from\s+previous\s+trials|"
    r"(?:(?:here(?:in)?\s+)?we\s+(?:present|report)\s+(?:(?:the\s+)?results\s+(?:of|from)\s+)?|"
    r"(?:the\s+)?results\s+(?:of|from)\s+)"
    r"(?:the\s+|an?\s+)?(?:"
    r"(?:(?:pre[- ]?specified|planned|first|second)\s+)?interim\s+(?:analysis|results|report)|"
    + _EXTENSION_MODIFIER_RE
    + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"extension\s+(?:study|trial)|"
    r"secondary\s+analysis|post[- ]hoc\s+analysis|substudy|"
    r"(?:five[- ]year|5[- ]year|long[- ]term)\s+follow[- ]up)|"
    r"phase\s+2\s+component|"
    r"\(part\s+a\)|part\s+a\s+only)\b",
    re.IGNORECASE,
)

_PRIOR_BACKGROUND_PREFIX_RE = re.compile(
    r"\b(?:previously|earlier|prior|previous|formerly|in\s+a\s+prior|in\s+an\s+earlier)\b",
    re.IGNORECASE,
)

_POOLED_ROLE_RE = re.compile(
    r"\b(pooled\s+analysis|integrated\s+analysis\s+of\s+(?:two|three|multiple)|"
    r"across\s+(?:two|three|multiple)\s+(?:phase|trials|studies)|"
    r"results\s+from\s+(?:two|three)\s+(?:phase|randomi[sz]ed|multicentre|multicenter))\b",
    re.IGNORECASE,
)

# Broad clinical/research boilerplate excluded from study-specific metadata corroboration
_DOMAIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "study",
        "studies",
        "trial",
        "trials",
        "phase",
        "patients",
        "patient",
        "subjects",
        "subject",
        "participants",
        "participant",
        "adults",
        "adult",
        "children",
        "child",
        "pediatric",
        "older",
        "elderly",
        "healthy",
        "volunteers",
        "human",
        "humans",
        "women",
        "treatment",
        "treatments",
        "therapy",
        "therapies",
        "efficacy",
        "effectiveness",
        "safety",
        "tolerability",
        "feasibility",
        "performance",
        "placebo",
        "double",
        "single",
        "triple",
        "blind",
        "blinded",
        "masked",
        "randomized",
        "randomised",
        "controlled",
        "control",
        "controls",
        "multicenter",
        "multicentre",
        "international",
        "national",
        "global",
        "center",
        "centre",
        "open",
        "label",
        "clinical",
        "medical",
        "health",
        "healthcare",
        "evaluation",
        "evaluate",
        "evaluating",
        "evaluated",
        "assessment",
        "assess",
        "assessing",
        "assessed",
        "comparison",
        "compare",
        "comparing",
        "compared",
        "investigation",
        "investigate",
        "investigating",
        "investigated",
        "management",
        "examine",
        "examining",
        "examined",
        "determine",
        "determining",
        "determined",
        "measure",
        "measured",
        "measuring",
        "measures",
        "versus",
        "against",
        "with",
        "without",
        "from",
        "that",
        "this",
        "these",
        "those",
        "their",
        "into",
        "after",
        "before",
        "during",
        "between",
        "within",
        "under",
        "over",
        "among",
        "across",
        "through",
        "about",
        "results",
        "result",
        "report",
        "reported",
        "reporting",
        "effect",
        "effects",
        "impact",
        "outcome",
        "outcomes",
        "endpoint",
        "endpoints",
        "baseline",
        "change",
        "changes",
        "score",
        "scores",
        "index",
        "scale",
        "rate",
        "rates",
        "risk",
        "level",
        "levels",
        "status",
        "stage",
        "type",
        "types",
        "form",
        "forms",
        "disease",
        "diseases",
        "syndrome",
        "syndromes",
        "disorder",
        "disorders",
        "condition",
        "conditions",
        "acute",
        "chronic",
        "severe",
        "moderate",
        "mild",
        "advanced",
        "recurrent",
        "refractory",
        "primary",
        "secondary",
        "exploratory",
        "interim",
        "final",
        "initial",
        "early",
        "late",
        "long",
        "short",
        "term",
        "analysis",
        "analyses",
        "data",
        "oral",
        "intravenous",
        "subcutaneous",
        "topical",
        "daily",
        "weekly",
        "monthly",
        "twice",
        "once",
        "dose",
        "doses",
        "dosage",
        "dosing",
        "drug",
        "drugs",
        "agent",
        "agents",
        "medication",
        "medications",
        "intervention",
        "interventions",
        "device",
        "devices",
        "procedure",
        "procedures",
        "regimen",
        "regimens",
        "combination",
        "combined",
        "monotherapy",
        "standard",
        "usual",
        "care",
        "active",
        "novel",
        "current",
        "existing",
        "routine",
        "method",
        "methods",
        "approach",
        "strategy",
        "strategies",
        "protocol",
        "cohort",
        "group",
        "groups",
        "arms",
        "prospective",
        "retrospective",
        "observational",
        "pilot",
        "extension",
        "follow",
        "followup",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "days",
        "hours",
        "program",
        "programme",
        "system",
        "systems",
        "service",
        "services",
        "hospital",
        "clinic",
        "based",
        "guided",
        "assisted",
        "using",
        "used",
        "plus",
        "alone",
        "high",
        "behavioral",
        "behavioural",
        "biological",
        "surgical",
        "surgery",
        "carcinoma",
        "adenocarcinoma",
        "sarcoma",
        "cancer",
        "tumor",
        "tumour",
        "tumors",
        "tumours",
        "neoplasm",
        "neoplasms",
        "malignancy",
        "malignancies",
        "malignant",
        "metastatic",
        "locally",
        "unresectable",
        "solid",
        "lesion",
        "lesions",
        "cell",
        "cells",
        "tissue",
        "infection",
        "infections",
        "infectious",
        "inflammatory",
        "inflammation",
        "injury",
        "injuries",
        "pain",
        "failure",
        "insufficiency",
        "deficiency",
        "dysfunction",
        "complication",
        "complications",
        "symptom",
        "symptoms",
        "chemotherapy",
        "radiotherapy",
        "radiation",
        "immunotherapy",
        "biologic",
        "biologics",
        "vaccine",
        "vaccination",
        "tablet",
        "tablets",
        "capsule",
        "capsules",
        "injection",
        "infusion",
        "solution",
        "suspension",
        "cream",
        "ointment",
        "patch",
        "spray",
        "inhaler",
        "delivery",
        "monitoring",
        "support",
        "training",
        "education",
        "counseling",
        "counselling",
        "exercise",
        "rehabilitation",
        "screening",
        "testing",
        "diagnostic",
        "imaging",
        "biomarker",
        "biomarkers",
        "first",
        "second",
        "third",
        "line",
        "grade",
        "normal",
        "general",
        "total",
        "mean",
        "median",
        "benefit",
        "benefits",
        "response",
        "responses",
        "survival",
        "progression",
        "remission",
        "recurrence",
        "relapse",
        "mortality",
        "morbidity",
        "toxicity",
        "adverse",
        "event",
        "events",
        "quality",
        "life",
        "function",
        "functional",
        "activity",
        "capacity",
    }
)


def extract_nct_ids(text: str) -> list[str]:
    """Return sorted unique NCT identifiers found in free text."""
    return sorted({match.group(0).upper() for match in _NCT_RE.finditer(text)})


_AFTER_NCT_PRIOR_RE = re.compile(
    r"^\s*\)?\s*(?:(?:was|were|is|are)\s+(?:(?:selected|used|utilized|chosen)\s+)?|"
    r"(?:served|acted)\s+)?"
    r"(?:for|of|as)\s+(?:the\s+|our\s+|a\s+|an\s+)?"
    r"(?:prior|previous|earlier|preceding|parent|original|historical|external|comparator|reference)\b",
    re.IGNORECASE,
)


def _registration_clause_is_prior_context(
    prefix: str, clause_before_nct: str, clause_after_nct: str = ""
) -> bool:
    """Return True when a registration mention refers to a prior/comparator study rather than this study."""
    if _AFTER_NCT_PRIOR_RE.search(clause_after_nct):
        return True
    combined_before = f"{prefix}{clause_before_nct}"
    prior_matches = list(_PRIOR_STUDY_CONTEXT_RE.finditer(combined_before))
    if not prior_matches:
        return False
    # If the sentence clearly shifted to "this trial / here we report" AFTER the prior-study cue,
    # treat the later registration clause as belonging to the current study.
    after_last_prior = combined_before[prior_matches[-1].end() :]
    if _CURRENT_STUDY_SHIFT_RE.search(after_last_prior):
        return False
    return True


def extract_registration_nct_ids(text: str) -> list[str]:
    """Return sorted unique NCT identifiers appearing in current-study trial-registration clauses.

    Excludes registration mentions whose enclosing sentence/clause explicitly refers to a prior,
    parent, or comparator study (e.g., ``previous study registered at ClinicalTrials.gov NCT...``).
    """
    found: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for clause in _REGISTRATION_CLAUSE_RE.finditer(sentence):
            prefix = sentence[: clause.start()]
            clause_str = clause.group(0)
            for m in _NCT_RE.finditer(clause_str):
                if _registration_clause_is_prior_context(
                    prefix, clause_str[: m.start()], clause_str[m.end() :]
                ):
                    continue
                found.add(m.group(0).upper())
    return sorted(found)


def _extract_self_identified_nct_ids(text: str) -> list[str]:
    """Return NCT IDs affirmatively identifying the current reported trial in appositive prose."""
    found: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for m in _SELF_ID_NCT_RE.finditer(sentence):
            prefix = sentence[: m.start()]
            before_nct = sentence[m.start() : m.start(1)]
            after_nct = sentence[m.end(1) :]
            if _registration_clause_is_prior_context(prefix, before_nct, after_nct):
                continue
            found.add(m.group(1).upper())
    return sorted(found)


def _extract_background_nct_ids(text: str) -> set[str]:
    """Return NCT IDs mentioned in prior, parent, external-control, or comparator context."""
    found: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for m in _BACKGROUND_NCT_RE.finditer(sentence):
            nct = m.group(1) or m.group(2)
            if nct:
                # Ensure a shift to "this/our trial" did not occur between the prior cue and the NCT
                span_text = sentence[m.start() : m.end()]
                if not _CURRENT_STUDY_SHIFT_RE.search(span_text):
                    found.add(nct.upper())
        for m in _NCT_RE.finditer(sentence):
            after_nct = sentence[m.end() :]
            if _AFTER_NCT_PRIOR_RE.search(after_nct):
                found.add(m.group(0).upper())
        for clause in _REGISTRATION_CLAUSE_RE.finditer(sentence):
            prefix = sentence[: clause.start()]
            clause_str = clause.group(0)
            for m in _NCT_RE.finditer(clause_str):
                if _registration_clause_is_prior_context(
                    prefix, clause_str[: m.start()], clause_str[m.end() :]
                ):
                    found.add(m.group(0).upper())
    return found


def _domain_tokens(texts: list[str]) -> set[str]:
    tokens: set[str] = set()
    for txt in texts:
        for tok in re.findall(r"[a-z0-9]{4,}", txt.lower()):
            if tok not in _DOMAIN_STOPWORDS and not tok.isdigit():
                tokens.add(tok)
    return tokens


_CLAUSE_SPLIT_RE = re.compile(
    r"\n+|;\s*|(?<!\bvs)(?<!\bno)(?<!\bfig)(?<!\bdr)\.\s+|"
    r",\s+(?=(?:but|however|whereas|except|excluding|without|although|while)\b)",
    re.IGNORECASE,
)

# Negation, exclusion, or ineligibility cues immediately preceding a term in the same clause.
_TERM_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:no|not|without|never|neither|nor|except|excluding|excluded|prohibited|disallowed|"
    r"contraindicated|ineligible\s+for|unsuitable\s+for|intolerant\s+to|refractory\s+to|"
    r"resistant\s+to|instead\s+of|rather\s+than|unlike|other\s+than|absent|lacking)\s+"
    r"(?:[\w-]+\s+){0,4}|"
    r"\b(?:exclusion\s+criteria|excluded\s+(?:if|patients?|participants?|subjects?|were|those))"
    r"[^.;\n]{0,45}|"
    r"\bnon-)$",
    re.IGNORECASE,
)

# Additional prior/historical-exposure cues disqualifying an intervention as the trial's active treatment.
_INTERVENTION_PRIOR_BEFORE_RE = re.compile(
    r"\b(?:prior|previous|previously\s+(?:treated|exposed|received)|pre[- ]?treated\s+with|"
    r"history\s+of|failed\s+(?:prior\s+)?)\s*(?:[\w-]+\s+){0,3}$",
    re.IGNORECASE,
)

# Negation, exclusion, or ineligibility cues immediately following a term in the same clause.
_TERM_NEGATION_AFTER_RE = re.compile(
    r"^(?:[- ]?(?:free|ineligible|intolerant|na[iï]ve|refractory|resistant)\b|"
    r"\s+(?:(?:[\w,-]+\s+){0,4}(?:was|were|is|are|be|been)\s+(?:not\s+)?"
    r"(?:excluded|prohibited|disallowed|withheld|omitted|avoided|contraindicated|"
    r"not\s+(?:used|permitted|allowed|administered|given|included|eligible))|"
    r"(?:[\w,-]+\s+){0,4}(?:was|were)\s+not\s+(?:used|given|administered|included|permitted|allowed|evaluated|studied)\b|"
    r"exclusion\b))",
    re.IGNORECASE,
)

_AFFIRMATIVE_CONDITION_CUE_RE = re.compile(
    r"\b(?:patients?|participants?|subjects?|adults?|children|women|men|individuals?|"
    r"enrolled|randomi[sz]ed|assigned|allocated|diagnosed|treating|treatment|therapy|"
    r"with|for|in|trial|study|cohort|population)\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_INTERVENTION_CUE_RE = re.compile(
    r"\b(?:randomi[sz]ed|randomly|assigned|allocated|received|receiving|treated|administered|"
    r"given|comparing|compared|versus|vs\.?|placebo|arms?|groups?|doses?|mg|mcg|iu|daily|weekly|"
    r"oral|intravenous|subcutaneous|infusion|injection|therapy|regimen|treatment|efficacy|safety|"
    r"effect|effects|trial|study|evaluated|investigated|assessed|combination|monotherapy|"
    r"induction|maintenance|prophylaxis|supplementation|plus|with|intervention)\b",
    re.IGNORECASE,
)

# Optional taxonomic suffixes that may be omitted in valid abstracts (e.g., "Type 2 Diabetes" for
# "Type 2 Diabetes Mellitus") when the rest of the condition phrase matches affirmatively.
_OPTIONAL_CONDITION_SUFFIXES: frozenset[str] = frozenset({"mellitus"})

# Paired/mutually discriminating diagnostic qualifiers preserved on condition phrases even when
# a general token like "acute" or "chronic" is in _DOMAIN_STOPWORDS.
_CONDITION_SUBTYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("acute", re.compile(r"\bacute\b", re.IGNORECASE)),
    ("chronic", re.compile(r"\bchronic\b", re.IGNORECASE)),
    ("type_1", re.compile(r"\btype\s*(?:1|i)\b", re.IGNORECASE)),
    ("type_2", re.compile(r"\btype\s*(?:2|ii)\b", re.IGNORECASE)),
    ("non_small_cell", re.compile(r"\bnon[- ]small[- ]cell\b", re.IGNORECASE)),
    ("small_cell", re.compile(r"(?<!non[- ])(?<!non)\bsmall[- ]cell\b", re.IGNORECASE)),
    ("hep_b", re.compile(r"\bhepatitis\s+b\b", re.IGNORECASE)),
    ("hep_c", re.compile(r"\bhepatitis\s+c\b", re.IGNORECASE)),
)


def _split_article_clauses(article_title: str, abstract_text: str) -> list[tuple[bool, str]]:
    """Return ``(is_title, clause_text)`` pairs for affirmative context evaluation."""
    clauses: list[tuple[bool, str]] = []
    if article_title.strip():
        clauses.append((True, article_title.strip()))
    for raw in _CLAUSE_SPLIT_RE.split(abstract_text):
        cleaned = raw.strip()
        if cleaned:
            clauses.append((False, cleaned))
    return clauses


def _term_occurs_affirmatively_in_clause(
    term: str,
    clause: str,
    *,
    is_title: bool,
    kind: str,
) -> tuple[bool, bool]:
    """Return ``(has_affirmative_match, has_excluded_match)`` for ``term`` within one clause."""
    pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
    has_aff = False
    has_excl = False
    for m in pattern.finditer(clause):
        before = clause[max(0, m.start() - 60) : m.start()]
        after = clause[m.end() : min(len(clause), m.end() + 60)]
        is_negated = bool(
            _TERM_NEGATION_BEFORE_RE.search(before) or _TERM_NEGATION_AFTER_RE.search(after)
        )
        if not is_negated and kind == "intervention":
            is_negated = bool(_INTERVENTION_PRIOR_BEFORE_RE.search(before))
        if is_negated:
            has_excl = True
            continue
        if is_title:
            has_aff = True
        elif kind == "condition" and _AFFIRMATIVE_CONDITION_CUE_RE.search(clause):
            has_aff = True
        elif kind == "intervention" and _AFFIRMATIVE_INTERVENTION_CUE_RE.search(clause):
            has_aff = True
        elif kind == "title":
            has_aff = True
    return has_aff, has_excl


def _token_affirmatively_present(
    token: str,
    clauses: list[tuple[bool, str]],
    *,
    kind: str,
) -> bool:
    """Return True iff ``token`` appears in an affirmative participant/treatment clause."""
    for is_title, clause in clauses:
        has_aff, _ = _term_occurs_affirmatively_in_clause(
            token, clause, is_title=is_title, kind=kind
        )
        if has_aff:
            return True
    return False


def _token_exclusively_negated(
    token: str,
    clauses: list[tuple[bool, str]],
    *,
    kind: str,
) -> bool:
    """Return True when ``token`` appears ONLY in negated/excluded/prior-exposure context."""
    any_aff = False
    any_excl = False
    for is_title, clause in clauses:
        has_aff, has_excl = _term_occurs_affirmatively_in_clause(
            token, clause, is_title=is_title, kind=kind
        )
        any_aff = any_aff or has_aff
        any_excl = any_excl or has_excl
    return any_excl and not any_aff


def _condition_phrase_corroborated(
    cond_phrase: str,
    clauses: list[tuple[bool, str]],
) -> bool:
    """Require complete specific condition-phrase corroboration in affirmative participant context.

    Prevents distinct diagnoses that merely share a broad disease family noun (e.g. "Acute
    Lymphoblastic Leukemia" vs. "Acute Myeloid Leukemia", or "Psoriatic Arthritis" vs.
    "Rheumatoid Arthritis") from auto-joining.
    """
    raw_tokens = _domain_tokens([cond_phrase])
    if not raw_tokens:
        return False
    required_tokens = {
        tok
        for tok in raw_tokens
        if not (tok in _OPTIONAL_CONDITION_SUFFIXES and len(raw_tokens) > 1)
    }
    if not required_tokens:
        required_tokens = raw_tokens

    # Check subtype qualifiers (e.g., acute vs chronic, type 1 vs type 2, small-cell vs non-small-cell)
    required_subtypes = [
        (name, pat) for name, pat in _CONDITION_SUBTYPE_PATTERNS if pat.search(cond_phrase)
    ]

    # Every required discriminating token AND subtype qualifier of this condition phrase must
    # co-occur affirmatively in the SAME participant/title clause so scattered unrelated words
    # (e.g., "Chronic myeloid leukemia" + "Acute toxicity") cannot accidentally form a diagnosis.
    for is_title, clause in clauses:
        if all(
            _term_occurs_affirmatively_in_clause(tok, clause, is_title=is_title, kind="condition")[
                0
            ]
            for tok in required_tokens
        ) and all(pat.search(clause) for _, pat in required_subtypes):
            return True

    return False


def _intervention_phrase_corroborated(
    int_phrase: str,
    clauses: list[tuple[bool, str]],
) -> bool:
    """Require affirmative treatment-context corroboration for a CT.gov intervention phrase.

    Rejects negated, excluded, or prior-therapy mentions (e.g., "Cisplatin was excluded").
    """
    tokens = _domain_tokens([int_phrase])
    if not tokens:
        return False
    for tok in tokens:
        if _token_exclusively_negated(tok, clauses, kind="intervention"):
            return False
        if not _token_affirmatively_present(tok, clauses, kind="intervention"):
            return False
    return True


def _has_substudy_or_extension_role(article_title: str, abstract_text: str) -> bool:
    """Return True iff the article's primary purpose is an interim, extension, or substudy report.

    Distinguishes the paper's main analysis from background references to earlier interim cutoffs,
    passing post-hoc checks, or primary reports mentioning participants later entering an extension.
    """
    if _SUBSTUDY_TITLE_RE.search(article_title):
        return True
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence:
            continue
        for m in _SUBSTUDY_PURPOSE_RE.finditer(sentence):
            prefix = sentence[: m.start()]
            # Ignore background mentions like "Previously, results of an interim analysis showed..."
            if _PRIOR_BACKGROUND_PREFIX_RE.search(prefix) and not _CURRENT_STUDY_SHIFT_RE.search(
                prefix
            ):
                continue
            return True
    return False


def classify_linkage_automated(
    *,
    target_nct_id: str,
    pmid: str,
    article_title: str,
    abstract_text: str,
    pubmed_databank_ncts: list[str] | None = None,
    pubmed_publication_types: list[str] | None = None,
    ctgov_start_year: int | None = None,
    pub_year: int | None = None,
    ctgov_conditions: list[str] | None = None,
    ctgov_interventions: list[str] | None = None,
    ctgov_title: str | None = None,
) -> tuple[LinkageStatus, ArticleClass, bool, str]:
    """Deterministically screen a CT.gov-to-PubMed join, separating study identity from publication role.

    - Distinguishes authoritative PubMed ``<DataBankList>`` registration accessions and explicit
      registration clauses from incidental background NCT mentions.
    - Requires trial-specific PubMed ``PublicationType`` and trial-specific textual/metadata
      corroboration when no target-NCT registration is present; fails closed to
      ``quarantined_unresolved`` for manual adjudication otherwise.

    Returns ``(linkage_status, article_class, eligible_for_silver, reason)``.
    """
    target = target_nct_id.upper()
    databank = sorted({x.upper() for x in (pubmed_databank_ncts or []) if _NCT_RE.fullmatch(x)})
    blob = f"{article_title}\n{abstract_text}"
    text_ncts = extract_nct_ids(blob)
    reg_ncts = extract_registration_nct_ids(blob)
    self_id_ncts = _extract_self_identified_nct_ids(blob)
    background_ncts = _extract_background_nct_ids(blob)
    pub_types = list(pubmed_publication_types or [])
    bad_pub_types = sorted(set(pub_types) & NON_TRIAL_PUB_TYPES)
    protocol_pub_types = sorted(set(pub_types) & PROTOCOL_PUB_TYPES)

    # 1a. Authoritative PubMed DataBank registration conflict:
    # If PubMed DataBank explicitly registers different NCT(s) and omits target, never let an
    # incidental text mention of target in background prose override the conflicting registration.
    if databank and target not in databank:
        return (
            "quarantined_conflict",
            "conflicting_trial",
            False,
            f"PMID {pmid} PubMed DataBank registers {', '.join(databank)} rather than target {target}.",
        )

    # 1b. Abstract explicit registration conflict (when DataBank is empty):
    if not databank and reg_ncts and target not in reg_ncts:
        return (
            "quarantined_conflict",
            "conflicting_trial",
            False,
            f"PMID {pmid} explicit registration cites {', '.join(reg_ncts)} rather than target {target}.",
        )

    # 1c. Any NCT printed in text without target at all:
    all_ncts = sorted(set(databank) | set(text_ncts))
    if all_ncts and target not in all_ncts:
        return (
            "quarantined_conflict",
            "conflicting_trial",
            False,
            f"PMID {pmid} explicitly identifies {', '.join(all_ncts)} rather than target {target}.",
        )

    # 2. Temporal impossibility: article published strictly before the registered study start year.
    if ctgov_start_year is not None and pub_year is not None and pub_year < ctgov_start_year:
        return (
            "quarantined_background",
            "background_citation",
            False,
            f"PMID {pmid} published in {pub_year} predates {target} start year ({ctgov_start_year}).",
        )

    # 3. Protocol / design paper without trial results.
    if protocol_pub_types or _PROTOCOL_TITLE_RE.search(article_title):
        return (
            "quarantined_protocol",
            "protocol_only",
            False,
            f"PMID {pmid} is a trial design/protocol publication rather than a trial results report.",
        )

    # 4. Non-trial publication type (review, meta-analysis, guideline, editorial, letter).
    if bad_pub_types:
        return (
            "quarantined_background",
            "background_citation",
            False,
            f"PMID {pmid} has non-trial PubMed PublicationType: {', '.join(bad_pub_types)}.",
        )

    # Determine authoritative verified registration & affirmative current-study identification sets.
    verified_reg_ncts = sorted(set(databank) | set(reg_ncts))
    affirmative_ncts = sorted(set(verified_reg_ncts) | set(self_id_ncts))

    # 4b. If target appears in prose WITHOUT affirmative registration or current-study identification
    # (including external-control / comparator mentions or bare unframed mentions), route to manual
    # adjudication rather than auto-admitting on an incidental mention.
    if target in text_ncts and target not in affirmative_ncts:
        if target in background_ncts:
            return (
                "quarantined_unresolved",
                "unresolved",
                False,
                f"PMID {pmid} mentions {target} only in background/external-control context without registration backing.",
            )
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions {target} without affirmative registration or current-study identification; routing to adjudication.",
        )

    # 5. Multi-NCT pooled report verified via DataBank or explicit registration
    if len(verified_reg_ncts) > 1 and target in verified_reg_ncts:
        return (
            "verified_nct_pooled_or_substudy",
            "pooled_report",
            True,
            f"PMID {pmid} registers multiple trials including target {target}: {', '.join(verified_reg_ncts)}.",
        )

    # If multiple NCTs appear in free text (without DataBank/registration disambiguating all of them),
    # fail closed unless target itself is affirmatively identified (in which case check role).
    if len(all_ncts) > 1 and target not in affirmative_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions multiple NCTs ({', '.join(all_ncts)}) without authoritative registration for {target}.",
        )

    # 6. Single target-NCT verification (requires affirmative DataBank, registration, or current-study self-ID).
    if target in affirmative_ncts:
        # Other NCTs that are NOT clearly framed as prior/comparator/external-control background mentions
        non_bg_other_ncts = [n for n in all_ncts if n != target and n not in background_ncts]
        if _POOLED_ROLE_RE.search(blob):
            return (
                "verified_nct_pooled_or_substudy",
                "pooled_report",
                True,
                f"PMID {pmid} matches {target} but text indicates a pooled/multi-trial analysis.",
            )
        if non_bg_other_ncts:
            # Ambiguous second NCT without pooling wording or comparison framing: route to adjudication
            return (
                "quarantined_unresolved",
                "unresolved",
                False,
                f"PMID {pmid} registers {target} but also mentions {', '.join(non_bg_other_ncts)} without clear comparison or pooled framing.",
            )
        if _has_substudy_or_extension_role(article_title, abstract_text):
            return (
                "verified_nct_pooled_or_substudy",
                "substudy_or_extension",
                True,
                f"PMID {pmid} matches {target} but framing indicates an interim, extension, or substudy report.",
            )
        return (
            "verified_nct_primary",
            "primary_report",
            True,
            f"PMID {pmid} explicitly matches target {target} via PubMed DataBank or abstract registration.",
        )

    # 7. No explicit target NCT printed: require STRICT trial-specific PubMed PublicationType,
    # trial-design textual evidence, post-start chronology, AND affirmative study-specific CT.gov
    # condition & intervention corroboration (rejecting negated/excluded treatments and partial
    # shared disease-family overlaps such as ALL vs. AML).
    has_trial_pub_type = bool(set(pub_types) & TRIAL_SPECIFIC_PUB_TYPES)
    has_design_cue = bool(_TRIAL_DESIGN_CUE_RE.search(blob))
    if (
        ctgov_start_year is None
        or pub_year is None
        or not has_trial_pub_type
        or not has_design_cue
        or not article_title.strip()
        or len(abstract_text.strip()) < 200
    ):
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"Insufficient trial-specific corroboration for PMID {pmid} / {target} without explicit NCT registration.",
        )

    clauses = _split_article_clauses(article_title, abstract_text)
    cond_phrases = [c for c in (ctgov_conditions or []) if _domain_tokens([c])]
    int_phrases = [i for i in (ctgov_interventions or []) if _domain_tokens([i])]
    title_tokens = _domain_tokens([ctgov_title] if ctgov_title else [])

    cond_matched = any(_condition_phrase_corroborated(c, clauses) for c in cond_phrases)
    int_matched = any(_intervention_phrase_corroborated(i, clauses) for i in int_phrases)

    has_specific_corroboration = False
    if cond_phrases and int_phrases:
        has_specific_corroboration = cond_matched and int_matched
    elif cond_phrases or int_phrases or title_tokens:
        aff_title_hits = {
            tok for tok in title_tokens if _token_affirmatively_present(tok, clauses, kind="title")
        }
        matched_signals = int(cond_matched) + int(int_matched) + len(aff_title_hits)
        if cond_phrases and not cond_matched:
            has_specific_corroboration = False
        elif int_phrases and not int_matched:
            has_specific_corroboration = False
        else:
            has_specific_corroboration = matched_signals >= 2

    if not has_specific_corroboration:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} lacks affirmative study-specific condition/intervention corroboration with {target}; routing to adjudication.",
        )

    if _POOLED_ROLE_RE.search(blob):
        return (
            "corroborated_metadata_pooled_or_substudy",
            "pooled_report",
            True,
            f"PMID {pmid} corroborated via trial-specific metadata for {target} as a pooled report.",
        )
    if _has_substudy_or_extension_role(article_title, abstract_text):
        return (
            "corroborated_metadata_pooled_or_substudy",
            "substudy_or_extension",
            True,
            f"PMID {pmid} corroborated via trial-specific metadata for {target} as an interim, extension, or substudy report.",
        )

    return (
        "corroborated_metadata_primary",
        "primary_report",
        True,
        f"PMID {pmid} linked via CT.gov RESULT reference with post-start year ({pub_year} >= {ctgov_start_year}), trial-specific PublicationType, and corroborating trial design.",
    )


def load_linkage_adjudications(path: Path) -> list[TrialLinkageRecord]:
    """Load all per-trial linkage adjudication records preserving duplicates for fail-closed checks."""
    if not path.exists():
        return []
    return load_jsonl_models(path, TrialLinkageRecord)


def _synthetic_quarantine(trial: TrialRecord, reason: str) -> TrialLinkageRecord:
    return TrialLinkageRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=compute_abstract_sha256(trial.abstract_text),
        article_title_sha256=compute_title_sha256(trial.article_title),
        pub_year=trial.pub_year,
        abstract_mentioned_ncts=extract_nct_ids(f"{trial.article_title}\n{trial.abstract_text}"),
        linkage_status="quarantined_unresolved",
        article_class="unresolved",
        eligible_for_silver=False,
        eligible_for_gold=False,
        reason=reason,
    )


def resolve_trial_adjudication(
    trial: TrialRecord,
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[TrialLinkageRecord | None, TrialLinkageRecord | None]:
    """Resolve exactly one valid linkage adjudication bound to live title & abstract bytes.

    Recomputes SHA-256 digests directly from ``trial.abstract_text`` and ``trial.article_title``
    and fails closed on tampered trial bytes, missing/duplicate rows, stale PMID, stale abstract
    digest, or missing/stale title digest.
    """
    actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
    if trial.abstract_sha256 != actual_abs_sha:
        return None, _synthetic_quarantine(
            trial,
            f"Tampered TrialRecord for {trial.nct_id} / PMID {trial.pmid}: stored abstract_sha256 disagrees with live abstract_text bytes.",
        )
    actual_title_sha = compute_title_sha256(trial.article_title)

    records = list(adjudications.values()) if isinstance(adjudications, dict) else adjudications
    matches = [rec for rec in records if rec.nct_id == trial.nct_id]

    if not matches:
        return None, _synthetic_quarantine(
            trial,
            f"Missing linkage adjudication for {trial.nct_id} / PMID {trial.pmid}; failing closed.",
        )
    if len(matches) > 1:
        return None, _synthetic_quarantine(
            trial,
            f"Duplicate linkage adjudications ({len(matches)} rows) found for {trial.nct_id}; failing closed.",
        )

    adj = matches[0]
    if adj.pmid != trial.pmid:
        return None, _synthetic_quarantine(
            trial,
            f"Stale linkage adjudication for {trial.nct_id}: ledger PMID {adj.pmid} != current PMID {trial.pmid}.",
        )
    if adj.abstract_sha256 != actual_abs_sha:
        return None, _synthetic_quarantine(
            trial,
            f"Stale linkage adjudication for {trial.nct_id} / PMID {trial.pmid}: abstract_sha256 mismatch against live bytes.",
        )
    if adj.article_title_sha256 is None or adj.article_title_sha256 != actual_title_sha:
        return None, _synthetic_quarantine(
            trial,
            f"Stale or missing title digest for {trial.nct_id} / PMID {trial.pmid}: article_title_sha256 mismatch against live bytes.",
        )
    return adj, None


def index_valid_adjudications(
    trials: list[TrialRecord],
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[dict[str, TrialLinkageRecord], list[TrialLinkageRecord]]:
    """Map each trial with a single exact live-byte ``(nct_id, pmid, abstract_sha256, article_title_sha256)`` ledger row, else quarantine."""
    records = list(adjudications.values()) if isinstance(adjudications, dict) else adjudications
    by_nct: dict[str, list[TrialLinkageRecord]] = defaultdict(list)
    for rec in records:
        by_nct[rec.nct_id].append(rec)

    valid: dict[str, TrialLinkageRecord] = {}
    invalid: list[TrialLinkageRecord] = []
    for trial in trials:
        adj, quarantine = resolve_trial_adjudication(trial, by_nct.get(trial.nct_id, []))
        if adj is not None:
            valid[trial.nct_id] = adj
        elif quarantine is not None:
            invalid.append(quarantine)
    return valid, invalid


def filter_eligible_trials(
    trials: list[TrialRecord],
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[list[TrialRecord], list[TrialLinkageRecord]]:
    """Fail-closed silver eligibility filter enforcing exact live-byte title & abstract binding."""
    valid_map, invalid_quarantines = index_valid_adjudications(trials, adjudications)
    eligible: list[TrialRecord] = []
    excluded: list[TrialLinkageRecord] = list(invalid_quarantines)

    for trial in trials:
        adj = valid_map.get(trial.nct_id)
        if adj is None:
            continue
        if adj.eligible_for_silver:
            eligible.append(trial)
        else:
            excluded.append(adj)

    excluded.sort(key=lambda r: r.nct_id)
    return eligible, excluded


def filter_eligible_gold_audits(
    trials: list[TrialRecord],
    gold_audits: list[GoldAuditRecord],
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[list[TrialRecord], list[GoldAuditRecord]]:
    """Independently enforce ``eligible_for_gold``, unique per-trial gold rows, and live-byte digest binding.

    Fails closed (rejects) if a trial has duplicate gold audit rows, a missing or stale
    ``abstract_sha256`` / ``article_title_sha256``, or tampered live ``TrialRecord`` bytes.
    """
    valid_map, _ = index_valid_adjudications(trials, adjudications)
    trial_by_nct = {t.nct_id: t for t in trials}

    audits_by_nct: dict[str, list[GoldAuditRecord]] = defaultdict(list)
    for audit in gold_audits:
        audits_by_nct[audit.nct_id].append(audit)

    eligible_gold_trials: list[TrialRecord] = []
    eligible_gold_audits: list[GoldAuditRecord] = []

    for nct_id in sorted(audits_by_nct.keys()):
        rows = audits_by_nct[nct_id]
        if len(rows) != 1:
            # Fail closed on duplicate gold audits for the same trial
            continue
        audit = rows[0]
        trial = trial_by_nct.get(nct_id)
        adj = valid_map.get(nct_id)
        if trial is None or adj is None:
            continue
        if not adj.eligible_for_gold:
            continue
        actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
        actual_title_sha = compute_title_sha256(trial.article_title)
        if trial.abstract_sha256 != actual_abs_sha:
            continue
        if audit.pmid != trial.pmid:
            continue
        if audit.abstract_sha256 is None or audit.abstract_sha256 != actual_abs_sha:
            continue
        if audit.article_title_sha256 is None or audit.article_title_sha256 != actual_title_sha:
            continue
        eligible_gold_trials.append(trial)
        eligible_gold_audits.append(audit)

    return eligible_gold_trials, eligible_gold_audits
