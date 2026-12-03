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
    r"the\s+(?:present|current)\s+(?:trial|study)|our\s+current\s+(?:trial|study)|"
    r"here\s+we\s+(?:report|present|conducted|evaluated))\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"\n+|;\s*|(?<!\bvs)(?<!\bno)(?<!\bfig)(?<!\bdr)\.\s+")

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

# Primary-purpose statements in abstract body (distinct from passing mentions of IA2/post-hoc/optional follow-up)
_SUBSTUDY_PURPOSE_RE = re.compile(
    r"\b(this\s+(?:study|report|analysis)\s+(?:was|is)\s+(?:the\s+|an?\s+)?"
    r"(?:" + _EXTENSION_MODIFIER_RE + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"extension\s+(?:study|trial)|"
    r"(?:pre[- ]?specified\s+|planned\s+)?interim\s+(?:analysis|report)|"
    r"substudy|sub-study|secondary\s+analysis|post[- ]hoc\s+analysis|"
    r"(?:five[- ]year|5[- ]year|long[- ]term)\s+follow[- ]up)|"
    r"in\s+this\s+" + _EXTENSION_MODIFIER_RE + r"extension(?:\s+(?:study|trial|phase|period))?|"
    r"entered\s+the\s+[\w-]+\s+open-label\s+extension|"
    r"reconsented\s+to\s+the\s+extension|"
    r"enrolled\s+from\s+previous\s+trials|"
    r"(?:we\s+(?:present|report)\s+(?:(?:the\s+)?results\s+(?:of|from)\s+)?|(?:the\s+)?results\s+(?:of|from)\s+)"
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
    r"^\s*\)?\s*(?:for|of|as)\s+(?:the\s+|our\s+|a\s+|an\s+)?"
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


def _extract_background_nct_ids(text: str) -> set[str]:
    """Return NCT IDs mentioned in prior, parent, or comparator context."""
    found: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for m in _BACKGROUND_NCT_RE.finditer(sentence):
            nct = m.group(1) or m.group(2)
            if nct:
                # Ensure a shift to "this trial" did not occur between the prior cue and the NCT
                span_text = sentence[m.start() : m.end()]
                if not _CURRENT_STUDY_SHIFT_RE.search(span_text):
                    found.add(nct.upper())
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


def _has_substudy_or_extension_role(article_title: str, abstract_text: str) -> bool:
    """Return True iff the article's primary purpose is an interim, extension, or substudy report.

    Distinguishes primary-purpose interim/extension framing from primary trial reports that mention
    a passing post-hoc check, interim standard-of-care therapy, or an earlier interim cutoff (IA2)
    alongside final primary analysis (FA).
    """
    return bool(
        _SUBSTUDY_TITLE_RE.search(article_title) or _SUBSTUDY_PURPOSE_RE.search(abstract_text)
    )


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

    # Determine authoritative verified registration sets
    verified_reg_ncts = sorted(set(databank) | set(reg_ncts))

    # 4b. If target ONLY appears in background-comparison text (not in DataBank or registration clause),
    # send to manual adjudication rather than admitting on an incidental mention.
    if target in text_ncts and target not in verified_reg_ncts and target in background_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions {target} only in background/comparison context without registration backing.",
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
    # fail closed unless target itself is verified in DataBank/registration (in which case check role).
    if len(all_ncts) > 1 and target not in verified_reg_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions multiple NCTs ({', '.join(all_ncts)}) without authoritative registration for {target}.",
        )

    # 6. Single target-NCT verification (study identity verified; check publication role separately).
    if target in verified_reg_ncts or all_ncts == [target]:
        # Other NCTs that are NOT clearly framed as prior/comparator background mentions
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
    # trial-design textual evidence, post-start chronology, AND study-specific CT.gov metadata overlap.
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

    cond_tokens = _domain_tokens(ctgov_conditions or [])
    int_tokens = _domain_tokens(ctgov_interventions or [])
    title_tokens = _domain_tokens([ctgov_title] if ctgov_title else [])
    expected_tokens = cond_tokens | int_tokens | title_tokens
    article_tokens = _domain_tokens([article_title, abstract_text])

    cond_hits = cond_tokens & article_tokens
    int_hits = int_tokens & article_tokens
    all_hits = expected_tokens & article_tokens

    # Require sufficiently specific study corroboration when registration is absent:
    # - When both condition and intervention metadata carry specific tokens, require BOTH to match.
    # - Otherwise require at least 2 distinct specific tokens matched so a single broad disease/class
    #   word (e.g., "carcinoma", "breast", "diabetes") cannot auto-join unrelated trials.
    has_specific_corroboration = False
    if cond_tokens and int_tokens:
        has_specific_corroboration = bool(cond_hits) and bool(int_hits)
    elif len(all_hits) >= 2:
        has_specific_corroboration = True

    if not expected_tokens or not has_specific_corroboration:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} lacks study-specific condition/intervention/title corroboration with {target}; routing to adjudication.",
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
