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
    r"(?:clinicaltrials?\.gov|clinicaltrials\s*:\s*gov|trial\s+registration(?:\s+number)?|"
    r"clinical\s+trials?\s+registration(?:\s+number)?|"
    r"registered(?:\s+at|\s+with|\s+as|\s+under|\s+on)?|"
    r"registration\s*(?:number|no\.?|id|identifier)?|unique\s+identifier|"
    r"identifier|study\s+number|trial\s+number)" + _CLAUSE_CHAR + r"{0,120}",
    re.IGNORECASE,
)

# Text allowed between a registration header and its first NCT (or between consecutive NCTs in one
# registration list). Rejects finite clauses/verbs and comparator/external-control wording so one
# registration header can never swallow a later comparator NCT in the same sentence.
_REG_HEADER_FORBIDDEN_RE = re.compile(
    r"\b(?:compared|comparison|comparator|versus|vs\.?|against|unlike|contrast|"
    r"historical|external|prior|previous|earlier|preceding|parent|original|"
    r"reference|benchmark|benchmarked|matched|selected|used|utilized|served|acted|"
    r"control|controls|borrowed|derived|drawn|obtained|retrieved|extracted|sourced|"
    r"acquired|collected|downloaded|imported|pulled|estimated|calculated|adapted|"
    r"adopted|reused|leveraged|informed|cited|referenced|excluded|excluding|"
    r"supplied|provided|furnished|separate|separately|future|planned|ongoing|"
    r"subsequent|follow[- ]?up|rollover|continuation)\b",
    re.IGNORECASE,
)
_REG_LIST_BETWEEN_NCTS_ALLOWED_RE = re.compile(
    r"^[\s,;/&\-–—:()]*"
    r"(?:(?:and|or|numbers?|no\.?|ids?|identifiers?|clinicaltrials?\.gov|"
    r"registered(?:\s+on\s+[\w\s,.-]{1,30})?)[\s,;/&\-–—:()]*)*$",
    re.IGNORECASE,
)

# Study/cohort referent nouns tying prior/historical/comparator cues to ANOTHER study
# (deliberately excluding patient clinical history like "previously untreated" or arm-level "compared with placebo").
_OTHER_STUDY_NOUN_RE = (
    r"(?:phase\s+[1234iv]+\s+)?"
    r"(?:(?:randomi[sz]ed|clinical|observational|open[- ]label|double[- ]blind|"
    r"pilot|feasibility|prospective|retrospective|published|pivotal|parent|"
    r"external|historical|comparator|comparison|reference|benchmark|interim)\s+){0,3}"
    r"(?:trial|study|studies|cohort|controls?|control\s+(?:arm|arms|group|groups|cohort|data|trial|study)|"
    r"arm|arms|report|publication|analys(?:is|es)|results?|outcomes?|data|dataset|registry|record|benchmark|comparator)"
)

_COMPARISON_TARGET_PREFIX_RE = (
    r"(?:(?:the|a|an|our|those\s+(?:in|from)(?:\s+the)?|patients?\s+(?:in|from)(?:\s+the)?|"
    r"participants?\s+(?:in|from)(?:\s+the)?|subjects?\s+(?:in|from)(?:\s+the)?|"
    r"controls?\s+(?:in|from)(?:\s+the)?|data\s+(?:in|from)(?:\s+the)?|"
    r"results?\s+(?:in|from|of)(?:\s+the)?|outcomes?\s+(?:in|from|of)(?:\s+the)?)\s+){0,2}"
    r"(?:clinicaltrials?\.gov\b|registered\b|\(?NCT\d{8}\b|"
    r"(?:(?:prior|previous|earlier|preceding|parent|original|historical|external|"
    r"comparator|comparison|other|another|separate|published|benchmark|reference)\s+){0,2}"
    + _OTHER_STUDY_NOUN_RE
    + r"\b)"
)

_EXTERNAL_SOURCE_VERB_RE = (
    r"(?:drawn|derived|borrowed|obtained|selected|taken|retrieved|extracted|sourced|"
    r"acquired|collected|downloaded|imported|pulled|estimated|calculated|adapted|"
    r"adopted|reused|leveraged|informed|cited|referenced|supplied|provided|furnished)"
)

_PRIOR_STUDY_PHRASE_PATTERN = (
    r"(?:\b(?:prior|previous|earlier|preceding|parent|original|separate|external|"
    r"other|another|companion|comparator|comparison|reference|historical|future|"
    r"planned|ongoing|subsequent|upcoming)\s+" + _OTHER_STUDY_NOUN_RE + r"\b"
    r"|\bseparately\s+registered\b"
    r"|\bregistered\s+separately\b"
    r"|\b(?:a|an)\s+(?:(?:separate|future|planned|ongoing|subsequent|long[- ]term|"
    r"open[- ]label|safety|companion)\s+){0,2}"
    r"(?:follow[- ]?up|rollover|continuation)\s+(?:study|trial|extension|cohort)\b"
    r"|\b(?:historical|external|published|reference)\s+(?:controls?|comparators?|benchmarks?)\b"
    r"|\b(?:the\s+|a\s+|an\s+|external\s+|historical\s+)?comparator\b"
    r"|\bfor\s+comparison(?:\s+(?:with|to|against))?\b"
    r"|\b(?:in\s+)?comparison\s+(?:with|to|against)\b"
    r"|\bpreviously\s+(?:published|reported|completed|conducted|described|registered)\b"
    r"|\b(?:compared|comparing|contrasted|contrasting)\s+(?:(?:[\w'.()/,-]+\s+){0,10})?(?:with|to|against)\s+"
    + _COMPARISON_TARGET_PREFIX_RE
    + r"|\b(?:unlike|in\s+contrast\s+(?:with|to)|building\s+on|companion\s+to|"
    r"benchmarked\s+(?:(?:[\w'.()/,-]+\s+){0,8})?against|relative\s+to|"
    r"matched\s+(?:(?:[\w'.()/,-]+\s+){0,8})?(?:to|with|against))\s+"
    + _COMPARISON_TARGET_PREFIX_RE
    + r"|\b"
    + _EXTERNAL_SOURCE_VERB_RE
    + r"\s+(?:(?:[\w'.()/-]+\s+){0,8})?(?:from|in|of|via|by|using)\s+"
    + _COMPARISON_TARGET_PREFIX_RE
    + r"|\b(?:placebo|control|reference|historical|external|background|prior|comparator|benchmark)"
    r"[-\s]+(?:response|rate|rates|arm|group|cohort|data|estimate|estimates|outcomes?|results?|parameters?)"
    r"(?:\s+(?:was|were))?\s+(?:[\w-]+\s+){0,3}from\s+"
    + _COMPARISON_TARGET_PREFIX_RE
    + r"|\b(?:versus|vs\.?)\s+"
    + _COMPARISON_TARGET_PREFIX_RE
    + r")"
)

_PRIOR_STUDY_CONTEXT_RE = re.compile(
    r"(?:"
    + _PRIOR_STUDY_PHRASE_PATTERN
    + r"|\b(?:unlike|compared\s+(?:with|to|against)|in\s+contrast\s+(?:with|to)|"
    r"building\s+on|companion\s+to|versus|vs\.?|against)\s+"
    r"(?:the\s+)?(?:clinicaltrials?\.gov\s+)?\(?NCT\d{8}\b)",
    re.IGNORECASE,
)

_CURRENT_STUDY_SHIFT_RE = re.compile(
    r"\b(?:this\s+(?:randomized|randomised|phase|clinical|double-blind|open-label|trial|study|report)|"
    r"the\s+(?:present|current)\s+(?:trial|study|report|analysis)|"
    r"our\s+(?!prior\b|previous\b|earlier\b|preceding\b|parent\b|original\b|"
    r"historical\b|external\b|comparator\b|comparison\b|reference\b)"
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
    r"historical\b|external\b|comparator\b|comparison\b|reference\b)"
    r"(?:[\w.,/-]+\s+){0,8}(?:trial|study|trials|studies|analysis|extension|substudy)"
    r"|\b(?:here(?:in)?\s+we\s+(?:report|present|describe|evaluated|conducted|pooled))"
    r"\s+(?:a|an|the|two|three|multiple)\s+(?:[\w.,/-]+\s+){0,8}(?:trial|study|trials|studies|analysis|extension|substudy)"
    r"|\b(?:we\s+(?:pooled|combined|evaluated\s+combined\s+outcomes\s+across)\s+"
    r"(?:data\s+from\s+)?(?:two|three|multiple)\s+(?:[\w.,/-]+\s+){0,6}(?:trials|studies))"
    r"|\b(?:patients|participants|subjects)\s+were\s+(?:enrolled|randomi[sz]ed|assigned|allocated))"
    r"\s*\(([^()\n]{0,120})\)",
    re.IGNORECASE,
)

_BACKGROUND_NCT_TARGET_BRIDGE = (
    r"(?:the\s+|a\s+|an\s+)?"
    r"(?:(?:published|prior|previous|earlier|historical|external|separate|pooled|"
    r"interim|primary|final|baseline|placebo|control|benchmark|reference)\s+){0,3}"
    r"(?:(?:results?|outcomes?|data|findings|estimates?|rates?|analys(?:is|es)|"
    r"reports?|cohorts?|controls?|arms?|groups?)\s+(?:of|from|in)\s+)?"
    r"(?:the\s+)?(?:clinicaltrials?\.gov\s+)?"
    r"(?:record\s+|entry\s+|trial\s+|study\s+|identifier\s+|number\s+)?\(?(NCT\d{8})\b"
)

_BACKGROUND_NCT_RE = re.compile(
    r"(?:\b(?:unlike|(?:compared|contrasted)\s+(?:(?:[\w'.()/,-]+\s+){0,10})?(?:with|to|against)|"
    r"comparison\s+(?:with|to|against)|in\s+contrast\s+(?:with|to)|building\s+on|companion\s+to|"
    r"benchmarked\s+(?:(?:[\w'.()/,-]+\s+){0,8})?against|relative\s+to|"
    r"matched\s+(?:(?:[\w'.()/,-]+\s+){0,8})?(?:to|with|against)|"
    r"(?:external|historical|reference|published)\s+(?:benchmarks?|comparators?|controls?|references?)\s*(?::|is|was|=)?|"
    + _EXTERNAL_SOURCE_VERB_RE
    + r"\s+(?:(?:[\w'.()/-]+\s+){0,8})?(?:from|in|of|via|by|using)|"
    r"(?:versus|vs\.?)(?:\s+(?:the\s+)?(?:(?:prior|previous|earlier|historical|external|"
    r"published|reference|benchmark|control|comparator|separate)\s+){0,2}"
    r"(?:trial|study|cohort|controls?|clinicaltrials?\.gov))?)\s*"
    + _BACKGROUND_NCT_TARGET_BRIDGE
    + r"|"
    + _PRIOR_STUDY_PHRASE_PATTERN
    + _CLAUSE_CHAR_NO_NCT
    + r"{0,80}\b(NCT\d{8})\b)",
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
    r"secondary\s+analysis|post[- ]hoc\s+analysis|exploratory\s+analysis|"
    r"substudy|sub-study|ancillary\s+study|"
    r"predictors\s+of\s+long-term\s+outcomes|diabetes-related\s+quality\s+of\s+life|"
    r"quality\s+of\s+life\s+in\s+\w+\s+\d+|"
    r"(?:five[- ]year|5[- ]year)\s+follow[- ]up)\b",
    re.IGNORECASE,
)

# Strong primary-purpose substudy/extension/interim statements declaring the article's OWN main analysis.
_SUBSTUDY_PURPOSE_RE = re.compile(
    r"\b((?:this|the\s+(?:present|current)|our)\s+(?:study|trial|report|analysis|paper|article)\s+"
    r"(?:was|is|represents?|describes?|characteri[sz]es?|evaluates?|reports?|presents?)\s+(?:the\s+|an?\s+)?"
    r"(?:(?:"
    + _EXTENSION_MODIFIER_RE
    + r")?extension(?:\s+(?:study|trial|phase|period))?(?=\b)(?!\s+(?:was|were|will)\s+planned)|"
    r"(?:pre[- ]?specified\s+|planned\s+)?interim\s+(?:analysis|report)|"
    r"phase\s+2\s+component|"
    r"(?:(?:nested|ancillary|biomarker|imaging|pharmacokinetic)\s+){0,2}(?:substudy|sub-study|ancillary\s+study)|"
    r"secondary\s+analysis|post[- ]hoc\s+analysis|"
    r"(?:five[- ]year|5[- ]year|long[- ]term)\s+follow[- ]up)|"
    r"in\s+(?:this|the\s+(?:present|current))\s+"
    r"(?:(?:" + _EXTENSION_MODIFIER_RE + r")?extension(?:\s+(?:study|trial|phase|period))?|"
    r"(?:(?:nested|ancillary)\s+)?(?:substudy|sub-study|ancillary\s+study)|"
    r"secondary\s+analysis|post[- ]hoc\s+analysis|"
    r"(?:pre[- ]?specified\s+|planned\s+)?interim\s+analysis)|"
    r"(?:(?:here(?:in)?\s+)?we\s+(?:conducted|performed|undertook|carried\s+out|designed)\s+"
    r"(?:the\s+|an?\s+)?(?:(?:nested|ancillary|pre[- ]?specified|planned|biomarker|imaging|"
    r"pharmacokinetic|open[- ]label|double[- ]blind|long[- ]term)\s+){0,2}"
    r"(?:substudy|sub-study|ancillary\s+study|extension(?:\s+(?:study|trial))?|interim\s+analysis))|"
    r"enrolled\s+from\s+previous\s+trials|"
    r"(?:(?:here(?:in)?\s+)?we\s+(?:present|report|describe|evaluate)\s+(?:(?:the\s+)?results\s+(?:of|from)\s+)?|"
    r"(?:the\s+)?results\s+(?:of|from)\s+)"
    r"(?:the\s+|an?\s+)?(?:"
    r"(?:(?:pre[- ]?specified|planned|first|second)\s+)?interim\s+(?:analysis|results|report)|"
    r"(?:" + _EXTENSION_MODIFIER_RE + r")?extension(?:\s+(?:study|trial|phase|period))?|"
    r"phase\s+2\s+component|"
    r"(?:(?:nested|ancillary)\s+)?(?:substudy|sub-study|ancillary\s+study)|"
    r"(?:five[- ]year|5[- ]year|long[- ]term)\s+follow[- ]up)|"
    r"(?:in\s+the\s+phase\s+2\s+component\s*,|"
    r"(?:^|(?:methods|results|objective|purpose)\s*:\s*)the\s+phase\s+2\s+component\s+"
    r"(?:randomly\s+assigned|randomi[sz]ed|enrolled|included|evaluated|assessed|reported|investigated))|"
    r"NCT\d{8}\s*\(part\s+a\)|"
    r"(?:this|the\s+(?:present|current)|our)\s+(?:study|trial|report|analysis)[^.;\n]{0,60}\bpart\s+a\s+only|"
    r"(?:here(?:in)?\s+)?we\s+(?:report|present|evaluate|describe)\s+(?:only\s+)?part\s+a(?:\s+only)?)\b",
    re.IGNORECASE,
)

# Secondary/post-hoc/exploratory result-clause phrasing that indicates a substudy ONLY when the
# article does NOT report the trial's prespecified primary endpoint/outcome as its main analysis
# and is not phrased as an additive/supplementary analysis.
_POSTHOC_OR_SECONDARY_RESULT_RE = re.compile(
    r"\b(?:(?:here(?:in)?\s+)?we\s+(?:present|report|describe|evaluate|conducted|performed|undertook)\s+"
    r"(?:(?:the\s+)?results\s+(?:of|from)\s+)?|(?:the\s+)?results\s+(?:of|from)\s+)"
    r"(?:the\s+|an?\s+)?(?:"
    r"(?:exploratory\s+)?(?:secondary\s+analysis|post[- ]hoc\s+analysis)|"
    r"exploratory\s+(?:(?:biomarker|subgroup|subset|correlative)\s+)?analys(?:is|es))\b",
    re.IGNORECASE,
)

_SUPPLEMENTARY_ADDITIVE_PREFIX_RE = re.compile(
    r"\b(?:also|additionally|in\s+addition|furthermore|moreover|alongside|together\s+with|"
    r"as\s+well\s+as|supplemented\s+by|accompanied\s+by|supplementary)\b",
    re.IGNORECASE,
)

_PRIMARY_MAIN_ANALYSIS_RE = re.compile(
    r"\b(?:(?:pre[- ]?specified|planned|confirmatory)\s+primary\s+(?:efficacy\s+|clinical\s+)?(?:endpoint|end\s+point|outcome|analysis)|"
    r"(?:the\s+)?primary\s+(?:efficacy\s+)?(?:endpoint|end\s+point|outcome)\s+(?:was\s+(?:met|achieved|improved|reduced|increased|reached)|were\s+(?:met|achieved)|met|achieved|improved|demonstrated|showed|reduced|increased)|"
    r"(?:we|this\s+(?:report|paper|article|study|trial))\s+(?:report|reports|present|presents|evaluate|evaluates)\s+"
    r"(?:the\s+)?(?:pre[- ]?specified\s+)?primary\s+(?:efficacy\s+)?(?:endpoint|end\s+point|outcome|analysis))\b",
    re.IGNORECASE,
)

# Parent/original-trial attribution phrases that disqualify a primary-endpoint mention from
# overriding an explicit secondary-analysis purpose statement.
_PARENT_TRIAL_ENDPOINT_RE = re.compile(
    r"\b(?:for|of|in)\s+(?:the\s+)?(?:parent|original|main|primary|index|prior|previous|earlier)\s+"
    r"(?:randomi[sz]ed\s+)?(?:clinical\s+)?(?:trial|study)\b",
    re.IGNORECASE,
)

# Phrases stating an endpoint/result was reported elsewhere, previously, or in a separate publication.
_REPORTED_ELSEWHERE_RE = re.compile(
    r"\b(?:"
    r"(?:was|were|has\s+been|have\s+been)\s+"
    r"(?:previously|already|earlier|separately)\s+"
    r"(?:reported|published|presented|described)"
    r"|(?:reported|published|presented|described)\s+"
    r"(?:elsewhere|separately|previously|earlier|"
    r"in\s+(?:a|an|another|the)\s+"
    r"(?:prior|previous|earlier|separate|primary|companion|parent|main|initial|original)\s+"
    r"(?:report|paper|article|publication|manuscript|study))"
    r")\b",
    re.IGNORECASE,
)

# Direct statement that the trial's primary endpoint/outcome/results were reported elsewhere.
_PRIMARY_ENDPOINT_REPORTED_ELSEWHERE_RE = re.compile(
    r"\b(?:(?:pre[- ]?specified|planned|trial(?:'s)?|study(?:'s)?)\s+)?"
    r"primary\s+(?:efficacy\s+|clinical\s+)?(?:endpoint|end\s+point|outcome|results?|analysis)"
    r"[^.;\n]{0,60}"
    r"(?:(?:was|were|has\s+been|have\s+been)\s+(?:previously|already|earlier|separately)\s+"
    r"(?:reported|published|presented|described)|"
    r"(?:reported|published|presented|described)\s+"
    r"(?:elsewhere|separately|previously|earlier|"
    r"in\s+(?:a|an|another|the)\s+"
    r"(?:prior|previous|earlier|separate|primary|companion|parent|main|initial|original)\s+"
    r"(?:report|paper|article|publication|manuscript|study)))\b",
    re.IGNORECASE,
)

# Explicit whole-paper secondary/exploratory-analysis purpose statement (not overridden by Methods
# descriptions of a parent trial's prespecified primary endpoint unless phrased additively).
_EXPLICIT_SECONDARY_PURPOSE_RE = re.compile(
    r"\b(?:(?:here(?:in)?\s+)?we\s+(?:report|present|describe|conducted|performed|undertook)\s+"
    r"(?:a|an|this)\s+(?:(?:pre[- ]?specified|planned|exploratory)\s+)?secondary\s+analysis|"
    r"(?:this|the\s+(?:present|current)|our)\s+(?:report|paper|article|study|analysis)\s+"
    r"(?:reports|presents|describes|is|was|represents)\s+(?:a|an)\s+"
    r"(?:(?:(?:pre[- ]?specified|planned|exploratory)\s+)?secondary\s+analysis|"
    r"exploratory\s+(?:(?:biomarker|subgroup|subset|correlative)\s+)?analysis)|"
    r"in\s+(?:this|the\s+(?:present|current))\s+exploratory\s+"
    r"(?:(?:biomarker|subgroup|subset|correlative)\s+)?analysis)\b",
    re.IGNORECASE,
)

_PRIOR_BACKGROUND_PREFIX_RE = re.compile(
    r"\b(?:previously|earlier|prior|previous|formerly|in\s+a\s+prior|in\s+an\s+earlier|"
    r"unlike\s+(?:a|an|the)?\s*(?:prior|previous|earlier)?|compared\s+(?:with|to|against)\s+(?:a|an|the)?\s*(?:prior|previous|earlier)?|"
    r"followed\s+(?:the\s+)?|following\s+(?:the\s+)?)\b",
    re.IGNORECASE,
)

_POOLED_ROLE_RE = re.compile(
    r"\b(pooled\s+analysis\s+(?:of|across)\s+(?:two|three|four|multiple|both|the\s+(?:two|three|four))|"
    r"pooled\s+(?:phase\s+[1234iv]+\s+)?analysis\b|"
    r"integrated\s+analysis\s+of\s+(?:two|three|four|multiple|both)|"
    r"(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,4}"
    r"(?:data|results?|outcomes?|endpoints?|efficacy|safety|survival|mortality)\s+"
    r"(?:from|of|across)\s+(?:(?:two|three|four|multiple|both|the\s+(?:two|three|four))\s+(?:[\w,-]+\s+){0,4}(?:trials|studies)|"
    r"NCT\d{8}\b[^.;\n]{0,35}\bNCT\d{8})|"
    r"across\s+(?:two|three|four|multiple|both)\s+(?:[\w,-]+\s+){0,4}(?:phase|trials|studies)|"
    r"results\s+from\s+(?:two|three|four)\s+(?:[\w,-]+\s+){0,5}(?:phase|randomi[sz]ed|multicentre|multicenter|trials|studies))\b",
    re.IGNORECASE,
)

# Sentences explicitly disclaiming, deferring, or planning a future pooled/combined analysis
# (distinguished from completed "we conducted/performed/report a planned pooled analysis").
_DEFERRED_OR_EXCLUDED_POOLING_RE = re.compile(
    r"\b(?:"
    r"(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|results?|outcomes?|efficacy|safety|data|evaluation|assessment)"
    r"(?:(?![.;\n]|\b(?:whereas|while|although|though)\b|,\s*(?:and|but)\s+(?:[\w-]+\s+){0,3}(?:results?|outcomes?|endpoints?|findings|data|analyses?|efficacy|safety)\b).){0,90}"
    r"(?:(?:was|were|is|are|has\s+been|have\s+been|will\s+be)\s+"
    r"(?:reserved|deferred|planned|scheduled|slated|intended|postponed|saved|set\s+aside|"
    r"pending|forthcoming|excluded|omitted|"
    r"not\s+(?:reported|presented|included|performed|conducted|shown|described|provided|available))|"
    r"(?:will\s+be|to\s+be|is\s+being|are\s+being|was|were|are|is)\s+"
    r"(?:reported|published|presented|described|analy[sz]ed|conducted|performed)\s+"
    r"(?:separately|elsewhere|later|after\s+completion|once\s+follow[- ]?up|"
    r"in\s+(?:another|a\s+separate|a\s+future|a\s+subsequent|a\s+later|a\s+companion)\s+"
    r"(?:publication|report|paper|article|manuscript|study))|"
    r"reserved\s+for\s+(?:another|a\s+separate|a\s+future|a\s+subsequent|a\s+later|a\s+companion)\s+"
    r"(?:publication|report|paper|article|manuscript|study))"
    r"|pooling\s+(?:across|of|from)\s+(?:(?![.;\n]|\b(?:whereas|while|although|though)\b).){0,70}"
    r"(?:is|are|was|were|will\s+be)\s+(?:planned|deferred|reserved|scheduled|pending|postponed|"
    r"conducted\s+(?:later|separately|after|once))"
    r"|(?:we\s+|the\s+(?:study|trial|protocol|authors?|investigators?)\s+)?"
    r"(?:plan|plans|planned|intend|intended|schedule|scheduled|propose|proposed|pre[- ]?planned|"
    r"envision(?:ed)?)\s+"
    r"(?:(?:a|an|the)\s+(?:[\w-]+\s+){0,2}|to\s+(?:conduct|perform|report|present)\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,2})"
    r"(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|results?|outcomes?|efficacy|safety|data|evaluation|assessment)"
    r"|(?:we\s+)?(?:plan|planned|intend|intended|aim|expect|will)\s+to\s+"
    r"(?:pool|combine|integrate)\b"
    r"|(?:will|shall|may|might|are\s+to|is\s+to|expected\s+to|planned\s+to|scheduled\s+to|"
    r"intended\s+to|going\s+to)\s+be\s+(?:pooled|combined|integrated|merged|analy[sz]ed\s+together)"
    r"|to\s+be\s+(?:pooled|combined|integrated|merged)\s+"
    r"(?:later|separately|after|once|in\s+(?:a\s+)?(?:future|separate|subsequent))"
    r"|(?:reserved|deferred|postponed|set\s+aside|excluded|omitted|"
    r"(?:did|do|does)\s+not\s+(?:report|present|include|perform|conduct|pool))"
    r"\s+(?:the\s+|a\s+|an\s+)?(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|results?|outcomes?|efficacy|safety|data)"
    r"|no\s+(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|results?|outcomes?|efficacy|safety|data)"
    r"|(?:did|do|does|have|has|had|were|was|are|is)\s+(?:not|never)\s+(?:yet\s+)?"
    r"(?:pool|pooled|combine|combined|integrate|integrated|merge|merged)\b"
    r"|(?:never|not|neither|nor)\s+(?:pooled|combined|integrated|merged)\b"
    r"|(?:refrain(?:ed|s)?\s+from|avoid(?:ed|s)?|declin(?:ed|es)?\s+to|"
    r"(?:chos(?:e|en)|decid(?:ed|es)?|opt(?:ed|s)?|elect(?:ed|s)?)\s+not\s+to|"
    r"without|instead\s+of|rather\s+than)\s+"
    r"(?:pooling|combining|integrating|merging|pool|combine|integrate|(?:a\s+)?pooled)\b"
    r"|\bunpooled\b"
    r")\b",
    re.IGNORECASE,
)

# Conditional, counterfactual, future-conditional, or modal sentences hypothesizing or
# conditioning pooling rather than reporting completed pooling in this article
# (e.g. "If outcomes from NCT1 and NCT2 were pooled, power would increase",
# "When data from NCT1 and NCT2 are pooled, the analysis will have more power").
_HYPOTHETICAL_POOLING_SENTENCE_RE = re.compile(
    r"(?:^\s*(?:if|unless|suppos(?:e|ing)|assum(?:e|ing)|in\s+the\s+event\s+that|"
    r"provided\s+that|whether|had|were|should)\b[^.;\n]{0,160}"
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged)\b|"
    r"\b(?:if|unless|provided\s+that|in\s+the\s+event\s+that)\b[^.;\n]{0,120}"
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged)\b|"
    # Temporal-conditional clauses ("When/Once/Whenever/Until/As soon as ... are pooled / pool")
    # or any temporal-conditional clause paired with future/irrealis modality in the sentence.
    r"\b(?:when|whenever|once|until|as\s+soon\s+as)\b[^.;\n]{0,140}"
    r"\b(?:(?:is|are)\s+(?:jointly\s+)?(?:pooled|combined|integrated|merged)|"
    r"(?:we|they|authors?|investigators?)\s+(?:pool|combine|integrate|merge))\b|"
    r"\b(?:when|whenever|once|until|as\s+soon\s+as)\b[^.;\n]{0,160}"
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged)\b[^.;\n]{0,160}"
    r"\b(?:will|shall|would|could|might|should|may|can|future|planned|next)\b|"
    r"\b(?:will|shall|would|could|might|should)\b[^.;\n]{0,140}"
    r"\b(?:when|whenever|once|until|as\s+soon\s+as)\b[^.;\n]{0,140}"
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged)\b|"
    r"\b(?:will|shall|would|could|might|should)\s+(?:be\s+)?"
    r"(?:pooled|combined|integrated|merged|pool|combine|integrate)\b|"
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged)\b[^.;\n]{0,140}"
    r"\b(?:will|shall)\s+(?:have|provide|yield|increase|improve|enable|allow|offer|produce|give|be)\b|"
    r"\bwere\s+to\s+be\s+(?:pooled|combined|integrated|merged)\b)",
    re.IGNORECASE,
)

# Prior-publication scope cues indicating a separate-reporting statement describes earlier
# primary/original trial publications rather than contradicting pooling in the current report.
_SEPARATE_REPORT_PRIOR_PUB_RE = re.compile(
    r"\b(?:"
    r"(?:in|by|within)\s+(?:(?:the|their|each|two|three|four|these|those)\s+)?"
    r"(?:(?:trials?'s?|stud(?:y's|ies'))\s+)?"
    r"(?:(?:original|initial|primary|prior|previous|earlier|preceding|parent|individual|respective|separate)\s+){1,3}"
    r"(?:(?:trial|study)\s+)?(?:publications?|reports?|papers?|articles?|manuscripts?)"
    r"|(?:previously|originally|initially|formerly|earlier)\s+(?:been\s+)?"
    r"(?:reported|published|presented|analy[sz]ed|described)"
    r"|(?:reported|published|presented|analy[sz]ed|described)\s+"
    r"(?:separately|individually|independently|unpooled)\s+"
    r"(?:previously|originally|initially|formerly|earlier|elsewhere|before)"
    r"|had\s+(?:(?:previously|originally|initially|earlier)\s+)?been\s+"
    r"(?:reported|published|presented|analy[sz]ed|described)\s+"
    r"(?:separately|individually|independently|unpooled)"
    r")\b",
    re.IGNORECASE,
)

_SEPARATE_REPORT_CURRENT_SHIFT_RE = re.compile(
    r"\b(?:here|herein|in\s+this\s+(?:report|paper|article|publication|manuscript|analysis)|"
    r"in\s+the\s+(?:present|current)\s+(?:report|paper|article|publication|manuscript|analysis)|"
    r"also\s+(?:reported|presented)\s+separately|remains?\s+(?:reported|presented)\s+separately)\b",
    re.IGNORECASE,
)

# Explicit statements that results/findings/endpoints are reported separately or per individual
# trial rather than pooled (deliberately excluding "a separate comparison").
_SEPARATE_NOT_POOLED_REPORT_RE = re.compile(
    r"(?:"
    r"\b(?:findings|results|outcomes?|endpoints?|data|trials|studies|analyses|"
    r"efficacy|effectiveness|safety|adverse\s+(?:events?|effects?|reactions?)|"
    r"toxicity|toxicities|tolerability|"
    r"(?:overall\s+|progression[- ]free\s+|disease[- ]free\s+|recurrence[- ]free\s+|"
    r"relapse[- ]free\s+|event[- ]free\s+)?survival|"
    r"(?:all[- ]cause\s+|cardiovascular\s+)?mortality|"
    r"(?:(?:objective|overall|complete|partial|pathologic(?:al)?|clinical)\s+)?response(?:\s+rates?)?|"
    r"remission(?:\s+rates?)?|duration\s+of\s+response|time\s+to\s+progression|"
    r"hospitali[sz]ations?|exacerbations?|quality\s+of\s+life|"
    r"patient[- ]reported\s+outcomes?|pharmacokinetics?|pharmacodynamics?|biomarkers?|immunogenicity|"
    r"(?:[A-Za-z][A-Za-z0-9-]{1,20}\s+){1,4}(?:glucose|pressure|a1c|hba1c|cholesterol|fev1|score|scores|index|level|levels|rate|rates|time|count|counts|change|changes))"
    r"(?:\s*\([A-Za-z0-9-]{1,10}\))?\s+"
    r"(?:are|were|was|is|have\s+been|has\s+been)\s+"
    r"(?:presented|reported|analy[sz]ed|evaluated|described|kept)\s+"
    r"(?:separately|individually|independently|unpooled)\b"
    r"|(?-i:\b(?:OS|PFS|DFS|RFS|EFS|ORR|pCR|TTP|DoR|DOR|QoL|HRQoL|PROs?|PK|PD|AEs?|SAEs?|TEAEs?)\b)\s+"
    r"(?:are|were|was|is|have\s+been|has\s+been)\s+"
    r"(?:presented|reported|analy[sz]ed|evaluated|described|kept)\s+"
    r"(?:separately|individually|independently|unpooled)\b"
    r"|\b(?:present|presents|presented|report|reports|reported|analy[sz]e|analy[sz]es|analy[sz]ed)\s+"
    r"(?:only\s+)?(?:separate|individual[- ]trial|trial[- ]by[- ]trial|unpooled|single[- ]trial)\s+"
    r"(?:(?:overall\s+|progression[- ]free\s+|disease[- ]free\s+)?survival|"
    r"results|outcomes?|endpoints?|findings|data|analyses|efficacy|safety|"
    r"(?-i:(?:OS|PFS|DFS|RFS|EFS|ORR|TTP|QoL|PK|PD|AEs?|SAEs?)))\b"
    r")",
    re.IGNORECASE,
)

# Prospective, unstarted, ongoing-only, or protocol/design framing indicating a pooling plan
# rather than a completed analysis whose results are reported here.
_PROSPECTIVE_CLAUSE_POOLING_RE = re.compile(
    r"\b(?:"
    r"(?:has|have|is|are)\s+(?:not\s+)?yet\s+(?:to\s+)?"
    r"(?:begin|begun|start|started|commence|commenced|open|opened|enroll|enrolled|enrol|enroled|"
    r"occur|occurred|complete|completed|be\s+(?:performed|conducted|completed|undertaken|"
    r"carried\s+out|done|executed|initiated|started|analy[sz]ed|evaluated|reported|published))"
    r"|(?:has|have)\s+not\s+(?:yet\s+)?(?:begun|started|commenced|opened|enrolled|enroled|"
    r"completed|occurred|been\s+(?:performed|conducted|completed|undertaken|carried\s+out|"
    r"done|executed|initiated|started|analy[sz]ed|evaluated|reported|published))"
    r"|(?:is|are|remains?)\s+(?:still\s+)?(?:pending|not\s+yet\s+(?:open|underway|started|begun|initiated|complete|completed|available))"
    r"|(?:no|zero)\s+(?:results|outcomes|findings|data)\s+(?:are|is|were)\s+(?:yet\s+)?available(?:\s+yet)?"
    r"|(?:will|shall|(?:is|are)\s+(?:scheduled|planned|expected|slated|due|projected|intended|set)\s+to)\s+"
    r"(?:be\s+(?:performed|conducted|completed|undertaken|carried\s+out|done|executed|initiated|"
    r"started|analy[sz]ed|evaluated|reported|published)|"
    r"begin|start|commence|open|enroll|enrol|occur|take\s+place|pool|combine|integrate)"
    r"|await(?:s|ing)\s+(?:enrollment|enrolment|accrual|recruitment|initiation|data|results|"
    r"completion|maturation|approval|clearance)"
    r"|(?:protocol|design|rationale|plan|methodology|statistical\s+analysis\s+plan)\s+(?:for|of)\s+"
    r"(?:(?:a|an|the|this)\s+)?(?:[\w-]+\s+){0,3}(?:pooled|combined|integrated)"
    r")\b",
    re.IGNORECASE,
)

# Abstract-level prospective/unstarted status statements that veto pooling even across a
# sentence or semicolon boundary (and prevent title cues or implicit fallback from rescuing it).
_PROSPECTIVE_ABSTRACT_POOLING_RE = re.compile(
    r"\b(?:"
    r"(?:enrollment|enrolment|accrual|recruitment|data\s+collection)\s+"
    r"(?:(?:for\s+(?:this|the|these|both)\s+(?:[\w-]+\s+){0,3}(?:analys(?:is|es)|trials?|studies)\s+)?)?"
    r"(?:(?:has|have|is)\s+(?:not\s+)?yet\s+(?:to\s+)?(?:begin|begun|start|started|commence|commenced|open|opened)|"
    r"(?:has|have)\s+not\s+(?:yet\s+)?(?:begun|started|commenced|opened)|"
    r"(?:is|remains?)\s+(?:still\s+)?(?:pending|not\s+yet\s+(?:open|underway|started|begun|complete|completed))|"
    r"(?:will|shall|(?:is|are)\s+(?:scheduled|planned|expected|slated)\s+to)\s+(?:begin|start|commence|open))"
    r"|(?:no|zero)\s+(?:results|outcomes|findings|data)\s+(?:are|is|were)\s+(?:yet\s+)?available(?:\s+yet)?"
    r"|(?:both|all|the|these)\s+(?:[\w-]+\s+){0,3}(?:trials|studies)\s+(?:are|remain)\s+(?:still\s+)?(?:recruiting|enrolling|enroling|not\s+yet\s+recruiting)"
    r"|(?:the|this|that|a)\s+(?:(?:pooled|combined|integrated|joint)\s+)?(?:analys(?:is|es)|pooling)\s+"
    r"(?:(?:of|across|from)\s+[^.;\n]{0,70})?"
    r"(?:(?:has|have|is)\s+(?:not\s+)?yet\s+(?:to\s+)?(?:begin|begun|start|started|occur|occurred|"
    r"be\s+(?:performed|conducted|completed|undertaken|carried\s+out|done|executed|analy[sz]ed))|"
    r"(?:has|have)\s+not\s+(?:yet\s+)?(?:begun|started|occurred|been\s+(?:performed|conducted|completed|undertaken|carried\s+out|done|executed))|"
    r"(?:will|shall|(?:is|are)\s+(?:scheduled|planned|expected|slated|due|projected|intended|set)\s+to)\s+"
    r"(?:be\s+(?:performed|conducted|completed|undertaken|carried\s+out|done|executed|initiated|started|analy[sz]ed)|"
    r"begin|start|commence|occur|take\s+place))"
    r"|(?:protocol|design|rationale|plan|methodology|statistical\s+analysis\s+plan)\s+(?:for|of)\s+"
    r"(?:(?:a|an|the|this)\s+)?(?:[\w-]+\s+){0,3}(?:pooled|combined|integrated)\s+(?:analys(?:is|es)|study)"
    r")\b",
    re.IGNORECASE,
)

# Abandoned, rejected, proposed-only, or considered-without-execution pooling statements
# (e.g. "The pooled analysis of NCT1 and NCT2 was abandoned because of heterogeneity",
# "We considered a pooled analysis of NCT1 and NCT2 but decided against it").
_ABANDONED_OR_NON_EXECUTED_POOLING_RE = re.compile(
    r"\b(?:"
    r"(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,4}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|efficacy|safety|evaluation|assessment)"
    r"(?:(?![.;\n]|\b(?:whereas|while|although|though)\b).){0,110}\b"
    r"(?:(?:was|were|is|are|has\s+been|have\s+been|proved|deemed|considered|found|judged)\s+"
    r"(?:to\s+be\s+)?(?:abandoned|canceled|cancelled|halted|stopped|dropped|aborted|discontinued|"
    r"foregone|forgone|rejected|declined|dismissed|precluded|prevented|prohibited|ruled\s+out|"
    r"set\s+aside|shelved|scrapped|tabled|terminated|withdrawn|suspended|ceased|called\s+off|"
    r"mothballed|infeasible|not\s+feasible|unfeasible|impossible|"
    r"unsuitable|inappropriate|not\s+appropriate|not\s+justified|not\s+possible|"
    r"not\s+(?:performed|conducted|undertaken|carried\s+out|done|attempted|pursued|completed))|"
    r"(?:never|did\s+not)\s+(?:take\s+place|took\s+place|occur(?:red)?|materialize(?:d)?|proceed(?:ed)?|happen(?:ed)?)|"
    r"failed\s+to\s+(?:proceed|materialize|occur|be\s+completed)|"
    r"could\s+not\s+be\s+(?:completed|performed|conducted|done|carried\s+out|undertaken))\b"
    r"|(?:we|the\s+(?:authors?|investigators?|protocol|committee)|authors?|investigators?)\s+"
    r"(?:(?:initially|originally|briefly|also)\s+)?"
    r"(?:considered|contemplated|proposed|discussed|explored|weighed|"
    r"evaluated\s+whether|assessed\s+whether|examined\s+whether|"
    r"decided\s+against|opted\s+against|elected\s+against|declined|rejected|abandoned|"
    r"forwent|forewent|forsook|halted|canceled|cancelled|dropped|aborted|shelved|scrapped|"
    r"called\s+off|terminated|withdrew|suspended)\s+"
    r"(?:(?:a|an|the|this)\s+)?(?:[\w-]+\s+){0,2}(?:pooled|combined|integrated|joint|pooling|combining)\b"
    r"|(?:but|and|yet|however)\s+(?:we\s+)?(?:decided\s+against|opted\s+against|elected\s+against|"
    r"rejected|abandoned|declined|forwent|forewent|called\s+off|shelved|scrapped)\s+"
    r"(?:it|pooling|combining|(?:a|the|that|this)\s+(?:pooled|combined|integrated)\s+(?:analys(?:is|es)|approach))\b"
    r"|proposed\s+(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,3}(?:analys(?:is|es)|study)\b"
    r")",
    re.IGNORECASE,
)

# Guard preventing a pooling subject noun phrase from skipping across finite clause boundaries or
# another finite verb to grab an unrelated downstream verb (e.g. "was called off because investigators found").
_POOLING_SUBJECT_GAP = (
    r"(?:(?![.;\n]|\b(?:because|since|although|though|whereas|while|but|yet|if|unless|"
    r"whether|when|after|before|which|that|who|was|were|is|are|has|have|had|did|do|does|"
    r"not|never|no|without|neither|nor|would|could|should|might)\b).){0,95}"
)

# Positive execution/reporting predicates confirming that pooling actually occurred in an abstract
# clause (preventing bare noun phrases like "The pooled analysis of NCT1 and NCT2 was <unknown verb>"
# or "We discussed a pooled analysis of NCT1 and NCT2" from establishing pooled contribution).
_AFFIRMATIVE_POOLING_EXECUTION_RE = re.compile(
    r"\b(?:"
    r"(?:we|here(?:in)?\s+we|this\s+(?:study|paper|report|article|publication|manuscript|analysis)|"
    r"authors?|investigators?)\s+"
    r"(?:(?:also|then|subsequently|first|prospectively|retrospectively|further)\s+)?"
    r"(?:pooled|combined|integrated|merged)\b"
    r"|(?:were|have\s+been)\s+"
    r"(?:(?:jointly|prospectively|retrospectively|subsequently)\s+)?"
    r"(?:pooled|combined|integrated|merged|analy[sz]ed\s+together)\b"
    r"|(?:here(?:in)?\b|in\s+(?:this|the\s+(?:present|current))\s+(?:study|paper|report|article|publication|manuscript|analysis)\b)[^.;\n]{0,85}\b"
    r"(?:is|are)\s+(?:(?:jointly|prospectively|retrospectively|subsequently)\s+)?"
    r"(?:pooled|combined|integrated|merged|analy[sz]ed\s+together)\b"
    r"|\b(?:is|are)\s+(?:(?:jointly|prospectively|retrospectively|subsequently)\s+)?"
    r"(?:pooled|combined|integrated|merged|analy[sz]ed\s+together)\b[^.;\n]{0,65}\b"
    r"(?:here(?:in)?|in\s+(?:this|the\s+(?:present|current))\s+(?:study|paper|report|article|publication|manuscript|analysis))\b"
    r"|(?:we|here(?:in)?\s+we|this\s+(?:study|paper|report|article|publication|manuscript))\s+"
    r"(?:(?:also|then|prospectively|retrospectively)\s+)?"
    r"(?:(?:conducted|performed|completed|undertook|carried\s+out|report(?:s|ed)?(?:\s+on)?|"
    r"present|presents|presented|provide|provides|provided|"
    r"evaluated|assessed|analy[sz]ed|examined|did)\s+"
    r"(?:(?:a|an|the|this|our)\s+)?(?:(?:pre[- ]?specified|planned|pre[- ]?planned|prespecified|"
    r"post[- ]?hoc|exploratory|final|updated|efficacy|safety|primary|secondary|phase\s+[1234iv]+)\s+){0,3}"
    r"(?:(?:pooled|combined|integrated|joint)\b|"
    r"(?:(?:data|results|outcomes|efficacy|safety)\s+(?:from|of|across)\s+)?"
    r"(?:two|three|four|multiple|both)\s+(?:[\w,-]+\s+){0,6}(?:trials|studies)\b)"
    r"|(?:describe|describes|described)\s+"
    r"(?:(?:the|these|our|final|updated|primary|secondary|efficacy|safety)\s+){0,3}"
    r"(?:(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,2}(?:results?|outcomes?|findings|data|efficacy|safety)|"
    r"(?:results?|outcomes?|findings|data|efficacy|safety)\s+(?:of|from)\s+"
    r"(?:(?:a|an|the|this|our)\s+)?(?:[\w-]+\s+){0,2}(?:pooled|combined|integrated))\b)"
    r"|(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,4}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|efficacy|safety|population|cohort)"
    + _POOLING_SUBJECT_GAP
    + r"\b(?:was|were|is|are|has\s+been|have\s+been)\s+"
    r"(?:(?:prospectively|retrospectively|successfully)\s+)?"
    r"(?:conducted|performed|completed|undertaken|carried\s+out|done|executed|reported|"
    r"presented|evaluated|assessed|included|analy[sz]ed)\b"
    r"|(?:(?:pooled|combined|integrated|joint)\s+(?:[\w-]+\s+){0,4}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|efficacy|safety|population|cohort)|"
    r"(?:results|outcomes|findings|data|efficacy|safety)\s+(?:from|of|across)\s+"
    r"(?:(?:the|two|three|four|multiple|both)\s+)?(?:[\w,-]+\s+){0,8}(?:trials|studies)|"
    r"(?:both|all\s+(?:two|three|four)|two|three|four|the\s+(?:two|three|four))\s+"
    r"(?:[\w,-]+\s+){0,5}(?:trials|studies))"
    + _POOLING_SUBJECT_GAP
    + r"\b(?:included|enrolled|enroled|randomi[sz]ed|comprised|evaluated|assessed|demonstrated|"
    r"showed|revealed|found|confirmed|indicated|met|achieved|improved|reduced|increased|"
    r"yielded|contributed|compared|provided|were\s+(?:enrolled|randomi[sz]ed|included|evaluated|assessed|compared))\b"
    r"|NCT\d{8}\b[^.;\n]{0,40}\bNCT\d{8}\b[^.;\n]{0,30}\b"
    r"contributed\s+(?:[\w-]+\s+){0,3}(?:data|results|outcomes|patients|participants)\b"
    r"|in\s+(?:a|an|the|this|our)\s+"
    r"(?:(?:pre[- ]?specified|planned|pre[- ]?planned|prespecified|post[- ]?hoc|final|updated|"
    r"efficacy|safety|phase\s+[1234iv]+)\s+){0,3}"
    r"(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|study|report|evaluation|assessment)\b"
    r"(?:(?![.;\n]|\b(?:because|since|although|though|whereas|while|but|yet|if|unless|whether|not|never|no|without|would|could|should|might)\b).){0,120}\b"
    r"(?:included|enrolled|enroled|randomi[sz]ed|evaluated|assessed|demonstrated|showed|revealed|"
    r"found|confirmed|indicated|met|achieved|improved|reduced|increased|yielded|compared|"
    r"was\s+(?:superior|non[- ]?inferior|associated|higher|lower|greater)|"
    r"were\s+(?:enrolled|randomi[sz]ed|assigned|allocated|treated|evaluated|assessed|improved|reduced|similar))\b"
    r"|was\s+(?:superior|non[- ]?inferior|associated|higher|lower|greater|similar|comparable|consistent|maintained|sustained|improved|reduced|observed)"
    r"[^.;\n]{0,220}\b(?:across|in)\s+(?:both|all|two|three|four|the\s+(?:two|three|four))\s+(?:[\w,-]+\s+){0,4}(?:trials|studies)\b"
    r"|composite\b[^.;\n]{0,60}\b(?:trial|study)\b"
    r")",
    re.IGNORECASE,
)

# Explicit pooling/combining terms whose non-executed finite usage in the abstract must prevent
# title cues or implicit contributor fallback from re-admitting rejected pooling evidence.
_EXPLICIT_POOLING_TERM_RE = re.compile(
    r"\b(?:pool(?:ed|ing)?|combin(?:ed|ing)|integrat(?:ed|ing)|merged|merging|"
    r"joint\s+(?:analys(?:is|es)|study|report|evaluation|assessment))\b",
    re.IGNORECASE,
)

# Structured abstract objective/aim infinitive header (not a finite rejection of pooling).
_OBJECTIVE_INFINITIVE_HEADER_RE = re.compile(
    r"^\s*(?:(?:background|objective|objectives|aim|aims|purpose)\s*:\s*)?"
    r"to\s+(?:evaluate|assess|examine|investigate|determine|compare|report|present|describe|"
    r"summarize|analy[sz]e|confirm|characteri[sz]e)\b",
    re.IGNORECASE,
)

# Canonical specific clinical endpoints and their parent broad domains, used to compare
# specific endpoint identity before falling back to broad domain comparisons when evaluating
# separate-reporting statements (e.g. pooled OS vs separate PFS stays eligible, while pooled
# overall survival vs separate OS routes to adjudication).
_SPECIFIC_ENDPOINT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "overall_survival",
        "efficacy",
        re.compile(r"(?i:\boverall\s+survival\b)|(?-i:\bOS\b)"),
    ),
    (
        "progression_free_survival",
        "efficacy",
        re.compile(r"(?i:\bprogression[- ]free\s+survival\b)|(?-i:\bPFS\b)"),
    ),
    (
        "disease_free_survival",
        "efficacy",
        re.compile(
            r"(?i:\b(?:disease|recurrence|relapse|event)[- ]free\s+survival\b)|(?-i:\b(?:DFS|RFS|EFS)\b)"
        ),
    ),
    (
        "response_rate",
        "efficacy",
        re.compile(
            r"(?i:\b(?:(?:objective|overall|complete|partial|pathologic(?:al)?|clinical)\s+)?response\s+rates?\b"
            r"|\b(?:objective|complete|partial|pathologic(?:al)?)\s+response\b"
            r"|\bremission(?:\s+rates?)?\b)|(?-i:\b(?:ORR|pCR)\b)"
        ),
    ),
    (
        "duration_of_response",
        "efficacy",
        re.compile(r"(?i:\bduration\s+of\s+response\b)|(?-i:\b(?:DoR|DOR)\b)"),
    ),
    (
        "time_to_progression",
        "efficacy",
        re.compile(r"(?i:\btime\s+to\s+progression\b)|(?-i:\bTTP\b)"),
    ),
    (
        "mortality",
        "efficacy",
        re.compile(r"\b(?:all[- ]cause\s+|cardiovascular\s+)?mortality\b", re.IGNORECASE),
    ),
    (
        "hospitalization",
        "efficacy",
        re.compile(r"\bhospitali[sz]ations?\b", re.IGNORECASE),
    ),
    (
        "exacerbation",
        "efficacy",
        re.compile(r"\bexacerbations?\b", re.IGNORECASE),
    ),
    (
        "adverse_events",
        "safety",
        re.compile(
            r"(?i:\b(?:serious\s+|treatment[- ]emergent\s+)?adverse\s+(?:events?|effects?|reactions?)\b"
            r"|\btoxicit(?:y|ies)\b)|(?-i:\b(?:AEs?|SAEs?|TEAEs?)\b)"
        ),
    ),
    (
        "quality_of_life",
        "secondary_domain",
        re.compile(
            r"(?i:\bquality[- ]of[- ]life\b|\bpatient[- ]reported\s+outcomes?\b)|(?-i:\b(?:QoL|HRQoL|PROs?)\b)"
        ),
    ),
    (
        "pharmacokinetics",
        "secondary_domain",
        re.compile(r"(?i:\bpharmacokinetics?\b|\bpharmacodynamics?\b)|(?-i:\b(?:PK|PD)\b)"),
    ),
    (
        "biomarker",
        "secondary_domain",
        re.compile(r"\b(?:biomarkers?|immunogenicity)\b", re.IGNORECASE),
    ),
)

_ENDPOINT_TO_DOMAIN: dict[str, str] = {ep: domain for ep, domain, _ in _SPECIFIC_ENDPOINT_PATTERNS}

# Broad outcome-domain tags used when a statement names a domain rather than a specific endpoint
# (e.g. "Safety results were reported separately by trial" vs "We pooled efficacy data...").
_OUTCOME_DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "efficacy",
        re.compile(
            r"\b(?:efficacy|effectiveness|primary\s+(?:endpoint|outcome|efficacy)|"
            r"clinical\s+(?:benefit|response))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safety",
        re.compile(
            r"\b(?:safety|tolerability|harm|harms|side\s+effects?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secondary_domain",
        re.compile(
            r"\b(?:patient[- ]reported|exploratory\s+(?:endpoints?|outcomes?)|"
            r"secondary\s+(?:endpoints?|outcomes?|results?|analyses?))\b",
            re.IGNORECASE,
        ),
    ),
)

# Local negation or irrealis cues immediately governing a pooling predicate.
_LOCAL_POOLING_NEGATION_OR_IRREALIS_RE = re.compile(
    r"\b(?:never|not|no|without|neither|nor|cannot|can't|couldn't|didn't|don't|doesn't|"
    r"haven't|hasn't|hadn't|weren't|wasn't|unable\s+to|failed\s+to|refrain(?:ed|s)?\s+from|"
    r"avoid(?:ed|s)?|declin(?:ed|es)?\s+to|instead\s+of|rather\s+than|"
    r"considered|contemplated|proposed|discussed|explored|weighed|"
    r"abandoned|canceled|cancelled|halted|stopped|dropped|aborted|rejected|"
    r"if|unless|whether|would|could|might|should)\b",
    re.IGNORECASE,
)

# Explicit single-trial reporting disclaimer when multiple trials are mentioned or co-registered
# (e.g., "here we report results from the first trial").
_SINGLE_TRIAL_ONLY_REPORT_RE = re.compile(
    r"\b(?:here(?:in)?\s+we\s+|this\s+(?:report|paper|article|publication|manuscript)\s+)"
    r"(?:report|reports|present|presents|describe|describes)\s+"
    r"(?:(?:the\s+)?(?:results|data|outcomes|findings)\s+)?"
    r"(?:from|of|for)\s+(?:only\s+)?(?:the\s+)?(?:first|second|initial|single|one)\s+(?:trial|study)\b",
    re.IGNORECASE,
)

# Clause splitter separating affirmative pooling clauses from comparator/contrastive clauses
# inside the same sentence (e.g., "We pooled efficacy data from NCT2 and NCT3, then compared
# pooled outcomes with NCT1", "We pooled efficacy data from NCT2 and NCT3 and benchmarked them
# against the published results of NCT1", or "Compared with NCT1, we pooled efficacy data...").
_POOLING_ROLE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?(?:then\s+)?|(?:\s+and\s+)?\s+then\s+)"
    r"(?=(?:also\s+)?(?:compared|comparing|contrasted|contrasting|benchmarked|benchmarking|"
    r"matched\s+(?:(?:[\w'-]+\s+){0,4})?(?:to|with|against)|"
    r"versus|vs\.?|unlike|against|while|whereas|but|except|excluding|omitting|although|"
    r"however(?!\s*,\s*(?:was|were|is|are|has|have|had|did|do|does|could|would|should|may|might|proved|deemed|never)\b)|"
    r"rather\s+than|instead\s+of|relative\s+to|in\s+contrast\s+(?:with|to)|"
    r"for\s+comparison\s+(?:with|to|against))\b)"
    r"|\s+and\s+(?=(?:also\s+)?(?:compared|comparing|contrasted|contrasting|"
    r"benchmarked|benchmarking|matched\s+(?:(?:[\w'-]+\s+){0,4})?(?:to|with|against)|"
    r"evaluated\s+(?:(?:[\w'-]+\s+){0,4})?against|"
    r"made\s+(?:a\s+)?(?:separate\s+)?comparison)\b)"
    r"|,\s+(?=(?:then\s+|we\s+then\s+|we\s+(?:also\s+)?(?:compared|contrasted|benchmarked|"
    r"made\s+(?:a\s+)?(?:separate\s+)?comparison)|and\s+(?:compared|contrasted|benchmarked)|"
    r"(?:and|but)\s+(?:[\w-]+\s+){0,5}(?:results?|outcomes?|endpoints?|findings|data|analyses?|"
    r"efficacy|safety|survival|mortality|response(?:\s+rates?)?|(?-i:(?:OS|PFS|DFS|RFS|EFS|ORR|TTP|QoL|PK|PD|AEs?|SAEs?)))\s+"
    r"(?:are|were|was|is|have\s+been|has\s+been)\b)\b)"
    r"|\s+(?=(?:benchmarked\s+(?:(?:[\w'-]+\s+){0,4})?against|"
    r"for\s+comparison\s+(?:with|to|against)|in\s+contrast\s+(?:with|to)|relative\s+to|"
    r"rather\s+than|instead\s+of|unlike|excluding|omitting|except\s+(?:for\s+)?)\b)",
    re.IGNORECASE,
)

_LEADING_COMPARATOR_CLAUSE_RE = re.compile(
    r"^((?:compared\s+(?:with|to|against)|in\s+contrast\s+(?:with|to)|unlike|"
    r"relative\s+to|benchmarked\s+(?:(?:[\w'-]+\s+){0,4})?against|"
    r"(?:although|while|whereas)\s+(?:[\w-]+\s+){0,5}(?:results?|outcomes?|endpoints?|findings|data|analyses?|"
    r"efficacy|safety|survival|mortality|response(?:\s+rates?)?|(?-i:(?:OS|PFS|DFS|RFS|EFS|ORR|TTP|QoL|PK|PD|AEs?|SAEs?)))\s+"
    r"(?:are|were|was|is|have\s+been|has\s+been)\s+(?:presented|reported|analy[sz]ed|evaluated|described|kept)\s+"
    r"(?:separately|individually|independently|unpooled))\b[^,.;\n]{0,120}),\s+(.+)$",
    re.IGNORECASE,
)

_COMPARATOR_CLAUSE_START_RE = re.compile(
    r"^\s*(?:(?:and\s+)?(?:then\s+)?(?:we\s+)?(?:also\s+)?(?:compared|comparing|contrasted|contrasting|"
    r"benchmarked|benchmarking|matched\s+(?:(?:[\w'-]+\s+){0,4})?(?:to|with|against)|"
    r"evaluated\s+(?:(?:[\w'-]+\s+){0,4})?against|made\s+(?:a\s+)?(?:separate\s+)?comparison)|"
    r"for\s+comparison|versus|vs\.?|unlike|in\s+contrast\s+(?:with|to)|"
    r"relative\s+to|rather\s+than|instead\s+of|except|excluding|omitting)\b",
    re.IGNORECASE,
)

_PAREN_SEGMENT_RE = re.compile(r"(?:\(([^()\n]{1,220})\)|\[([^\]\[\n]{1,220})\])")

_PAREN_NON_CONTRIBUTOR_CUE_RE = re.compile(
    r"\b(?:external|historical|comparator|comparison|benchmark(?:ed|ing)?|reference|"
    r"(?:external|historical|reference|benchmark)\s+controls?|controls?\s*[:=]|"
    r"prior|previous|earlier|preceding|parent|original|separate|companion|follow[- ]?up|"
    r"compared|comparing|contrasted|versus|vs\.?|unlike|relative\s+to|"
    r"matched\s+(?:(?:[\w'-]+\s+){0,4})?(?:to|with|against)|"
    r"excluding|excluded|omitting|omitted|not\s+(?:included|pooled|reported|contributing)|"
    r"published\s+(?:results?|outcomes?|data|interim)|for\s+comparison|see|cf\.?)\b",
    re.IGNORECASE,
)

# Intra-trial pooling across patient strata, subgroups, cohorts, arms, or centers within one study
# (must NOT be misread as multi-trial pooling across distinct NCTs).
_SINGLE_TRIAL_STRATA_POOLING_RE = re.compile(
    r"\b(?:"
    r"(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,3}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|efficacy|safety|population|cohort)\s+"
    r"(?:across|of|from)\s+(?:(?:all|both|the|patient|participant|subject|biomarker|risk|"
    r"age|sex|dose|treatment|geographic|regional|clinical|histologic|molecular|baseline|study)\s+){0,3}"
    r"(?:strata|stratum|subgroups?|subpopulations?|subcohorts?|cohorts?|arms?|groups?|"
    r"regimens?|doses?|centers?|centres?|sites?|regions?|countries)"
    r"|(?:we\s+)?(?:pooled|combined)\s+(?:data|results|outcomes|efficacy|safety|patients|participants)\s+"
    r"(?:across|from|of)\s+(?:(?:all|both|the|patient|participant|biomarker|risk|age|dose|treatment|study)\s+){0,3}"
    r"(?:strata|stratum|subgroups?|subpopulations?|subcohorts?|cohorts?|arms?|groups?|"
    r"regimens?|doses?|centers?|centres?|sites?|regions?|countries)"
    r")\b",
    re.IGNORECASE,
)

# Affirmative evidence that multiple/pooled trials contributed results to THIS publication
# (bare co-registration in a Trial registration footer alone and intra-trial strata pooling do NOT satisfy this).
_MULTI_TRIAL_RESULTS_EVIDENCE_RE = re.compile(
    r"\b(?:"
    r"(?:pooled|combined|integrated)\s+"
    r"(?:(?:phase\s+[1234iv]+|randomi[sz]ed|efficacy|safety|overall|progression[- ]free|"
    r"disease[- ]free|recurrence[- ]free|relapse[- ]free|event[- ]free|objective|complete|"
    r"survival|mortality|response|rate|rates|adverse|event|events|(?-i:OS|PFS|DFS|RFS|EFS|ORR|TTP))\s+){0,4}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|endpoints?|findings|efficacy|safety|population|cohort|"
    r"survival|mortality|response(?:\s+rates?)?|remission|(?-i:OS|PFS|DFS|RFS|EFS|ORR|TTP))\s+"
    r"(?:of|from|across)\s+(?:(?:the|two|three|four|multiple|both|all)\s+)?(?:[\w,-]+\s+){0,6}"
    r"(?:trials|studies|NCT\d{8})"
    r"|(?:we|here(?:in)?\s+we)\s+(?:pooled|combined|integrated)\s+"
    r"(?:(?:the|all|both|our)\s+)?"
    r"(?:(?:(?:[\w()-]+\s+){0,8})?(?:from|of|across)\s+)?"
    r"(?:(?:only|solely|exclusively)\s+)?(?:(?:from|of|across)\s+)?"
    r"(?:(?:two|three|four|multiple|both|all)\s+(?:[\w,-]+\s+){0,6}(?:trials|studies)|"
    r"NCT\d{8}\b[^.;\n]{0,40}\bNCT\d{8}\b)"
    r"|(?:we|here(?:in)?\s+we)\s+(?:did|conducted|performed|report(?:ed)?\s+on|present(?:ed)?)\s+"
    r"(?:(?:data|results|outcomes|efficacy)\s+(?:from|of|across)\s+)?"
    r"(?:two|three|four|multiple|both)\s+(?:[\w,-]+\s+){0,6}(?:trials|studies)"
    r"|(?:results|outcomes|findings|data|efficacy|safety)\s+(?:from|of|across)\s+"
    r"(?:(?:the|two|three|four|multiple|both)\s+)?(?:[\w,-]+\s+){0,8}(?:trials|studies)"
    r"|(?:both|all\s+(?:two|three|four))\s+(?:[\w-]+\s+){0,3}(?:trials|studies)\s+"
    r"(?:were|enrolled|randomi[sz]ed|included|evaluated|assessed|met|achieved|showed|demonstrated|contributed)"
    r"|NCT\d{8}\b[^.;\n]{0,40}\bNCT\d{8}\b[^.;\n]{0,30}\b"
    r"(?:(?:were|are|have\s+been)\s+(?:jointly\s+)?(?:pooled|combined|integrated|merged|analy[sz]ed\s+together)|"
    r"contributed\s+(?:[\w-]+\s+){0,3}(?:data|results|outcomes|patients|participants))"
    r"|composite\b[^.;\n]{0,60}\b(?:trial|study)"
    r")\b",
    re.IGNORECASE,
)

# Plural trial/study reference used to confirm that a title-level "Pooled Analysis" actually spans
# multiple trials rather than pooling patient strata inside one trial.
_PLURAL_TRIALS_CUE_RE = re.compile(
    r"\b(?:two|three|four|multiple|both|these)\s+(?:[\w,-]+\s+){0,6}(?:trials|studies)\b|"
    r"\bcomposite\b[^.;\n]{0,60}\b(?:trial|study)\b|"
    r"\b(?:pooled|combined|integrated)\s+(?:[\w-]+\s+){0,4}"
    r"(?:analys(?:is|es)|data|results?|outcomes?|endpoints?|efficacy|safety|survival|mortality|"
    r"response(?:\s+rates?)?|(?-i:OS|PFS|DFS|RFS|EFS|ORR|TTP))\s+"
    r"(?:from|of|across)\s+[^.;\n]{0,40}\bNCT\d{8}\b[^.;\n]{0,30}\bNCT\d{8}\b",
    re.IGNORECASE,
)

_MULTI_TRIAL_TITLE_RE = re.compile(
    r"\b(?:two|three|four|multiple|pooled|integrated|combined)\s+(?:[\w,-]+\s+){0,7}(?:trials|studies)\b",
    re.IGNORECASE,
)

_TRIAL_COUNT_WORDS: dict[str, int] = {
    "two": 2,
    "2": 2,
    "both": 2,
    "three": 3,
    "3": 3,
    "four": 4,
    "4": 4,
}

_STATED_MULTI_TRIAL_COUNT_RE = re.compile(
    r"\b(two|three|four|both|2|3|4)\s+(?:[\w,-]+\s+){0,5}(?:trials|studies)\b",
    re.IGNORECASE,
)

_EXCLUDED_OPT_ADV_PAT = r"(?:(?:[a-z]+ly|also|ever|still|actually)\s+){0,2}"

# Sentences explicitly excluding a specific NCT from contributing to or appearing in THIS report.
_EXCLUDED_NCT_PREDICATE_RE = (
    r"(?:"
    r"(?:(?:did|do|does|could|would|should|will)\s+not\s+"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:contribute|provide|supply|furnish|yield|participate|enter|appear|report|present|include|pool)"
    r"|never\s+"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:contributed|provided|supplied|furnished|yielded|participated|entered|appeared|reported|presented|included|pooled))"
    r"|(?:failed|unable)\s+to\s+(?:contribute|provide|supply|participate|enroll|enrol)"
    r"|(?:contributed|provided|supplied|yielded|enrolled|enroled)\s+(?:no|zero|0)\s+"
    r"(?:(?:available|evaluable|reportable|efficacy|safety|clinical|outcome|overall|progression[- ]free|"
    r"disease[- ]free|survival|primary|secondary|quality[- ]of[- ]life|biomarker)\s+){0,4}"
    r"(?:data|patients?|participants?|subjects?|results?|outcomes?|cases?|events?|observations?|findings|endpoints?)"
    r"|(?:has|have|had)\s+(?:(?:not|never)\s+(?:yet\s+)?"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:contributed|reported|matured|completed)|"
    r"(?:no|zero)\s+(?:(?:available|evaluable|reportable|efficacy|safety|clinical|overall|survival)\s+){0,4}"
    r"(?:data|patients?|participants?|results?|outcomes?|findings|endpoints?))"
    r"|(?:lacks?|lacked)\s+(?:(?:available|evaluable|reportable|efficacy|safety|clinical)\s+){0,2}"
    r"(?:data|results?|outcomes?|findings)"
    r"|(?:are|is|was|were|will|remain|remains|remained|have|has)\s+(?:still\s+)?"
    r"(?:(?:not|never)\s+(?:yet\s+)?(?:be\s+|been\s+)?"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:reported|presented|included|analy[sz]ed|evaluated|evaluable|"
    r"shown|described|covered|available|mature|matured|complete|completed|pooled|combined|integrated|"
    r"incorporated|used|contributing|part\s+of)"
    r"(?:\s+(?:here|yet|in\s+this\s+(?:report|paper|article|publication|manuscript|study|analysis)|"
    r"in\s+the\s+(?:pooled\s+|combined\s+|integrated\s+)?(?:analysis|report|dataset|cohort)))?|"
    r"(?:unavailable|unreported|missing|absent|pending|forthcoming|recruiting|enrolling|enroling|"
    r"ongoing(?:\s+(?:without\s+(?:results|outcomes|data)|with\s+no\s+(?:results|outcomes|data)|"
    r"and\s+not\s+(?:yet\s+)?(?:completed|reported)))?)(?:\s+(?:here|yet|at\s+this\s+time|"
    r"for\s+this\s+(?:report|paper|article|publication|manuscript|analysis)|"
    r"in\s+this\s+(?:report|paper|article|publication|manuscript|study|analysis)))?|"
    r"(?:be\s+|been\s+)?"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:excluded|omitted|removed|withheld|dropped|withdrawn|left\s+out)\s+from\s+"
    r"(?:this\s+(?:report|paper|article|publication|manuscript|study|analysis)|"
    r"the\s+(?:pooled\s+|combined\s+|integrated\s+)?(?:analysis|report|dataset|cohort)|here)|"
    r"(?:be\s+|been\s+)?(?:reported|published|presented|described|analy[sz]ed)\s+"
    r"(?:separately|elsewhere|in\s+(?:another|a\s+separate|a\s+future|a\s+subsequent|a\s+later|a\s+companion)\s+"
    r"(?:publication|report|paper|article|manuscript|study))|"
    r"(?:be\s+|been\s+)?(?:reserved|deferred|planned|scheduled|slated|postponed|pending|ongoing)\s+"
    r"(?:for\s+(?:another|a\s+separate|a\s+future|a\s+subsequent|a\s+later|a\s+companion)\s+"
    r"(?:publication|report|paper|article|manuscript|study)|and\s+not\s+(?:reported|presented|included|pooled)))|"
    r"(?:not|never)\s+(?:yet\s+)?"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:reported|presented|included|analy[sz]ed|pooled|combined|contributing|available)\s+"
    r"(?:here|in\s+this\s+(?:report|paper|article|publication|manuscript|study|analysis)|"
    r"in\s+the\s+(?:pooled\s+|combined\s+)?analysis)"
    r")"
)

_EXCLUDED_FROM_REPORT_AFTER_NCT_RE = re.compile(
    r"\b(NCT\d{8})\b[^.;\n]{0,65}\b" + _EXCLUDED_NCT_PREDICATE_RE + r"\b",
    re.IGNORECASE,
)

_EXCLUDED_FROM_REPORT_BEFORE_NCT_RE = re.compile(
    r"\b(?:(?:we\s+(?:(?:did|do)\s+not|never)|(?:did|do)\s+not|not|never)\s+"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:report(?:ed)?|present(?:ed)?|includ(?:e|ed)|analy[sz](?:e|ed)|pool(?:ed)?|"
    r"combin(?:e|ed)|integrat(?:e|ed)|incorporat(?:e|ed)|us(?:e|ed))|"
    r"(?:excluding|omitting|without|except(?:\s+for)?)\s+"
    r"(?:(?:any\s+)?(?:results|data|outcomes|findings|patients|participants)\s+(?:from|for|of)\s+)?|"
    r"(?:no|zero)\s+(?:(?:available|evaluable|efficacy|safety|overall|survival)\s+){0,3}"
    r"(?:results|data|outcomes|findings|patients|participants)\s+"
    r"(?:(?:are|is|were|was|remain|remains)\s+(?:yet\s+)?available\s+)?(?:from|for|of)\s+|"
    r"(?:results|data|outcomes|findings)\s+(?:are|is|were|was|remain|remains)\s+(?:still\s+)?"
    r"(?:unavailable|unreported|missing|not\s+(?:yet\s+)?available|pending|forthcoming)\s+(?:for|from|of)\s+)"
    r"[^.;\n]{0,55}\b(NCT\d{8})\b",
    re.IGNORECASE,
)

# Quantifier-negated subjects naming a trial followed by a positive contribution/inclusion verb
# (e.g. "None of the participants in NCT00000001 contributed any outcomes to this analysis",
# "None of NCT00000001's participants contributed outcomes", "No NCT00000001 patients entered
# this analysis", "No patients from NCT00000001 were included in the pooled analysis").
_QUANTIFIER_NEGATED_NCT_CONTRIB_RE = re.compile(
    r"\b(?:"
    r"(?:(?:none|zero|0)\s+of\s+(?:the\s+)?(?:[\w-]+\s+){0,3}"
    r"(?:participants?|patients?|subjects?|adults?|children|women|men|individuals?|"
    r"cases?|events?|observations?|outcomes?|results?|data|findings|endpoints?)"
    r"|(?:no|zero|0|not\s+a\s+single)\s+(?:[\w-]+\s+){0,3}"
    r"(?:participants?|patients?|subjects?|adults?|children|women|men|individuals?|"
    r"cases?|events?|observations?|outcomes?|results?|data|findings|endpoints?)"
    r"|neither\s+(?:[\w-]+\s+){1,2}nor\s+(?:[\w-]+\s+){0,2}"
    r"(?:participants?|patients?|subjects?|cases?|events?|outcomes?|results?|data|findings|endpoints?))"
    r"\s+(?:(?:enrolled|randomi[sz]ed|treated|included|followed|recruited)\s+)?"
    r"(?:in|from|of|for)\s+(?:(?:the\s+)?(?:trial|study|clinicaltrials?\.gov)\s+)?\(?(NCT\d{8})\)?"
    r"|(?:none|zero|0)\s+of\s+\(?(NCT\d{8})\)?(?:'s|’s)\s+(?:[\w-]+\s+){0,3}"
    r"(?:participants?|patients?|subjects?|outcomes?|results?|data|findings|endpoints?|cases?|events?)"
    r"|(?:no|zero|0|not\s+a\s+single)\s+\(?(NCT\d{8})\)?\s+(?:[\w-]+\s+){0,2}"
    r"(?:participants?|patients?|subjects?|outcomes?|results?|data|findings|endpoints?|cases?|events?)"
    r")"
    r"[^.;\n]{0,75}\b(?:"
    r"contributed|provided|supplied|furnished|yielded|entered|participated|"
    r"(?:was|were|is|are|have\s+been|has\s+been)\s+"
    + _EXCLUDED_OPT_ADV_PAT
    + r"(?:included|pooled|combined|integrated|incorporated|analy[sz]ed|evaluated|evaluable|"
    r"reported|presented|used|counted)"
    r")\b",
    re.IGNORECASE,
)

# Clauses that scope a non-contribution statement strictly to a separate/ancillary/prior
# analysis or publication rather than denying contribution to the current pooled report.
_NON_CURRENT_ANALYSIS_TARGET_RE = re.compile(
    r"\b(?:"
    r"(?:to|in|for|into|of)\s+(?:a|an|the|any)\s+"
    r"(?:(?:separate|ancillary|secondary|exploratory|sensitivity|companion|subsequent|"
    r"future|later|prior|previous|earlier|preceding|original|initial|preliminary|interim|"
    r"open[- ]label|long[- ]term|extension|biomarker|pharmacokinetic|pharmacodynamic|"
    r"translational|imaging|correlative|genomic|post[- ]hoc|subgroup|subset)\s+){1,3}"
    r"(?:analys(?:is|es)|substudy|sub-study|study|trial|report|paper|article|publication|manuscript|extension|cohort|dataset)"
    r"|(?:in|by|within)\s+(?:(?:the|their|each|a|an)\s+)?"
    r"(?:(?:original|initial|primary|prior|previous|earlier|preceding|parent|separate|companion)\s+){1,2}"
    r"(?:(?:trial|study|interim)\s+)?(?:publications?|reports?|papers?|articles?|manuscripts?)"
    r"|(?:previously|originally|initially|formerly|earlier)\s+(?:published|reported|presented|conducted|performed)"
    r")\b",
    re.IGNORECASE,
)

_CURRENT_ANALYSIS_TARGET_RE = re.compile(
    r"\b(?:here|herein|"
    r"(?:to|in|for|into|of)\s+(?:this|the\s+(?:present|current|main|primary)?\s*(?:pooled|combined|integrated)?)\s*"
    r"(?:analys(?:is|es)|report|paper|article|publication|manuscript|pool|dataset))\b",
    re.IGNORECASE,
)

_DEFERRED_ELSEWHERE_EXCLUSION_RE = re.compile(
    r"\b(?:reported|published|presented|described|analy[sz]ed|reserved|deferred|planned|"
    r"scheduled|slated|postponed)\s+"
    r"(?:separately|elsewhere|"
    r"(?:for|in)\s+(?:another|a\s+separate|a\s+future|a\s+subsequent|a\s+later|a\s+companion)\s+"
    r"(?:publication|report|paper|article|manuscript|study))\b",
    re.IGNORECASE,
)

_NCT_LIST_PATTERN = r"\(?NCT\d{8}\)?(?:\s*(?:,|;|/|\band\b|&)\s*(?:\band\b\s*)?\(?NCT\d{8}\)?)*"

_REPORT_OUTCOME_NP_OPT = (
    r"(?:(?:the|primary|secondary|final|updated|clinical|efficacy|safety|survival|"
    r"outcome|patient|trial|study)\s+){0,3}"
    r"(?:results?|data|outcomes?|findings|endpoints?|efficacy|safety)\s+"
)

_ONLY_REPORTED_NCT_LIST_RE = re.compile(
    r"\b(?:"
    r"(?:here(?:in)?\s+(?:we\s+)?|"
    r"in\s+(?:this|the\s+(?:present|current))\s+(?:report|paper|article|publication|manuscript|study|analysis)\s+(?:we\s+)?|"
    r"(?:this|the\s+(?:present|current)|our)\s+(?:report|paper|article|publication|manuscript|study|analysis)\s+|"
    r"we\s+)"
    r"(?:report|reports|reported|present|presents|presented|include|includes|included|"
    r"analy[sz]e|analy[sz]es|analy[sz]ed|pool|pools|pooled|combine|combines|combined|"
    r"integrate|integrates|integrated|evaluate|evaluates|evaluated|assess|assesses|assessed|"
    r"examine|examines|examined)\s+"
    r"(?:" + _REPORT_OUTCOME_NP_OPT + r")?"
    r"(?:(?:(?:from|for|of|across)\s+)?(?:only|solely|exclusively)\s+(?:(?:from|for|of|across)\s+)?"
    r"(" + _NCT_LIST_PATTERN + r")"
    r"|(?:from|for|of|across)\s+(" + _NCT_LIST_PATTERN + r")\s+(?:only|alone)\b)"
    r"|(?:results?|data|outcomes?|findings|efficacy|safety)\s+"
    r"(?:are|is|were|was)\s+(?:available|reported|presented|analy[sz]ed|included|evaluated)\s+"
    r"(?:(?:only|solely|exclusively)\s+(?:for|from|of)\s+(" + _NCT_LIST_PATTERN + r")"
    r"|(?:for|from|of)\s+(" + _NCT_LIST_PATTERN + r")\s+(?:only|alone)\b)"
    r"|(?:restricted|limited|confined)\s+to\s+(?:(?:"
    + _REPORT_OUTCOME_NP_OPT
    + r")?(?:from|for|of)\s+)?"
    r"(" + _NCT_LIST_PATTERN + r")"
    r"|(?:only|solely|exclusively)\s+(?:(?:" + _REPORT_OUTCOME_NP_OPT + r")?(?:from|for|of)\s+)?"
    r"(" + _NCT_LIST_PATTERN + r")"
    r"[^.;\n]{0,45}\b(?:is|are|was|were|contributed|supplied|provided|yielded)\s+"
    r"(?:reported|presented|included|analy[sz]ed|pooled|combined|data|results?|outcomes?|efficacy|safety)"
    r")",
    re.IGNORECASE,
)

# Prose clauses attributing analysis/outcomes/results directly to specific NCT(s) outside
# registration footers (used to prevent implicit fallback from admitting an unmentioned trial
# when the abstract restricts prose attribution to a proper subset of registered NCTs).
_PROSE_REPORTED_NCT_RE = re.compile(
    r"\b(?:"
    r"(?:here(?:in)?\s+(?:we\s+)?|"
    r"in\s+(?:this|the\s+(?:present|current))\s+(?:report|paper|article|publication|manuscript|study|analysis)\s+(?:we\s+)?|"
    r"(?:this|the\s+(?:present|current)|our)\s+(?:report|paper|article|publication|manuscript|study|analysis)\s+|"
    r"we\s+)"
    r"(?:report|reports|reported|present|presents|presented|analy[sz]e|analy[sz]es|analy[sz]ed|"
    r"evaluate|evaluates|evaluated|assess|assesses|assessed|examine|examines|examined)\s+"
    r"(?:" + _REPORT_OUTCOME_NP_OPT + r")?"
    r"(?:from|for|of)\s+(" + _NCT_LIST_PATTERN + r")"
    r"|(?:results?|data|outcomes?|findings|efficacy|safety)\s+(?:from|for|of)\s+"
    r"(" + _NCT_LIST_PATTERN + r")\s+"
    r"(?:are|is|were|was|showed|demonstrated|indicated|confirmed|revealed|met|achieved|improved|reduced)\b"
    r")",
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
    r"^\s*\)?\s*(?:"
    r"\(\s*(?:comparator|comparison(?:\s+(?:trial|study|cohort|group|arm))?|"
    r"external\s+(?:control|comparator)|historical\s+(?:control|comparator)|"
    r"reference(?:\s+(?:trial|study|cohort))?|prior\s+(?:trial|study)|previous\s+(?:trial|study)|"
    r"follow[- ]?up(?:\s+(?:study|trial))?|separate\s+(?:study|trial))\s*\)|"
    r",?\s*(?:an?\s+)?(?:external|historical|prior|previous|comparator|comparison|reference|"
    r"separate|future|planned|ongoing|subsequent|follow[- ]?up)\s+"
    r"(?:control|comparator|trial|study|cohort|arm|group|extension)\b|"
    r"(?:(?:was|were|is|are|will\s+be)\s+(?:(?:selected|used|utilized|chosen|employed|included|drawn|borrowed|cited|referenced)\s+)?|"
    r"(?:served|acted)\s+)?"
    r"(?:only\s+|solely\s+|strictly\s+)?(?:for|of|as)\s+(?:the\s+|our\s+|a\s+|an\s+)?"
    r"(?:(?:prior|previous|earlier|preceding|parent|original|historical|external|comparator|"
    r"comparison|reference|benchmark)\b|"
    r"(?:point|basis|source)\s+of\s+(?:comparison|reference|context)\b|"
    r"(?:(?:separate|future|planned|ongoing|subsequent|long[- ]term|open[- ]label|safety|companion)\s+){0,2}"
    r"(?:follow[- ]?up|extension|continuation|rollover|companion|separate)\s+(?:study|trial|cohort)\b)|"
    r"(?:is|was|will\s+be)?\s*(?:separately\s+registered|registered\s+separately)\b|"
    r"(?:supplied|provided|furnished|yielded|contributed|established|defined|set|gave)\s+"
    r"(?:(?:a|an|the|our)\s+)?(?:[\w-]+\s+){0,3}"
    r"(?:benchmark|reference|historical|external|comparator|comparison|control|placebo)\b)",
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


def _strip_short_paren_labels(text: str) -> str:
    """Strip short trial-acronym parenthetical labels such as ``(UK)`` or ``(reSURFACE 1)``."""
    return re.sub(r"\([^()\n]{1,35}\)", " ", text)


def _extract_clause_bound_ncts(clause_str: str) -> list[re.Match[str]]:
    """Return only NCT matches tightly bound to this registration header's identifier list.

    Prevents a single registration header (e.g. ``ClinicalTrials.gov NCT00000002``) from swallowing
    a later comparator or unrelated NCT in the same sentence.
    """
    matches = list(_NCT_RE.finditer(clause_str))
    if not matches:
        return []
    bound: list[re.Match[str]] = []
    first = matches[0]
    header_gap = clause_str[: first.start()]
    if _REG_HEADER_FORBIDDEN_RE.search(header_gap):
        return []
    # Reject a registration header that already closed a parenthetical before the first NCT
    # and then transitioned into unrelated prose.
    if ")" in header_gap and re.search(r"\)\s+[a-z]{3,}", header_gap, re.IGNORECASE):
        return []
    bound.append(first)
    prev = first
    for m in matches[1:]:
        between = clause_str[prev.end() : m.start()]
        if _REG_HEADER_FORBIDDEN_RE.search(between):
            break
        cleaned_between = _strip_short_paren_labels(between)
        if not _REG_LIST_BETWEEN_NCTS_ALLOWED_RE.match(cleaned_between):
            break
        bound.append(m)
        prev = m
    return bound


def _extract_registration_nct_groups(text: str) -> list[set[str]]:
    """Return per-clause sets of current-study NCT IDs bound together in one registration list."""
    groups: list[set[str]] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for clause in _REGISTRATION_CLAUSE_RE.finditer(sentence):
            prefix = sentence[: clause.start()]
            clause_str = clause.group(0)
            clause_ncts: set[str] = set()
            for m in _extract_clause_bound_ncts(clause_str):
                after_in_sentence = sentence[clause.start() + m.end() :]
                if _registration_clause_is_prior_context(
                    prefix, clause_str[: m.start()], after_in_sentence
                ):
                    continue
                clause_ncts.add(m.group(0).upper())
            if clause_ncts:
                groups.append(clause_ncts)
    return groups


def extract_registration_nct_ids(text: str) -> list[str]:
    """Return sorted unique NCT identifiers appearing in current-study trial-registration clauses.

    Excludes registration mentions whose enclosing sentence/clause explicitly refers to a prior,
    parent, external-control, separate follow-up, or comparator study.
    """
    found: set[str] = set()
    for grp in _extract_registration_nct_groups(text):
        found.update(grp)
    return sorted(found)


def _extract_self_identified_nct_groups(text: str) -> list[set[str]]:
    """Return per-parenthetical sets of NCT IDs affirmatively identifying the current reported trial(s)."""
    groups: list[set[str]] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for m in _SELF_ID_NCT_RE.finditer(sentence):
            paren_content = m.group(1)
            paren_offset = m.start(1)
            nct_matches = list(_NCT_RE.finditer(paren_content))
            if not nct_matches:
                continue
            # Reject parentheticals that themselves introduce a comparator/control/prior trial
            if _REG_HEADER_FORBIDDEN_RE.search(paren_content):
                continue
            prefix = sentence[: m.start()]
            after_paren = sentence[m.end() :]
            grp: set[str] = set()
            for nm in nct_matches:
                before_nct = sentence[m.start() : paren_offset + nm.start()]
                after_nct = paren_content[nm.end() :] + ")" + after_paren
                if _registration_clause_is_prior_context(prefix, before_nct, after_nct):
                    continue
                grp.add(nm.group(0).upper())
            if grp:
                groups.append(grp)
    return groups


def _extract_self_identified_nct_ids(text: str) -> list[str]:
    """Return NCT IDs affirmatively identifying the current reported trial(s) in appositive prose."""
    found: set[str] = set()
    for grp in _extract_self_identified_nct_groups(text):
        found.update(grp)
    return sorted(found)


_COORDINATED_NCT_FOLLOW_RE = re.compile(
    r"^\s*(?:,|;|/|\band\b|&)\s*(?:\band\b\s*)?\(?(NCT\d{8})\)?",
    re.IGNORECASE,
)

# Affirmative pooling/contribution predicate lead-in whose immediate argument list names
# contributing trials (e.g. "pooled efficacy data from NCT2 and NCT3",
# "pooled analysis of drug A versus placebo across NCT2 and NCT3",
# "pooled efficacy data from two randomized trials (NCT2 and NCT3)").
_POOLING_CONTRIB_LEAD_RE = re.compile(
    r"\b(?:"
    r"(?:pooled|combined|integrated|merged)\s+"
    r"(?:(?:(?!\b(?:from|of|across|in|with|versus|vs\.?|NCT\d{8})\b)[\w()-]+\s+){0,8})"
    r"(?:(?:of|for)\s+(?:[\w-]+\s+){1,5}?(?:(?:versus|vs\.?)\s+[\w-]+\s+)?(?:across|in|from)\s+|"
    r"(?:from|of|across|in)\s+)"
    r"|(?:pooling|combining|integrating|merging)\s+"
    r"(?:(?:the|all|both|efficacy|safety|patient[- ]?level|trial|study|outcomes?|results?|data|findings)\s+){0,5}"
    r"(?:(?:from|of|across|in)\s+)?"
    r"|(?:pooled|combined|integrated|merged)\s+"
    r"|(?:outcomes?|results?|data|findings|efficacy|safety)\s+(?:from|of|across)\s+"
    r")"
    r"(?:(?:only|solely|exclusively)\s+)?"
    r"(?:(?:the|these|both|all|two|three|four|multiple)\s+)?"
    r"(?:(?:randomi[sz]ed|double[- ]blind|open[- ]label|multicenter|multicentre|pivotal|"
    r"companion|identical|parallel|replicated|clinical|phase\s+[1234iv]+(?:[ab]|/[1234iv]+)?)\s+){0,5}"
    r"(?:(trials?|studies|cohorts?)\s*)?"
    r"(?:clinicaltrials?\.gov\s*)?(?:[:,-]\s*)?",
    re.IGNORECASE,
)

_TIGHT_CONTRIB_FIRST_ITEM_RE = re.compile(
    r"^(?:(?:[A-Z][A-Za-z0-9-]{1,18}(?:\s+[0-9IVX]{1,4})?)\s*(?:,\s*|\(\s*))?"
    r"(?:clinicaltrials?\.gov\s+)?\(?(NCT\d{8})\)?",
    re.IGNORECASE,
)

_TIGHT_CONTRIB_NEXT_ITEM_RE = re.compile(
    r"^\s*(?:,\s*(?:and\s+)?|;\s*(?:and\s+)?|\s+and\s+|\s*&\s*|/\s*)"
    r"(?:(?:[A-Z][A-Za-z0-9-]{1,18}(?:\s+[0-9IVX]{1,4})?)\s*(?:,\s*|\(\s*))?"
    r"(?:clinicaltrials?\.gov\s+)?\(?(NCT\d{8})\)?",
    re.IGNORECASE,
)

# Passive or active pooling predicate directly following a tight contributor subject list
# (e.g. "NCT00000002 and NCT00000003 were pooled", "NCT00000002 and NCT00000003 contributed data").
_POOLING_SUBJECT_PREDICATE_RE = re.compile(
    r"\b(?:"
    r"(?:were|are|have\s+been)\s+(?:jointly\s+)?(?:pooled|combined|integrated|merged|"
    r"analy[sz]ed\s+together|included\s+in\s+(?:this|the)\s+(?:pooled|combined|integrated))"
    r"|contributed\s+(?:(?:efficacy|safety|clinical|patient|participant|outcome)\s+){0,3}"
    r"(?:data|results|outcomes|patients|participants|subjects)"
    r")\b",
    re.IGNORECASE,
)

_PURE_CONTRIB_ID_ALLOWED_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "clinicaltrials",
        "gov",
        "trial",
        "trials",
        "study",
        "studies",
        "number",
        "numbers",
        "id",
        "ids",
        "identifier",
        "identifiers",
        "registration",
        "registrations",
        "both",
        "all",
    }
)


def _find_top_level_parentheticals(text: str) -> list[tuple[int, int, int, int]]:
    """Return ``(outer_start, outer_end, inner_start, inner_end)`` for balanced ``(...)`` / ``[...]``."""
    results: list[tuple[int, int, int, int]] = []
    stack: list[tuple[str, int]] = []
    pairs = {"(": ")", "[": "]"}
    closers = {")": "(", "]": "["}
    for i, ch in enumerate(text):
        if ch in pairs:
            stack.append((ch, i))
        elif ch in closers:
            if stack and stack[-1][0] == closers[ch]:
                _, start = stack.pop()
                if not stack:
                    results.append((start, i + 1, start + 1, i))
    return results


def _split_top_level_semicolons(text: str, base_offset: int) -> list[tuple[int, int, str]]:
    """Split ``text`` on ``;`` only at nesting depth 0, returning ``(abs_start, abs_end, part)``."""
    parts: list[tuple[int, int, str]] = []
    depth = 0
    seg_start = 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            parts.append((base_offset + seg_start, base_offset + i, text[seg_start:i]))
            seg_start = i + 1
    parts.append((base_offset + seg_start, base_offset + len(text), text[seg_start:]))
    return parts


def _is_pure_contributor_id_segment(segment: str) -> bool:
    """Return True iff ``segment`` is strictly an appositive list of trial IDs / short acronyms."""
    if not _NCT_RE.search(segment):
        return False
    if (
        _PAREN_NON_CONTRIBUTOR_CUE_RE.search(segment)
        or _BACKGROUND_NCT_RE.search(segment)
        or _EXCLUDED_FROM_REPORT_BEFORE_NCT_RE.search(segment)
        or _EXCLUDED_FROM_REPORT_AFTER_NCT_RE.search(segment)
    ):
        return False
    # Strip NCT IDs, ClinicalTrials.gov, and short uppercase/mixed-case trial acronyms (e.g. SOLO-1, reSURFACE 1)
    cleaned = _NCT_RE.sub(" ", segment)
    cleaned = re.sub(r"\bclinicaltrials\.gov\b", " ", cleaned, flags=re.IGNORECASE)
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", cleaned):
        low = tok.lower()
        if low in _PURE_CONTRIB_ID_ALLOWED_WORDS:
            continue
        # Allow short trial acronyms containing at least one uppercase letter (e.g. SOLO, ARISE, reSURFACE)
        if any(ch.isupper() for ch in tok) and len(tok) <= 18:
            continue
        return False
    return True


def _extract_outcome_scope(text: str) -> tuple[set[str], set[str]]:
    """Return ``(specific_endpoints, explicit_broad_domains)`` mentioned in ``text``."""
    specific = {ep for ep, _, pat in _SPECIFIC_ENDPOINT_PATTERNS if pat.search(text)}
    broad = {name for name, pat in _OUTCOME_DOMAIN_PATTERNS if pat.search(text)}
    return specific, broad


def _sentence_denies_or_hypothesizes_pooling(sentence: str) -> bool:
    """Return True when ``sentence`` negates, abandons, proposes-only, defers, plans-only, or hypothesizes pooling."""
    return bool(
        _DEFERRED_OR_EXCLUDED_POOLING_RE.search(sentence)
        or _ABANDONED_OR_NON_EXECUTED_POOLING_RE.search(sentence)
        or _PROSPECTIVE_CLAUSE_POOLING_RE.search(sentence)
        or _HYPOTHETICAL_POOLING_SENTENCE_RE.search(sentence)
        or _SINGLE_TRIAL_ONLY_REPORT_RE.search(sentence)
    )


def _clause_affirms_pooling_execution(clause: str, *, is_title: bool = False) -> bool:
    """Return True iff ``clause`` affirmatively states that pooling actually occurred in this report."""
    if _sentence_denies_or_hypothesizes_pooling(clause) or _SEPARATE_NOT_POOLED_REPORT_RE.search(
        clause
    ):
        return False
    if is_title:
        return True
    return bool(_AFFIRMATIVE_POOLING_EXECUTION_RE.search(clause))


def _extract_explicit_pooled_contributor_spans(
    role_clause: str,
    comparator_spans: set[tuple[int, int]],
    *,
    is_title: bool = False,
) -> set[tuple[int, int]]:
    """Return character spans of NCT occurrences positively bound to an affirmed pooling predicate.

    Verifies that pooling is affirmatively stated (not negated, deferred, or hypothetical) before
    binding contributor IDs. Requires affirmative syntactic binding (direct coordinated argument of
    a pooling predicate, pure-ID appositive parenthetical immediately after a plural-trials pooling
    noun phrase, or a tight subject list immediately preceding a passive/active pooling predicate).
    Unrecognized mentions elsewhere in the clause are NOT included and remain unresolved.
    """
    if not _clause_affirms_pooling_execution(role_clause, is_title=is_title):
        return set()
    if _COMPARATOR_CLAUSE_START_RE.search(role_clause) and not _CURRENT_STUDY_SHIFT_RE.search(
        role_clause
    ):
        return set()

    contributor_spans: set[tuple[int, int]] = set()
    top_parens = _find_top_level_parentheticals(role_clause)
    paren_by_start = {
        outer_s: (outer_s, outer_e, in_s, in_e) for outer_s, outer_e, in_s, in_e in top_parens
    }

    # Shape 1: Post-predicate direct NCT list or immediately following pure-ID parenthetical.
    for lm in _POOLING_CONTRIB_LEAD_RE.finditer(role_clause):
        prefix = role_clause[: lm.start()]
        if _PRIOR_BACKGROUND_PREFIX_RE.search(prefix) and not _CURRENT_STUDY_SHIFT_RE.search(
            prefix
        ):
            continue
        local_prefix = role_clause[max(0, lm.start() - 50) : lm.start()]
        if _LOCAL_POOLING_NEGATION_OR_IRREALIS_RE.search(local_prefix):
            continue
        cursor = lm.end()
        tail = role_clause[cursor:]

        # Shape 1a: Direct tight NCT list right after the pooling predicate lead-in.
        fm = _TIGHT_CONTRIB_FIRST_ITEM_RE.match(tail)
        if fm:
            span = (cursor + fm.start(1), cursor + fm.end(1))
            if span not in comparator_spans:
                contributor_spans.add(span)
            cursor += fm.end()
            while True:
                nm = _TIGHT_CONTRIB_NEXT_ITEM_RE.match(role_clause[cursor:])
                if not nm:
                    break
                nspan = (cursor + nm.start(1), cursor + nm.end(1))
                if nspan not in comparator_spans:
                    contributor_spans.add(nspan)
                cursor += nm.end()
            continue

        # Shape 1b: Plural-trials noun phrase followed immediately by an appositive pure-ID parenthetical
        # (e.g. "We pooled efficacy data from two randomized trials (NCT2 and NCT3; external benchmark: NCT1)").
        if lm.group(1):
            ws = re.match(r"^\s*", role_clause[cursor:])
            p_start = cursor + (ws.end() if ws else 0)
            paren = paren_by_start.get(p_start)
            if paren is not None:
                _, _, in_s, in_e = paren
                for p_abs_s, _, part in _split_top_level_semicolons(role_clause[in_s:in_e], in_s):
                    if _is_pure_contributor_id_segment(part):
                        for nm in _NCT_RE.finditer(part):
                            span = (p_abs_s + nm.start(), p_abs_s + nm.end())
                            if span not in comparator_spans:
                                contributor_spans.add(span)

    # Shape 2: Tight subject NCT list immediately preceding a passive/active pooling predicate.
    for pm in _POOLING_SUBJECT_PREDICATE_RE.finditer(role_clause):
        before = role_clause[: pm.start()].rstrip()
        if not before:
            continue
        if _LOCAL_POOLING_NEGATION_OR_IRREALIS_RE.search(before[max(0, len(before) - 60) :]):
            continue
        # Walk backwards over a contiguous coordinated NCT list right before the predicate.
        cand_matches = list(_NCT_RE.finditer(before))
        if not cand_matches:
            continue
        last = cand_matches[-1]
        gap_to_pred = before[last.end() :].strip()
        if gap_to_pred and not re.fullmatch(
            r"\)?(?:\s*(?:trials?|studies|cohorts?))?", gap_to_pred, flags=re.IGNORECASE
        ):
            continue
        subj_spans: list[tuple[int, int]] = [(last.start(), last.end())]
        prev_start = last.start()
        for prev_m in reversed(cand_matches[:-1]):
            between = before[prev_m.end() : prev_start]
            if not re.fullmatch(
                r"\)?\s*(?:,|;|/|\band\b|&)\s*(?:\band\b\s*)?\(?",
                between,
                flags=re.IGNORECASE,
            ):
                break
            subj_spans.append((prev_m.start(), prev_m.end()))
            prev_start = prev_m.start()
        for span in subj_spans:
            if span not in comparator_spans:
                contributor_spans.add(span)

    return contributor_spans


def _classify_nct_occurrences_in_clause(
    role_clause: str,
    *,
    is_title: bool = False,
) -> tuple[set[str], set[str], set[str]]:
    """Resolve each NCT occurrence in ``role_clause`` into ``(contributors, comparators, unresolved)``.

    Distinguishes three occurrence roles by character span:
    - ``contributor``: positively bound to an affirmative pooling/contribution predicate.
    - ``comparator``: explicitly governed by a comparator, external-benchmark, prior-study,
      or non-reporting cue (including nested balanced parentheticals).
    - ``unresolved``: any remaining mention that lacks positive contributor binding and falls
      outside recognized comparator patterns (never admitted as a contributor).
    """
    all_matches = list(_NCT_RE.finditer(role_clause))
    if not all_matches:
        return set(), set(), set()

    comparator_spans: set[tuple[int, int]] = set()
    masked_chars = list(role_clause)

    # 1. Inspect balanced top-level parenthetical/bracketed segments (handles nested parens such as
    #    "(using only aggregate outcomes as a reference value (NCT00000001))").
    for _, _, inner_base, inner_end in _find_top_level_parentheticals(role_clause):
        inner = role_clause[inner_base:inner_end]
        for part_start, part_end, part in _split_top_level_semicolons(inner, inner_base):
            if (
                _PAREN_NON_CONTRIBUTOR_CUE_RE.search(part)
                or _BACKGROUND_NCT_RE.search(part)
                or _EXCLUDED_FROM_REPORT_BEFORE_NCT_RE.search(part)
                or _EXCLUDED_FROM_REPORT_AFTER_NCT_RE.search(part)
            ):
                for nm in _NCT_RE.finditer(part):
                    comparator_spans.add((part_start + nm.start(), part_start + nm.end()))
                for idx in range(part_start, part_end):
                    masked_chars[idx] = " "

    masked = "".join(masked_chars)

    # 2. If the role clause itself begins with a comparator/contrastive header (without shifting
    #    back to the current study), every NCT occurrence remaining in it has a comparator role.
    if _COMPARATOR_CLAUSE_START_RE.search(masked) and not _CURRENT_STUDY_SHIFT_RE.search(masked):
        for nm in _NCT_RE.finditer(masked):
            comparator_spans.add((nm.start(), nm.end()))

    # 3. Direct comparator/external/prior-study phrases and any immediately coordinated NCTs.
    for bm in _BACKGROUND_NCT_RE.finditer(masked):
        nct_group_idx = 1 if bm.group(1) else (2 if bm.group(2) else None)
        if nct_group_idx is None:
            continue
        span_text = masked[bm.start() : bm.end()]
        if _CURRENT_STUDY_SHIFT_RE.search(span_text):
            continue
        comparator_spans.add((bm.start(nct_group_idx), bm.end(nct_group_idx)))
        cursor = bm.end()
        while True:
            fm = _COORDINATED_NCT_FOLLOW_RE.match(masked[cursor:])
            if not fm:
                break
            comparator_spans.add((cursor + fm.start(1), cursor + fm.end(1)))
            cursor += fm.end()

    # 4. Per-occurrence prior/exclusion checks on remaining unmasked NCT spans.
    for em in _EXCLUDED_FROM_REPORT_BEFORE_NCT_RE.finditer(masked):
        comparator_spans.add((em.start(1), em.end(1)))
    for em in _EXCLUDED_FROM_REPORT_AFTER_NCT_RE.finditer(masked):
        comparator_spans.add((em.start(1), em.end(1)))

    for nm in _NCT_RE.finditer(masked):
        span = (nm.start(), nm.end())
        if span in comparator_spans:
            continue
        prefix = masked[: nm.start()]
        after_nct = masked[nm.end() :]
        if _AFTER_NCT_PRIOR_RE.search(after_nct) or _registration_clause_is_prior_context(
            prefix, "", after_nct
        ):
            comparator_spans.add(span)

    # 5. Positive-evidence binding for explicit pooling contributors (never defaults unrecognized mentions).
    contributor_spans = _extract_explicit_pooled_contributor_spans(
        role_clause, comparator_spans, is_title=is_title
    )

    contributor_ncts: set[str] = set()
    comparator_ncts: set[str] = set()
    unresolved_ncts: set[str] = set()
    for nm in all_matches:
        nct = nm.group(0).upper()
        span = (nm.start(), nm.end())
        if span in comparator_spans:
            comparator_ncts.add(nct)
        elif span in contributor_spans:
            contributor_ncts.add(nct)
        else:
            unresolved_ncts.add(nct)
    return contributor_ncts, comparator_ncts, unresolved_ncts


def _extract_background_nct_ids(text: str) -> set[str]:
    """Return NCT IDs mentioned in prior, parent, external-control, or comparator context."""
    found: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for role_clause in _split_pooling_role_clauses(sentence):
            _, comp_ncts, _ = _classify_nct_occurrences_in_clause(role_clause)
            found.update(comp_ncts)
            for clause in _REGISTRATION_CLAUSE_RE.finditer(role_clause):
                prefix = role_clause[: clause.start()]
                clause_str = clause.group(0)
                for m in _extract_clause_bound_ncts(clause_str):
                    after_in_clause = role_clause[clause.start() + m.end() :]
                    if _registration_clause_is_prior_context(
                        prefix, clause_str[: m.start()], after_in_clause
                    ):
                        found.add(m.group(0).upper())
    return found


def _non_contribution_clause_contradicts_analysis(
    role_clause: str,
    pooled_clauses: list[str] | None,
) -> bool:
    """Return True when a trial non-contribution/exclusion clause governs the current reported analysis.

    Preserves genuine pooling when a non-contribution statement explicitly refers only to:
    - a separate/ancillary/subsequent/earlier analysis or prior publication (never a deferred-elsewhere
      disclaimer for the trial's results as a whole), or
    - a clinical endpoint or broad outcome domain strictly disjoint from the pooled analysis
      (e.g. pooled overall survival alongside no quality-of-life or biomarker outcomes from one trial).
    """
    is_deferred_elsewhere = bool(_DEFERRED_ELSEWHERE_EXCLUSION_RE.search(role_clause))
    if (
        not is_deferred_elsewhere
        and _NON_CURRENT_ANALYSIS_TARGET_RE.search(role_clause)
        and not _CURRENT_ANALYSIS_TARGET_RE.search(role_clause)
    ):
        return False

    if not pooled_clauses:
        return True

    excl_endpoints, excl_domains = _extract_outcome_scope(role_clause)
    if not excl_endpoints and not excl_domains:
        # Unscoped non-contribution (e.g. "any outcomes", "data", "results") contradicts the pool.
        return True

    pooled_endpoints: set[str] = set()
    pooled_explicit_domains: set[str] = set()
    for clause in pooled_clauses:
        ep, dom = _extract_outcome_scope(clause)
        pooled_endpoints.update(ep)
        pooled_explicit_domains.update(dom)
    pooled_inferred_domains = pooled_explicit_domains | {
        _ENDPOINT_TO_DOMAIN[ep] for ep in pooled_endpoints
    }

    if excl_endpoints:
        if pooled_endpoints:
            return bool(pooled_endpoints & excl_endpoints)
        excl_ep_domains = {_ENDPOINT_TO_DOMAIN[ep] for ep in excl_endpoints}
        if pooled_explicit_domains:
            return bool(pooled_explicit_domains & excl_ep_domains)
        # Unscoped pooling ("We pooled data from NCT1 and NCT2"): secondary-domain-only
        # exclusions (QoL, PK, biomarker) do not deny primary/efficacy contribution.
        return not (excl_ep_domains <= {"secondary_domain"})

    if pooled_inferred_domains:
        return bool(pooled_inferred_domains & excl_domains)
    return not (excl_domains <= {"secondary_domain"})


def _extract_excluded_from_report_nct_ids(
    text: str,
    all_ncts: list[str],
    *,
    pooled_clauses: list[str] | None = None,
) -> set[str]:
    """Return NCT IDs explicitly excluded from contributing to or appearing in THIS publication."""
    excluded: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        for role_clause in _split_pooling_role_clauses(sentence):
            clause_contradicts = _non_contribution_clause_contradicts_analysis(
                role_clause, pooled_clauses
            )
            if clause_contradicts:
                for m in _EXCLUDED_FROM_REPORT_AFTER_NCT_RE.finditer(role_clause):
                    excluded.add(m.group(1).upper())
                    # Also catch coordinated subjects before the same non-contribution predicate
                    # (e.g., "NCT00000001 and NCT00000004 did not contribute any data")
                    lead = role_clause[: m.end()]
                    for nct in extract_nct_ids(lead):
                        span_after = lead[lead.upper().rfind(nct) + len(nct) : m.start()]
                        if not span_after or re.fullmatch(
                            r"[\s,;/&()andor]*", span_after, flags=re.IGNORECASE
                        ):
                            excluded.add(nct)
                for m in _EXCLUDED_FROM_REPORT_BEFORE_NCT_RE.finditer(role_clause):
                    # Capture every NCT inside the negated/excluded object span plus any coordinated followers
                    # (e.g. "We did not combine efficacy data from NCT00000001 and NCT00000002").
                    excluded.update(extract_nct_ids(m.group(0)))
                    cursor = m.end()
                    while True:
                        fm = _COORDINATED_NCT_FOLLOW_RE.match(role_clause[cursor:])
                        if not fm:
                            break
                        excluded.add(fm.group(1).upper())
                        cursor += fm.end()
                for m in _QUANTIFIER_NEGATED_NCT_CONTRIB_RE.finditer(role_clause):
                    nct_grp_idx = next((i for i, g in enumerate(m.groups(), start=1) if g), None)
                    if nct_grp_idx is None:
                        continue
                    excluded.add(m.group(nct_grp_idx).upper())
                    cursor = m.end(nct_grp_idx)
                    while True:
                        fm = _COORDINATED_NCT_FOLLOW_RE.match(role_clause[cursor:])
                        if not fm:
                            break
                        excluded.add(fm.group(1).upper())
                        cursor += fm.end()
                only_ncts: set[str] = set()
                for m in _ONLY_REPORTED_NCT_LIST_RE.finditer(role_clause):
                    list_str = next((g for g in m.groups() if g), None)
                    if list_str:
                        only_ncts.update(extract_nct_ids(list_str))
                if only_ncts:
                    for other in all_ncts:
                        if other not in only_ncts:
                            excluded.add(other)
    return excluded


def _split_pooling_role_clauses(sentence: str) -> list[str]:
    """Split a sentence into role-scoped clauses so comparator or separate-outcome clauses stay isolated."""
    clauses: list[str] = []
    for _, _, semi_part in _split_top_level_semicolons(sentence.strip(), 0):
        part = semi_part.strip()
        if not part:
            continue
        m_lead = _LEADING_COMPARATOR_CLAUSE_RE.match(part)
        if m_lead:
            clauses.append(m_lead.group(1).strip())
            rest = m_lead.group(2).strip()
        else:
            rest = part
        for sub in _POOLING_ROLE_CLAUSE_SPLIT_RE.split(rest):
            cleaned = sub.strip()
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _has_deferred_or_excluded_pooling(abstract_text: str) -> bool:
    """Return True when the abstract denies, abandons, rejects, defers, prospectively plans, or disclaims pooling."""
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence:
            continue
        if _SINGLE_TRIAL_ONLY_REPORT_RE.search(sentence) or _PROSPECTIVE_ABSTRACT_POOLING_RE.search(
            sentence
        ):
            return True
        for role_clause in _split_pooling_role_clauses(sentence):
            if _DEFERRED_OR_EXCLUDED_POOLING_RE.search(
                role_clause
            ) or _ABANDONED_OR_NON_EXECUTED_POOLING_RE.search(role_clause):
                return True
    return False


_GENERIC_SEPARATE_SUBJECT_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "these",
        "those",
        "all",
        "both",
        "their",
        "our",
        "this",
        "findings",
        "results",
        "result",
        "outcomes",
        "outcome",
        "endpoints",
        "endpoint",
        "data",
        "trials",
        "trial",
        "studies",
        "study",
        "analyses",
        "analysis",
        "whereas",
        "while",
        "although",
        "but",
        "and",
        "however",
        "other",
    }
)


def _extract_separate_subject_tokens(role_clause: str) -> set[str]:
    """Return discriminating clinical measure tokens from the subject before 'was/were reported separately'."""
    m = re.search(
        r"^(.*?)\b(?:are|were|was|is|have\s+been|has\s+been)\s+"
        r"(?:presented|reported|analy[sz]ed|evaluated|described|kept)\s+"
        r"(?:separately|individually|independently|unpooled)\b",
        role_clause.strip(),
        re.IGNORECASE,
    )
    if not m:
        return set()
    subj = m.group(1)
    toks = {t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", subj)}
    return toks - _GENERIC_SEPARATE_SUBJECT_TOKENS


def _extract_pooled_measure_tokens(clause: str) -> set[str]:
    """Return discriminating clinical measure tokens from the object of a pooling predicate."""
    m = re.search(
        r"\b(?:pooled|combined|integrated|merged)\s+(.+?)\s+(?:from|of|across|in)\s+",
        clause,
        re.IGNORECASE,
    )
    if not m:
        return set()
    toks = {t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", m.group(1))}
    return toks - _GENERIC_SEPARATE_SUBJECT_TOKENS


def _separate_reporting_vetoes_pooling(
    abstract_text: str,
    affirmative_clauses: list[str],
) -> bool:
    """Return True when separate-reporting language contradicts the reported pooled analysis.

    - Unscoped whole-report statements (e.g. "The findings are presented separately in this report",
      "The current report presents only individual-trial results") veto pooling globally.
    - When specific clinical endpoints are supplied (e.g. pooled overall survival vs. separate
      progression-free survival, or open-vocabulary measures like HbA1c vs. fasting plasma glucose),
      compare endpoint identity first (resolving aliases such as "overall survival" <-> "OS" and
      "progression-free survival" <-> "PFS") rather than collapsing distinct endpoints into one
      broad domain.
    - Broad domain-level separate reporting (e.g. "Efficacy results were reported separately")
      contradicts pooled efficacy or a specific efficacy endpoint, while disjoint domains
      (e.g. pooled efficacy / OS + separate safety) remain eligible.
    """
    pooled_endpoints: set[str] = set()
    pooled_explicit_domains: set[str] = set()
    pooled_measure_tokens: set[str] = set()
    for clause in affirmative_clauses:
        ep, dom = _extract_outcome_scope(clause)
        pooled_endpoints.update(ep)
        pooled_explicit_domains.update(dom)
        pooled_measure_tokens.update(_extract_pooled_measure_tokens(clause))
    pooled_inferred_domains = pooled_explicit_domains | {
        _ENDPOINT_TO_DOMAIN[ep] for ep in pooled_endpoints
    }

    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence:
            continue
        for role_clause in _split_pooling_role_clauses(sentence):
            if not _SEPARATE_NOT_POOLED_REPORT_RE.search(role_clause):
                continue
            # Separate reporting explicitly attributed to prior/original trial publications does
            # not contradict pooling in the current report unless the clause also reasserts
            # separate reporting here.
            if _SEPARATE_REPORT_PRIOR_PUB_RE.search(
                role_clause
            ) and not _SEPARATE_REPORT_CURRENT_SHIFT_RE.search(role_clause):
                continue
            sep_endpoints, sep_explicit_domains = _extract_outcome_scope(role_clause)
            if not sep_endpoints and not sep_explicit_domains:
                sep_subj_tokens = _extract_separate_subject_tokens(role_clause)
                if sep_subj_tokens:
                    if not affirmative_clauses:
                        return True
                    # Named open-vocabulary clinical measure (e.g. "Fasting plasma glucose"):
                    # contradict iff it overlaps with the pooled measure tokens.
                    if pooled_measure_tokens and (pooled_measure_tokens & sep_subj_tokens):
                        return True
                    continue
                # Unscoped whole-report separate reporting vetoes pooling globally.
                return True
            if not affirmative_clauses:
                return True
            if sep_endpoints:
                # Specific endpoint separate reporting contradicts pooling iff it names an endpoint
                # that was itself claimed pooled (e.g. overall survival <-> OS).
                if pooled_endpoints and (pooled_endpoints & sep_endpoints):
                    return True
                continue
            # Broad domain-level separate reporting contradicts pooled evidence in the same domain.
            if pooled_inferred_domains & sep_explicit_domains:
                return True
    return False


def _title_has_candidate_multi_trial_cue(
    article_title: str,
    *,
    has_plural_trial_context: bool,
) -> bool:
    """Return True when ``article_title`` signals candidate multi-trial or pooled reporting.

    Title wording identifies candidate evidence and plural-trial context only; it never
    establishes an executed pooled analysis or trial contribution without affirmative
    abstract evidence.
    """
    if not article_title.strip():
        return False
    if _SINGLE_TRIAL_STRATA_POOLING_RE.search(
        article_title
    ) or _sentence_denies_or_hypothesizes_pooling(article_title):
        return False
    if _MULTI_TRIAL_RESULTS_EVIDENCE_RE.search(article_title) or _MULTI_TRIAL_TITLE_RE.search(
        article_title
    ):
        return True
    return bool(_POOLED_ROLE_RE.search(article_title) and has_plural_trial_context)


def _extract_prose_reported_nct_ids(
    abstract_text: str,
    *,
    background_ncts: set[str] | None = None,
    excluded_report_ncts: set[str] | None = None,
) -> set[str]:
    """Return NCT IDs explicitly named in non-registration results/analysis prose clauses."""
    bg = set(background_ncts or set())
    excl = set(excluded_report_ncts or set())
    reported: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence or _REGISTRATION_CLAUSE_RE.search(sentence):
            continue
        for role_clause in _split_pooling_role_clauses(sentence):
            if _COMPARATOR_CLAUSE_START_RE.search(role_clause):
                continue
            for m in _PROSE_REPORTED_NCT_RE.finditer(role_clause):
                list_str = next((g for g in m.groups() if g), None)
                if not list_str:
                    continue
                for nct in extract_nct_ids(list_str):
                    if nct not in bg and nct not in excl:
                        reported.add(nct)
    return reported


def _collect_raw_abstract_pooling_clauses(
    article_title: str,
    abstract_text: str,
) -> tuple[list[str], set[str]]:
    """Return ``(abstract_evidence_clauses, rejected_pooling_ncts)`` before trial-exclusion filtering."""
    if _has_deferred_or_excluded_pooling(abstract_text):
        return [], set()

    blob = f"{article_title}\n{abstract_text}"
    has_plural_trial_context = bool(
        _PLURAL_TRIALS_CUE_RE.search(blob) or _MULTI_TRIAL_TITLE_RE.search(article_title)
    )

    abstract_evidence_clauses: list[str] = []
    rejected_pooling_ncts: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence or _SINGLE_TRIAL_STRATA_POOLING_RE.search(sentence):
            continue
        if _HYPOTHETICAL_POOLING_SENTENCE_RE.search(sentence):
            if _MULTI_TRIAL_RESULTS_EVIDENCE_RE.search(sentence) or (
                _POOLED_ROLE_RE.search(sentence) and has_plural_trial_context
            ):
                rejected_pooling_ncts.update(extract_nct_ids(sentence))
            continue
        for clause in _split_pooling_role_clauses(sentence):
            if _COMPARATOR_CLAUSE_START_RE.search(clause) or _SEPARATE_NOT_POOLED_REPORT_RE.search(
                clause
            ):
                continue
            has_pooling_cue = False
            for pat in (_MULTI_TRIAL_RESULTS_EVIDENCE_RE, _POOLED_ROLE_RE):
                for m in pat.finditer(clause):
                    prefix = clause[: m.start()]
                    if _PRIOR_BACKGROUND_PREFIX_RE.search(
                        prefix
                    ) and not _CURRENT_STUDY_SHIFT_RE.search(prefix):
                        continue
                    if pat is _POOLED_ROLE_RE and not has_plural_trial_context:
                        continue
                    has_pooling_cue = True
                    break
                if has_pooling_cue:
                    break
            if not has_pooling_cue:
                continue
            if _clause_affirms_pooling_execution(clause, is_title=False):
                abstract_evidence_clauses.append(clause)
            elif not _OBJECTIVE_INFINITIVE_HEADER_RE.search(clause) and (
                _EXPLICIT_POOLING_TERM_RE.search(clause) or _NCT_RE.search(clause)
            ):
                rejected_pooling_ncts.update(extract_nct_ids(clause))

    if not abstract_evidence_clauses:
        return [], rejected_pooling_ncts

    if _separate_reporting_vetoes_pooling(abstract_text, abstract_evidence_clauses):
        return [], rejected_pooling_ncts

    return abstract_evidence_clauses, rejected_pooling_ncts


def _collect_affirmative_pooling_evidence(
    article_title: str,
    abstract_text: str,
    *,
    excluded_report_ncts: set[str] | None = None,
) -> tuple[list[str], set[str], set[str], set[str], set[str]]:
    """Collect affirmative executed multi-trial pooling clauses and occurrence-level NCT role sets.

    Returns ``(evidence_clauses, contributor_ncts, comparator_ncts, unresolved_ncts, rejected_ncts)``.
    Enforces a shared admission rule across explicit binding, implicit fallback, and title cues:
    - Title wording and registration identify candidate multi-trial context only.
    - At least one abstract clause must affirmatively state that an executed pooled/multi-trial
      analysis occurred in THIS report (never abandoned, considered-only, negated, deferred,
      prospective, hypothetical, or title-only).
    - Direct same-analysis / same-endpoint non-contribution contradictions are resolved BEFORE
      contributor binding or implicit fallback can authorize a join.
    - Only NCT occurrences positively bound to an affirmed abstract pooling predicate (and not
      contradicted/excluded for this analysis) enter ``contributor_ncts``.
    """
    abstract_evidence_clauses, rejected_pooling_ncts = _collect_raw_abstract_pooling_clauses(
        article_title, abstract_text
    )
    if not abstract_evidence_clauses:
        return [], set(), set(), set(), rejected_pooling_ncts

    blob = f"{article_title}\n{abstract_text}"
    contradicted_ncts = _extract_excluded_from_report_nct_ids(
        blob,
        extract_nct_ids(blob),
        pooled_clauses=abstract_evidence_clauses,
    )
    excl = set(excluded_report_ncts or set()) | contradicted_ncts
    rejected_pooling_ncts = rejected_pooling_ncts | contradicted_ncts

    explicitly_pooled_ncts: set[str] = set()
    comparator_in_pooling_ncts: set[str] = set()
    unresolved_in_pooling_ncts: set[str] = set()
    for clause in abstract_evidence_clauses:
        contrib_ncts, comp_ncts, unres_ncts = _classify_nct_occurrences_in_clause(
            clause, is_title=False
        )
        for nct in contrib_ncts:
            if nct not in excl:
                explicitly_pooled_ncts.add(nct)
        comparator_in_pooling_ncts.update(comp_ncts)
        unresolved_in_pooling_ncts.update(unres_ncts)

    return (
        abstract_evidence_clauses,
        explicitly_pooled_ncts,
        comparator_in_pooling_ncts,
        unresolved_in_pooling_ncts,
        rejected_pooling_ncts,
    )


def _has_affirmative_multi_trial_results_evidence(
    article_title: str,
    abstract_text: str,
    *,
    affirmative_ncts: list[str] | None = None,
    target_nct: str | None = None,
    background_ncts: set[str] | None = None,
    excluded_report_ncts: set[str] | None = None,
) -> bool:
    """Return True iff the article affirmatively reports multi-trial pooled results that cover ``target_nct``.

    Distinguishes multi-trial pooling from intra-trial pooling across patient strata/subgroups/arms,
    requires affirmative abstract execution evidence (rejecting title-only cues and deferred,
    planned, abandoned, or non-executed pooling), requires positive contributor binding when NCTs
    appear in pooling clauses (routing comparators, unresolved mentions, asymmetric subset prose
    attributions, and rejected pooling mentions to adjudication without erasing a genuine
    contributor that is also compared elsewhere), and rejects trial-count mismatches.
    """
    (
        evidence_clauses,
        explicitly_pooled_ncts,
        comparator_in_pooling_ncts,
        unresolved_in_pooling_ncts,
        rejected_pooling_ncts,
    ) = _collect_affirmative_pooling_evidence(
        article_title,
        abstract_text,
        excluded_report_ncts=excluded_report_ncts,
    )
    if not evidence_clauses:
        return False

    bg_ncts = set(background_ncts or set())
    excl_ncts = set(excluded_report_ncts or set())

    if target_nct is not None:
        target_up = target_nct.upper()
        if target_up in excl_ncts or target_up in rejected_pooling_ncts:
            return False
        if explicitly_pooled_ncts:
            # Explicit contributors are positively bound in pooling clauses: require target_nct
            # to be among those bound contributors (and at least two contributors when multiple
            # trials are registered).
            if target_up not in explicitly_pooled_ncts:
                return False
            if affirmative_ncts and len(affirmative_ncts) > 1 and len(explicitly_pooled_ncts) < 2:
                return False
        elif unresolved_in_pooling_ncts or comparator_in_pooling_ncts:
            # Pooling clauses named NCTs, yet none had affirmative contributor binding:
            # route unresolved/comparator-only/rejected mentions to adjudication rather than guessing.
            if (
                target_up in unresolved_in_pooling_ncts
                or target_up in comparator_in_pooling_ncts
                or target_up in rejected_pooling_ncts
            ):
                return False
            if target_up in bg_ncts:
                return False
        else:
            # No NCTs named directly in any pooling clause (e.g. "pooled across both trials"):
            # a trial appearing in background/comparator context or a rejected pooling clause
            # cannot be auto-admitted via implicit contributor fallback. Likewise, if non-registration
            # prose attributes reported data/outcomes only to a proper subset of registered trials,
            # do not assume an unmentioned trial contributed.
            if target_up in bg_ncts or target_up in rejected_pooling_ncts:
                return False
            prose_reported = _extract_prose_reported_nct_ids(
                abstract_text,
                background_ncts=bg_ncts,
                excluded_report_ncts=excl_ncts,
            )
            if prose_reported:
                if target_up not in prose_reported:
                    return False
                if affirmative_ncts and len(affirmative_ncts) > 1 and len(prose_reported) < 2:
                    return False

    # If affirmative_ncts (or explicitly pooled contributors) exceeds stated trial count without
    # unambiguous binding, route to adjudication.
    if affirmative_ncts and len(affirmative_ncts) > 1:
        count_clauses = list(evidence_clauses)
        if _title_has_candidate_multi_trial_cue(article_title, has_plural_trial_context=True):
            count_clauses.append(article_title)
        stated_counts: list[int] = []
        for clause in count_clauses:
            for cm in _STATED_MULTI_TRIAL_COUNT_RE.finditer(clause):
                cnt = _TRIAL_COUNT_WORDS.get(cm.group(1).lower())
                if cnt is not None:
                    stated_counts.append(cnt)
        expected_pool_size = (
            len(explicitly_pooled_ncts)
            if explicitly_pooled_ncts
            else len([n for n in affirmative_ncts if n not in bg_ncts])
        )
        if stated_counts and max(stated_counts) < expected_pool_size:
            return False

    return True


def _domain_tokens(texts: list[str]) -> set[str]:
    tokens: set[str] = set()
    for txt in texts:
        for tok in re.findall(r"[a-z0-9]{4,}", txt.lower()):
            if tok not in _DOMAIN_STOPWORDS and not tok.isdigit():
                tokens.add(tok)
    return tokens


_INTRA_SENTENCE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s+|\s+)(?=(?:whereas|while)\b)|"
    r",\s+(?=(?:but|however|except|excluding|without|although|though|albeit|yet|"
    r"(?:in\s+)?(?:this|our|the\s+(?:present|current))\s+(?:trial|study|cohort)|"
    r"current\s+(?:[\w-]+\s+){0,3}(?:patients?|participants?|subjects?|cohort)|"
    r"enrolled\s+(?:patients?|participants?|subjects?)|"
    r"participants?\s+in\s+(?:this|our)\s+(?:trial|study)|"
    r"and\s+(?:excluded|excluding|we\s+excluded|patients?\s+with|participants?\s+with|"
    r"(?:[\w-]+\s+){1,3}(?:patients?|participants?|subjects?|cohort)\s+(?:received|were\s+(?:assigned|randomi[sz]ed|treated|given))|"
    r"none\s+of|no\s+(?:patients?|participants?|subjects?)))\b)|"
    r"\s+(?=and\s+(?:excluded|excluding|we\s+excluded|"
    r"(?:[\w-]+\s+){1,3}(?:patients?|participants?|subjects?|cohort|group)\s+"
    r"(?:received|were\s+(?:assigned|randomi[sz]ed|treated|given)))\b)",
    re.IGNORECASE,
)

_AFTER_FINISHING_STUDY_PAT = (
    r"(?:after|following|upon|subsequent\s+to|once)\s+"
    r"(?:(?:both|all|the|these|those)\s+)?"
    r"(?:cohorts?(?:\s+[A-Z0-9]+(?:\s+and\s+[A-Z0-9]+)?)?|arms?|groups?|"
    r"patients?|participants?|subjects?|they)\s+"
    r"(?:had\s+)?"
    r"(?:finished|completed|concluded|ended|exited|left|discontinued|"
    r"withdrawn\s+from|withdrew\s+from)\s+"
    r"(?:(?:treatment|therapy)\s+(?:in|on)\s+)?"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|"
    r"blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment|intervention)"
)

_PERIOD_LEAD_OPT_PAT = (
    r"(?:(?:confined|restricted|limited)\s+to\s+)?"
    r"(?:(?:in|during|to)\s+)?(?:(?:the|a)\s+)?(?:period|time|window|phase|interval|follow[- ]?up)\s+"
)

# Trailing contrastive/restrictive qualifiers scoping the preceding clause's temporal,
# negation, eligibility, or prior-study attribution (e.g. "but only before enrollment",
# "although not during this trial", "but only in a prior phase 2 study"). Kept attached
# to their host clause through clause splitting so ordered-cohort rewrites preserve them.
_TRAILING_SCOPE_QUALIFIER_RE = re.compile(
    r"^(?:(?:but|however|although|though|albeit|yet|except|while|whereas)\s+)?"
    r"(?:(?:only|solely|exclusively|strictly)\s+)?"
    r"(?:(?:confined|restricted|limited)\s+to\s+|"
    r"(?:before|prior\s+to|previously|formerly|historically|outside|off[- ]?(?:study|trial|protocol)|"
    r"post[- ]?(?:trial|study|protocol)|not|never|no\s+longer|"
    r"as\s+(?:a\s+|an\s+)?(?:prior|previous|earlier|baseline|pre[- ]?study|post[- ]?(?:trial|study)|eligibility|inclusion)|"
    r"in\s+(?:a|an|the)\s+(?:prior|previous|earlier|preceding|historical|external|separate|other|another|post[- ]?(?:trial|study)|period\s+(?:after|before|following|prior\s+to))\b|"
    r"during\s+(?:a|an|the)\s+(?:prior|previous|earlier|preceding|historical|external|separate|run[- ]?in|washout|screening|post[- ]?(?:trial|study)|period\s+(?:after|before|following|prior\s+to))\b|"
    + _AFTER_FINISHING_STUDY_PAT
    + r"\b|"
    r"(?:after|following|upon|subsequent\s+to)\s+(?:prior|previous|earlier|first[- ]line|"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}(?:study|trial|protocol)|"
    r"(?:the\s+)?(?:end|completion|conclusion|termination|close)\s+of\s+(?:this|the|our)\s+(?:study|trial|protocol)|"
    r"(?:study|trial|protocol|treatment)\s+(?:end|completion|conclusion|termination)|"
    r"(?:completing|finishing|exiting|leaving|discontinuing)\s+(?:this|the|our)\s+(?:study|trial|protocol))\b|"
    r"once\s+(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}"
    r"(?:study|trial|protocol)\s+(?:ended|concluded|finished|completed|closed|terminated|had\s+(?:ended|concluded|finished|completed)|was\s+(?:completed|concluded|ended))\b|"
    r"(?:none|neither|no\s+(?:patients?|participants?|subjects?))\b[^.;\n]{0,65}\b"
    r"(?:(?:during|in|for|as\s+part\s+of)\s+(?:this|the|our)\s+(?:trial|study|protocol|period|phase)|"
    r"(?:was|were|is|are)\s+(?:an?\s+)?(?:(?:assigned|randomi[sz]ed|investigational|active|protocol[- ]specified|allocated)\s+)?"
    r"(?:study|trial|protocol)\s+(?:treatment|therap(?:y|ies)|drug|agent|medication|regimen|intervention)s?))\b|"
    r"(?:only|solely|exclusively|strictly)\b(?:\s+(?:if|when|for|as|in|before|prior|after|following|once|during|among|outside|post[- ]?(?:trial|study))\b))",
    re.IGNORECASE,
)

_QUALIFIER_NEG_OR_PRIOR_CUE_RE = re.compile(
    r"\b(?:not|never|no|none|neither|before|prior\s+to|outside|off[- ]?(?:study|trial|protocol)|"
    r"post[- ]?(?:trial|study|protocol)|previously|formerly|historically|"
    + _AFTER_FINISHING_STUDY_PAT
    + r"|(?:after|following|upon|subsequent\s+to|once)\s+(?:(?:this|the|our)\s+"
    r"(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}(?:trial|study|protocol)|"
    r"(?:the\s+)?(?:end|completion|conclusion|termination)\s+of|"
    r"(?:study|trial|protocol|treatment)\s+(?:end|completion|conclusion|termination)))\b",
    re.IGNORECASE,
)

_RESPECTIVELY_CONSTRAINING_TAIL_RE = re.compile(
    r"^(?:\(?\s*)(?:but|however|although|though|albeit|yet|except|unless|outside|without|"
    r"off[- ]?(?:study|trial|protocol)|post[- ]?(?:trial|study|protocol)|"
    r"confined|restricted|limited|"
    r"only|solely|exclusively|strictly|not|never|no\s+longer|before|prior\s+to|"
    r"after|following|upon|subsequent\s+to|once|"
    r"previously|formerly|historically|"
    r"(?:these|those|this|both|such|neither|they|it)\b|"
    r"(?:during|in)\s+(?:the\s+)?(?:post[- ]?(?:trial|study|protocol)|period\s+(?:after|before|following|prior\s+to))|"
    r"as\s+(?:a\s+|an\s+)?(?:prior|previous|earlier|baseline|pre[- ]?study|post[- ]?(?:trial|study)|subsequent|eligibility|inclusion)|"
    r"in\s+(?:a|an|the)\s+(?:prior|previous|earlier|preceding|historical|external|separate|other|another|post[- ]?(?:trial|study)))\b",
    re.IGNORECASE,
)

_DISCOURSE_ADVERB_PAREN = (
    r"(?:(?:however|though|nevertheless|nonetheless|instead|meanwhile|"
    r"moreover|furthermore|indeed|therefore|in\s+contrast|by\s+contrast|"
    r"for\s+example|in\s+addition|in\s+particular)\s*,\s+)?"
)

# Finite clause predicate cues used to keep predicate-less leading qualifiers (e.g. "Before
# enrollment", "In a prior phase 2 study", "No patients in cohorts A and B") attached to the
# clause they modify when an intervening discourse marker like ", however," appears.
_FINITE_CLAUSE_PREDICATE_RE = re.compile(
    r"\b(?:received|enrolled|enroled|included|excluded|assigned|allocated|randomi[sz]ed|"
    r"treated|administered|given|took|used|underwent|completed|ended|concluded|finished|"
    r"terminated|closed|withdrew|discontinued|"
    r"had|have|has|were|was|are|is|did|do|does|showed|demonstrated|achieved|met|"
    r"improved|reported|presented|evaluated|assessed|compared|pooled|combined|failed|progressed)\b",
    re.IGNORECASE,
)

# Parenthetical discourse adverb immediately followed by a verb/auxiliary without a new subject
# (e.g. "Patients who had received cisplatin, however, were excluded").
_DISCOURSE_ADVERB_VERB_CONT_RE = re.compile(
    r"^(?:however|though|nevertheless|nonetheless|instead|meanwhile|moreover|furthermore|"
    r"indeed|therefore)\s*,\s+(?:were|was|are|is|had|have|has|did|do|does|received|enrolled|"
    r"enroled|included|excluded|assigned|allocated|randomi[sz]ed|treated|administered|given|"
    r"completed|withdrew|discontinued)\b",
    re.IGNORECASE,
)

_LEADING_SUBORDINATE_CLAUSE_RE = re.compile(
    r"^(?:before|after|when|whenever|while|whereas|although|though|even\s+if|even\s+though|"
    r"if|unless|once|until|since|because|provided\s+that|assuming\s+that)\b",
    re.IGNORECASE,
)

_PARENTHETICAL_DISCOURSE_START_RE = re.compile(
    r"^(?:however|though|nevertheless|nonetheless|instead|meanwhile|moreover|furthermore|"
    r"indeed|therefore)\s*,",
    re.IGNORECASE,
)

# Subordinating conditional/contrastive leading clause in ``before_cohorts`` whose scope cannot
# be safely reduced to an affirmative in-trial assignment unless explicitly recognized.
_SUBORDINATING_LEADING_CLAUSE_RE = re.compile(
    r"^(?:if|when|whenever|unless|although|though|even\s+if|even\s+though|whereas|while|"
    r"once|until|provided\s+that|assuming\s+that)\b",
    re.IGNORECASE,
)

# Cues attributing a clause or span to a historical/external/comparator/prior cohort rather than
# the current trial's enrolled population or treatment arms.
_EXTERNAL_COHORT_CUE_RE = re.compile(
    r"\b(?:(?:historical|external|comparator|comparison|reference|benchmark|prior|previous|earlier|"
    r"preceding|separate|other|another|published)\s+"
    r"(?:(?:comparator|control|clinical|randomi[sz]ed|retrospective|observational|external|historical|"
    r"phase\s+[1234iv]+(?:[ab]|/[1234iv]+)?)\s+){0,2}"
    r"(?:cohort|cohorts|controls?|control\s+(?:arm|arms|group|groups|cohort|patients?|participants?)|"
    r"trial|trials|study|studies|series|group|groups|arm|arms|patients?|participants?|subjects?|data|dataset|report|publication)|"
    r"(?:historical|external)\s+(?:controls?|comparators?))\b",
    re.IGNORECASE,
)

_CURRENT_COHORT_SHIFT_RE = re.compile(
    r"\b(?:this\s+(?:(?:randomized|randomised|phase\s+[1234iv]+|clinical|double[- ]blind|open[- ]label)\s+){0,2}(?:trial|study|report|cohort)|"
    r"the\s+(?:present|current)\s+(?:trial|study|report|analysis|cohort)|"
    r"our\s+(?!prior\b|previous\b|earlier\b|preceding\b|parent\b|original\b|historical\b|external\b|comparator\b|comparison\b|reference\b)"
    r"(?:(?:current|present|randomized|randomised|phase\s+[1234iv]+|clinical|double[- ]blind|open[- ]label)\s+){0,2}(?:trial|study|report|cohort)|"
    r"current\s+(?:[\w-]+\s+){0,4}(?:patients?|participants?|subjects?|cohort|trial|study)|"
    r"enrolled\s+(?:[\w-]+\s+){0,2}(?:patients?|participants?|subjects?)|"
    r"here(?:in)?\s+we\s+(?:report|present|describe|conducted|evaluated|enrolled|randomi[sz]ed))\b",
    re.IGNORECASE,
)

_EXTERNAL_COHORT_AFTER_RE = re.compile(
    r"^[^.;]{0,80}\bin\s+(?:a|an|the)?\s*"
    r"(?:historical|external|comparator|comparison|prior|previous|earlier|preceding|separate|reference)\s+"
    r"(?:(?:comparator|control|phase\s+[1234iv]+(?:[ab]|/[1234iv]+)?)\s+){0,2}"
    r"(?:cohort|trial|study|group|arm|series|controls?)\b",
    re.IGNORECASE,
)

# Negation, exclusion, or ineligibility cues immediately preceding a term in the same clause.
# Disallows crossing commas/parentheses in wide windows so negation does not bleed across clauses.
_TERM_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:no|not|without|never|neither|nor|except|excluding|excluded|prohibited|disallowed|"
    r"contraindicated|ineligible\s+for|unsuitable\s+for|intolerant\s+(?:to|of)|refractory\s+to|"
    r"resistant\s+to|instead\s+of|rather\s+than|unlike|other\s+than|absent|lacking|"
    r"avoiding|avoided|omitting|omitted|withholding|withheld|discontinuing|discontinued|"
    r"free\s+of|sparing)\s+(?:[\w-]+\s+){0,4}|"
    r"\b(?:none\s+of|neither\s+of|none\s+(?:received|had|were|was|took|used|underwent|tolerated|completed))\b"
    r"(?:,\s*" + _DISCOURSE_ADVERB_PAREN + r"|[^.,;()\n]){0,80}|"
    r"\bno\s+(?:patients?|participants?|subjects?|adults?|children|individuals?|arms?|groups?)\b"
    r"(?:,\s*" + _DISCOURSE_ADVERB_PAREN + r"|[^.,;()\n]){0,70}|"
    r"\b(?:0|zero)\s*(?:%|percent)?\s+(?:of\s+)?(?:patients?|participants?|subjects?)\b[^.,;()\n]{0,45}|"
    r"\b(?:exclusion\s+(?:criteria|criterion|of)|we\s+excluded|were\s+excluded\s+if|"
    r"excluded\s+(?:if|patients?|participants?|subjects?|adults?|children|individuals?|were|those|included|with))"
    r"[^.;()\n]{0,75}|"
    r"\bnon-)$",
    re.IGNORECASE,
)

# Explicit negated auxiliary verb form (cleanly separated from affirmative "were treated" etc.)
_NEGATED_VERB_BEFORE_RE = re.compile(
    r"\b(?:did\s+not|do\s+not|does\s+not|had\s+not|have\s+not|were\s+not|was\s+not|"
    r"could\s+not|cannot|can\s+not|unable\s+to|failed\s+to)\s+"
    r"(?:receive|received|take|use|undergo|tolerate|complete|have|include|enroll|enrol|"
    r"assign|allocate|administer|give|be\s+(?:treated|given|administered|enrolled|included|assigned|allocated))\b"
    r"[^.,;()\n]{0,45}$",
    re.IGNORECASE,
)

# Additional prior/historical-exposure and eligibility-criteria cues disqualifying an intervention
# as the trial's active assigned treatment.
_INTERVENTION_PRIOR_BEFORE_RE = re.compile(
    r"(?:\b(?:prior|previous|earlier|preceding)\s+(?:[\w-]+\s+){0,4}"
    r"|\b(?:previously\s+(?:treated|exposed|received|given|administered)|pre[- ]?treated\s+with|"
    r"had\s+(?:(?:previously|already|prior|recently|ever)\s+)?"
    r"(?:received|taken|used|undergone|completed|failed|initiated|started|"
    r"been\s+(?:treated|exposed|given|administered|prescribed))|"
    r"must\s+have\s+(?:received|taken|used|undergone|failed|progressed|completed)|"
    r"having\s+(?:received|failed|progressed|undergone|completed)|"
    r"history\s+of|failed\s+(?:prior\s+)?)\s*(?:[\w-]+\s+){0,4}"
    r"|\b(?:historically|previously|formerly)\b(?:,\s+|\s+)"
    + _DISCOURSE_ADVERB_PAREN
    + r"[^.,;()\n]{0,65}"
    r"|\b(?:outside(?:\s+of)?\s+(?:this|the|our)\s+"
    r"(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+(?:[ab]|/[1234iv]+)?|current|present)\s+){0,2}"
    r"(?:trial|study|protocol|intervention|study\s+protocol|trial\s+protocol)|"
    r"off[- ]?(?:study|trial|protocol)|"
    r"(?:as\s+)?non[- ]?(?:study|trial|protocol)\s+(?:therapy|treatment|care|medication|regimen)|"
    r"in\s+routine\s+(?:clinical\s+)?(?:care|practice)|"
    r"(?:independent(?:ly)?\s+of|separate(?:ly)?\s+from|apart\s+from)\s+(?:this|the|our)\s+(?:trial|study|protocol))"
    r"(?:,\s+|\s+)" + _DISCOURSE_ADVERB_PAREN + r"[^.,;()\n]{0,65}"
    r"|\b(?:"
    + _PERIOD_LEAD_OPT_PAT
    + r")?(?:"
    + _AFTER_FINISHING_STUDY_PAT
    + r"|(?:after|following|upon|subsequent\s+to)\s+"
    r"(?:(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment\s+period|intervention\s+period|study\s+period|trial\s+period)"
    r"(?:\s+(?:ended|concluded|finished|completed|closed|terminated|"
    r"had\s+(?:ended|concluded|finished|completed|closed|terminated)|"
    r"was\s+(?:completed|concluded|terminated|ended))|(?=\s*(?:[,.;)]|$)))|"
    r"(?:the\s+)?(?:end|conclusion|completion|termination|close|cessation|discontinuation)\s+of\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment|intervention|study\s+period|trial\s+period)|"
    r"(?:completing|finishing|concluding|exiting|leaving|discontinuing|withdrawing\s+from|withdrawal\s+from)\s+"
    r"(?:(?:treatment|therapy)\s+(?:in|on)\s+)?"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}"
    r"(?:study|trial|protocol|treatment|intervention)|"
    r"(?:study|trial|protocol|treatment)\s+(?:completion|end|conclusion|termination|exit|withdrawal|discontinuation|cessation))|"
    r"once\s+(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment\s+period|intervention\s+period|study\s+period|trial\s+period)\s+"
    r"(?:ended|concluded|finished|completed|closed|terminated|"
    r"had\s+(?:ended|concluded|finished|completed|closed|terminated)|"
    r"was\s+(?:completed|concluded|terminated|ended))|"
    r"(?:(?:during|in)\s+(?:the\s+)?)?post[- ]?(?:trial|study|protocol)(?:\s+(?:period|phase|follow[- ]?up|care|setting|therapy|treatment))?)"
    r"(?:,\s+|\s+)" + _DISCOURSE_ADVERB_PAREN + r"[^.,;()\n]{0,85}"
    r"|\b(?:" + _PERIOD_LEAD_OPT_PAT + r")?(?:before|prior\s+to)\s+"
    r"(?:(?:entering|enrolling\s+in|starting|initiating|beginning|joining|participating\s+in)\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)|"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)\s+"
    r"(?:began|started|commenced|initiated|opened|launched|enrolled|was\s+(?:started|initiated|launched|opened))|"
    r"(?:the\s+)?(?:start|beginning|initiation|commencement|onset|launch|opening)\s+of\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)|"
    r"(?:study|trial|treatment|protocol)\s+(?:entry|enrollment|enrolment|initiation|start|beginning|commencement|randomi[sz]ation|baseline)|"
    r"enrollment|enrolment|randomi[sz]ation|screening|baseline|inclusion|entry)"
    r"(?:,\s+|\s+)" + _DISCOURSE_ADVERB_PAREN + r"[^.,;()\n]{0,65}"
    r"|\b(?:(?:eligibility|inclusion)\s+criteri(?:on|a)|to\s+be\s+eligible|"
    r"(?:were|was|are|is)\s+eligible\s+if|eligible\s+(?:for\s+(?:enrollment|enrolment|inclusion|entry|the\s+(?:study|trial)|this\s+(?:study|trial))|if))"
    r"[^.;()\n]{0,75}"
    r"|\b(?:after|following|upon|despite|subsequent\s+to)\s+"
    r"(?:(?:disease|tumor|tumour|radiographic|clinical|biochemical)\s+)?"
    r"(?:progression|relapse|recurrence|failure|intolerance|resistance|toxicity|discontinuation)\s+"
    r"(?:on|with|to|after|following|during|of)\s+(?:[\w-]+\s+){0,3}"
    r"|\b(?:progressed|relapsed|recurred|failed)\s+(?:on|after|during|following|despite|with)\s+(?:[\w-]+\s+){0,3}"
    r"|\b(?:following|after)\s+(?:prior|previous)\s+(?:[\w-]+\s+){0,3}"
    r"|\b(?:exposed|exposure)\s+to\s+(?:prior\s+|previous\s+)?(?:[\w-]+\s+){0,2}"
    r"|\bpost[- ])$",
    re.IGNORECASE,
)

# Explicit active study-assignment phrasing overriding a generic "eligible patients" subject
# (e.g. "Eligible patients for enrollment were randomized to receive cisplatin").
_ACTIVE_STUDY_ASSIGNMENT_RE = re.compile(
    r"\b(?:were|was|are)\s+(?:randomly\s+)?(?:randomi[sz]ed|assigned|allocated)\b",
    re.IGNORECASE,
)

# Negation, exclusion, or ineligibility cues immediately following a term in the same clause.
_TERM_NEGATION_AFTER_RE = re.compile(
    r"^(?:[- ]?(?:free|ineligible|intolerant|na[iï]ve|refractory|resistant|excluded)\b|"
    r"(?:[;,]\s*|\s+)(?:\(?\s*)(?:(?:[\w',()-]+\s+){0,16})?"
    r"(?:(?:but|however|although|though|albeit|yet)\s+)?"
    r"(?:not|never|no\s+longer)\s+(?:(?:given|administered|received|used|delivered|provided|permitted|allowed|assigned|part\s+of)\s+)?"
    r"(?:during|in|within|on|for|as\s+part\s+of)\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|current|present|clinical|phase\s+[1234iv]+)\s+){0,2}"
    r"(?:trial|study|protocol|treatment|intervention|period|phase)\b|"
    r"(?:[;,]\s*|\s+)(?:(?:[\w',()-]+\s+){0,14})?(?:(?:but|however|although|though|yet)\s+)?"
    r"(?:none|neither|no\s+(?:patients?|participants?|subjects?))\b[^.\n]{0,80}\b"
    r"(?:during|in|within|for|as\s+part\s+of)\s+(?:this|the|our)\s+(?:trial|study|protocol|period|phase)\b|"
    r"\s+(?:(?:[\w,-]+\s+){0,5}(?:was|were|is|are|be|been)\s+(?:not\s+)?"
    r"(?:excluded|prohibited|disallowed|withheld|omitted|avoided|contraindicated|ineligible|"
    r"(?:an?\s+)?exclusion\s+criteri(?:on|a)|"
    r"not\s+(?:used|permitted|allowed|administered|given|included|eligible|enrolled|enroled|received))|"
    r"(?:[\w,-]+\s+){0,4}(?:was|were|is|are)\s+not\s+(?:used|given|administered|included|permitted|allowed|evaluated|studied|eligible|enrolled|received|part\s+of)\b|"
    r"(?:(?:patients?|participants?|subjects?|cases?|individuals?|diabetes|mellitus|disease|therapy|treatment)\s+){0,3}"
    r"(?:excluded|ineligible|prohibited|disallowed|omitted|not\s+(?:eligible|included|enrolled))\b|"
    r"exclusion(?:\s+criteri(?:on|a))?\b))",
    re.IGNORECASE,
)

_INTERVENTION_PRIOR_AFTER_RE = re.compile(
    r"^(?:[- ]?(?:pre[- ]?treated|refractory|resistant|intolerant|ineligible|na[iï]ve|"
    r"exposed|experienced|failure|progression|relapse)\b|"
    r"\s+had\s+(?:(?:previously|already|prior|formerly|recently|ever)\s+)?been\s+"
    r"(?:administered|given|received|used|prescribed|initiated|started|completed)\b|"
    r"(?:[;,]\s*|\s+)(?:\(?\s*)(?:(?:[\w',()-]+\s+){0,20})?(?:"
    + _AFTER_FINISHING_STUDY_PAT
    + r"\b|"
    r"(?:before|prior\s+to)\s+(?:(?:entering|enrolling\s+in|starting|initiating|beginning|joining|participating\s+in)\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)|"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)\s+"
    r"(?:began|started|commenced|initiated|opened|launched|enrolled|was\s+(?:started|initiated|launched|opened))|"
    r"(?:the\s+)?(?:start|beginning|initiation|commencement|onset|launch|opening)\s+of\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)|"
    r"(?:study|trial|treatment|protocol)\s+(?:entry|enrollment|enrolment|initiation|start|beginning|commencement|randomi[sz]ation|baseline)|"
    r"enrollment|enrolment|randomi[sz]ation|screening|baseline|inclusion|entry|"
    r"starting\s+(?:study|trial|assigned|randomi[sz]ed|investigational)\s+(?:therapy|treatment|drug))\b|"
    r"outside(?:\s+of)?\s+(?:this|the|our)\s+"
    r"(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial|protocol|intervention)\b|"
    r"off[- ]?(?:study|trial|protocol)\b|"
    r"(?:after|following|upon|subsequent\s+to)\s+(?:(?:this|the|our)\s+"
    r"(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment\s+period|intervention\s+period|study\s+period|trial\s+period)"
    r"(?:\s+(?:ended|concluded|finished|completed|closed|terminated|"
    r"had\s+(?:ended|concluded|finished|completed|closed|terminated)|"
    r"was\s+(?:completed|concluded|terminated|ended))|(?=\s*(?:[,.;)]|$)))|"
    r"(?:the\s+)?(?:end|conclusion|completion|termination|close|cessation|discontinuation)\s+of\s+"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment|intervention|study\s+period|trial\s+period)|"
    r"(?:completing|finishing|concluding|exiting|leaving|discontinuing|withdrawing\s+from|withdrawal\s+from)\s+"
    r"(?:(?:treatment|therapy)\s+(?:in|on)\s+)?"
    r"(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}"
    r"(?:study|trial|protocol|treatment|intervention)|"
    r"(?:study|trial|protocol|treatment)\s+(?:completion|end|conclusion|termination|exit|withdrawal|discontinuation|cessation))\b|"
    r"once\s+(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|blinded|double[- ]blind|main|primary|core|parent)\s+){0,2}"
    r"(?:study|trial|protocol|treatment\s+period|intervention\s+period|study\s+period|trial\s+period)\s+"
    r"(?:ended|concluded|finished|completed|closed|terminated|"
    r"had\s+(?:ended|concluded|finished|completed|closed|terminated)|"
    r"was\s+(?:completed|concluded|terminated|ended))\b|"
    r"(?:(?:during|in)\s+(?:the\s+)?)?post[- ]?(?:trial|study|protocol)\b|"
    r"as\s+(?:a\s+|an\s+)?(?:subsequent|post[- ]?(?:trial|study))\s+(?:therapy|treatment|chemotherapy|regimen|care)\b|"
    r"(?:as\s+(?:a\s+|an\s+)?)?(?:prior|previous|earlier|first[- ]line|preceding|baseline|pre[- ]?study)\s+"
    r"(?:therapy|treatment|chemotherapy|regimen|line|eligibility\s+requirement)\b|"
    r"in\s+(?:a\s+|an\s+|the\s+)?(?:prior|previous|earlier|preceding|historical|external|separate)\s+"
    r"(?:(?:phase\s+[1234iv]+(?:[ab]|/[1234iv]+)?|comparator|control)\s+){0,2}"
    r"(?:line|regimen|therapy|treatment|study|trial|cohort)\b|"
    r"previously\b))",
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

# Paired/mutually discriminating diagnostic qualifier groups preserved on condition phrases even
# when a general token like "acute" or "type" is in _DOMAIN_STOPWORDS.
_CONDITION_SUBTYPE_GROUPS: tuple[tuple[tuple[str, re.Pattern[str]], ...], ...] = (
    (
        ("acute", re.compile(r"\bacute\b", re.IGNORECASE)),
        ("chronic", re.compile(r"\bchronic\b", re.IGNORECASE)),
    ),
    (
        ("type_1", re.compile(r"\btype\s*(?:1|i)\b|\bt1dm\b", re.IGNORECASE)),
        ("type_2", re.compile(r"\btype\s*(?:2|ii)\b|\bt2dm\b", re.IGNORECASE)),
    ),
    (
        ("non_small_cell", re.compile(r"\bnon[- ]small[- ]cell\b|\bnsclc\b", re.IGNORECASE)),
        (
            "small_cell",
            re.compile(r"(?<!non[- ])(?<!non)\bsmall[- ]cell\b|\bsclc\b", re.IGNORECASE),
        ),
    ),
    (
        ("hep_b", re.compile(r"\bhepatitis\s+b\b|\bhbv\b", re.IGNORECASE)),
        ("hep_c", re.compile(r"\bhepatitis\s+c\b|\bhcv\b", re.IGNORECASE)),
    ),
)

_CONDITION_SUBTYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    item for group in _CONDITION_SUBTYPE_GROUPS for item in group
)

_SUBTYPE_COMPETITORS: dict[str, tuple[re.Pattern[str], ...]] = {
    name: tuple(other_pat for other_name, other_pat in group if other_name != name)
    for group in _CONDITION_SUBTYPE_GROUPS
    for name, _ in group
}


_TX_NOUN_PAT = (
    r"(?:treatments?|therap(?:y|ies)|agents?|drugs?|regimens?|medications?|"
    r"interventions?|compounds?|chemotherap(?:y|ies)|exposures?|administrations?|courses?)"
)

# Anaphoric back-references in a following clause/sentence (across ";" or ".") that qualify the
# temporal, spatial, or study-period scope of the immediately preceding treatment assignment
# (e.g. "these treatments were confined to the period after both cohorts had finished the trial").
_ANAPHORIC_TX_QUALIFIER_START_RE = re.compile(
    r"^(?:(?:however|though|nevertheless|nonetheless|specifically|notably|importantly),?\s+)?"
    r"(?:(?:neither|none|both|each|all)\s+of\s+(?:these|those|the(?:\s+(?:two|three|aforementioned|preceding|foregoing|latter|above|prior|subsequent))?|them|which)\s*"
    r"(?:(?:(?:two|three|study|prior|subsequent|latter)\s+)?" + _TX_NOUN_PAT + r")?"
    r"|(?:these|those|this|that|both|such|all\s+such|neither|none|"
    r"the\s+(?:two|three|aforementioned|preceding|foregoing|latter|above|same))\s+"
    r"(?:(?:two|three|study|prior|subsequent|latter)\s+)?"
    + _TX_NOUN_PAT
    + r"|(?:(?:the\s+)?(?:use|administration|receipt|delivery|timing|provision)\s+of\s+"
    r"(?:these|those|this|that|both|such|either|neither)\s+" + _TX_NOUN_PAT + r")"
    r"|(?:their|its)\s+(?:use|administration|receipt|delivery|timing|provision)"
    r"|(?:they|it|both|neither|none)\s+(?:were|was|is|are|occurred|took\s+place|happened))\b",
    re.IGNORECASE,
)

# Anaphoric treatment back-references appearing anywhere in a clause (including object position,
# e.g. "The protocol did not include either drug", "The study excluded both agents").
_ANAPHORIC_TX_REF_RE = re.compile(
    r"\b(?:"
    r"(?:either|neither|both|none|each|all|any)\s+of\s+"
    r"(?:these|those|the(?:\s+(?:two|three|aforementioned|preceding|foregoing|latter|above|prior|subsequent))?|them|which)"
    r"(?:\s+(?:(?:two|three|study|prior|subsequent|latter)\s+)?" + _TX_NOUN_PAT + r")?"
    r"|(?:either|neither|both|these|those|this|that|such|all\s+such|"
    r"the\s+(?:two|three|aforementioned|preceding|foregoing|latter|above|same))\s+"
    r"(?:(?:two|three|study|prior|subsequent|latter)\s+)?"
    + _TX_NOUN_PAT
    + r"|(?:either|neither|both)\s+(?:one|of\s+them)"
    r"|(?:their|its)\s+(?:use|administration|receipt|delivery|timing|provision|role|status)"
    r")\b",
    re.IGNORECASE,
)

# Dual/plural anaphoric treatment references that can govern two immediately preceding
# single-cohort treatment-assignment clauses (e.g. "Cohort A received cisplatin. Cohort B
# received carboplatin. The protocol did not include either drug.").
_DUAL_OR_PLURAL_ANAPHOR_RE = re.compile(
    r"\b(?:either|neither|both|none\s+of\s+(?:these|those|the|them|which)|"
    r"(?:these|those|all\s+such|the\s+(?:two|three|aforementioned|preceding|foregoing|above))\s+"
    r"(?:(?:two|three|prior|subsequent|latter)\s+)?"
    r"(?:treatments|therapies|agents|drugs|regimens|medications|interventions|compounds|chemotherapies|exposures)|"
    r"their\s+(?:use|administration|receipt|delivery|timing|provision|role|status))\b",
    re.IGNORECASE,
)

# Unresolved study-period or protocol-membership scope statements attached to an anaphoric
# treatment reference (routed to adjudication rather than silently assumed in-study).
_UNRESOLVED_TX_SCOPE_RE = re.compile(
    r"\b(?:"
    r"(?:timing|period|window|schedule|status|role)\b[^.;\n]{0,55}\b"
    r"(?:was|were|is|are|remained|remains)\s+(?:not\s+(?:specified|reported|stated|clear|known|established|defined)|"
    r"unspecified|unclear|unknown|undetermined|uncertain|ambiguous)"
    r"|(?:it\s+(?:was|is)|remains?)\s+(?:unclear|unknown|uncertain|not\s+(?:clear|known|specified|established))\s+"
    r"whether\b[^.;\n]{0,90}\b(?:protocol|study|trial|regimen|during|enrolled|randomi[sz]ed)"
    r"|whether\b[^.;\n]{0,90}\b(?:was|were|is|are)\s+(?:part\s+of|included\s+in|administered\s+during|"
    r"given\s+during|a\s+study|study\s+treatments?)\b[^.;\n]{0,55}\b"
    r"(?:was|is|remained|remains)\s+(?:not\s+(?:specified|reported|stated|clear|known)|unclear|unknown|unspecified)"
    r")\b",
    re.IGNORECASE,
)

# Up to 2 intervening adverbs (e.g. "expressly", "explicitly", "strictly", "also", "ever")
# allowed inside protocol-exclusion predicates so adverb modifiers never break binding.
_OPT_ADV_PAT = r"(?:(?:[a-z]+ly|also|ever|still|actually|indeed|already)\s+){0,2}"

_STUDY_ENTITY_NP = (
    r"(?:(?:this|the|our|a|an)\s+)?"
    r"(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|study|trial|active|"
    r"assigned|main|primary|core|current|present|written|approved)\s+){0,3}"
    r"(?:study|trial|protocol|regimen|intervention|arm|treatment\s+plan|study\s+plan)"
)

_STUDY_TX_PREDICATE_NP = (
    r"(?:an?\s+)?(?:(?:assigned|randomi[sz]ed|investigational|experimental|active|"
    r"protocol[- ]specified|allocated|evaluated|tested)\s+)*"
    r"(?:study|trial|protocol|assigned|randomi[sz]ed|investigational|experimental|allocated)\s+"
    r"(?:treatment|therap(?:y|ies)|drug|agent|medication|regimen|intervention|arm)s?"
)

_PASSIVE_STUDY_MEMBERSHIP_PAT = (
    r"(?:part\s+of|a\s+component\s+of|under\s+investigation\s+in|"
    r"(?:being\s+)?(?:included|incorporated|involved|covered|encompassed|"
    r"assigned|allocated|randomi[sz]ed|evaluated|investigated|studied|tested|examined|"
    r"permitted|allowed|authori[sz]ed|prescribed|specified|required|"
    r"given|administered|delivered|provided|dispensed|received|used|utili[sz]ed|employed)\s+"
    r"(?:in|into|during|within|under|by|per|on|for|as\s+part\s+of|as\s+a\s+component\s+of|"
    r"as|under\s+the\s+terms\s+of|according\s+to|pursuant\s+to))\s+" + _STUDY_ENTITY_NP
)

_PROTOCOL_NEGATED_INCLUDE_VERB_PAT = (
    r"(?:include|incorporate|involve|contain|cover|encompass|evaluate|test|study|assess|"
    r"investigate|examine|assign|allocate|administer|give|deliver|provide|dispense|"
    r"use|utili[sz]e|employ|permit|allow|authori[sz]e|prescribe|specify|require)"
)

_PROTOCOL_PAST_INCLUDE_VERB_PAT = (
    r"(?:included|incorporated|involved|contained|covered|encompassed|evaluated|tested|"
    r"studied|assessed|investigated|examined|assigned|allocated|administered|gave|"
    r"delivered|provided|dispensed|used|utili[sz]ed|employed|permitted|allowed|"
    r"authori[sz]ed|prescribed|specified|required)"
)

_PROTOCOL_ACTIVE_EXCLUDE_VERB_PAT = (
    r"(?:excluded|excludes|omitted|omits|prohibited|prohibits|disallowed|disallows|"
    r"forbade|forbid|forbids|barred|bars|banned|bans|withheld|withholds|avoided|avoids|"
    r"precluded|precludes|ruled\s+out|left\s+out|eliminated|removed)"
)

_IN_STUDY_LEADING_PREP_PAT = (
    r"(?:under|per|in|within|during|on|by|according\s+to|pursuant\s+to|"
    r"under\s+the\s+terms\s+of|as\s+part\s+of)\s+" + _STUDY_ENTITY_NP
)

# Explicit study-membership or treatment-role exclusions in both subject position ("Neither of
# these drugs was a study treatment", "Neither agent was administered under the protocol",
# "These drugs were not study treatments") and object position ("The protocol did not include
# either drug", "The study protocol expressly excluded both drugs"), distinct from clinical
# efficacy/safety outcome statements ("Neither drug improved survival").
_NON_STUDY_TX_EXCLUSION_RE = re.compile(
    r"\b(?:"
    r"(?:neither|none)\b[^.\n]{0,70}\b(?:"
    r"(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+"
    + _OPT_ADV_PAT
    + r"(?:"
    + _STUDY_TX_PREDICATE_NP
    + r"|"
    + _PASSIVE_STUDY_MEMBERSHIP_PAT
    + r")|"
    + _OPT_ADV_PAT
    + r"(?:belong(?:s|ed)?\s+to|constitute(?:s|d)?|represent(?:s|ed)?|served?\s+as)\s+"
    r"(?:(?:an?\s+|the\s+|this\s+|our\s+)?"
    + _STUDY_TX_PREDICATE_NP
    + r"|"
    + _STUDY_ENTITY_NP
    + r"))"
    r"|(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+(?:not|never|no\s+longer)\s+"
    + _OPT_ADV_PAT
    + r"(?:"
    + _STUDY_TX_PREDICATE_NP
    + r"|"
    + _PASSIVE_STUDY_MEMBERSHIP_PAT
    + r")"
    r"|(?:was|were|is|are|served?\s+as|represented?|constituted?)\s+"
    + _OPT_ADV_PAT
    + r"(?:(?:only|solely|strictly|exclusively)\s+)?(?:an?\s+)?"
    r"(?:non[- ]?(?:study|trial|protocol)|off[- ]?(?:study|trial|protocol|label)|"
    r"concomitant|background|rescue|salvage|supportive|ancillary|adjunctive|standard[- ]of[- ]care|routine[- ]care|"
    r"prior|previous|subsequent|post[- ]?(?:trial|study)|pre[- ]?(?:study|trial))\s+"
    r"(?:treatment|therap(?:y|ies)|drug|agent|medication|regimen|intervention|care)s?"
    r"|"
    + _OPT_ADV_PAT
    + r"(?:predated|preceded)\s+(?:randomi[sz]ation|enrollment|enrolment|this\s+(?:trial|study)|the\s+(?:trial|study)|study\s+(?:entry|start))"
    r"|(?<!neither\s)(?<!none\s)(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+"
    + _OPT_ADV_PAT
    + r"(?:excluded|omitted|prohibited|disallowed|withheld|barred|banned|forbidden|precluded)\s+"
    r"(?:from|by|under|in)\s+"
    + _STUDY_ENTITY_NP
    + r"|(?:(?:the|this|our)\s+)?(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+|study|trial|active|assigned|protocol[- ]assigned|protocol[- ]specified|written|approved)\s+){0,3}"
    r"(?:protocol|study|trial|regimen|intervention|design|treatment\s+plan|"
    r"(?:study|trial|protocol|assigned|protocol[- ]assigned|randomi[sz]ed)\s+(?:therapy|treatment))\s+"
    r"(?:(?:did|do|does|would|could|should|will)\s+not\s+"
    + _OPT_ADV_PAT
    + _PROTOCOL_NEGATED_INCLUDE_VERB_PAT
    + r"|never\s+"
    + _OPT_ADV_PAT
    + _PROTOCOL_PAST_INCLUDE_VERB_PAT
    + r"|(?:(?:had|has|have)\s+)?"
    + _OPT_ADV_PAT
    + _PROTOCOL_ACTIVE_EXCLUDE_VERB_PAT
    + r"|(?:was|were|is|are)\s+"
    + _OPT_ADV_PAT
    + r"(?:devoid\s+of|without|free\s+of))"
    r"|" + _IN_STUDY_LEADING_PREP_PAT + r"\s*,\s*(?:"
    r"(?:neither|none)\b[^.;\n]{0,55}\b(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+"
    + _OPT_ADV_PAT
    + r"(?:given|administered|delivered|provided|dispensed|received|used|utili[sz]ed|employed|"
    r"included|incorporated|assigned|allocated|evaluated|studied|tested|permitted|allowed|prescribed|specified)"
    r"|[^.;\n]{0,65}\b(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+"
    r"(?:(?:not|never|no\s+longer)\s+"
    + _OPT_ADV_PAT
    + r"(?:given|administered|delivered|provided|dispensed|received|used|utili[sz]ed|employed|"
    r"included|incorporated|assigned|allocated|evaluated|studied|tested|permitted|allowed|prescribed|specified)|"
    + _OPT_ADV_PAT
    + r"(?:excluded|omitted|prohibited|disallowed|withheld|barred|banned|forbidden|precluded)))"
    r"|no\s+(?:(?:randomized|randomised|clinical|study|trial|protocol|active|assigned)\s+){0,2}"
    r"(?:protocol|study|trial|arm|cohort|group|regimen|intervention)\s+"
    + _OPT_ADV_PAT
    + _PROTOCOL_PAST_INCLUDE_VERB_PAT
    + r"|(?:we|the\s+(?:authors?|investigators?|trialists?)|authors?|investigators?|trialists?)\s+"
    r"(?:(?:(?:did|do|would|could)\s+not\s+"
    + _OPT_ADV_PAT
    + _PROTOCOL_NEGATED_INCLUDE_VERB_PAT
    + r"|never\s+"
    + _OPT_ADV_PAT
    + _PROTOCOL_PAST_INCLUDE_VERB_PAT
    + r")\s+(?:(?:either|neither|both|any|these|those|such)\b|"
    r"[^.;\n]{0,65}\b(?:in|into|as\s+part\s+of|during|within|under|per)\s+"
    + _STUDY_ENTITY_NP
    + r")"
    r"|(?:(?:had|has|have)\s+)?"
    + _OPT_ADV_PAT
    + _PROTOCOL_ACTIVE_EXCLUDE_VERB_PAT
    + r"\s+(?:(?:either|neither|both|these|those|such)\s+"
    + _TX_NOUN_PAT
    + r"|(?:either|neither|both)\s+(?:one|of\s+(?:these|those|the|them))"
    r"|[^.;\n]{0,65}\bfrom\s+" + _STUDY_ENTITY_NP + r"))"
    r")\b",
    re.IGNORECASE,
)

_RESTRICTIVE_SCOPE_CUE_RE = re.compile(
    r"\b(?:confined\s+to|restricted\s+to|limited\s+to|occurred\s+(?:only|solely|exclusively)|"
    r"(?:were|was)\s+(?:only|solely|exclusively)\s+(?:given|administered|received|used|delivered|provided)|"
    r"(?:were|was)\s+(?:given|administered|received|used|delivered|provided)\s+(?:only|solely|exclusively)|"
    r"(?:were|was)\s+not\s+(?:given|administered|received|used|delivered|provided|part\s+of)|"
    r"neither\b[^.\n]{0,60}\b(?:during|in|within)\s+(?:this|the|our)\s+(?:trial|study|protocol))\b",
    re.IGNORECASE,
)

_EXPLICIT_IN_STUDY_PERIOD_RE = re.compile(
    r"\b(?:during|within|in)\s+(?:this|the|our)\s+"
    r"(?:(?:active|randomized|randomised|blinded|double[- ]blind|clinical|phase\s+[1234iv]+|main|core)\s+){0,2}"
    r"(?:trial|study|protocol)\b|"
    r"\b(?:active|assigned|randomi[sz]ed|study|trial)\s+(?:treatment|intervention)\s+period\s+"
    r"(?:of|during|in)\s+(?:this|the|our)\s+(?:trial|study|protocol)\b",
    re.IGNORECASE,
)


def _clause_is_backref_treatment_qualifier(prev_clause: str, cur_clause: str) -> bool:
    """Return True when ``cur_clause`` restricts, negates, or renders unresolved the study-period or study-treatment status of ``prev_clause``."""
    prev_head = prev_clause.split("; ", 1)[0]
    if not _TREATMENT_ASSIGNMENT_VERB_RE.search(prev_head):
        return False
    # Never let a cohort-specific exclusion (e.g. "For cohort B, the protocol excluded carboplatin")
    # bind to a clause that belongs strictly to a different cohort ("Cohort A received cisplatin").
    cur_labels = _extract_named_cohort_labels(cur_clause)
    if cur_labels and not _ALL_COHORTS_CUE_RE.search(cur_clause):
        prev_labels = _extract_named_cohort_labels(prev_head)
        if prev_labels and not (prev_labels & cur_labels):
            return False
    probe = f" {cur_clause}"
    has_non_in_study = bool(
        _INTERVENTION_PRIOR_AFTER_RE.search(probe)
        or _TERM_NEGATION_AFTER_RE.search(probe)
        or _NON_STUDY_TX_EXCLUSION_RE.search(cur_clause)
        or (
            _EXTERNAL_COHORT_CUE_RE.search(cur_clause)
            and not _CURRENT_COHORT_SHIFT_RE.search(cur_clause)
        )
    )
    has_explicit_in_study = bool(_EXPLICIT_IN_STUDY_PERIOD_RE.search(cur_clause))
    is_anaphoric = bool(
        _ANAPHORIC_TX_QUALIFIER_START_RE.search(cur_clause)
        or _ANAPHORIC_TX_REF_RE.search(cur_clause)
    )
    is_restrictive = bool(
        _RESTRICTIVE_SCOPE_CUE_RE.search(cur_clause)
        or _NON_STUDY_TX_EXCLUSION_RE.search(cur_clause)
    )
    is_unresolved_scope = bool(_UNRESOLVED_TX_SCOPE_RE.search(cur_clause))

    if is_anaphoric:
        if has_non_in_study or is_unresolved_scope:
            return True
        # An anaphoric confinement/restriction that does NOT explicitly confirm the active study
        # period cannot be ignored — attach it so unresolved scope routes to adjudication.
        if is_restrictive and not has_explicit_in_study:
            return True
        return False

    # Explicit drug re-mention with restrictive or non-study-treatment exclusion when prev_clause
    # lacks an explicit in-study period anchor (e.g. "Cohorts A and B received cisplatin and
    # carboplatin, respectively; neither cisplatin nor carboplatin was a study treatment.",
    # "The protocol did not include cisplatin or carboplatin.").
    if is_restrictive and has_non_in_study and not _EXPLICIT_IN_STUDY_PERIOD_RE.search(prev_head):
        prev_toks = _domain_tokens([prev_head]) - _POPULATION_GENERIC_MODIFIERS
        cur_toks = _domain_tokens([cur_clause]) - _POPULATION_GENERIC_MODIFIERS
        if prev_toks & cur_toks:
            return True
    return False


def _split_article_clauses(article_title: str, abstract_text: str) -> list[tuple[bool, str]]:
    """Return ``(is_title, clause_text)`` pairs while keeping leading, trailing, and back-referring qualifiers attached."""
    clauses: list[tuple[bool, str]] = []
    if article_title.strip():
        clauses.append((True, article_title.strip()))
    abstract_clauses: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        sentence = sentence.strip()
        if not sentence:
            continue
        merged: list[str] = []
        for raw_frag in _INTRA_SENTENCE_CLAUSE_SPLIT_RE.split(sentence):
            frag = raw_frag.strip()
            if not frag:
                continue
            # Preserve predicate-less leading qualifiers (e.g. "Before enrollment, however, cohorts A..."),
            # dependent subordinating leading clauses across parenthetical discourse markers
            # (e.g. "When prior therapy failed, however, cohorts A...", "Before patients received X, however, ..."),
            # and parenthetical discourse-adverb continuations without a new subject.
            is_leading_qualifier_continuation = bool(
                merged
                and (
                    not _FINITE_CLAUSE_PREDICATE_RE.search(merged[-1])
                    or _DISCOURSE_ADVERB_VERB_CONT_RE.search(frag)
                    or (
                        _LEADING_SUBORDINATE_CLAUSE_RE.search(merged[-1])
                        and _PARENTHETICAL_DISCOURSE_START_RE.search(frag)
                    )
                )
            )
            is_trailing_qualifier = bool(
                merged
                and _TRAILING_SCOPE_QUALIFIER_RE.search(frag)
                and not (
                    _CURRENT_COHORT_SHIFT_RE.search(frag)
                    and _TREATMENT_ASSIGNMENT_VERB_RE.search(frag)
                    and not _QUALIFIER_NEG_OR_PRIOR_CUE_RE.search(frag)
                )
            )
            if is_leading_qualifier_continuation or is_trailing_qualifier:
                merged[-1] = f"{merged[-1]}, {frag}"
            else:
                merged.append(frag)
        abstract_clauses.extend(merged)

    # Second pass: re-attach following semicolon/sentence-level anaphoric or restrictive scope
    # qualifiers onto the treatment assignment clause(s) they govern (delimited by "; ").
    # Anaphoric back-references bind to the most recent preceding treatment-assignment clause
    # (stepping back across intervening non-assignment sentences such as follow-up duration),
    # and dual/plural anaphoric exclusions (e.g. "The protocol did not include either drug") bind
    # across two immediately preceding single-cohort assignment clauses, stopping at any
    # non-assignment clause or explicit in-study period anchor.
    attached: list[str] = []
    for clause in abstract_clauses:
        is_anaphoric_clause = bool(
            _ANAPHORIC_TX_QUALIFIER_START_RE.search(clause) or _ANAPHORIC_TX_REF_RE.search(clause)
        )
        if attached and _clause_is_backref_treatment_qualifier(attached[-1], clause):
            target_idx = len(attached) - 1
            last_head = attached[target_idx].split("; ", 1)[0]
            last_is_multi = bool(
                _RESPECTIVELY_RE.search(last_head)
                or len(_extract_named_cohort_labels(last_head)) >= 2
            )
            attached[target_idx] = f"{attached[target_idx]}; {clause}"
            if (
                not last_is_multi
                and _DUAL_OR_PLURAL_ANAPHOR_RE.search(clause)
                and target_idx >= 1
                and not _EXPLICIT_IN_STUDY_PERIOD_RE.search(
                    attached[target_idx - 1].split("; ", 1)[0]
                )
                and _clause_is_backref_treatment_qualifier(attached[target_idx - 1], clause)
            ):
                attached[target_idx - 1] = f"{attached[target_idx - 1]}; {clause}"
        elif (
            attached
            and is_anaphoric_clause
            and (
                _RESTRICTIVE_SCOPE_CUE_RE.search(clause)
                or _NON_STUDY_TX_EXCLUSION_RE.search(clause)
                or _UNRESOLVED_TX_SCOPE_RE.search(clause)
            )
        ):
            bound_earlier = False
            for idx in range(len(attached) - 1, -1, -1):
                head_i = attached[idx].split("; ", 1)[0]
                if not _TREATMENT_ASSIGNMENT_VERB_RE.search(head_i):
                    continue
                if _clause_is_backref_treatment_qualifier(attached[idx], clause):
                    is_multi_i = bool(
                        _RESPECTIVELY_RE.search(head_i)
                        or len(_extract_named_cohort_labels(head_i)) >= 2
                    )
                    attached[idx] = f"{attached[idx]}; {clause}"
                    if (
                        not is_multi_i
                        and _DUAL_OR_PLURAL_ANAPHOR_RE.search(clause)
                        and idx >= 1
                        and not _EXPLICIT_IN_STUDY_PERIOD_RE.search(
                            attached[idx - 1].split("; ", 1)[0]
                        )
                        and _clause_is_backref_treatment_qualifier(attached[idx - 1], clause)
                    ):
                        attached[idx - 1] = f"{attached[idx - 1]}; {clause}"
                    bound_earlier = True
                break
            if not bound_earlier:
                attached.append(clause)
        elif (
            attached
            and not is_anaphoric_clause
            and (
                _RESTRICTIVE_SCOPE_CUE_RE.search(clause)
                or _NON_STUDY_TX_EXCLUSION_RE.search(clause)
            )
        ):
            bound_earlier = False
            for idx in range(len(attached) - 1, -1, -1):
                if _clause_is_backref_treatment_qualifier(attached[idx], clause):
                    attached[idx] = f"{attached[idx]}; {clause}"
                    bound_earlier = True
                    break
            if not bound_earlier:
                attached.append(clause)
        else:
            attached.append(clause)

    for cleaned in attached:
        clauses.append((False, cleaned))
    return clauses


def _match_attributed_to_external_cohort(clause: str, match_start: int, match_end: int) -> bool:
    """Return True when a match in ``clause`` describes a historical/external/comparator cohort."""
    before_full = clause[:match_start]
    ext_matches = list(_EXTERNAL_COHORT_CUE_RE.finditer(before_full))
    if ext_matches:
        after_last_ext = before_full[ext_matches[-1].end() :]
        if not _CURRENT_COHORT_SHIFT_RE.search(after_last_ext):
            return True
    after_full = clause[match_end:]
    if _EXTERNAL_COHORT_AFTER_RE.search(after_full):
        return True
    return False


def _pattern_occurs_affirmatively_in_clause(
    pattern: re.Pattern[str],
    clause: str,
    *,
    is_title: bool,
    kind: str,
) -> tuple[list[re.Match[str]], bool]:
    """Return ``(affirmative_matches, has_excluded_match)`` for ``pattern`` within one clause."""
    aff_matches: list[re.Match[str]] = []
    has_excl = False
    for m in pattern.finditer(clause):
        if not is_title and _match_attributed_to_external_cohort(clause, m.start(), m.end()):
            has_excl = True
            continue
        before = clause[max(0, m.start() - 180) : m.start()]
        after = clause[m.end() : min(len(clause), m.end() + 240)]
        is_negated = bool(
            _TERM_NEGATION_BEFORE_RE.search(before)
            or _NEGATED_VERB_BEFORE_RE.search(before)
            or _TERM_NEGATION_AFTER_RE.search(after)
        )
        if not is_negated and kind == "intervention":
            prior_before = _INTERVENTION_PRIOR_BEFORE_RE.search(before)
            if prior_before and not (
                "eligible" in prior_before.group(0).lower()
                and "had " not in before.lower()
                and _ACTIVE_STUDY_ASSIGNMENT_RE.search(before[prior_before.start() :])
            ):
                is_negated = True
            elif _INTERVENTION_PRIOR_AFTER_RE.search(after) or _NON_STUDY_TX_EXCLUSION_RE.search(
                after
            ):
                is_negated = True
            elif "; " in clause:
                attached_tail = clause.split("; ", 1)[1]
                if (
                    _NON_STUDY_TX_EXCLUSION_RE.search(attached_tail)
                    or _UNRESOLVED_TX_SCOPE_RE.search(attached_tail)
                    or (
                        _RESTRICTIVE_SCOPE_CUE_RE.search(attached_tail)
                        and not _EXPLICIT_IN_STUDY_PERIOD_RE.search(attached_tail)
                    )
                ):
                    # Unresolved restrictive, study-period, or non-study exclusion attached to this treatment clause -> fail closed.
                    is_negated = True
        if is_negated:
            has_excl = True
            continue
        if is_title:
            aff_matches.append(m)
        elif kind == "condition" and _AFFIRMATIVE_CONDITION_CUE_RE.search(clause):
            aff_matches.append(m)
        elif kind == "intervention" and _AFFIRMATIVE_INTERVENTION_CUE_RE.search(clause):
            aff_matches.append(m)
        elif kind == "title":
            aff_matches.append(m)
    return aff_matches, has_excl


def _term_occurs_affirmatively_in_clause(
    term: str,
    clause: str,
    *,
    is_title: bool,
    kind: str,
) -> tuple[bool, bool]:
    """Return ``(has_affirmative_match, has_excluded_match)`` for ``term`` within one clause."""
    pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
    aff_matches, has_excl = _pattern_occurs_affirmatively_in_clause(
        pattern, clause, is_title=is_title, kind=kind
    )
    return bool(aff_matches), has_excl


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


def _pattern_exclusively_negated(
    pattern: re.Pattern[str],
    clauses: list[tuple[bool, str]],
    *,
    kind: str,
) -> bool:
    """Return True when ``pattern`` appears ONLY in negated/excluded context across clauses."""
    any_aff = False
    any_excl = False
    for is_title, clause in clauses:
        aff_matches, has_excl = _pattern_occurs_affirmatively_in_clause(
            pattern, clause, is_title=is_title, kind=kind
        )
        any_aff = any_aff or bool(aff_matches)
        any_excl = any_excl or has_excl
    return any_excl and not any_aff


_POPULATION_GENERIC_MODIFIERS: frozenset[str] = frozenset(
    {
        "enrolled",
        "enroled",
        "enrollment",
        "enrolment",
        "randomization",
        "randomisation",
        "screening",
        "baseline",
        "entry",
        "initiation",
        "eligible",
        "ineligible",
        "current",
        "present",
        "included",
        "remaining",
        "other",
        "another",
        "additional",
        "consecutive",
        "consenting",
        "evaluated",
        "evaluable",
        "analyzed",
        "analysed",
        "assessed",
        "screened",
        "treated",
        "untreated",
        "naive",
        "active",
        "intervention",
        "assigned",
        "allocated",
        "overall",
        "total",
        "male",
        "female",
        "older",
        "younger",
        "young",
        "aged",
        "hospitalized",
        "hospitalised",
        "outpatient",
        "outpatients",
        "inpatient",
        "inpatients",
        "newly",
        "diagnosed",
        "previously",
        "refractory",
        "relapsed",
        "recurrent",
        "metastatic",
        "advanced",
        "unresectable",
        "resectable",
        "localized",
        "localised",
        "locally",
        "early",
        "late",
        "stage",
        "severe",
        "moderate",
        "mild",
        "persistent",
        "symptomatic",
        "asymptomatic",
        "confirmed",
        "documented",
        "idiopathic",
        "primary",
        "secondary",
        "postmenopausal",
        "premenopausal",
        "pregnant",
        "pediatric",
        "paediatric",
        "geriatric",
        "adolescent",
        "adolescents",
        "infant",
        "infants",
        "neonatal",
        "neonate",
        "neonates",
        "veterans",
        "responders",
        "nonresponders",
        "high",
        "risk",
        "intermediate",
        "positive",
        "negative",
        "known",
        "without",
        "during",
        "after",
        "before",
        "outside",
        "off",
        "began",
        "started",
        "commenced",
        "launched",
        "opened",
        "ended",
        "concluded",
        "finished",
        "terminated",
        "closed",
        "completion",
        "conclusion",
        "post",
        "while",
        "whereas",
        "however",
        "though",
        "nevertheless",
        "nonetheless",
        "therefore",
        "moreover",
        "furthermore",
        "meanwhile",
        "instead",
        "indeed",
        "under",
        "over",
        "between",
        "among",
        "across",
        "into",
        "onto",
        "about",
        "then",
        "also",
        "only",
        "each",
        "both",
        "most",
        "some",
        "many",
        "such",
        "same",
        "different",
        "standard",
        "usual",
        "care",
        "comparator",
        "placebo",
        "oral",
        "daily",
        "weekly",
        "dose",
        "doses",
        "plus",
        "alone",
        "regimen",
        "combination",
        "monotherapy",
        "maintenance",
        "induction",
        "adjuvant",
        "neoadjuvant",
        "systemic",
        "topical",
        "inhaled",
        "intravenous",
        "subcutaneous",
        "intravitreal",
        "arm",
        "arms",
        "group",
        "groups",
        "cohort",
        "cohorts",
        "were",
        "have",
        "been",
        "received",
        "receiving",
        "given",
        "administered",
        "undergoing",
        "underwent",
        "participating",
        "selected",
        "randomly",
        "randomised",
        "randomized",
        "these",
        "those",
        "this",
        "that",
        "their",
        "with",
        "from",
        "than",
        "when",
        "where",
        "here",
        "there",
    }
)

_POP_PRE_MODIFIER_RE = re.compile(
    r"\b([a-z][a-z0-9-]*(?:\s+[a-z][a-z0-9-]*){0,3})\s+"
    r"(?:patients?|participants?|subjects?|cohort|cohorts|group|groups|cases?|individuals?|adults?|women|men|children)\b",
    re.IGNORECASE,
)

_POP_POST_WITH_RE = re.compile(
    r"\b(?:patients?|participants?|subjects?|those|individuals?|adults?|women|men|children|"
    r"cohort|cohorts|group|groups|cases?)\s+with\s+"
    r"([a-z0-9][a-z0-9\s-]{2,55}?)"
    r"(?=\s+(?:were|was|are|is|had|have|received|receiving|assigned|allocated|randomi[sz]ed|"
    r"treated|given|administered|underwent|enrolled|enroled|included|to\s+receive|versus|vs\.?)\b|[,.;()?!]|$)",
    re.IGNORECASE,
)

_CONTRASTIVE_CLAUSE_START_RE = re.compile(
    r"^\s*(?:while|whereas|in\s+contrast|conversely|meanwhile)\b",
    re.IGNORECASE,
)

_TREATMENT_ASSIGNMENT_VERB_RE = re.compile(
    r"\b(?:received|receiving|assigned\s+to|randomi[sz]ed\s+to|allocated\s+to|"
    r"treated\s+with|given|administered)\b",
    re.IGNORECASE,
)

# Named study cohort / arm / group / part / stratum labels used for cross-sentence coreference.
_COHORT_KIND_NORMALIZE: dict[str, str] = {
    "cohort": "cohort",
    "cohorts": "cohort",
    "group": "group",
    "groups": "group",
    "arm": "arm",
    "arms": "arm",
    "part": "part",
    "parts": "part",
    "stratum": "stratum",
    "strata": "stratum",
    "subgroup": "subgroup",
    "subgroups": "subgroup",
    "subcohort": "subcohort",
    "subcohorts": "subcohort",
}

# Compound or simple cohort identifier token:
#   - Compound hyphenated/underscored/slashed: A-1, A-2, A-1a, A_1, A/1, 1-A, II-A
#     (never multi-letter lowercase English suffixes like "B-cell")
#   - Alphanumeric: A1, B2, 1a, 2B, 1, 2
#   - Roman numeral: I, II, III, IV, Ia, IIb
#   - Single capital letter: A, B, C
_COHORT_ID_CORE = (
    r"(?:"
    r"(?:[A-Z]|I{1,3}V?|\d+[a-zA-Z]?)(?:[-_/](?:\d+[a-zA-Z]?|I{1,3}V?|[A-Z]))+"
    r"|[A-Z]\d+[a-zA-Z]?"
    r"|\d+[a-zA-Z]?"
    r"|I{1,3}V?[a-z]?"
    r"|[A-Z]"
    r")(?![A-Za-z0-9_/-])"
)

_COHORT_ID_SINGLE_LOWER = (
    r"[a-z](?=\s+(?:received|receiving|was|were|had|enrolled|enroled|included|assigned|"
    r"allocated|treated|given|and|or|\)|,|;|\.|$))"
)

_COHORT_KIND_PAT = r"(?i:cohorts?|groups?|arms?|parts?|strat(?:um|a)|subgroups?|subcohorts?)"

_SINGLE_COHORT_LABEL_RE = re.compile(
    r"\b(" + _COHORT_KIND_PAT + r")\s+(" + _COHORT_ID_CORE + r"|" + _COHORT_ID_SINGLE_LOWER + r")"
)

_PLURAL_COHORT_LIST_RE = re.compile(
    r"\b("
    + _COHORT_KIND_PAT
    + r")\s+((?:"
    + _COHORT_ID_CORE
    + r"\s*,\s*)*"
    + _COHORT_ID_CORE
    + r"\s*(?:,\s*)?(?i:and|&)\s+"
    + _COHORT_ID_CORE
    + r")"
)

_COHORT_ID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])(" + _COHORT_ID_CORE + r")")

_COHORT_SPLIT_CONNECTOR_RE = re.compile(
    r"(?:,\s*(?:while|whereas|and|but)\s+|\s+(?:while|whereas|and|but)\s+|,\s+)",
    re.IGNORECASE,
)

_ALL_COHORTS_CUE_RE = re.compile(
    r"\b(?:all|both|each|every)\s+(?:(?:enrolled|eligible|included|participating)\s+)?"
    r"(?:patients?|participants?|subjects?|cohorts?|groups?|arms?|strata|subgroups?|parts?)\b",
    re.IGNORECASE,
)

_RESPECTIVELY_RE = re.compile(r"\brespectively\b", re.IGNORECASE)

_RESPECTIVELY_VERB_AFTER_COHORT_RE = re.compile(
    r"^\s*((?:(?:did|do|does|had|have|were|was|are|is)\s+(?:not\s+)?)?"
    r"(?:(?:previously|already|prior|formerly|randomly)\s+)?"
    r"(?:(?:assigned|allocated|randomi[sz]ed)\s+(?:to\s+(?:receive\s+)?)?|"
    r"treated\s+with|given|administered|received|receive|receiving|"
    r"(?:enrolled|enroled|included|excluded|comprised|consisted\s+of|had)"
    r"(?:\s+(?:patients?|participants?|subjects?|adults?|children|women|men|individuals?)\s+with)?))"
    r"\s+(.+?)\s*$",
    re.IGNORECASE,
)

_RESPECTIVELY_BRIDGE_BEFORE_COHORT_RE = re.compile(
    r"^(.+?)\s+((?:(?:were|was|had\s+been)\s+(?:not\s+)?)?"
    r"(?:(?:previously|randomly)\s+)?"
    r"(?:(?:assigned|allocated|randomi[sz]ed)\s+to|"
    r"(?:enrolled|enroled|included|excluded)\s+(?:in|into|from)|"
    r"(?:administered|given)\s+to|in|into|to|for))\s*$",
    re.IGNORECASE,
)

_RESPECTIVELY_LEAD_PREFIX_RE = re.compile(
    r"^((?:(?:we|this\s+(?:trial|study))\s+)?(?:(?:did|do)\s+not\s+)?"
    r"(?:enrolled|enroled|included|excluded|assigned|allocated|"
    r"administered|administer|gave|give|treated)\s+"
    r"(?:(?:patients?|participants?|subjects?|adults?|children|women|men)\s+with\s+)?|"
    r"(?:patients?|participants?|subjects?|adults?|children|women|men)\s+with\s+)(.+)$",
    re.IGNORECASE,
)

# Leading adverbial/prepositional context separated by a comma before Pattern 2 item lists
# (e.g. "Before enrollment, however, cisplatin and carboplatin were administered to cohorts A and B, respectively").
_RESPECTIVELY_ADVERBIAL_LEAD_RE = re.compile(
    r"^((?:(?:confined|restricted|limited)\s+to\b[^,.;\n]{1,90}|"
    r"(?:before|prior\s+to|after|following|upon|subsequent\s+to|once|during|despite|unlike|outside(?:\s+of)?|"
    r"off[- ]?(?:study|trial|protocol)|post[- ]?(?:trial|study|protocol)|"
    r"apart\s+from|independent(?:ly)?\s+of|separate(?:ly)?\s+from|"
    r"in|at|on|without|among)\b[^,.;\n]{1,85}|"
    r"(?:previously|historically|formerly|earlier|initially|off[- ]?(?:study|trial|protocol)|"
    r"post[- ]?(?:trial|study|protocol)))\s*,\s+" + _DISCOURSE_ADVERB_PAREN + r")(.+)$",
    re.IGNORECASE,
)

# Clause/head tokens inside Pattern 2's first split item indicating an unfactored syntactic head
# (e.g. "Patients who had received cisplatin" or "Patients pretreated with cisplatin") whose scope
# would be silently dropped from subsequent items in the list. Fail closed when detected.
_UNFACTORED_PATTERN2_HEAD_RE = re.compile(
    r"\b(?:patients?|participants?|subjects?|adults?|children|women|men|individuals?|we|"
    r"who|that|which|not|no|never|without|neither|nor|ineligible|eligible|excluded|excluding|"
    r"pre[- ]?treated|previously|formerly|historically|prior|before|after|had|have|has|"
    r"received|receiving|treated|administered|given|assigned|allocated|enrolled|enroled|"
    r"failed|progressed|refractory|resistant|intolerant|na[iï]ve|exposed)\b",
    re.IGNORECASE,
)

# Finite independent-clause verbs inside ``before_cohorts`` indicating a separate preceding clause
# whose scope cannot be safely copied onto synthesized per-cohort subclauses.
_UNSCOPABLE_LEADING_CLAUSE_RE = re.compile(
    r"\b(?:received|enrolled|enroled|assigned|allocated|randomi[sz]ed|treated|administered|"
    r"completed|withdrew|discontinued|showed|demonstrated|improved)\b[^,]{0,40},\s*(?:and|but|then|so)\s*$",
    re.IGNORECASE,
)


def _extract_ordered_named_cohort_spans(
    clause: str,
) -> list[tuple[int, int, tuple[str, str]]]:
    """Return left-to-right ``(start, end, (kind, label))`` occurrences without double-counting."""
    spans: list[tuple[int, int, tuple[str, str]]] = []
    covered: list[tuple[int, int]] = []
    for m in _PLURAL_COHORT_LIST_RE.finditer(clause):
        kind = _COHORT_KIND_NORMALIZE[m.group(1).lower()]
        covered.append((m.start(), m.end()))
        for tm in _COHORT_ID_TOKEN_RE.finditer(m.group(2)):
            spans.append((m.start(), m.end(), (kind, tm.group(1).lower())))
    for m in _SINGLE_COHORT_LABEL_RE.finditer(clause):
        if any(cs <= m.start() and m.end() <= ce for cs, ce in covered):
            continue
        kind = _COHORT_KIND_NORMALIZE.get(m.group(1).lower())
        if kind:
            spans.append((m.start(), m.end(), (kind, m.group(2).lower())))
    spans.sort(key=lambda item: (item[0], item[1]))
    return spans


def _extract_named_cohort_labels(clause: str) -> set[tuple[str, str]]:
    """Return normalized ``(kind, label)`` pairs for named cohorts/arms/groups in ``clause``."""
    return {lbl for _, _, lbl in _extract_ordered_named_cohort_spans(clause)}


def _split_coordinated_list(text: str) -> list[str]:
    """Split a coordinated list (``A and B`` or ``A, B, and C``) outside parentheses."""
    cleaned = text.strip().rstrip(".,;:")
    if not cleaned:
        return []
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        if depth == 0:
            m_sep = re.match(r"(?:,\s+and\s+|,\s+|\s+and\s+)", cleaned[i:], re.IGNORECASE)
            if m_sep:
                item = "".join(buf).strip()
                if item:
                    parts.append(item)
                buf = []
                i += m_sep.end()
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _filter_attached_qualifiers_for_subclause(
    attached_qual: str,
    subclause_labels: set[tuple[str, str]],
    item_text: str = "",
) -> str:
    """Keep only semicolon-delimited attached qualifiers that govern ``subclause_labels`` / ``item_text``.

    Prevents a cohort-specific or single-drug exclusion (e.g. "For cohort B, the protocol excluded
    carboplatin") attached to a multi-cohort clause from leaking onto a sibling cohort ("Cohort A").
    """
    if not attached_qual:
        return ""
    kept: list[str] = []
    item_toks = _domain_tokens([item_text]) - _POPULATION_GENERIC_MODIFIERS if item_text else set()
    for part in (p.strip() for p in attached_qual.split("; ") if p.strip()):
        qual_labels = _extract_named_cohort_labels(part)
        if qual_labels and not _ALL_COHORTS_CUE_RE.search(part):
            if subclause_labels and not (subclause_labels & qual_labels):
                continue
        is_anaphoric = bool(
            _ANAPHORIC_TX_QUALIFIER_START_RE.search(part) or _ANAPHORIC_TX_REF_RE.search(part)
        )
        if not is_anaphoric and item_toks:
            qual_toks = _domain_tokens([part]) - _POPULATION_GENERIC_MODIFIERS
            if qual_toks and not (item_toks & qual_toks):
                continue
        kept.append(part)
    return "; ".join(kept)


def _expand_respectively_clause(clause: str) -> list[str] | None:
    """Resolve an ordered ``respectively`` clause binding >=2 named cohorts into per-cohort subclauses.

    Returns:
    - ``None`` when the clause is not a multi-cohort ``respectively`` assignment (leave unchanged).
    - A non-empty list of synthesized per-cohort subclauses when a clean 1-to-1 ordered mapping holds.
    - ``[]`` (fail-closed) when >=2 cohorts appear with ``respectively`` but the mapping is ambiguous
      or mismatched in arity (routing the ambiguous clause to adjudication rather than merging cohorts).
    """
    attached_qual = ""
    head_clause = clause
    if "; " in clause:
        head_clause, attached_qual = clause.split("; ", 1)
    if not _RESPECTIVELY_RE.search(head_clause):
        return None
    spans = _extract_ordered_named_cohort_spans(head_clause)
    # Deduplicate preserving order
    ordered_cohorts: list[tuple[str, str]] = []
    for _, _, lbl in spans:
        if lbl not in ordered_cohorts:
            ordered_cohorts.append(lbl)
    if len(ordered_cohorts) < 2:
        return None

    # Verify all cohort spans form one contiguous cohort-list phrase (e.g. "Cohorts A and B" or
    # "Cohort A and Cohort B"); if separate non-cohort words sit inside, treat as ambiguous.
    first_start = spans[0][0]
    last_end = max(end for _, end, _ in spans)
    cohort_span_text = head_clause[first_start:last_end]
    # Remove matched cohort expressions and conjunctions/punctuation from cohort_span_text
    residual = _PLURAL_COHORT_LIST_RE.sub("", cohort_span_text)
    residual = _SINGLE_COHORT_LABEL_RE.sub("", residual)
    residual = re.sub(r"\b(?:and|&)\b|[\s,]", "", residual, flags=re.IGNORECASE)
    if residual:
        return []

    resp_m = _RESPECTIVELY_RE.search(head_clause)
    assert resp_m is not None
    # Preserve both leading context (e.g. "Before enrollment,", "No patients in",
    # "In a historical comparator study,") and trailing context after "respectively"
    # (e.g. "before entering this study", "prior to randomization", or an attached "; ..." qualifier)
    # on every synthesized subclause.
    trimmed_end = resp_m.start()
    before_cohorts = head_clause[:first_start].strip()
    after_cohorts = head_clause[last_end:trimmed_end].strip().rstrip(",")
    after_cohorts = re.sub(
        r"^,\s*" + _DISCOURSE_ADVERB_PAREN,
        "",
        after_cohorts,
        flags=re.IGNORECASE,
    ).strip()
    after_respectively = head_clause[resp_m.end() :].lstrip(" ,;:—–-").strip()
    if after_respectively and _RESPECTIVELY_CONSTRAINING_TAIL_RE.search(after_respectively):
        tail_probe = f" {after_respectively}"
        if not (
            _INTERVENTION_PRIOR_AFTER_RE.search(tail_probe)
            or _TERM_NEGATION_AFTER_RE.search(tail_probe)
            or _EXTERNAL_COHORT_AFTER_RE.search(tail_probe)
            or _NON_STUDY_TX_EXCLUSION_RE.search(tail_probe)
        ):
            # Restrictive/contrastive trailing qualifier cannot be bound confidently; fail closed.
            return []
    base_suffix_str = f" {after_respectively}" if after_respectively else ""

    # Pattern 1: Cohorts FIRST, verb + coordinated items AFTER
    # e.g. "Before enrollment, cohorts A and B received cisplatin and carboplatin, respectively"
    # e.g. "Cohorts A and B enrolled patients with lung carcinoma and ovarian carcinoma, respectively"
    m_after = _RESPECTIVELY_VERB_AFTER_COHORT_RE.match(after_cohorts)
    if m_after:
        is_explicit_non_in_study_prefix = bool(
            before_cohorts and _INTERVENTION_PRIOR_BEFORE_RE.search(f"{before_cohorts} ")
        )
        if (
            before_cohorts
            and not is_explicit_non_in_study_prefix
            and (
                _UNSCOPABLE_LEADING_CLAUSE_RE.search(before_cohorts)
                or _SUBORDINATING_LEADING_CLAUSE_RE.search(before_cohorts)
                or (
                    _LEADING_SUBORDINATE_CLAUSE_RE.search(before_cohorts)
                    and _FINITE_CLAUSE_PREDICATE_RE.search(before_cohorts)
                )
            )
        ):
            return []
        verb_phrase = m_after.group(1).strip()
        items = _split_coordinated_list(m_after.group(2))
        if len(items) == len(ordered_cohorts):
            prefix_str = f"{before_cohorts} " if before_cohorts else ""
            out: list[str] = []
            for (kind, lbl), item in zip(ordered_cohorts, items, strict=True):
                scoped_qual = _filter_attached_qualifiers_for_subclause(
                    attached_qual, {(kind, lbl)}, item
                )
                qual_tail = f"; {scoped_qual}" if scoped_qual else ""
                out.append(
                    f"{prefix_str}{kind} {lbl.upper()} {verb_phrase} {item}{base_suffix_str}{qual_tail}".strip()
                )
            return out
        return []

    # Pattern 2: Coordinated items FIRST, bridge + Cohorts AFTER
    # e.g. "We enrolled lung carcinoma and ovarian carcinoma in cohorts A and B, respectively"
    # e.g. "Before enrollment, cisplatin and carboplatin were administered to cohorts A and B, respectively"
    m_before = _RESPECTIVELY_BRIDGE_BEFORE_COHORT_RE.match(before_cohorts)
    if m_before:
        lhs_raw = m_before.group(1).strip()
        bridge = m_before.group(2).strip()
        adverbial_prefix = ""
        m_adv = _RESPECTIVELY_ADVERBIAL_LEAD_RE.match(lhs_raw)
        if m_adv:
            adverbial_prefix = m_adv.group(1)
            lhs_body = m_adv.group(2).strip()
        else:
            lhs_body = lhs_raw
        lead_prefix = ""
        m_lead = _RESPECTIVELY_LEAD_PREFIX_RE.match(lhs_body)
        if m_lead:
            lead_prefix = m_lead.group(1).strip() + " "
            lhs_items_str = m_lead.group(2).strip()
        else:
            lhs_items_str = lhs_body
        items = _split_coordinated_list(lhs_items_str)
        if len(items) == len(ordered_cohorts):
            # If the first split item still carries an unfactored subject/verb/negation/eligibility/
            # prior-treatment head, splitting would silently drop that scope from items[1..]. Fail closed.
            if _UNFACTORED_PATTERN2_HEAD_RE.search(items[0]):
                return []
            out2: list[str] = []
            for (kind, lbl), item in zip(ordered_cohorts, items, strict=True):
                scoped_qual = _filter_attached_qualifiers_for_subclause(
                    attached_qual, {(kind, lbl)}, item
                )
                qual_tail = f"; {scoped_qual}" if scoped_qual else ""
                out2.append(
                    f"{adverbial_prefix}{lead_prefix}{item} {bridge} {kind} {lbl.upper()}{base_suffix_str}{qual_tail}".strip()
                )
            return out2
        return []

    # Ambiguous multi-cohort "respectively" structure: fail closed to adjudication
    return []


def _split_multi_cohort_clause(clause: str) -> list[str]:
    """Split a clause binding >=2 distinct named cohorts to separate descriptions into per-cohort subclauses.

    Resolves ordered ``respectively`` mappings first, and preserves explicit shared-cohort phrases
    like ``"Cohort A and Cohort B received cisplatin"`` intact when no content words intervene.
    """
    resp_expanded = _expand_respectively_clause(clause)
    if resp_expanded is not None:
        return resp_expanded

    attached_qual = ""
    head_clause = clause
    if "; " in clause:
        head_clause, attached_qual = clause.split("; ", 1)

    matches = list(_SINGLE_COHORT_LABEL_RE.finditer(head_clause))
    if len(matches) < 2:
        return [clause]
    split_points: list[int] = []
    for prev_m, next_m in zip(matches, matches[1:], strict=False):
        prev_lbl = (
            _COHORT_KIND_NORMALIZE.get(prev_m.group(1).lower(), prev_m.group(1).lower()),
            prev_m.group(2).lower(),
        )
        next_lbl = (
            _COHORT_KIND_NORMALIZE.get(next_m.group(1).lower(), next_m.group(1).lower()),
            next_m.group(2).lower(),
        )
        if prev_lbl == next_lbl:
            continue
        between = head_clause[prev_m.end() : next_m.start()]
        # Skip direct conjunctions like "Cohort A and Cohort B" (no domain/content words between them)
        stripped_between = re.sub(r"\b(?:and|or)\b", "", between, flags=re.IGNORECASE)
        if not re.search(r"[a-zA-Z0-9]{2,}", stripped_between):
            continue
        # Prefer explicit conjunctions (while/whereas/and/but) over plain commas
        conns = list(_COHORT_SPLIT_CONNECTOR_RE.finditer(between))
        if not conns:
            continue
        preferred = [
            c
            for c in conns
            if re.search(r"\b(?:while|whereas|and|but)\b", c.group(0), re.IGNORECASE)
        ]
        chosen = preferred[0] if preferred else conns[0]
        split_points.append(prev_m.end() + chosen.end())
    if not split_points:
        return [clause]
    parts: list[str] = []
    start = 0
    for pt in split_points:
        piece = re.sub(
            r"[\s,]+(?:and|but)?\s*$", "", head_clause[start:pt], flags=re.IGNORECASE
        ).strip()
        if piece:
            parts.append(piece)
        start = pt
    tail = head_clause[start:].strip()
    if tail:
        parts.append(tail)
    if len(parts) < 2:
        return [f"{p}; {attached_qual}" for p in parts] if attached_qual and parts else [clause]

    # Propagate shared leading non-in-study temporal/external/negation scope onto later split
    # cohorts (e.g. "After the trial ended, cohort A received cisplatin and cohort B received
    # carboplatin.") unless a later piece explicitly shifts scope back into the reported trial.
    leading_ctx = head_clause[: matches[0].start()].strip()
    in_study_reset_re = re.compile(
        r"\bduring\s+(?:this|the|our)\s+(?:(?:randomized|randomised|clinical|phase\s+[1234iv]+)\s+){0,2}"
        r"(?:study|trial|protocol)\b",
        re.IGNORECASE,
    )
    if leading_ctx and (
        _INTERVENTION_PRIOR_BEFORE_RE.search(f"{leading_ctx} ")
        or _TERM_NEGATION_BEFORE_RE.search(f"{leading_ctx} ")
        or _EXTERNAL_COHORT_CUE_RE.search(leading_ctx)
        or _LEADING_SUBORDINATE_CLAUSE_RE.search(leading_ctx)
    ):
        propagated: list[str] = [parts[0]]
        for piece in parts[1:]:
            if _CURRENT_COHORT_SHIFT_RE.search(piece) or in_study_reset_re.search(piece):
                propagated.append(piece)
            else:
                propagated.append(f"{leading_ctx} {piece}")
        parts = propagated

    # Propagate a shared trailing non-in-study temporal/external/negation qualifier on the final
    # coordinated cohort clause back onto earlier pieces that lack explicit in-study framing
    # (e.g. "Cohort A received cisplatin and cohort B received carboplatin after the trial ended.").
    last_piece = parts[-1]
    m_trail = re.search(
        r"((?:,\s*|\s+)(?:(?:but\s+)?(?:only\s+)?)?(?:"
        r"(?:confined|restricted|limited)\s+to\b[^.;\n]{0,95}|"
        r"(?:after|following|upon|subsequent\s+to|once|before|prior\s+to|outside(?:\s+of)?|"
        r"(?:during|in)\s+(?:the\s+)?(?:post[- ]?(?:trial|study|protocol)|period\s+(?:after|before|following|prior\s+to))|"
        r"off[- ]?(?:study|trial|protocol))\b[^.;\n]{0,95}"
        r"))[.\s]*$",
        last_piece,
        re.IGNORECASE,
    )
    if m_trail:
        trail_phrase = m_trail.group(1).strip()
        if _INTERVENTION_PRIOR_AFTER_RE.search(
            f" {trail_phrase}"
        ) or _TERM_NEGATION_AFTER_RE.search(f" {trail_phrase}"):
            updated: list[str] = []
            for piece in parts[:-1]:
                if (
                    _CURRENT_COHORT_SHIFT_RE.search(piece)
                    or in_study_reset_re.search(piece)
                    or _INTERVENTION_PRIOR_AFTER_RE.search(piece)
                    or _INTERVENTION_PRIOR_BEFORE_RE.search(piece)
                ):
                    updated.append(piece)
                else:
                    updated.append(f"{piece} {trail_phrase}")
            updated.append(last_piece)
            parts = updated

    if attached_qual:
        scoped_parts: list[str] = []
        for p in parts:
            p_labels = _extract_named_cohort_labels(p)
            scoped_qual = _filter_attached_qualifiers_for_subclause(attached_qual, p_labels, p)
            scoped_parts.append(f"{p}; {scoped_qual}" if scoped_qual else p)
        parts = scoped_parts

    return parts or [clause]


def _expand_named_cohort_clauses(
    clauses: list[tuple[bool, str]],
) -> list[tuple[bool, str]]:
    """Expand multi-cohort abstract clauses into per-cohort subclauses while keeping titles intact."""
    expanded: list[tuple[bool, str]] = []
    for is_title, clause in clauses:
        if is_title:
            expanded.append((True, clause))
        else:
            for sub in _split_multi_cohort_clause(clause):
                expanded.append((False, sub))
    return expanded


def _clause_cohort_population_tokens(clause: str, all_int_tokens: set[str]) -> set[str]:
    """Extract disease/population tokens attributed to the named cohort(s) in ``clause``."""
    tx_m = _TREATMENT_ASSIGNMENT_VERB_RE.search(clause)
    pop_segment = clause[: tx_m.start()] if tx_m else clause
    return _domain_tokens([pop_segment]) - _POPULATION_GENERIC_MODIFIERS - all_int_tokens


def _clause_has_competing_population(
    clause: str,
    target_cond_tokens: set[str],
    target_int_tokens: set[str],
) -> bool:
    """Return True when ``clause`` explicitly scopes its participants to a disease population
    different from ``target_cond_tokens``."""
    allowed = target_cond_tokens | target_int_tokens | _POPULATION_GENERIC_MODIFIERS
    for pat in (_POP_PRE_MODIFIER_RE, _POP_POST_WITH_RE):
        for m in pat.finditer(clause):
            phrase = m.group(1)
            # Strip trailing clause-entry verbs/conjunctions from pre-modifiers
            phrase = re.sub(
                r"^(?:.*\b(?:while|whereas|and|or|but|that|who|if|when|in|of|for|to|with|from|"
                r"were|was|are|is|had|have|enrolled|enroled|included|received|receiving|assigned|"
                r"allocated|randomi[sz]ed|treated|given|administered|compared|comparing)\s+)",
                "",
                phrase,
                flags=re.IGNORECASE,
            )
            mod_tokens = _domain_tokens([phrase]) - allowed
            if mod_tokens:
                return True
    return False


def _condition_phrase_matching_clauses(
    cond_phrase: str,
    clauses: list[tuple[bool, str]],
) -> set[int]:
    """Return indices of clauses where ``cond_phrase`` is affirmatively corroborated."""
    raw_tokens = _domain_tokens([cond_phrase])
    if not raw_tokens:
        return set()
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

    # Reject immediately if any required token or required subtype appears exclusively in excluded context.
    for tok in required_tokens:
        if _token_exclusively_negated(tok, clauses, kind="condition"):
            return set()
    for _, sub_pat in required_subtypes:
        if _pattern_exclusively_negated(sub_pat, clauses, kind="condition"):
            return set()

    # Every required discriminating token AND subtype qualifier of this condition phrase must
    # co-occur affirmatively in the SAME participant/title clause, with each subtype qualifier
    # affirmatively bound near an affirmative condition token without intervening exclusion or a
    # competing subtype directly modifying that token.
    token_patterns = {
        tok: re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE) for tok in required_tokens
    }
    matched_indices: set[int] = set()
    for idx, (is_title, clause) in enumerate(clauses):
        tok_matches: dict[str, list[re.Match[str]]] = {}
        missing_tok = False
        for tok, tok_pat in token_patterns.items():
            aff_m, _ = _pattern_occurs_affirmatively_in_clause(
                tok_pat, clause, is_title=is_title, kind="condition"
            )
            if not aff_m:
                missing_tok = True
                break
            tok_matches[tok] = aff_m
        if missing_tok:
            continue

        if not required_subtypes:
            matched_indices.add(idx)
            continue

        all_tok_spans = [m for ms in tok_matches.values() for m in ms]
        subtypes_ok = True
        for sub_name, sub_pat in required_subtypes:
            aff_sub, _ = _pattern_occurs_affirmatively_in_clause(
                sub_pat, clause, is_title=is_title, kind="condition"
            )
            if not aff_sub:
                subtypes_ok = False
                break
            competitors = _SUBTYPE_COMPETITORS.get(sub_name, ())
            bound_to_condition = False
            for sm in aff_sub:
                for tm in all_tok_spans:
                    lo = min(sm.end(), tm.end())
                    hi = max(sm.start(), tm.start())
                    if hi - lo > 45:
                        continue
                    between = clause[lo:hi]
                    if re.search(r"[,;()]", between):
                        continue
                    if _TERM_NEGATION_BEFORE_RE.search(between) or _NEGATED_VERB_BEFORE_RE.search(
                        between
                    ):
                        continue
                    if any(comp_pat.search(between) for comp_pat in competitors):
                        continue
                    # Also ensure the condition token is not directly modified by a competing subtype
                    # immediately before it (unless the required subtype itself sits closer).
                    immediate_before_tok = clause[max(0, tm.start() - 25) : tm.start()]
                    comp_before = [
                        cm
                        for comp_pat in competitors
                        for cm in comp_pat.finditer(immediate_before_tok)
                    ]
                    if comp_before:
                        last_comp_end = max(cm.end() for cm in comp_before) + max(
                            0, tm.start() - 25
                        )
                        if not (sm.start() >= last_comp_end and sm.end() <= tm.start()):
                            continue
                    bound_to_condition = True
                    break
                if bound_to_condition:
                    break
            if not bound_to_condition:
                subtypes_ok = False
                break

        if subtypes_ok:
            matched_indices.add(idx)

    return matched_indices


def _condition_phrase_corroborated(
    cond_phrase: str,
    clauses: list[tuple[bool, str]],
) -> bool:
    """Require complete specific condition-phrase corroboration in affirmative participant context."""
    return bool(_condition_phrase_matching_clauses(cond_phrase, clauses))


def _intervention_phrase_matching_clauses(
    int_phrase: str,
    clauses: list[tuple[bool, str]],
) -> set[int]:
    """Return indices of clauses where ``int_phrase`` appears as an affirmative assigned intervention."""
    tokens = _domain_tokens([int_phrase])
    if not tokens:
        return set()
    for tok in tokens:
        if _token_exclusively_negated(tok, clauses, kind="intervention"):
            return set()
        if not _token_affirmatively_present(tok, clauses, kind="intervention"):
            return set()

    same_clause_hits: set[int] = set()
    any_tok_hits: set[int] = set()
    for idx, (is_title, clause) in enumerate(clauses):
        present = [
            tok
            for tok in tokens
            if _term_occurs_affirmatively_in_clause(
                tok, clause, is_title=is_title, kind="intervention"
            )[0]
        ]
        if len(present) == len(tokens):
            same_clause_hits.add(idx)
        elif present:
            any_tok_hits.add(idx)
    return same_clause_hits or any_tok_hits


def _intervention_phrase_corroborated(
    int_phrase: str,
    clauses: list[tuple[bool, str]],
) -> bool:
    """Require affirmative treatment-context corroboration for a CT.gov intervention phrase."""
    return bool(_intervention_phrase_matching_clauses(int_phrase, clauses))


_STUDY_TX_ROLE_NP = (
    r"(?:(?:assigned|randomi[sz]ed|investigational|experimental|active|"
    r"protocol[- ]specified|allocated)\s+)*"
    r"(?:study|trial|protocol|assigned|randomi[sz]ed|investigational|experimental|allocated)\s+"
    r"(?:treatment|therap(?:y|ies)|drug|agent|medication|regimen|intervention)s?"
)

_ONLY_STUDY_TREATMENT_RE = re.compile(
    # Shape 1: "Only oxaliplatin was evaluated as study therapy" / "Only oxaliplatin was included in the protocol"
    r"\b(?:only|solely|exclusively)\s+([^.;\n]{2,60}?)\s+"
    r"(?:was|were|is|are)\s+(?:"
    r"(?:evaluated|studied|tested|assigned|allocated|randomi[sz]ed|"
    r"administered|given|used)\s+as\s+(?:a\s+|an\s+|the\s+)?"
    + _STUDY_TX_ROLE_NP
    + r"|(?:included\s+in|part\s+of)\s+(?:this|the|our)\s+"
    r"(?:(?:study|trial)\s+)?(?:protocol|regimen))\b|"
    # Shape 2: "The only/sole study treatment (for cohort B)? was oxaliplatin"
    r"\b(?:the\s+)?(?:only|sole)\s+"
    + _STUDY_TX_ROLE_NP
    + r"\s+(?:(?:for|in|across|among)\s+(?:(?:both|all|the)\s+)?"
    r"(?:cohorts?|arms?|groups?|strata|stratum|parts?)"
    r"(?:\s+[A-Z0-9]+(?:\s*(?:,|and)\s*[A-Z0-9]+)*)?\s+)?"
    r"(?:was|were|is|are)\s+([^.;\n]{2,60}?)(?=[.,;]|$)|"
    # Shape 3: "Oxaliplatin was the only/sole study treatment"
    r"(?:^|[,;:]\s*)\s*([^,.;:\n]{2,60}?)\s+"
    r"(?:was|were|is|are)\s+the\s+(?:only|sole)\s+" + _STUDY_TX_ROLE_NP + r"\b|"
    # Shape 4: "The protocol included/evaluated only oxaliplatin" / "The study evaluated only oxaliplatin as study therapy"
    r"\b(?:the|this|our)\s+(?:(?:randomi[sz]ed|clinical|phase\s+[1234iv]+)\s+){0,2}"
    r"(?:(?:study|trial)\s+)?protocol\s+"
    r"(?:evaluated|studied|tested|included|incorporated|assigned|allocated|administered|used)\s+"
    r"(?:only|solely|exclusively)\s+([^.;\n]{2,60}?)(?=\s+(?:as\s+|in\s+|for\s+|during\s+)|[.,;]|$)|"
    r"\b(?:the|this|our)\s+(?:(?:randomi[sz]ed|clinical|phase\s+[1234iv]+)\s+){0,2}(?:study|trial)\s+"
    r"(?:evaluated|studied|tested|included|assigned|allocated|administered|used)\s+"
    r"(?:only|solely|exclusively)\s+([^.;\n]{2,60}?)\s+as\s+(?:a\s+|an\s+|the\s+)?"
    + _STUDY_TX_ROLE_NP
    + r"\b",
    re.IGNORECASE,
)

_LEADING_COHORT_SCOPE_STRIP_RE = re.compile(
    r"^(?:(?:whereas|while|however|but|and|for|in)\s+)*"
    r"(?:(?:for|in|across|among)\s+)?"
    r"(?:(?:both|all|the|each|every)\s+)?"
    r"(?:cohorts?|arms?|groups?|strata|stratum|parts?|stages?|subcohorts?)"
    r"(?:\s+[A-Z0-9]+(?:\s*(?:,|and)\s*[A-Z0-9]+)*)?\s*,?\s*",
    re.IGNORECASE,
)

_NON_TX_EXCLUSIVITY_SUBJECT_RE = re.compile(
    r"\b(?:patients?|participants?|subjects?|adults?|children|women|men|individuals?|cases?|"
    r"cohorts?|arms?|groups?|sites?|centers?|centres?|hospitals?|institutions?|"
    r"outcomes?|endpoints?|events?|trials?|studies)\b",
    re.IGNORECASE,
)

# Leading disease/population scope on an exclusivity clause without a named cohort label
# (e.g. "For ovarian carcinoma, the only study treatment was carboplatin"), distinguished from
# whole-study or discourse prefixes ("Across the entire trial,", "Specifically,", "In this study,").
_DISEASE_SCOPE_PREFIX_RE = re.compile(
    r"^(?:(?:whereas|while|however|but|and)\s+)?"
    r"(?:for|in|among)\s+(?:(?:the\s+)?(?:patients?|participants?|subjects?|adults?|women|men)\s+with\s+)?"
    r"(?!this\b|the\s+(?:entire|whole|overall|present|current|main|primary|randomi[sz]ed|phase|clinical)?\s*(?:trial|study|protocol|report|cohort)\b|"
    r"our\b|both\b|all\b|each\b|every\b)"
    r"([A-Za-z][A-Za-z0-9\s-]{2,60}?)\s*,?\s*$",
    re.IGNORECASE,
)

_WHOLE_STUDY_PREFIX_TOKENS: frozenset[str] = frozenset(
    {
        "entire",
        "whole",
        "overall",
        "specifically",
        "notably",
        "importantly",
        "finally",
        "accordingly",
        "consequently",
        "here",
        "herein",
        "report",
        "paper",
        "article",
        "manuscript",
        "publication",
        "protocol",
        "study",
        "trial",
    }
)


def _condition_and_intervention_bound_to_same_population(
    cond_phrases: list[str],
    int_phrases: list[str],
    clauses: list[tuple[bool, str]],
) -> bool:
    """Require that a CT.gov condition and intervention describe the SAME enrolled population.

    Accepts same-clause co-occurrence directly, resolves named cohort labels (e.g. Cohort A vs
    Cohort B) across sentences, scopes "only/sole study treatment" restrictions to the named
    cohort or population they govern (applying whole-study exclusivity globally only when the
    clause establishes report-wide or all-cohort scope), and accepts cross-sentence corroboration
    ONLY when the intervention clause does not scope treatment to a different disease population
    or an ambiguous/mismatched cohort.
    """
    subclauses = _expand_named_cohort_clauses(clauses)
    clause_labels = [
        set() if is_title else _extract_named_cohort_labels(text.split("; ", 1)[0])
        for is_title, text in subclauses
    ]
    all_int_tokens: set[str] = set()
    for phrase in int_phrases:
        all_int_tokens.update(_domain_tokens([phrase]))

    # Partition explicit "only/sole study treatment" restrictions by the scope established in
    # their clause: cohort-specific restrictions govern ONLY their named cohort(s); disease-
    # scoped restrictions govern ONLY that condition; unscoped or all-cohort restrictions apply
    # across the entire report.
    global_exclusive_tx_tokens: set[str] = set()
    cohort_exclusive_tx_tokens: dict[tuple[str, str], set[str]] = defaultdict(set)
    pop_scoped_exclusive_tx: list[tuple[set[str], set[str]]] = []
    for idx, (is_title, text) in enumerate(subclauses):
        if is_title:
            continue
        head_text = text.split("; ", 1)[0]
        labels = clause_labels[idx]
        has_all_cohorts = bool(_ALL_COHORTS_CUE_RE.search(head_text))
        for m in _ONLY_STUDY_TREATMENT_RE.finditer(head_text):
            raw_named = next((g for g in m.groups() if g), "")
            named = _LEADING_COHORT_SCOPE_STRIP_RE.sub("", raw_named).strip()
            if not named or _NON_TX_EXCLUSIVITY_SUBJECT_RE.search(named):
                continue
            named_tokens = _domain_tokens([named])
            if not named_tokens:
                continue
            if labels and not has_all_cohorts:
                for lbl in labels:
                    cohort_exclusive_tx_tokens[lbl].update(named_tokens)
            else:
                prefix = head_text[: m.start()].strip()
                prefix_pop: set[str] = set()
                if prefix and not has_all_cohorts:
                    m_pop = _DISEASE_SCOPE_PREFIX_RE.match(prefix)
                    if m_pop:
                        prefix_pop = (
                            _domain_tokens([m_pop.group(1)])
                            - _POPULATION_GENERIC_MODIFIERS
                            - _WHOLE_STUDY_PREFIX_TOKENS
                            - named_tokens
                        )
                if prefix_pop:
                    pop_scoped_exclusive_tx.append((prefix_pop, named_tokens))
                else:
                    global_exclusive_tx_tokens.update(named_tokens)

    def _blocked_by_cohort_exclusivity(
        pair_labels: set[tuple[str, str]],
        cand_int_tokens: set[str],
    ) -> bool:
        if not pair_labels or not cohort_exclusive_tx_tokens:
            return False
        restricted = [
            cohort_exclusive_tx_tokens[lbl]
            for lbl in pair_labels
            if lbl in cohort_exclusive_tx_tokens
        ]
        if not restricted:
            return False
        return not any(cand_int_tokens & allowed for allowed in restricted)

    # Resolve each named cohort label to the disease/population tokens bound to it in the abstract.
    cohort_pop_tokens: dict[tuple[str, str], set[str]] = defaultdict(set)
    for idx, (is_title, text) in enumerate(subclauses):
        if is_title or len(clause_labels[idx]) != 1:
            continue
        lbl = next(iter(clause_labels[idx]))
        cohort_pop_tokens[lbl].update(_clause_cohort_population_tokens(text, all_int_tokens))

    # Determine whether the article defines >=2 named cohorts of the same kind with distinct diseases.
    cohorts_by_kind: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for lbl, toks in cohort_pop_tokens.items():
        if toks:
            cohorts_by_kind[lbl[0]].append(lbl)
    has_distinct_disease_cohorts = False
    for kind_lbls in cohorts_by_kind.values():
        if len(kind_lbls) >= 2:
            for a_idx in range(len(kind_lbls)):
                for b_idx in range(a_idx + 1, len(kind_lbls)):
                    if cohort_pop_tokens[kind_lbls[a_idx]] != cohort_pop_tokens[kind_lbls[b_idx]]:
                        has_distinct_disease_cohorts = True
                        break
                if has_distinct_disease_cohorts:
                    break

    for cond_phrase in cond_phrases:
        cond_idxs = _condition_phrase_matching_clauses(cond_phrase, subclauses)
        if not cond_idxs:
            continue
        cond_tokens = _domain_tokens([cond_phrase])
        cond_named_labels: set[tuple[str, str]] = set()
        for c_idx in cond_idxs:
            cond_named_labels.update(clause_labels[c_idx])
        cond_named_kinds = {lbl[0] for lbl in cond_named_labels}

        for int_phrase in int_phrases:
            int_tokens = _domain_tokens([int_phrase])
            if global_exclusive_tx_tokens and not (int_tokens & global_exclusive_tx_tokens):
                continue
            if any(
                (cond_tokens & scope_pop) and not (int_tokens & allowed_tx)
                for scope_pop, allowed_tx in pop_scoped_exclusive_tx
            ):
                continue
            int_idxs = _intervention_phrase_matching_clauses(int_phrase, subclauses)
            if not int_idxs:
                continue
            for shared_idx in cond_idxs & int_idxs:
                if not _blocked_by_cohort_exclusivity(clause_labels[shared_idx], int_tokens):
                    return True
            for c_idx in cond_idxs:
                _, c_text = subclauses[c_idx]
                c_labels = clause_labels[c_idx]
                c_assigns_other_tx = bool(_TREATMENT_ASSIGNMENT_VERB_RE.search(c_text))
                for i_idx in int_idxs:
                    i_is_title, i_text = subclauses[i_idx]
                    i_labels = clause_labels[i_idx]
                    if not i_is_title and _clause_has_competing_population(
                        i_text, cond_tokens, int_tokens
                    ):
                        continue
                    if c_assigns_other_tx and _CONTRASTIVE_CLAUSE_START_RE.search(i_text):
                        continue

                    # Enforce named-cohort coreference across sentences.
                    pair_labels: set[tuple[str, str]] = set()
                    if c_labels and i_labels:
                        shared_kinds = {k for k, _ in c_labels} & {k for k, _ in i_labels}
                        if shared_kinds:
                            shared_labels = c_labels & i_labels
                            if not shared_labels:
                                continue
                            pair_labels = shared_labels
                        elif has_distinct_disease_cohorts:
                            # Disjoint label kinds (e.g. Cohort A vs Arm 1) in a multi-disease cohort study
                            continue
                        else:
                            pair_labels = c_labels | i_labels
                    elif i_labels:
                        # Condition came from title or general intro, while intervention names specific cohort(s).
                        # Reject unless at least one named cohort is compatible with cond_phrase (not bound to
                        # a competing disease and not excluded when cond_phrase was assigned to sibling cohorts).
                        compatible_labels: set[tuple[str, str]] = set()
                        for lbl in i_labels:
                            if lbl in cond_named_labels:
                                compatible_labels.add(lbl)
                                continue
                            if lbl[0] in cond_named_kinds:
                                continue
                            lbl_pop = cohort_pop_tokens.get(lbl, set())
                            competing = lbl_pop - (
                                cond_tokens | int_tokens | _POPULATION_GENERIC_MODIFIERS
                            )
                            if not competing:
                                compatible_labels.add(lbl)
                        if not compatible_labels:
                            continue
                        pair_labels = compatible_labels
                    elif c_labels and not i_is_title and has_distinct_disease_cohorts:
                        # Multi-disease named cohorts exist, but the intervention clause omits any cohort label
                        # and does not explicitly cover all/both cohorts -> route ambiguous reference to adjudication.
                        if not _ALL_COHORTS_CUE_RE.search(i_text):
                            continue
                        pair_labels = c_labels
                    else:
                        pair_labels = c_labels

                    if _blocked_by_cohort_exclusivity(pair_labels, int_tokens):
                        continue
                    return True
    return False


def _has_pooled_report_role(article_title: str, abstract_text: str) -> bool:
    """Return True iff the article's own main analysis is an executed pooled multi-trial report."""
    evidence_clauses, _, _, _, _ = _collect_affirmative_pooling_evidence(
        article_title, abstract_text
    )
    if not evidence_clauses:
        return False
    blob = f"{article_title}\n{abstract_text}"
    has_plural_trial_context = bool(
        _PLURAL_TRIALS_CUE_RE.search(blob) or _MULTI_TRIAL_TITLE_RE.search(article_title)
    )
    if not has_plural_trial_context:
        return False
    return bool(
        any(_POOLED_ROLE_RE.search(clause) for clause in evidence_clauses)
        or _POOLED_ROLE_RE.search(article_title)
    )


def _has_primary_main_analysis_statement(abstract_text: str) -> bool:
    """Return True when the abstract explicitly reports THIS article's prespecified primary endpoint.

    Excludes background/methods descriptions of a parent/original trial's primary endpoint and
    explicit statements that the primary endpoint was reported elsewhere or previously.
    """
    for sentence in _SENTENCE_SPLIT_RE.split(abstract_text):
        if not sentence:
            continue
        if _PARENT_TRIAL_ENDPOINT_RE.search(sentence) or _REPORTED_ELSEWHERE_RE.search(sentence):
            continue
        for m in _PRIMARY_MAIN_ANALYSIS_RE.finditer(sentence):
            prefix = sentence[: m.start()]
            if _PRIOR_BACKGROUND_PREFIX_RE.search(prefix) and not _CURRENT_STUDY_SHIFT_RE.search(
                prefix
            ):
                continue
            return True
    return False


def _has_substudy_or_extension_role(article_title: str, abstract_text: str) -> bool:
    """Return True iff the article's primary purpose is an interim, extension, or substudy report.

    Distinguishes the paper's main analysis from background references to earlier interim cutoffs,
    preceding trial phases, supplementary post-hoc/exploratory checks alongside a prespecified
    primary endpoint, or primary reports mentioning participants later entering an extension, while
    ensuring an explicit secondary/exploratory purpose or a primary endpoint reported elsewhere is
    classified as substudy_or_extension.
    """
    if _SUBSTUDY_TITLE_RE.search(article_title):
        return True
    has_primary_main = _has_primary_main_analysis_statement(abstract_text)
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
        for m in _EXPLICIT_SECONDARY_PURPOSE_RE.finditer(sentence):
            prefix = sentence[: m.start()]
            if _PRIOR_BACKGROUND_PREFIX_RE.search(prefix) and not _CURRENT_STUDY_SHIFT_RE.search(
                prefix
            ):
                continue
            if _SUPPLEMENTARY_ADDITIVE_PREFIX_RE.search(prefix):
                continue
            return True
        if not has_primary_main:
            if _PRIMARY_ENDPOINT_REPORTED_ELSEWHERE_RE.search(sentence):
                return True
            for m in _POSTHOC_OR_SECONDARY_RESULT_RE.finditer(sentence):
                prefix = sentence[: m.start()]
                if _PRIOR_BACKGROUND_PREFIX_RE.search(
                    prefix
                ) and not _CURRENT_STUDY_SHIFT_RE.search(prefix):
                    continue
                if _SUPPLEMENTARY_ADDITIVE_PREFIX_RE.search(prefix):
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
    all_ncts = sorted(set(databank) | set(text_ncts))
    raw_reg_groups = _extract_registration_nct_groups(blob)
    raw_self_id_groups = _extract_self_identified_nct_groups(blob)
    background_ncts = _extract_background_nct_ids(blob)
    raw_abstract_pooling_clauses, _ = _collect_raw_abstract_pooling_clauses(
        article_title, abstract_text
    )
    excluded_report_ncts = _extract_excluded_from_report_nct_ids(
        blob,
        all_ncts,
        pooled_clauses=raw_abstract_pooling_clauses,
    )
    pub_types = list(pubmed_publication_types or [])
    bad_pub_types = sorted(set(pub_types) & NON_TRIAL_PUB_TYPES)
    protocol_pub_types = sorted(set(pub_types) & PROTOCOL_PUB_TYPES)

    # Strip NCTs explicitly excluded from THIS publication's reported results from all affirmative sets.
    reg_groups = [g - excluded_report_ncts for g in raw_reg_groups if (g - excluded_report_ncts)]
    self_id_groups = [
        g - excluded_report_ncts for g in raw_self_id_groups if (g - excluded_report_ncts)
    ]
    reg_ncts = sorted({n for grp in reg_groups for n in grp})
    self_id_ncts = sorted({n for grp in self_id_groups for n in grp})

    # Exclude PubMed DataBank accessions that appear in prose strictly as background/comparator
    # citations (with no registration, self-ID, or affirmative pooled-contributor occurrence) or
    # are explicitly excluded from this report's results.
    _, pooled_contributor_ncts, _, _, _ = _collect_affirmative_pooling_evidence(
        article_title,
        abstract_text,
        excluded_report_ncts=excluded_report_ncts,
    )
    effective_databank = sorted(
        n
        for n in databank
        if n not in excluded_report_ncts
        and not (
            n in background_ncts
            and n not in reg_ncts
            and n not in self_id_ncts
            and n not in pooled_contributor_ncts
        )
    )

    # 1. Explicit non-reporting disclaimer for target NCT (even if co-registered or in DataBank):
    #    route contradictory or explicitly excluded target joins directly to adjudication.
    if target in excluded_report_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} explicitly excludes {target} from the results reported in this publication; routing to adjudication.",
        )

    # 1a. Authoritative PubMed DataBank registration conflict:
    # If PubMed DataBank explicitly registers different NCT(s) and omits target, never let an
    # incidental text mention of target in background prose override the conflicting registration.
    if effective_databank and target not in effective_databank:
        return (
            "quarantined_conflict",
            "conflicting_trial",
            False,
            f"PMID {pmid} PubMed DataBank registers {', '.join(effective_databank)} rather than target {target}.",
        )

    # 1b. Abstract explicit registration conflict (when DataBank is empty):
    if not effective_databank and reg_ncts and target not in reg_ncts:
        return (
            "quarantined_conflict",
            "conflicting_trial",
            False,
            f"PMID {pmid} explicit registration cites {', '.join(reg_ncts)} rather than target {target}.",
        )

    # 1c. Any NCT printed in text without target at all:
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
    verified_reg_ncts = sorted(set(effective_databank) | set(reg_ncts))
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
                f"PMID {pmid} mentions {target} only in background/external-control/comparison context without registration backing.",
            )
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions {target} without affirmative registration or current-study identification; routing to adjudication.",
        )

    # Require affirmative evidence for EVERY non-background/non-excluded study mentioned in the article
    # before assigning either a pooled report or a primary report.
    non_bg_other_ncts = [
        n
        for n in all_ncts
        if n != target and n not in background_ncts and n not in excluded_report_ncts
    ]
    unverified_other_ncts = [n for n in non_bg_other_ncts if n not in affirmative_ncts]
    if unverified_other_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions additional NCT(s) ({', '.join(unverified_other_ncts)}) without clear comparison framing or affirmative current-study evidence; routing to adjudication.",
        )

    # 5. Multi-NCT pooled report: co-registration alone is INSUFFICIENT to establish pooling.
    #    Require BOTH affirmative multi-NCT binding (co-listed in one registration/self-ID group or
    #    all in effective PubMed DataBank) AND affirmative multi-trial contribution evidence covering
    #    target_nct (with no deferred/planned/strata-only pooling or unattributed trial-count mismatch).
    if len(affirmative_ncts) > 1 and target in affirmative_ncts:
        affirmative_set = set(affirmative_ncts)
        co_reported_groups = [g for g in (reg_groups + self_id_groups) if len(g) > 1]
        all_co_registered = any(affirmative_set <= grp for grp in co_reported_groups)
        all_in_databank = bool(effective_databank) and affirmative_set <= set(effective_databank)
        has_multi_trial_results = _has_affirmative_multi_trial_results_evidence(
            article_title,
            abstract_text,
            affirmative_ncts=affirmative_ncts,
            target_nct=target,
            background_ncts=background_ncts,
            excluded_report_ncts=excluded_report_ncts,
        )
        if (all_co_registered or all_in_databank) and has_multi_trial_results:
            return (
                "verified_nct_pooled_or_substudy",
                "pooled_report",
                True,
                f"PMID {pmid} affirmatively identifies multiple trials contributing results to this publication including target {target}: {', '.join(affirmative_ncts)}.",
            )
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} lists multiple NCTs ({', '.join(affirmative_ncts)}) without unambiguous affirmative evidence that {target} and every counted trial contributed results to this publication; routing to adjudication.",
        )

    # If multiple NCTs appear in free text and target lacks affirmative identification, fail closed.
    if len(all_ncts) > 1 and target not in affirmative_ncts:
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"PMID {pmid} mentions multiple NCTs ({', '.join(all_ncts)}) without authoritative registration for {target}.",
        )

    # 6. Single target-NCT verification (requires affirmative DataBank, registration, or current-study self-ID).
    if target in affirmative_ncts:
        if _has_pooled_report_role(article_title, abstract_text):
            if excluded_report_ncts:
                return (
                    "quarantined_unresolved",
                    "unresolved",
                    False,
                    f"PMID {pmid} describes a pooled analysis while excluding {', '.join(sorted(excluded_report_ncts))}; routing contradictory join to adjudication.",
                )
            return (
                "verified_nct_pooled_or_substudy",
                "pooled_report",
                True,
                f"PMID {pmid} matches {target} but text indicates a pooled/multi-trial analysis.",
            )
        if excluded_report_ncts and _title_has_candidate_multi_trial_cue(
            article_title, has_plural_trial_context=True
        ):
            return (
                "quarantined_unresolved",
                "unresolved",
                False,
                f"PMID {pmid} carries a multi-trial/pooled title while excluding {', '.join(sorted(excluded_report_ncts))}; routing contradictory join to adjudication.",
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

    has_specific_corroboration = False
    if cond_phrases and int_phrases:
        has_specific_corroboration = _condition_and_intervention_bound_to_same_population(
            cond_phrases, int_phrases, clauses
        )
    elif cond_phrases or int_phrases or title_tokens:
        cond_matched = any(_condition_phrase_corroborated(c, clauses) for c in cond_phrases)
        int_matched = any(_intervention_phrase_corroborated(i, clauses) for i in int_phrases)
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

    if _has_pooled_report_role(article_title, abstract_text):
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
    *,
    gold_queue_ncts: set[str] | None = None,
    strict: bool = False,
) -> tuple[list[TrialRecord], list[GoldAuditRecord]]:
    """Independently enforce ``eligible_for_gold``, queue membership, unique per-trial gold rows, and live-byte digest binding.

    Fails closed on duplicate gold audit rows, off-queue records (when ``gold_queue_ncts`` is
    supplied), missing or stale ``abstract_sha256`` / ``article_title_sha256``, or tampered live
    ``TrialRecord`` bytes. When ``strict=True``, raises ``ValueError`` on duplicates and off-queue
    gold audits rather than silently dropping them.
    """
    valid_map, _ = index_valid_adjudications(trials, adjudications)
    trial_by_nct = {t.nct_id: t for t in trials}

    audits_by_nct: dict[str, list[GoldAuditRecord]] = defaultdict(list)
    for audit in gold_audits:
        audits_by_nct[audit.nct_id].append(audit)

    if strict:
        dup_ncts = sorted(nct for nct, rows in audits_by_nct.items() if len(rows) > 1)
        if dup_ncts:
            raise ValueError(
                f"Duplicate gold audit record(s) found for {', '.join(dup_ncts)}; refusing to score."
            )
        if gold_queue_ncts is not None:
            off_queue = sorted(nct for nct in audits_by_nct if nct not in gold_queue_ncts)
            if off_queue:
                raise ValueError(
                    f"Off-queue gold audit record(s) not in committed gold queue manifest: "
                    f"{', '.join(off_queue)}."
                )

    eligible_gold_trials: list[TrialRecord] = []
    eligible_gold_audits: list[GoldAuditRecord] = []

    for nct_id in sorted(audits_by_nct.keys()):
        rows = audits_by_nct[nct_id]
        if len(rows) != 1:
            # Fail closed on duplicate gold audits for the same trial
            continue
        if gold_queue_ncts is not None and nct_id not in gold_queue_ncts:
            continue
        audit = rows[0]
        trial = trial_by_nct.get(nct_id)
        adj = valid_map.get(nct_id)
        if trial is None:
            if strict:
                raise ValueError(
                    f"Gold audit record {nct_id} has no matching hydrated trial; refusing to score."
                )
            continue
        if adj is None:
            if strict:
                raise ValueError(
                    f"Gold audit record {nct_id} lacks a valid live-byte linkage adjudication; refusing to score."
                )
            continue
        if not adj.eligible_for_gold:
            if strict:
                raise ValueError(
                    f"Gold audit record {nct_id} is not eligible_for_gold ({adj.linkage_status}); refusing to score."
                )
            continue
        actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
        actual_title_sha = compute_title_sha256(trial.article_title)
        if trial.abstract_sha256 != actual_abs_sha:
            if strict:
                raise ValueError(
                    f"TrialRecord {nct_id} abstract_sha256 disagrees with live abstract bytes."
                )
            continue
        if audit.pmid != trial.pmid:
            if strict:
                raise ValueError(
                    f"Stale gold audit PMID for {nct_id}: audit={audit.pmid} != trial={trial.pmid}."
                )
            continue
        if audit.abstract_sha256 is None or audit.abstract_sha256 != actual_abs_sha:
            if strict:
                raise ValueError(
                    f"Stale or missing gold audit abstract_sha256 for {nct_id} / PMID {audit.pmid}."
                )
            continue
        if audit.article_title_sha256 is None or audit.article_title_sha256 != actual_title_sha:
            if strict:
                raise ValueError(
                    f"Stale or missing gold audit article_title_sha256 for {nct_id} / PMID {audit.pmid}."
                )
            continue
        eligible_gold_trials.append(trial)
        eligible_gold_audits.append(audit)

    return eligible_gold_trials, eligible_gold_audits
