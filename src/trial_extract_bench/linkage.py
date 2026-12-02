"""Fail-closed trial-to-article linkage verification, digest binding, and quarantine helpers."""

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
)

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)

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

CORROBORATING_PUB_TYPES: frozenset[str] = frozenset(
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
        "Multicenter Study",
        "Comparative Study",
        "Journal Article",
    }
)

_PROTOCOL_TITLE_RE = re.compile(
    r"\b(design and rationale|rationale and design|study protocol|protocol for|protocol of|"
    r"methods and design|statistical analysis plan)\b",
    re.IGNORECASE,
)

_SUBSTUDY_ROLE_RE = re.compile(
    r"\b(secondary analysis|post[- ]hoc|substudy|sub-study|ancillary study|"
    r"phase 2 component|part a\b|five-year follow-up|quality of life in \w+ \d+|"
    r"diabetes-related quality of life)\b",
    re.IGNORECASE,
)

_POOLED_ROLE_RE = re.compile(
    r"\b(pooled analysis|integrated analysis of (?:two|three|multiple)|"
    r"across (?:two|three|multiple) (?:phase|trials|studies))\b",
    re.IGNORECASE,
)


def extract_nct_ids(text: str) -> list[str]:
    """Return sorted unique NCT identifiers found in free text."""
    return sorted({match.group(0).upper() for match in _NCT_RE.finditer(text)})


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
) -> tuple[LinkageStatus, ArticleClass, bool, str]:
    """Deterministically screen a CT.gov-to-PubMed join, separating study identity from publication role.

    Fails closed (``quarantined_unresolved``) whenever an article lacks explicit target-NCT linkage
    and does not have sufficient corroborating PubMed/CT.gov metadata.

    Returns ``(linkage_status, article_class, eligible_for_silver, reason)``.
    """
    target = target_nct_id.upper()
    databank = sorted({x.upper() for x in (pubmed_databank_ncts or []) if _NCT_RE.fullmatch(x)})
    text_ncts = extract_nct_ids(f"{article_title}\n{abstract_text}")
    all_ncts = sorted(set(databank) | set(text_ncts))
    pub_types = list(pubmed_publication_types or [])
    bad_pub_types = sorted(set(pub_types) & NON_TRIAL_PUB_TYPES)
    protocol_pub_types = sorted(set(pub_types) & PROTOCOL_PUB_TYPES)

    # 1. Explicit NCT conflict: PubMed DataBank or abstract identifies other trial(s), never target.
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

    blob = f"{article_title}\n{abstract_text}"

    # 5. Multi-NCT pooled report including target.
    if len(all_ncts) > 1 and target in all_ncts:
        return (
            "verified_nct_pooled_or_substudy",
            "pooled_report",
            True,
            f"PMID {pmid} links to multiple trials including target {target}: {', '.join(all_ncts)}.",
        )

    # 6. Exact single-NCT verification (study identity verified; check publication role separately).
    if all_ncts == [target]:
        if _POOLED_ROLE_RE.search(blob):
            return (
                "verified_nct_pooled_or_substudy",
                "pooled_report",
                True,
                f"PMID {pmid} matches {target} but text indicates a pooled/multi-trial analysis.",
            )
        if _SUBSTUDY_ROLE_RE.search(blob):
            return (
                "verified_nct_pooled_or_substudy",
                "substudy_or_extension",
                True,
                f"PMID {pmid} matches {target} but title/abstract indicates a substudy, secondary analysis, or partial component.",
            )
        return (
            "verified_nct_primary",
            "primary_report",
            True,
            f"PMID {pmid} explicitly matches target {target} via PubMed DataBank or abstract text.",
        )

    # 7. No explicit NCT printed: require sufficient corroborating metadata (fail closed if missing!).
    has_corroborating_pub_type = bool(set(pub_types) & CORROBORATING_PUB_TYPES)
    if (
        ctgov_start_year is None
        or pub_year is None
        or not has_corroborating_pub_type
        or not article_title.strip()
        or len(abstract_text.strip()) < 200
    ):
        return (
            "quarantined_unresolved",
            "unresolved",
            False,
            f"Insufficient metadata to corroborate PMID {pmid} for {target} without an explicit NCT match.",
        )

    if _POOLED_ROLE_RE.search(blob):
        return (
            "corroborated_metadata_pooled_or_substudy",
            "pooled_report",
            True,
            f"PMID {pmid} corroborated via metadata for {target} as a pooled report.",
        )
    if _SUBSTUDY_ROLE_RE.search(blob):
        return (
            "corroborated_metadata_pooled_or_substudy",
            "substudy_or_extension",
            True,
            f"PMID {pmid} corroborated via metadata for {target} as a substudy or secondary report.",
        )

    return (
        "corroborated_metadata_primary",
        "primary_report",
        True,
        f"PMID {pmid} linked via CT.gov RESULT reference with post-start year ({pub_year} >= {ctgov_start_year}), trial-compatible PublicationType, and no conflicting NCT.",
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
        abstract_sha256=trial.abstract_sha256,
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
    """Resolve exactly one valid linkage adjudication bound to ``(nct_id, pmid, abstract_sha256)``.

    Returns ``(valid_record, quarantine_record)``. Fails closed on missing, duplicate, stale-PMID,
    or stale-abstract-digest adjudications.
    """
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
    if adj.abstract_sha256 != trial.abstract_sha256:
        return None, _synthetic_quarantine(
            trial,
            f"Stale linkage adjudication for {trial.nct_id} / PMID {trial.pmid}: abstract_sha256 mismatch.",
        )
    return adj, None


def index_valid_adjudications(
    trials: list[TrialRecord],
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[dict[str, TrialLinkageRecord], list[TrialLinkageRecord]]:
    """Map each trial with a single exact ``(nct_id, pmid, abstract_sha256)`` ledger row, else quarantine."""
    records = list(adjudications.values()) if isinstance(adjudications, dict) else adjudications
    by_nct: dict[str, list[TrialLinkageRecord]] = defaultdict(list)
    for rec in records:
        by_nct[rec.nct_id].append(rec)

    valid: dict[str, TrialLinkageRecord] = {}
    invalid: list[TrialLinkageRecord] = []
    for trial in trials:
        matches = by_nct.get(trial.nct_id, [])
        if len(matches) != 1:
            reason = (
                f"Missing linkage adjudication for {trial.nct_id} / PMID {trial.pmid}; failing closed."
                if not matches
                else f"Duplicate linkage adjudications ({len(matches)} rows) for {trial.nct_id}; failing closed."
            )
            invalid.append(_synthetic_quarantine(trial, reason))
            continue
        adj = matches[0]
        if adj.pmid != trial.pmid:
            invalid.append(
                _synthetic_quarantine(
                    trial,
                    f"Stale linkage adjudication for {trial.nct_id}: ledger PMID {adj.pmid} != current PMID {trial.pmid}.",
                )
            )
            continue
        if adj.abstract_sha256 != trial.abstract_sha256:
            invalid.append(
                _synthetic_quarantine(
                    trial,
                    f"Stale linkage adjudication for {trial.nct_id} / PMID {trial.pmid}: abstract_sha256 mismatch.",
                )
            )
            continue
        valid[trial.nct_id] = adj
    return valid, invalid


def filter_eligible_trials(
    trials: list[TrialRecord],
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord],
) -> tuple[list[TrialRecord], list[TrialLinkageRecord]]:
    """Fail-closed silver eligibility filter enforcing exact ``(nct_id, pmid, abstract_sha256)`` binding."""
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
    """Independently enforce ``eligible_for_gold`` and exact ``(nct_id, pmid, abstract_sha256)`` binding."""
    valid_map, _ = index_valid_adjudications(trials, adjudications)
    trial_by_nct = {t.nct_id: t for t in trials}

    eligible_gold_trials: list[TrialRecord] = []
    eligible_gold_audits: list[GoldAuditRecord] = []
    seen_gold_ncts: set[str] = set()

    for audit in gold_audits:
        if audit.nct_id in seen_gold_ncts:
            continue
        trial = trial_by_nct.get(audit.nct_id)
        adj = valid_map.get(audit.nct_id)
        if trial is None or adj is None:
            continue
        if not adj.eligible_for_gold:
            continue
        if audit.pmid != trial.pmid:
            continue
        if audit.abstract_sha256 is not None and audit.abstract_sha256 != trial.abstract_sha256:
            continue
        seen_gold_ncts.add(audit.nct_id)
        eligible_gold_trials.append(trial)
        eligible_gold_audits.append(audit)

    return eligible_gold_trials, eligible_gold_audits
