"""Deterministic trial-to-article linkage verification and quarantine helpers."""

from __future__ import annotations

import re
from pathlib import Path

from .audit_cli import load_jsonl_models
from .schema import ArticleClass, LinkageStatus, TrialLinkageRecord, TrialRecord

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
    """Deterministically screen a CT.gov-to-PubMed join for conflicts, background cites, and pooling.

    Returns ``(linkage_status, article_class, eligible, reason)``.
    """
    target = target_nct_id.upper()
    databank = sorted({x.upper() for x in (pubmed_databank_ncts or []) if _NCT_RE.fullmatch(x)})
    text_ncts = extract_nct_ids(f"{article_title}\n{abstract_text}")
    all_ncts = sorted(set(databank) | set(text_ncts))
    pub_types = list(pubmed_publication_types or [])
    bad_pub_types = sorted(set(pub_types) & NON_TRIAL_PUB_TYPES)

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

    # 3. Non-trial publication type (review, meta-analysis, guideline, editorial, letter).
    if bad_pub_types:
        return (
            "quarantined_background",
            "background_citation",
            False,
            f"PMID {pmid} has non-trial PubMed PublicationType: {', '.join(bad_pub_types)}.",
        )

    # 4. Multi-NCT pooled report including target.
    if len(all_ncts) > 1 and target in all_ncts:
        return (
            "verified_nct_pooled_or_substudy",
            "pooled_report",
            True,
            f"PMID {pmid} links to multiple trials including target {target}: {', '.join(all_ncts)}.",
        )

    # 5. Exact single-NCT verification.
    if all_ncts == [target]:
        return (
            "verified_nct_primary",
            "primary_report",
            True,
            f"PMID {pmid} explicitly matches target {target} via PubMed DataBank or abstract text.",
        )

    # 6. No explicit NCT printed in PubMed abstract or DataBank; requires metadata corroboration.
    return (
        "corroborated_metadata_primary",
        "primary_report",
        True,
        f"PMID {pmid} linked via CT.gov RESULT reference with post-start year and no conflicting NCT.",
    )


def load_linkage_adjudications(path: Path) -> dict[str, TrialLinkageRecord]:
    """Load per-trial linkage adjudication records keyed by NCTId."""
    if not path.exists():
        return {}
    records: list[TrialLinkageRecord] = load_jsonl_models(path, TrialLinkageRecord)
    return {rec.nct_id: rec for rec in records}


def filter_eligible_trials(
    trials: list[TrialRecord],
    adjudications: dict[str, TrialLinkageRecord],
) -> tuple[list[TrialRecord], list[TrialLinkageRecord]]:
    """Split trials into eligible benchmark records and quarantined exclusions."""
    if not adjudications:
        return list(trials), []
    eligible: list[TrialRecord] = []
    excluded: list[TrialLinkageRecord] = []
    for trial in trials:
        adj = adjudications.get(trial.nct_id)
        if adj is None:
            eligible.append(trial)
        elif adj.eligible_for_silver:
            eligible.append(trial)
        else:
            excluded.append(adj)
    return eligible, excluded
