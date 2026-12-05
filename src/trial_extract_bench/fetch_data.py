"""Deterministic public data fetcher for ClinicalTrials.gov v2 + NCBI PubMed."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .audit_cli import load_jsonl_models
from .linkage import classify_linkage_automated
from .schema import (
    AbstractSection,
    InterventionType,
    MaskingLevel,
    RegistryLabels,
    StudyPhase,
    TrialManifestRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

USER_AGENT = "trial-extract-bench/0.1 (public clinical trial evaluation benchmark)"
CTGOV_ENDPOINT = "https://clinicaltrials.gov/api/v2/studies"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_EXCLUDED_TITLE_RE = re.compile(
    r"\b(erratum|corrigendum|retraction|commentary|editorial|protocol|letter to the editor|"
    r"secondary analysis|post[- ]hoc|pooled analysis|meta-analysis|systematic review|subanalysis)\b",
    re.IGNORECASE,
)

_PHASE_MAP: dict[tuple[str, ...], StudyPhase] = {
    ("PHASE2",): "PHASE2",
    ("PHASE3",): "PHASE3",
    ("PHASE4",): "PHASE4",
    ("PHASE2", "PHASE3"): "PHASE2_3",
}

_MASKING_MAP: dict[str, MaskingLevel] = {
    "NONE": "OPEN_LABEL",
    "SINGLE": "SINGLE_BLIND",
    "DOUBLE": "DOUBLE_BLIND",
    "TRIPLE": "TRIPLE_OR_QUADRUPLE_BLIND",
    "QUADRUPLE": "TRIPLE_OR_QUADRUPLE_BLIND",
}

_INTERVENTION_PRIORITY: tuple[InterventionType, ...] = (
    "DRUG",
    "BIOLOGICAL",
    "DEVICE",
    "PROCEDURE",
    "BEHAVIORAL",
    "OTHER",
)


def _http_get(url: str, timeout: int = 30, max_retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            raise
    raise RuntimeError(f"HTTP GET failed after {max_retries} attempts: {last_err}")


def map_intervention_type(raw_types: list[str]) -> InterventionType:
    """Map ClinicalTrials.gov intervention types to a single canonical primary category."""
    cleaned = {t.upper() for t in raw_types if t}
    for candidate in ("DRUG", "BIOLOGICAL", "DEVICE", "PROCEDURE", "BEHAVIORAL"):
        if candidate in cleaned:
            return candidate  # type: ignore[return-value]
    return "OTHER"


def parse_ctgov_candidate(study: dict[str, Any]) -> dict[str, Any] | None:
    """Parse one ClinicalTrials.gov v2 study dict into a candidate record, or None if ineligible."""
    ps = study.get("protocolSection", {})
    nct_id = ps.get("identificationModule", {}).get("nctId")
    if not nct_id or not re.match(r"^NCT\d{8}$", nct_id):
        return None

    design = ps.get("designModule", {})
    phases_raw = tuple(sorted(design.get("phases") or []))
    study_phase = _PHASE_MAP.get(phases_raw)
    if not study_phase:
        return None

    enroll = design.get("enrollmentInfo") or {}
    enroll_count = enroll.get("count")
    enroll_type = enroll.get("type")
    if not isinstance(enroll_count, int) or enroll_count <= 0 or enroll_type != "ACTUAL":
        return None

    design_info = design.get("designInfo") or {}
    allocation = design_info.get("allocation")
    if allocation == "RANDOMIZED":
        is_randomized: bool | None = True
    elif allocation == "NON_RANDOMIZED":
        is_randomized = False
    else:
        is_randomized = None

    masking_info = design_info.get("maskingInfo") or {}
    masking_raw = masking_info.get("masking")
    masking_level = _MASKING_MAP.get(masking_raw or "")
    if not masking_level:
        return None
    who_masked = list(masking_info.get("whoMasked") or [])

    arms_mod = ps.get("armsInterventionsModule") or {}
    arm_groups = arms_mod.get("armGroups") or []
    arm_count = len(arm_groups)
    if arm_count < 1 or arm_count > 30:
        return None

    interventions = arms_mod.get("interventions") or []
    raw_int_types = [
        str(item.get("type", "")).upper() for item in interventions if item.get("type")
    ]
    if not raw_int_types:
        return None
    primary_int_type = map_intervention_type(raw_int_types)

    refs = (ps.get("referencesModule") or {}).get("references") or []
    result_pmids = list(
        dict.fromkeys(
            str(ref["pmid"]).strip()
            for ref in refs
            if ref.get("type") == "RESULT"
            and ref.get("pmid")
            and str(ref["pmid"]).strip().isdigit()
        )
    )
    # Explicit intake cap: retain completed trials with 1-2 unique RESULT PMIDs so multi-PMID
    # screening stays tractable and focused on trials with clear primary result publications.
    if not result_pmids or len(result_pmids) > 2:
        return None

    conditions = list((ps.get("conditionsModule") or {}).get("conditions") or [])[:5]
    intervention_names = [
        str(item.get("name", "")).strip() for item in interventions if item.get("name")
    ][:5]
    brief_title = str((ps.get("identificationModule") or {}).get("briefTitle") or "").strip()
    start_date_str = str(
        ((ps.get("statusModule") or {}).get("startDateStruct") or {}).get("date") or ""
    )
    start_year = int(start_date_str[:4]) if start_date_str[:4].isdigit() else None

    return {
        "nct_id": nct_id,
        "pmid": result_pmids[0],
        "result_pmids": result_pmids,
        "ctgov_start_year": start_year,
        "ctgov_title": brief_title,
        "interventions": intervention_names,
        "conditions": conditions,
        "registry_labels": RegistryLabels(
            enrollment_n=enroll_count,
            enrollment_type="ACTUAL",
            study_phase=study_phase,
            is_randomized=is_randomized,
            allocation_raw=allocation,
            masking_level=masking_level,
            masking_raw=masking_raw,
            who_masked=who_masked,
            arm_count=arm_count,
            intervention_type=primary_int_type,
            intervention_types_raw=sorted(set(raw_int_types)),
        ),
    }


def fetch_ctgov_candidates(max_candidates: int = 450, page_size: int = 100) -> list[dict[str, Any]]:
    """Fetch eligible completed Phase 2-4 trials with 1-2 linked RESULT PMIDs from ClinicalTrials.gov.

    Deduplicates intake strictly by ``nct_id`` (never by first-listed PMID) so a trial whose first
    RESULT PMID collides with an earlier trial still enters candidate evaluation with all of its
    alternate RESULT PMIDs intact.
    """
    candidates: list[dict[str, Any]] = []
    seen_nct: set[str] = set()
    next_token: str | None = None

    while len(candidates) < max_candidates:
        params: dict[str, str] = {
            "format": "json",
            "filter.overallStatus": "COMPLETED",
            "aggFilters": "results:with,studyType:int,phase:2 3 4",
            "filter.advanced": "AREA[ReferenceType]RESULT AND AREA[ResultsFirstPostDate]RANGE[2018-01-01,2026-12-01]",
            "pageSize": str(page_size),
        }
        if next_token:
            params["pageToken"] = next_token

        url = f"{CTGOV_ENDPOINT}?{urllib.parse.urlencode(params)}"
        payload = json.loads(_http_get(url).decode("utf-8"))
        studies = payload.get("studies") or []
        if not studies:
            break

        for study in studies:
            parsed = parse_ctgov_candidate(study)
            if not parsed:
                continue
            if parsed["nct_id"] in seen_nct:
                continue
            seen_nct.add(parsed["nct_id"])
            candidates.append(parsed)
            if len(candidates) >= max_candidates:
                break

        next_token = payload.get("nextPageToken")
        if not next_token:
            break
        time.sleep(0.25)

    return candidates


def parse_pubmed_xml(
    raw_xml: bytes,
    *,
    filter_exclusions: bool = True,
) -> dict[str, dict[str, Any]]:
    """Parse PubMed efetch XML into article dicts keyed by PMID.

    When ``filter_exclusions=True`` (new dataset intake), excludes errata/commentaries/protocols
    by title and abstracts shorter than 450 characters. When ``filter_exclusions=False``
    (hydrating a pinned manifest), parses every returned PMID unconditionally so exact
    SHA-256 verification can run against the manifest.
    """
    articles: dict[str, dict[str, Any]] = {}
    root = ET.fromstring(raw_xml)

    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()

        title_el = article.find(".//Article/ArticleTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        if not title:
            continue
        if filter_exclusions and _EXCLUDED_TITLE_RE.search(title):
            continue

        journal_el = article.find(".//Article/Journal/ISOAbbreviation")
        if journal_el is None or not journal_el.text:
            journal_el = article.find(".//Article/Journal/Title")
        journal = (
            (journal_el.text or "Unknown Journal").strip()
            if journal_el is not None
            else "Unknown Journal"
        )

        year_el = article.find(".//Article/Journal/JournalIssue/PubDate/Year")
        if year_el is None or not year_el.text:
            year_el = article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
        pub_year: int | None = None
        if year_el is not None and year_el.text:
            year_match = re.search(r"\b(19|20)\d{2}\b", year_el.text)
            if year_match:
                pub_year = int(year_match.group(0))

        sections: list[AbstractSection] = []
        for abs_el in article.findall(".//Article/Abstract/AbstractText"):
            text = " ".join("".join(abs_el.itertext()).split())
            if not text:
                continue
            label = abs_el.attrib.get("Label") or abs_el.attrib.get("NlmCategory")
            sections.append(AbstractSection(label=label, text=text))

        if not sections:
            continue

        formatted_parts = [
            f"{sec.label}: {sec.text}" if sec.label else sec.text for sec in sections
        ]
        abstract_text = "\n\n".join(formatted_parts)
        if filter_exclusions and len(abstract_text) < 450:
            continue

        databank_ncts: list[str] = []
        for db in article.findall(".//DataBankList/DataBank"):
            if (db.findtext("DataBankName") or "").lower() == "clinicaltrials.gov":
                for acc in db.findall(".//AccessionNumber"):
                    if acc.text and acc.text.strip():
                        databank_ncts.append(acc.text.strip().upper())

        pub_types = [
            pt.text.strip()
            for pt in article.findall(".//PublicationTypeList/PublicationType")
            if pt.text and pt.text.strip()
        ]

        articles[pmid] = {
            "pmid": pmid,
            "pub_year": pub_year,
            "journal": journal,
            "article_title": title,
            "article_title_sha256": compute_title_sha256(title),
            "abstract_text": abstract_text,
            "abstract_sections": sections,
            "abstract_sha256": compute_abstract_sha256(abstract_text),
            "pubmed_databank_ncts": sorted(set(databank_ncts)),
            "pubmed_publication_types": pub_types,
        }
    return articles


def fetch_pubmed_articles(
    pmids: list[str],
    batch_size: int = 50,
    *,
    filter_exclusions: bool = True,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch PubMed XML records via NCBI E-utilities with polite rate limiting."""
    articles: dict[str, dict[str, Any]] = {}
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    sleep_s = 0.12 if api_key else 0.40
    for start in range(0, len(pmids), batch_size):
        batch = pmids[start : start + batch_size]
        query: dict[str, str] = {
            "db": "pubmed",
            "retmode": "xml",
            "id": ",".join(batch),
            "tool": "trial-extract-bench",
        }
        if api_key:
            query["api_key"] = api_key
        params = urllib.parse.urlencode(query)
        raw_xml = _http_get(f"{PUBMED_EFETCH}?{params}")
        articles.update(parse_pubmed_xml(raw_xml, filter_exclusions=filter_exclusions))
        if start + batch_size < len(pmids):
            time.sleep(sleep_s)
    return articles


def select_stratified(
    records: list[TrialRecord],
    target_n: int,
    seed: int = 20261201,
) -> list[TrialRecord]:
    """Deterministically sample target_n trials balanced across study phases."""
    rng = random.Random(seed)
    by_phase: dict[str, list[TrialRecord]] = {}
    for rec in sorted(records, key=lambda r: r.nct_id):
        by_phase.setdefault(rec.registry_labels.study_phase, []).append(rec)

    for bucket in by_phase.values():
        rng.shuffle(bucket)

    selected: list[TrialRecord] = []
    phase_order = ["PHASE2", "PHASE3", "PHASE4", "PHASE2_3"]
    while len(selected) < target_n:
        progressed = False
        for phase in phase_order:
            bucket = by_phase.get(phase)
            if bucket:
                selected.append(bucket.pop())
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break

    selected.sort(key=lambda r: r.nct_id)
    return selected


_LINKAGE_RANK: dict[str, int] = {
    "verified_nct_primary": 4,
    "corroborated_metadata_primary": 3,
    "verified_nct_pooled_or_substudy": 2,
    "corroborated_metadata_pooled_or_substudy": 1,
}


def rank_eligible_result_pmids(
    cand: dict[str, Any],
    pubmed: dict[str, dict[str, Any]],
) -> list[tuple[int, str, dict[str, Any]]]:
    """Evaluate every available RESULT PMID for a candidate trial and return eligible joins ranked best-first."""
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    seen: set[str] = set()
    for pmid in cand.get("result_pmids") or [cand["pmid"]]:
        if pmid in seen:
            continue
        seen.add(pmid)
        art = pubmed.get(pmid)
        if not art:
            continue
        status, _, is_eligible, _ = classify_linkage_automated(
            target_nct_id=cand["nct_id"],
            pmid=pmid,
            article_title=art["article_title"],
            abstract_text=art["abstract_text"],
            pubmed_databank_ncts=art.get("pubmed_databank_ncts"),
            pubmed_publication_types=art.get("pubmed_publication_types"),
            ctgov_start_year=cand.get("ctgov_start_year"),
            pub_year=art["pub_year"],
            ctgov_conditions=cand.get("conditions"),
            ctgov_interventions=cand.get("interventions"),
            ctgov_title=cand.get("ctgov_title"),
        )
        if not is_eligible:
            continue
        ranked.append((_LINKAGE_RANK.get(status, 0), pmid, art))

    ranked.sort(key=lambda item: (-item[0], int(item[1]) if item[1].isdigit() else 0, item[1]))
    return ranked


def select_best_result_pmid(
    cand: dict[str, Any],
    pubmed: dict[str, dict[str, Any]],
    *,
    excluded_pmids: set[str] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Return the highest-ranked unused eligible RESULT PMID for one candidate trial."""
    blocked = excluded_pmids or set()
    for _, pmid, art in rank_eligible_result_pmids(cand, pubmed):
        if pmid not in blocked:
            return pmid, art
    return None


def assign_unique_result_pmids(
    candidates: list[dict[str, Any]],
    pubmed: dict[str, dict[str, Any]],
) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    """Deterministically assign unique eligible RESULT PMIDs by maximum cardinality, then evidence rank.

    Objectives (strict lexicographic priority):
      1. **Primary (maximum cardinality):** maximize the total number of trials assigned a unique
         eligible RESULT PMID (e.g., ``A:[1], B:[2,3], C:[1,2]`` assigns all three:
         ``A->1, B->3, C->2``).
      2. **Secondary (maximum total evidence rank):** among all maximum-cardinality assignments,
         maximize the sum of per-edge evidence ranks from ``rank_eligible_result_pmids``
         (reconsidering earlier choices when doing so increases total evidence quality at equal
         cardinality).

    Implemented via deterministic Successive Shortest Augmenting Paths (Bellman-Ford min-cost
    max-flow) over canonically sorted ``(nct_id, pmid)`` vertices, so the assignment is strictly
    independent of input candidate ordering.
    """
    seen_ncts: set[str] = set()
    duplicate_ncts: set[str] = set()
    for cand in candidates:
        raw_nct = str(cand.get("nct_id", "")).strip().upper()
        if not raw_nct:
            raise ValueError("Candidate in assign_unique_result_pmids is missing a valid nct_id")
        if raw_nct in seen_ncts:
            duplicate_ncts.add(raw_nct)
        seen_ncts.add(raw_nct)
    if duplicate_ncts:
        raise ValueError(
            "Duplicate candidate NCT ID(s) in assign_unique_result_pmids: "
            + ", ".join(sorted(duplicate_ncts))
        )

    scored_by_nct: list[tuple[dict[str, Any], list[tuple[int, str, dict[str, Any]]]]] = []
    for cand in sorted(candidates, key=lambda c: str(c["nct_id"]).strip().upper()):
        ranked = rank_eligible_result_pmids(cand, pubmed)
        if ranked:
            scored_by_nct.append((cand, ranked))

    if not scored_by_nct:
        return []

    pmids = sorted({pmid for _, ranked in scored_by_nct for _, pmid, _ in ranked})
    n_cands = len(scored_by_nct)
    n_pmids = len(pmids)
    pmid_to_idx = {pmid: idx for idx, pmid in enumerate(pmids)}
    art_by_cand_pmid: dict[tuple[int, str], dict[str, Any]] = {}

    # Graph node indices: source=0, candidates=1..n_cands, pmids=n_cands+1..n_cands+n_pmids, sink=last
    src = 0
    cand_offset = 1
    pmid_offset = 1 + n_cands
    sink = 1 + n_cands + n_pmids
    n_nodes = sink + 1

    # Each edge entry: [to, rev_idx, cap, cost]
    adj: list[list[list[int]]] = [[] for _ in range(n_nodes)]

    def _add_edge(u: int, v: int, cap: int, cost: int) -> None:
        fwd = [v, len(adj[v]), cap, cost]
        rev = [u, len(adj[u]), 0, -cost]
        adj[u].append(fwd)
        adj[v].append(rev)

    for c_idx, (_, ranked) in enumerate(scored_by_nct):
        u = cand_offset + c_idx
        _add_edge(src, u, 1, 0)
        for rank_score, pmid, art in sorted(ranked, key=lambda r: (-r[0], r[1])):
            art_by_cand_pmid[(c_idx, pmid)] = art
            v = pmid_offset + pmid_to_idx[pmid]
            _add_edge(u, v, 1, -rank_score)

    for p_idx in range(n_pmids):
        _add_edge(pmid_offset + p_idx, sink, 1, 0)

    # Successive shortest augmenting paths via Bellman-Ford (each step adds +1 cardinality at min cost)
    inf = 10**18
    while True:
        dist = [inf] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes
        dist[src] = 0
        for _ in range(n_nodes - 1):
            updated = False
            for u in range(n_nodes):
                du = dist[u]
                if du == inf:
                    continue
                for e_idx, (v, _, cap, cost) in enumerate(adj[u]):
                    if cap > 0 and du + cost < dist[v]:
                        dist[v] = du + cost
                        parent_node[v] = u
                        parent_edge[v] = e_idx
                        updated = True
            if not updated:
                break
        if dist[sink] == inf:
            break
        cur = sink
        while cur != src:
            prev = parent_node[cur]
            e_idx = parent_edge[cur]
            edge = adj[prev][e_idx]
            edge[2] -= 1
            adj[cur][edge[1]][2] += 1
            cur = prev

    assigned: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for c_idx, (cand, _) in enumerate(scored_by_nct):
        u = cand_offset + c_idx
        for v, _, cap, _ in adj[u]:
            if pmid_offset <= v < sink and cap == 0:
                pmid = pmids[v - pmid_offset]
                assigned.append((cand, pmid, art_by_cand_pmid[(c_idx, pmid)]))
                break
    assigned.sort(key=lambda item: item[0]["nct_id"])
    return assigned


def build_pinned_dataset(
    data_dir: Path,
    target_silver: int = 200,
    target_gold_queue: int = 40,
    seed: int = 20261201,
) -> tuple[list[TrialRecord], list[TrialRecord]]:
    """Fetch, join, stratify, and pin the silver 200-trial dataset and 40-trial audit queue."""
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    candidates = fetch_ctgov_candidates(max_candidates=max(target_silver * 2 + 80, 460))
    all_pmids = sorted(
        {pmid for cand in candidates for pmid in (cand.get("result_pmids") or [cand["pmid"]])}
    )
    pubmed = fetch_pubmed_articles(all_pmids)

    joined: list[TrialRecord] = []
    for cand, chosen_pmid, art in assign_unique_result_pmids(candidates, pubmed):
        joined.append(
            TrialRecord(
                nct_id=cand["nct_id"],
                pmid=chosen_pmid,
                pub_year=art["pub_year"],
                journal=art["journal"],
                article_title=art["article_title"],
                abstract_text=art["abstract_text"],
                abstract_sections=art["abstract_sections"],
                abstract_sha256=art["abstract_sha256"],
                conditions=cand["conditions"],
                registry_labels=cand["registry_labels"],
                fetched_at_utc=fetched_at,
            )
        )

    if len(joined) < target_silver:
        raise RuntimeError(
            f"Expected at least {target_silver} joined CT.gov+PubMed trials, got {len(joined)}."
        )

    silver = select_stratified(joined, target_n=target_silver, seed=seed)
    gold_queue = select_stratified(silver, target_n=target_gold_queue, seed=seed + 1)

    data_dir.mkdir(parents=True, exist_ok=True)
    silver_path = data_dir / "silver_trials_200.jsonl"
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"

    silver_path.write_text(
        "\n".join(rec.model_dump_json() for rec in silver) + "\n",
        encoding="utf-8",
    )
    gold_queue_path.write_text(
        "\n".join(rec.model_dump_json() for rec in gold_queue) + "\n",
        encoding="utf-8",
    )
    write_manifest_files(data_dir, silver, gold_queue)

    write_provenance_doc(
        data_dir / "PROVENANCE.md",
        silver=silver,
        gold_queue=gold_queue,
        total_candidates=len(candidates),
        total_joined=len(joined),
        seed=seed,
        fetched_at=fetched_at,
    )
    return silver, gold_queue


def write_manifest_files(
    data_dir: Path,
    silver: list[TrialRecord],
    gold_queue: list[TrialRecord],
) -> tuple[Path, Path]:
    """Write prose-free ID + SHA-256 manifest JSONLs from verified ``TrialRecord`` lists."""
    data_dir.mkdir(parents=True, exist_ok=True)
    silver_manifest_path = data_dir / "silver_manifest_200.jsonl"
    gold_manifest_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    silver_manifest_path.write_text(
        "\n".join(rec.to_manifest().model_dump_json() for rec in silver) + "\n",
        encoding="utf-8",
    )
    gold_manifest_path.write_text(
        "\n".join(rec.to_manifest().model_dump_json() for rec in gold_queue) + "\n",
        encoding="utf-8",
    )
    return silver_manifest_path, gold_manifest_path


def validate_trials_against_manifest(
    trials: list[TrialRecord],
    manifest: list[TrialManifestRecord],
    *,
    allow_subset: bool = False,
    label: str = "silver",
) -> None:
    """Validate live hydrated ``TrialRecord`` rows against complete committed ``TrialManifestRecord`` rows.

    Verifies unique ``nct_id`` entries, live ``abstract_sha256`` / ``article_title_sha256`` digests,
    and full manifest projection equality (including all ``registry_labels`` fields, PMID, journal,
    year, and metadata). Raises ``ValueError`` on any discrepancy.
    """
    manifest_by_nct: dict[str, TrialManifestRecord] = {}
    for man in manifest:
        if man.nct_id in manifest_by_nct:
            raise ValueError(f"Duplicate {label} manifest entry for {man.nct_id}")
        if not man.has_valid_title_digest():
            raise ValueError(
                f"{label.capitalize()} manifest {man.nct_id}/{man.pmid} "
                "article_title_sha256 disagrees with manifest title"
            )
        manifest_by_nct[man.nct_id] = man

    seen_trial_ncts: set[str] = set()
    for rec in trials:
        if rec.nct_id in seen_trial_ncts:
            raise ValueError(f"Duplicate hydrated {label} trial entry for {rec.nct_id}")
        seen_trial_ncts.add(rec.nct_id)
        if not rec.has_valid_abstract_digest():
            raise ValueError(
                f"Hydrated {label} trial {rec.nct_id} abstract_sha256 disagrees with live abstract bytes"
            )
        expected = manifest_by_nct.get(rec.nct_id)
        if expected is None:
            raise ValueError(
                f"Hydrated {label} trial {rec.nct_id} is absent from committed {label} manifest"
            )
        if rec.to_manifest() != expected:
            raise ValueError(
                f"Hydrated {label} trial {rec.nct_id}/{rec.pmid} disagrees with committed {label} "
                "manifest (registry labels, title, PMID, or digest modified); re-run "
                "`uv run trial-extract-bench hydrate --force`."
            )

    if not allow_subset and len(trials) != len(manifest):
        missing = sorted(set(manifest_by_nct) - seen_trial_ncts)
        raise ValueError(
            f"Hydrated {label} corpus count ({len(trials)}) disagrees with committed manifest "
            f"({len(manifest)}); missing: {', '.join(missing[:5])}"
        )


def load_and_validate_gold_queue_manifest(
    data_dir: Path,
    *,
    require_silver_manifest: bool = True,
    silver_man_by_nct: dict[str, TrialManifestRecord] | None = None,
) -> list[TrialManifestRecord]:
    """Load ``gold_audit_queue_manifest_40.jsonl`` and verify exact parity with ``silver_manifest_200.jsonl``.

    Fails closed when the committed gold queue manifest is missing or empty, contains duplicate
    entries or invalid title digests, or disagrees with its silver manifest counterpart.
    """
    silver_manifest_path = data_dir / "silver_manifest_200.jsonl"
    gold_manifest_path = data_dir / "gold_audit_queue_manifest_40.jsonl"

    if not gold_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing committed gold queue manifest: {gold_manifest_path}. "
            "Refusing to consume or score gold queue/audit records without the committed manifest."
        )

    if silver_man_by_nct is None:
        if not silver_manifest_path.exists():
            if require_silver_manifest:
                raise FileNotFoundError(
                    f"Missing committed silver manifest: {silver_manifest_path}. "
                    "Complete manifest cross-validation is required for gold queue/audit inputs."
                )
        else:
            silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
                silver_manifest_path, TrialManifestRecord
            )
            if not silver_manifest:
                raise ValueError(f"Committed silver manifest is empty: {silver_manifest_path}")
            silver_man_by_nct = {}
            for sman in silver_manifest:
                if sman.nct_id in silver_man_by_nct:
                    raise ValueError(f"Duplicate silver manifest entry for {sman.nct_id}")
                if not sman.has_valid_title_digest():
                    raise ValueError(
                        f"Silver manifest {sman.nct_id}/{sman.pmid} "
                        "article_title_sha256 disagrees with manifest title"
                    )
                silver_man_by_nct[sman.nct_id] = sman

    gold_manifest: list[TrialManifestRecord] = load_jsonl_models(
        gold_manifest_path, TrialManifestRecord
    )
    if not gold_manifest:
        raise ValueError(f"Committed gold queue manifest is empty: {gold_manifest_path}")

    seen_gold_ncts: set[str] = set()
    for gman in gold_manifest:
        if gman.nct_id in seen_gold_ncts:
            raise ValueError(f"Duplicate gold queue manifest entry for {gman.nct_id}")
        seen_gold_ncts.add(gman.nct_id)
        if not gman.has_valid_title_digest():
            raise ValueError(
                f"Gold queue manifest {gman.nct_id}/{gman.pmid} "
                "article_title_sha256 disagrees with manifest title"
            )
        if silver_man_by_nct is not None and gman != silver_man_by_nct.get(gman.nct_id):
            raise ValueError(
                f"Gold queue manifest entry {gman.nct_id}/{gman.pmid} "
                "disagrees with silver manifest counterpart"
            )

    return gold_manifest


def validate_gold_queue_against_manifests(
    data_dir: Path,
    gold_queue_trials: list[TrialRecord],
    *,
    require_manifests: bool = True,
) -> None:
    """Validate the complete hydrated gold queue against its committed manifest AND the silver manifest.

    Fails closed when a hydrated gold queue is present without its committed manifest or without
    the committed silver manifest, when any gold-queue trial's fields (including ``registry_labels``)
    disagree with the gold manifest, or when any gold manifest entry disagrees with its silver
    manifest counterpart.
    """
    gold_manifest = load_and_validate_gold_queue_manifest(
        data_dir, require_silver_manifest=require_manifests
    )
    validate_trials_against_manifest(
        gold_queue_trials, gold_manifest, allow_subset=False, label="gold queue"
    )


def validate_hydrated_trials_against_manifests(
    data_dir: Path,
    silver_trials: list[TrialRecord],
    *,
    gold_queue_trials: list[TrialRecord] | None = None,
    require_manifests: bool = True,
) -> None:
    """Shared complete-manifest validation called by ``hydrate``, ``compare``, ``baseline``, and ``run``."""
    silver_manifest_path = data_dir / "silver_manifest_200.jsonl"
    gold_manifest_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"

    if not silver_manifest_path.exists():
        if require_manifests:
            raise FileNotFoundError(
                f"Missing committed silver manifest: {silver_manifest_path}. "
                "Complete manifest validation is required before consuming hydrated trials."
            )
        for rec in silver_trials:
            if not rec.has_valid_abstract_digest():
                raise ValueError(
                    f"Hydrated silver trial {rec.nct_id} abstract_sha256 disagrees with live abstract bytes"
                )
        return

    silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
        silver_manifest_path, TrialManifestRecord
    )
    if not silver_manifest:
        raise ValueError(f"Committed silver manifest is empty: {silver_manifest_path}")
    validate_trials_against_manifest(
        silver_trials, silver_manifest, allow_subset=False, label="silver"
    )
    silver_man_by_nct = {m.nct_id: m for m in silver_manifest}

    has_hydrated_gold = gold_queue_trials is not None or gold_queue_path.exists()
    if has_hydrated_gold and not gold_manifest_path.exists():
        raise FileNotFoundError(
            f"Hydrated gold queue exists at {gold_queue_path} without committed manifest "
            f"{gold_manifest_path}; failing closed."
        )

    if gold_manifest_path.exists():
        gold_manifest = load_and_validate_gold_queue_manifest(
            data_dir,
            require_silver_manifest=require_manifests,
            silver_man_by_nct=silver_man_by_nct,
        )
        effective_gold = gold_queue_trials
        if effective_gold is None and gold_queue_path.exists():
            effective_gold = load_jsonl_models(gold_queue_path, TrialRecord)
        if effective_gold is not None:
            validate_trials_against_manifest(
                effective_gold, gold_manifest, allow_subset=False, label="gold queue"
            )


def _existing_hydrated_matches_manifests(
    silver_path: Path,
    gold_queue_path: Path,
    silver_manifest: list[TrialManifestRecord],
    gold_manifest: list[TrialManifestRecord],
) -> tuple[list[TrialRecord], list[TrialRecord]] | None:
    if not silver_path.exists() or not gold_queue_path.exists():
        return None
    try:
        silver = load_jsonl_models(silver_path, TrialRecord)
        gold = load_jsonl_models(gold_queue_path, TrialRecord)
        validate_trials_against_manifest(
            silver, silver_manifest, allow_subset=False, label="silver"
        )
        validate_trials_against_manifest(
            gold, gold_manifest, allow_subset=False, label="gold queue"
        )
        silver_man_by_nct = {m.nct_id: m for m in silver_manifest}
        for gman in gold_manifest:
            if gman != silver_man_by_nct.get(gman.nct_id):
                return None
    except Exception:
        return None
    return silver, gold


def hydrate_from_manifests(
    data_dir: Path,
    *,
    fetcher: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    force: bool = False,
) -> tuple[list[TrialRecord], list[TrialRecord]]:
    """Hydrate local gitignored PubMed abstracts from committed ID + SHA-256 manifests.

    Fetches public PubMed XML via NCBI E-utilities and verifies exact live ``abstract_sha256``
    and ``article_title_sha256`` parity against the manifest for every trial before writing
    ``silver_trials_200.jsonl`` and ``gold_audit_queue_40.jsonl`` locally.
    """
    silver_manifest_path = data_dir / "silver_manifest_200.jsonl"
    gold_manifest_path = data_dir / "gold_audit_queue_manifest_40.jsonl"
    silver_manifest: list[TrialManifestRecord] = load_jsonl_models(
        silver_manifest_path, TrialManifestRecord
    )
    gold_manifest: list[TrialManifestRecord] = load_jsonl_models(
        gold_manifest_path, TrialManifestRecord
    )
    if not silver_manifest:
        raise FileNotFoundError(f"Missing or empty silver manifest: {silver_manifest_path}")
    if not gold_manifest:
        raise FileNotFoundError(f"Missing or empty gold queue manifest: {gold_manifest_path}")

    silver_manifest_by_nct: dict[str, TrialManifestRecord] = {}
    for man in silver_manifest:
        if man.nct_id in silver_manifest_by_nct:
            raise ValueError(f"Duplicate silver manifest entry for {man.nct_id}")
        if not man.has_valid_title_digest():
            raise ValueError(
                f"Silver manifest {man.nct_id}/{man.pmid} article_title_sha256 disagrees with manifest title"
            )
        silver_manifest_by_nct[man.nct_id] = man

    seen_gold_ncts: set[str] = set()
    for gman in gold_manifest:
        if gman.nct_id in seen_gold_ncts:
            raise ValueError(f"Duplicate gold queue manifest entry for {gman.nct_id}")
        seen_gold_ncts.add(gman.nct_id)
        if not gman.has_valid_title_digest():
            raise ValueError(
                f"Gold queue manifest {gman.nct_id}/{gman.pmid} article_title_sha256 disagrees with manifest title"
            )
        if gman != silver_manifest_by_nct.get(gman.nct_id):
            raise ValueError(
                f"Gold queue manifest entry {gman.nct_id}/{gman.pmid} disagrees with silver manifest counterpart"
            )

    silver_path = data_dir / "silver_trials_200.jsonl"
    gold_queue_path = data_dir / "gold_audit_queue_40.jsonl"
    if not force:
        cached = _existing_hydrated_matches_manifests(
            silver_path, gold_queue_path, silver_manifest, gold_manifest
        )
        if cached is not None:
            return cached

    pmids = sorted({m.pmid for m in silver_manifest} | {m.pmid for m in gold_manifest})
    fetch_fn = fetcher or (lambda ids: fetch_pubmed_articles(ids, filter_exclusions=False))
    articles = fetch_fn(pmids)

    errors: list[str] = []
    hydrated_by_nct: dict[str, TrialRecord] = {}
    silver_records: list[TrialRecord] = []

    for man in silver_manifest:
        if not man.has_valid_title_digest():
            errors.append(
                f"{man.nct_id}/{man.pmid}: manifest article_title_sha256 disagrees with manifest title"
            )
            continue
        art = articles.get(man.pmid)
        if art is None:
            errors.append(f"{man.nct_id}/{man.pmid}: PMID missing from PubMed efetch response")
            continue
        live_abs_sha = compute_abstract_sha256(art["abstract_text"])
        live_title_sha = compute_title_sha256(art["article_title"])
        if live_abs_sha != man.abstract_sha256:
            errors.append(
                f"{man.nct_id}/{man.pmid}: hydrated abstract_sha256 mismatch "
                f"(expected {man.abstract_sha256[:12]}, got {live_abs_sha[:12]})"
            )
            continue
        if live_title_sha != man.article_title_sha256:
            errors.append(
                f"{man.nct_id}/{man.pmid}: hydrated article_title_sha256 mismatch "
                f"(expected {man.article_title_sha256[:12]}, got {live_title_sha[:12]})"
            )
            continue
        rec = TrialRecord(
            nct_id=man.nct_id,
            pmid=man.pmid,
            pub_year=man.pub_year,
            journal=man.journal,
            article_title=man.article_title,
            abstract_text=art["abstract_text"],
            abstract_sections=art["abstract_sections"],
            abstract_sha256=live_abs_sha,
            conditions=list(man.conditions),
            registry_labels=man.registry_labels,
            fetched_at_utc=man.fetched_at_utc,
        )
        silver_records.append(rec)
        hydrated_by_nct[rec.nct_id] = rec

    if errors:
        preview = "; ".join(errors[:5])
        suffix = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        raise ValueError(
            f"Hydration failed SHA-256 verification ({len(errors)}): {preview}{suffix}"
        )

    gold_records: list[TrialRecord] = []
    for gman in gold_manifest:
        rec = hydrated_by_nct.get(gman.nct_id)
        if rec is None or rec.to_manifest() != gman:
            raise ValueError(
                f"Gold queue manifest entry {gman.nct_id}/{gman.pmid} does not match hydrated silver manifest"
            )
        gold_records.append(rec)

    silver_path.write_text(
        "\n".join(rec.model_dump_json() for rec in silver_records) + "\n",
        encoding="utf-8",
    )
    gold_queue_path.write_text(
        "\n".join(rec.model_dump_json() for rec in gold_records) + "\n",
        encoding="utf-8",
    )
    return silver_records, gold_records


def write_provenance_doc(
    path: Path,
    silver: list[TrialRecord],
    gold_queue: list[TrialRecord],
    total_candidates: int,
    total_joined: int,
    seed: int,
    fetched_at: str,
) -> None:
    phase_counts = Counter(r.registry_labels.study_phase for r in silver)
    masking_counts = Counter(r.registry_labels.masking_level for r in silver)
    intervention_counts = Counter(r.registry_labels.intervention_type for r in silver)
    rand_counts = Counter(str(r.registry_labels.is_randomized) for r in silver)
    silver_sha = hashlib.sha256((path.parent / "silver_trials_200.jsonl").read_bytes()).hexdigest()

    lines = [
        "# Dataset Provenance",
        "",
        "Benchmark records are assembled from two public biomedical APIs:",
        "- **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies`)",
        "- **NCBI PubMed E-utilities** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi`)",
        "",
        "## Licensing & Third-Party Rights Notice",
        "- The **MIT License** in this repository covers the benchmark code, scoring harness, documentation, and original metadata annotations only; it does **not** relicense third-party registry text or publisher-copyrighted PubMed abstracts.",
        "- **ClinicalTrials.gov Terms & Conditions** (`https://clinicaltrials.gov/about-site/terms-conditions`): ClinicalTrials.gov data are made publicly available by NLM/NIH subject to its Terms and Conditions; study records are submitted by third-party sponsors and investigators and are not uniformly U.S. Government works in the public domain.",
        "- **PubMed Abstracts**: Publisher-supplied abstracts remain subject to original publisher copyright and NLM/NCBI terms of use.",
        "",
        "## Snapshot Metadata",
        f"- **Fetched (UTC):** `{fetched_at}`",
        f"- **Deterministic Sampling Seed:** `{seed}`",
        "- **ClinicalTrials.gov Filter:** Completed interventional trials (`PHASE2`, `PHASE3`, `PHASE4`, `PHASE2_3`) with posted results (`results:with`), `ACTUAL` enrollment counts, and 1–2 linked `RESULT` PMIDs posted between `2018-01-01` and `2026-12-01`.",
        "- **PubMed Filter:** Abstract length >= 450 characters; excludes errata, corrigenda, protocols, commentaries, secondary/post-hoc analyses, and meta-analyses by title.",
        f"- **Candidates Fetched:** `{total_candidates}` -> **Joined with Valid PubMed Abstract:** `{total_joined}`",
        f"- **Pinned Silver Benchmark (`silver_trials_200.jsonl`):** `{len(silver)}` trials (`SHA-256: {silver_sha[:16]}...`)",
        f"- **Stratified Human Audit Queue (`gold_audit_queue_40.jsonl`):** `{len(gold_queue)}` trials",
        "",
        "## Silver Dataset Distribution (N = 200)",
        "",
        "### Study Phase",
        *[f"- `{k}`: {v}" for k, v in sorted(phase_counts.items())],
        "",
        "### Masking Level (ClinicalTrials.gov Registry)",
        *[f"- `{k}`: {v}" for k, v in sorted(masking_counts.items())],
        "",
        "### Randomization Allocation",
        *[f"- `{k}`: {v}" for k, v in sorted(rand_counts.items())],
        "",
        "### Primary Intervention Type",
        *[f"- `{k}`: {v}" for k, v in sorted(intervention_counts.items())],
        "",
        "## Known Registry-vs.-Abstract Caveats (Why Tier B Gold Audit Matters)",
        "1. **Planned/Total vs. Analyzed Enrollment:** ClinicalTrials.gov records total `ACTUAL` enrolled participants, whereas PubMed abstracts sometimes report the efficacy-evaluable or primary-cohort subset.",
        "2. **Double-Blind vs. Triple/Quadruple Masking:** ClinicalTrials.gov encodes masking by number of masked parties (`TRIPLE`, `QUADRUPLE`), whereas clinical journals routinely refer to the same designs as `double-blind`.",
        "3. **Omitted Fields:** Abstracts frequently omit arm count, study phase, or blinding details entirely; a well-calibrated extractor should return `null` rather than hallucinate.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
