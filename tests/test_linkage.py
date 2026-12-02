"""Regression tests for trial-to-article linkage verification and quarantine."""

from __future__ import annotations

import json
from pathlib import Path

from trial_extract_bench.linkage import (
    classify_linkage_automated,
    extract_nct_ids,
    load_linkage_adjudications,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_known_conflicting_and_background_joins_rejected_automatically() -> None:
    # Confirmed defect 1: NCT02553915 -> PMID 25272149 identifies NCT00517036
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT02553915",
        pmid="25272149",
        article_title="Comparing EPA vs DHA in depression",
        abstract_text="Trial registration: ClinicalTrials.gov NCT00517036.",
        pubmed_databank_ncts=["NCT00517036"],
        ctgov_start_year=2015,
        pub_year=2015,
    )
    assert status == "quarantined_conflict"
    assert aclass == "conflicting_trial"
    assert elig is False
    assert "NCT00517036" in reason

    # Confirmed defect 2: NCT03213834 -> PMID 32421353 identifies NCT02973139
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT03213834",
        pmid="32421353",
        article_title="Intrapleural Fibrinolytic Therapy vs Medical Thoracoscopy",
        abstract_text="Registered at ClinicalTrials.gov as NCT02973139.",
        pubmed_databank_ncts=["NCT02973139"],
        ctgov_start_year=2017,
        pub_year=2020,
    )
    assert status == "quarantined_conflict"
    assert aclass == "conflicting_trial"
    assert elig is False
    assert "NCT02973139" in reason

    # Confirmed defect 3: NCT02739542 -> PMID 19073949 published 2009 before 2016 trial start
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT02739542",
        pmid="19073949",
        article_title="Incidental MRI anomalies suggestive of multiple sclerosis",
        abstract_text="Observational natural history cohort of 44 patients.",
        ctgov_start_year=2016,
        pub_year=2009,
    )
    assert status == "quarantined_background"
    assert aclass == "background_citation"
    assert elig is False
    assert "predates" in reason

    # Non-trial PublicationType (Review / Meta-Analysis / Guideline) rejected
    status, aclass, elig, _ = classify_linkage_automated(
        target_nct_id="NCT00865969",
        pmid="26921086",
        article_title="Belinostat for PTCL",
        abstract_text="Belinostat is a histone deacetylase inhibitor.",
        pubmed_publication_types=["Journal Article", "Review"],
        ctgov_start_year=2008,
        pub_year=2017,
    )
    assert status == "quarantined_background"
    assert aclass == "background_citation"
    assert elig is False


def test_pooled_multi_nct_and_primary_exact_match_classified() -> None:
    status, aclass, elig, _ = classify_linkage_automated(
        target_nct_id="NCT01722331",
        pmid="28596043",
        article_title="Tildrakizumab reSURFACE 1 and reSURFACE 2",
        abstract_text="Registered as NCT01722331 and NCT01729754.",
        pubmed_databank_ncts=["NCT01722331", "NCT01729754"],
        ctgov_start_year=2012,
        pub_year=2017,
    )
    assert status == "verified_nct_pooled_or_substudy"
    assert aclass == "pooled_report"
    assert elig is True

    status2, aclass2, elig2, _ = classify_linkage_automated(
        target_nct_id="NCT00106171",
        pmid="26600459",
        article_title="Randomized ART Trial",
        abstract_text="Trial registration: ClinicalTrials.gov NCT00106171.",
        pubmed_databank_ncts=["NCT00106171"],
        ctgov_start_year=2005,
        pub_year=2015,
    )
    assert status2 == "verified_nct_primary"
    assert aclass2 == "primary_report"
    assert elig2 is True
    assert extract_nct_ids("NCT00106171 and nct00106171") == ["NCT00106171"]


def test_pinned_adjudication_quarantines_all_known_bad_joins() -> None:
    adjs = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    assert len(adjs) == 200

    for bad_nct in (
        "NCT02553915",
        "NCT03213834",
        "NCT02739542",
        "NCT00746811",
        "NCT02589977",
        "NCT00205179",
        "NCT00865969",
        "NCT01158820",
        "NCT04182880",
        "NCT05740332",
    ):
        assert adjs[bad_nct].eligible_for_silver is False, f"{bad_nct} must be quarantined"
        assert adjs[bad_nct].eligible_for_gold is False, f"{bad_nct} must be excluded from gold"

    excluded = json.loads((DATA_DIR / "excluded_trials.json").read_text(encoding="utf-8"))
    assert excluded["raw_cohort_n"] == 200
    assert excluded["eligible_cohort_n"] == 181
    assert excluded["excluded_n"] == 19
    assert len(excluded["excluded_trials"]) == 19
