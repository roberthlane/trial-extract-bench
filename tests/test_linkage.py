"""Regression tests for fail-closed trial-to-article linkage verification and quarantine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trial_extract_bench.fetch_data import select_best_result_pmid
from trial_extract_bench.linkage import (
    classify_linkage_automated,
    extract_nct_ids,
    filter_eligible_gold_audits,
    filter_eligible_trials,
    load_linkage_adjudications,
)
from trial_extract_bench.metrics import evaluate_against_silver
from trial_extract_bench.regex_baseline import run_regex_baseline
from trial_extract_bench.schema import (
    GoldAuditRecord,
    GoldFieldAudit,
    RegistryLabels,
    TrialLinkageRecord,
    TrialRecord,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_trial(nct_id: str, pmid: str, abstract: str) -> TrialRecord:
    return TrialRecord(
        nct_id=nct_id,
        pmid=pmid,
        pub_year=2015,
        journal="Test J",
        article_title="Test Clinical Trial Report",
        abstract_text=abstract,
        abstract_sections=[],
        abstract_sha256=hashlib.sha256(abstract.encode("utf-8")).hexdigest(),
        conditions=["Test Condition"],
        registry_labels=RegistryLabels(
            enrollment_n=72,
            enrollment_type="ACTUAL",
            study_phase="PHASE2",
            is_randomized=True,
            masking_level="DOUBLE_BLIND",
            masking_raw="DOUBLE",
            arm_count=2,
            intervention_type="DRUG",
        ),
        fetched_at_utc="2026-12-02T00:00:00Z",
    )


def _make_gold(trial: TrialRecord) -> GoldAuditRecord:
    return GoldAuditRecord(
        nct_id=trial.nct_id,
        pmid=trial.pmid,
        abstract_sha256=trial.abstract_sha256,
        auditor="Test Auditor",
        audited_at_utc="2026-12-02T00:00:00Z",
        fields={
            "enrollment_n": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "study_phase": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "is_randomized": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "masking_level": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "arm_count": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
            "intervention_type": GoldFieldAudit(
                field_status="unreported", gold_value=None, stated_in_abstract=False
            ),
        },
    )


def test_known_conflicting_background_protocol_and_unresolved_joins_rejected() -> None:
    # Confirmed defect 1: NCT02553915 -> PMID 25272149 identifies NCT00517036
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT02553915",
        pmid="25272149",
        article_title="Comparing EPA vs DHA in depression",
        abstract_text="Trial registration: ClinicalTrials.gov NCT00517036.",
        pubmed_databank_ncts=["NCT00517036"],
        pubmed_publication_types=["Randomized Controlled Trial"],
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
        pubmed_publication_types=["Randomized Controlled Trial"],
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
        pubmed_publication_types=["Journal Article"],
        ctgov_start_year=2016,
        pub_year=2009,
    )
    assert status == "quarantined_background"
    assert aclass == "background_citation"
    assert elig is False
    assert "predates" in reason

    # Protocol-only design paper (ARISE NCT01653587 / PMID 24345099) quarantined even with matching NCT
    status, aclass, elig, _ = classify_linkage_automated(
        target_nct_id="NCT01653587",
        pmid="24345099",
        article_title="Design and rationale of the ARISE trial: a randomized comparison",
        abstract_text="This protocol describes the ARISE trial registered as NCT01653587.",
        pubmed_databank_ncts=["NCT01653587"],
        pubmed_publication_types=["Journal Article", "Randomized Controlled Trial"],
        ctgov_start_year=2012,
        pub_year=2013,
    )
    assert status == "quarantined_protocol"
    assert aclass == "protocol_only"
    assert elig is False

    # Fail-closed regression #3: insufficient article metadata without target NCT must NOT default to primary
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT09999999",
        pmid="11111111",
        article_title="A study of oral therapy",
        abstract_text="Patients received treatment and were followed for outcomes.",
        pubmed_databank_ncts=[],
        pubmed_publication_types=[],
        ctgov_start_year=None,
        pub_year=None,
    )
    assert status == "quarantined_unresolved"
    assert aclass == "unresolved"
    assert elig is False
    assert "Insufficient" in reason or "missing" in reason.lower()


def test_select_best_result_pmid_evaluates_all_result_pmids() -> None:
    cand = {
        "nct_id": "NCT01653587",
        "pmid": "24345099",
        "result_pmids": ["24345099", "27514319"],
        "ctgov_start_year": 2012,
    }
    pubmed = {
        "24345099": {
            "pmid": "24345099",
            "pub_year": 2013,
            "article_title": "Design and rationale of the ARISE trial",
            "abstract_text": "Protocol of NCT01653587 without results.",
            "pubmed_databank_ncts": ["NCT01653587"],
            "pubmed_publication_types": ["Journal Article"],
        },
        "27514319": {
            "pmid": "27514319",
            "pub_year": 2016,
            "article_title": "Randomized Comparison of Vascular Closure Device vs Radial Access (ARISE)",
            "abstract_text": "We randomized 240 patients in NCT01653587 and report primary endpoints.",
            "pubmed_databank_ncts": ["NCT01653587"],
            "pubmed_publication_types": ["Journal Article", "Randomized Controlled Trial"],
        },
    }
    chosen = select_best_result_pmid(cand, pubmed)
    assert chosen is not None
    assert chosen[0] == "27514319"


def test_fail_closed_missing_stale_duplicate_and_independent_silver_gold_eligibility() -> None:
    # Fail-closed regression #1: missing adjudication quarantines NCT02553915 instead of admitting it
    bad_trial = _make_trial(
        "NCT02553915",
        "25272149",
        "Trial registration: ClinicalTrials.gov NCT00517036. " * 20,
    )
    eligible, excluded = filter_eligible_trials([bad_trial], [])
    assert eligible == []
    assert len(excluded) == 1
    assert excluded[0].linkage_status == "quarantined_unresolved"
    assert "Missing linkage adjudication" in excluded[0].reason

    # Fail-closed regression #2: stale adjudication for old PMID 19054783 rejected for NCT00205179 / 26401779
    replaced_trial = _make_trial(
        "NCT00205179",
        "26401779",
        "Of the sixty-five participants enrolled in Alzheimer's disease, two groups received soy isoflavones or placebo. "
        * 6,
    )
    stale_pmid_adj = TrialLinkageRecord(
        nct_id="NCT00205179",
        pmid="19054783",
        abstract_sha256="f" * 64,
        linkage_status="corroborated_metadata_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Stale adjudication from prior PMID.",
    )
    eligible, excluded = filter_eligible_trials([replaced_trial], [stale_pmid_adj])
    assert eligible == []
    assert len(excluded) == 1
    assert excluded[0].linkage_status == "quarantined_unresolved"
    assert "Stale" in excluded[0].reason and "19054783" in excluded[0].reason

    # Stale abstract_sha256 on matching (nct_id, pmid) also fails closed
    stale_digest_adj = TrialLinkageRecord(
        nct_id="NCT00205179",
        pmid="26401779",
        abstract_sha256="0" * 64,
        linkage_status="corroborated_metadata_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Digest mismatch test.",
    )
    eligible, excluded = filter_eligible_trials([replaced_trial], [stale_digest_adj])
    assert eligible == []
    assert "abstract_sha256" in excluded[0].reason.lower()

    # Duplicate adjudications for the same (nct_id, pmid) fail closed
    valid_adj = TrialLinkageRecord(
        nct_id="NCT00205179",
        pmid="26401779",
        abstract_sha256=replaced_trial.abstract_sha256,
        linkage_status="corroborated_metadata_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Exact match.",
    )
    eligible, excluded = filter_eligible_trials([replaced_trial], [valid_adj, valid_adj])
    assert eligible == []
    assert "Duplicate" in excluded[0].reason

    # Independent eligible_for_silver vs eligible_for_gold enforcement
    silver_only_adj = valid_adj.model_copy(
        update={"eligible_for_silver": True, "eligible_for_gold": False}
    )
    s_elig, _ = filter_eligible_trials([replaced_trial], [silver_only_adj])
    assert len(s_elig) == 1
    g_trials, g_audits = filter_eligible_gold_audits(
        [replaced_trial], [_make_gold(replaced_trial)], [silver_only_adj]
    )
    assert g_trials == []
    assert g_audits == []

    gold_only_adj = valid_adj.model_copy(
        update={"eligible_for_silver": False, "eligible_for_gold": True}
    )
    s_elig2, s_excl2 = filter_eligible_trials([replaced_trial], [gold_only_adj])
    assert s_elig2 == [] and len(s_excl2) == 1
    g_trials2, g_audits2 = filter_eligible_gold_audits(
        [replaced_trial], [_make_gold(replaced_trial)], [gold_only_adj]
    )
    assert len(g_trials2) == 1 and len(g_audits2) == 1


def test_pooled_multi_nct_and_primary_exact_match_classified() -> None:
    status, aclass, elig, _ = classify_linkage_automated(
        target_nct_id="NCT01722331",
        pmid="28596043",
        article_title="Tildrakizumab reSURFACE 1 and reSURFACE 2",
        abstract_text="Registered as NCT01722331 and NCT01729754.",
        pubmed_databank_ncts=["NCT01722331", "NCT01729754"],
        pubmed_publication_types=["Randomized Controlled Trial"],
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
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2005,
        pub_year=2015,
    )
    assert status2 == "verified_nct_primary"
    assert aclass2 == "primary_report"
    assert elig2 is True
    assert extract_nct_ids("NCT00106171 and nct00106171") == ["NCT00106171"]


def test_pinned_adjudication_quarantines_all_known_bad_joins_and_roles() -> None:
    adj_list = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    assert len(adj_list) == 200
    adjs = {r.nct_id: r for r in adj_list}
    assert len(adjs) == 200

    for bad_nct in (
        "NCT02553915",
        "NCT03213834",
        "NCT02739542",
        "NCT00746811",
        "NCT00777491",
        "NCT01653587",
        "NCT02589977",
        "NCT00865969",
        "NCT01158820",
        "NCT04182880",
        "NCT05740332",
    ):
        assert adjs[bad_nct].eligible_for_silver is False, f"{bad_nct} must be quarantined"
        assert adjs[bad_nct].eligible_for_gold is False, f"{bad_nct} must be excluded from gold"

    # Five confirmed second-pass reclassifications
    assert adjs["NCT01653587"].linkage_status == "quarantined_protocol"
    assert adjs["NCT01653587"].article_class == "protocol_only"
    assert adjs["NCT01653587"].pending_replacement_pmid == "27514319"
    assert adjs["NCT03015220"].article_class == "substudy_or_extension"
    assert adjs["NCT03015220"].pending_replacement_pmid == "32333876"
    assert adjs["NCT03396874"].article_class == "pooled_report"
    assert adjs["NCT03940586"].article_class == "substudy_or_extension"
    assert adjs["NCT04575597"].article_class == "substudy_or_extension"

    # Preserved 4 replacements with replaced_from_pmid and Row 174 abstract NCT mention fix
    assert adjs["NCT00205179"].pmid == "26401779"
    assert adjs["NCT00205179"].replaced_from_pmid == "19054783"
    assert adjs["NCT03519412"].pmid == "35522273"
    assert adjs["NCT03519412"].replaced_from_pmid == "39594133"
    assert adjs["NCT01672892"].pmid == "29989857"
    assert adjs["NCT01672892"].replaced_from_pmid == "31104905"
    assert adjs["NCT04343261"].pmid == "32951151"
    assert adjs["NCT04343261"].replaced_from_pmid == "32883593"
    assert adjs["NCT04343261"].abstract_mentioned_ncts == ["NCT04343261"]

    excluded = json.loads((DATA_DIR / "excluded_trials.json").read_text(encoding="utf-8"))
    assert excluded["raw_cohort_n"] == 200
    assert excluded["eligible_cohort_n"] == 181
    assert excluded["excluded_n"] == 19
    assert len(excluded["excluded_trials"]) == 19
    assert {c["nct_id"] for c in excluded["pending_replacement_candidates"]} == {
        "NCT01525901",
        "NCT01653587",
        "NCT03015220",
    }


def test_evaluator_never_reuses_prediction_from_different_pmid_or_changed_digest() -> None:
    trial = _make_trial(
        "NCT00205179",
        "26401779",
        "Of the sixty-five participants enrolled, two treatment groups received soy isoflavones or placebo. "
        * 6,
    )
    stale_pmid_pred = run_regex_baseline([trial.model_copy(update={"pmid": "19054783"})])[0]
    res = evaluate_against_silver([trial], [stale_pmid_pred])
    assert res["n_matched_predictions"] == 0
    assert res["n_missing_predictions"] == 1
    assert res["total_missing_prediction_slots"] == 6
    assert res["total_answered_slots"] == 0

    # For replaced abstracts (require_digest_ncts), missing or mismatched abstract_sha256 is rejected
    pred_missing_digest = run_regex_baseline([trial])[0].model_copy(
        update={"abstract_sha256": None}
    )
    res_missing_digest = evaluate_against_silver(
        [trial], [pred_missing_digest], require_digest_ncts={"NCT00205179"}
    )
    assert res_missing_digest["n_matched_predictions"] == 0
    assert res_missing_digest["n_missing_predictions"] == 1

    pred_wrong_digest = run_regex_baseline([trial])[0].model_copy(
        update={"abstract_sha256": "0" * 64}
    )
    res_wrong_digest = evaluate_against_silver(
        [trial], [pred_wrong_digest], require_digest_ncts={"NCT00205179"}
    )
    assert res_wrong_digest["n_matched_predictions"] == 0
    assert res_wrong_digest["n_missing_predictions"] == 1
