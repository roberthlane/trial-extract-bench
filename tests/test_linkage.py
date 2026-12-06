"""Regression tests for fail-closed trial-to-article linkage, live-byte digests, and PMID collisions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trial_extract_bench.fetch_data import (
    assign_unique_result_pmids,
    fetch_ctgov_candidates,
    rank_eligible_result_pmids,
    select_best_result_pmid,
)
from trial_extract_bench.linkage import (
    classify_linkage_automated,
    extract_nct_ids,
    filter_eligible_gold_audits,
    filter_eligible_trials,
    load_linkage_adjudications,
)
from trial_extract_bench.metrics import evaluate_against_silver, prediction_matches_trial
from trial_extract_bench.prompts import compute_input_sha256
from trial_extract_bench.regex_baseline import run_regex_baseline
from trial_extract_bench.schema import (
    GoldAuditRecord,
    GoldFieldAudit,
    RegistryLabels,
    TrialLinkageRecord,
    TrialRecord,
    compute_abstract_sha256,
    compute_title_sha256,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_trial(
    nct_id: str,
    pmid: str,
    abstract: str,
    title: str = "Test Clinical Trial Report",
) -> TrialRecord:
    return TrialRecord(
        nct_id=nct_id,
        pmid=pmid,
        pub_year=2015,
        journal="Test J",
        article_title=title,
        abstract_text=abstract,
        abstract_sections=[],
        abstract_sha256=compute_abstract_sha256(abstract),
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
        abstract_sha256=compute_abstract_sha256(trial.abstract_text),
        article_title_sha256=compute_title_sha256(trial.article_title),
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

    # Protocol-only design paper quarantined even with matching NCT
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

    # P0 #3 false-positive regression 1: generic unrelated Journal Article with plausible dates
    # and long abstract (no NCT, no trial-specific PublicationType) must fail closed
    status, aclass, elig, _ = classify_linkage_automated(
        target_nct_id="NCT09999999",
        pmid="11111112",
        article_title="Serum biomarkers in outpatient nephrology clinics",
        abstract_text=(
            "We measured baseline serum biomarkers across 180 consecutive clinic visitors "
            "between 2021 and 2023 and correlated levels with laboratory panels. " * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Journal Article"],
        ctgov_start_year=2020,
        pub_year=2023,
    )
    assert status == "quarantined_unresolved"
    assert aclass == "unresolved"
    assert elig is False

    # P0 #3 false-positive regression 2: conflicting PubMed DataBank registration where target NCT
    # appears ONLY incidentally in background prose must fail closed as conflict
    status, aclass, elig, reason = classify_linkage_automated(
        target_nct_id="NCT00106171",
        pmid="99998888",
        article_title="Randomized Trial of Novel Regimen in HIV",
        abstract_text=(
            "BACKGROUND: Unlike our prior study NCT00106171, this phase 3 trial evaluated a new "
            "regimen in 300 patients. Trial registration: ClinicalTrials.gov NCT09999999."
        ),
        pubmed_databank_ncts=["NCT09999999"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2015,
        pub_year=2021,
    )
    assert status == "quarantined_conflict"
    assert aclass == "conflicting_trial"
    assert elig is False
    assert "NCT09999999" in reason


def test_distinguishes_primary_purpose_interim_extension_from_passing_mentions() -> None:
    # Primary-purpose interim analysis -> substudy_or_extension
    st1, cls1, elig1, _ = classify_linkage_automated(
        target_nct_id="NCT03221426",
        pmid="38134948",
        article_title="Neoadjuvant pembrolizumab plus chemotherapy (KEYNOTE-585): an interim analysis of the phase 3 study.",
        abstract_text="The study is registered at ClinicalTrials.gov, NCT03221426. " * 6,
        pubmed_databank_ncts=["NCT03221426"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2017,
        pub_year=2024,
    )
    assert (
        elig1 is True
        and cls1 == "substudy_or_extension"
        and st1 == "verified_nct_pooled_or_substudy"
    )

    # Primary-purpose trial extension -> substudy_or_extension
    st2, cls2, elig2, _ = classify_linkage_automated(
        target_nct_id="NCT05549726",
        pmid="39395424",
        article_title="Dynamic choice HIV prevention in rural Uganda and Kenya: a randomised trial extension.",
        abstract_text="This study was an extension of three randomised trials. The trial (NCT05549726) is closed. "
        * 5,
        pubmed_databank_ncts=["NCT05549726"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2023,
        pub_year=2024,
    )
    assert (
        elig2 is True
        and cls2 == "substudy_or_extension"
        and st2 == "verified_nct_pooled_or_substudy"
    )

    # Primary report mentioning an earlier IA2 cutoff alongside final OS analysis -> stays primary_report
    st3, cls3, elig3, _ = classify_linkage_automated(
        target_nct_id="NCT03515837",
        pmid="39173098",
        article_title="Phase III KEYNOTE-789 Study of Pemetrexed and Platinum With or Without Pembrolizumab.",
        abstract_text=(
            "We report results from the randomized, double-blind, phase III KEYNOTE-789 study "
            "(ClinicalTrials.gov identifier: NCT03515837). Final PFS testing was completed at the "
            "second interim analysis (IA2); OS was tested at final analysis (FA). "
            "In a post-hoc subgroup check, outcomes were consistent across strata."
        ),
        pubmed_databank_ncts=["NCT03515837"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2024,
    )
    assert elig3 is True and cls3 == "primary_report" and st3 == "verified_nct_primary"

    # Primary report mentioning interim chemotherapy and passing post-hoc check -> stays primary_report
    st4, cls4, elig4, _ = classify_linkage_automated(
        target_nct_id="NCT00998877",
        pmid="28229999",
        article_title="Adoptive immunotherapy for nasopharyngeal carcinoma.",
        abstract_text=(
            "We present a randomized phase 2 trial registered at ClinicalTrials.gov NCT00998877. "
            "During product manufacturing, patients received interim standard-of-care chemotherapy. "
            "A post-hoc exploratory analysis examined biomarker subsets."
        ),
        pubmed_databank_ncts=["NCT00998877"],
        pubmed_publication_types=["Clinical Trial, Phase II"],
        ctgov_start_year=2007,
        pub_year=2017,
    )
    assert elig4 is True and cls4 == "primary_report" and st4 == "verified_nct_primary"

    # P1 #4 role edge cases: prespecified interim analysis, primary-purpose extension, incidental follow-up
    st_pre, cls_pre, elig_pre, _ = classify_linkage_automated(
        target_nct_id="NCT04000101",
        pmid="40000101",
        article_title="Drug X versus placebo in asthma: prespecified interim analysis of a phase 3 trial.",
        abstract_text=(
            "We report results of the prespecified interim analysis of randomized phase 3 trial NCT04000101 "
            "enrolling 300 patients with severe asthma. " * 3
        ),
        pubmed_databank_ncts=["NCT04000101"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2024,
    )
    assert elig_pre is True and cls_pre == "substudy_or_extension"
    assert st_pre == "verified_nct_pooled_or_substudy"

    st_ext, cls_ext, elig_ext, _ = classify_linkage_automated(
        target_nct_id="NCT04000102",
        pmid="40000102",
        article_title="An Open-Label Extension Study of Drug Y in Plaque Psoriasis.",
        abstract_text=(
            "This study was an open-label extension study evaluating long-term safety in 180 patients "
            "from ClinicalTrials.gov NCT04000102. " * 3
        ),
        pubmed_databank_ncts=["NCT04000102"],
        pubmed_publication_types=["Clinical Trial, Phase III"],
        ctgov_start_year=2019,
        pub_year=2024,
    )
    assert elig_ext is True and cls_ext == "substudy_or_extension"
    assert st_ext == "verified_nct_pooled_or_substudy"

    st_fu, cls_fu, elig_fu, _ = classify_linkage_automated(
        target_nct_id="NCT04000103",
        pmid="40000103",
        article_title="Randomized Phase 3 Trial of Drug Z in Ulcerative Colitis.",
        abstract_text=(
            "In this double-blind phase 3 trial (ClinicalTrials.gov NCT04000103), 420 patients were "
            "randomly assigned to Drug Z or placebo for 24 weeks; primary remission was met at week 24, "
            "and an optional 52-week follow-up is ongoing. " * 3
        ),
        pubmed_databank_ncts=["NCT04000103"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert elig_fu is True and cls_fu == "primary_report" and st_fu == "verified_nct_primary"

    # P1 #3 regressions:
    # 1. Optional five-year follow-up mention must NOT demote a primary trial report
    st_opt5, cls_opt5, elig_opt5, _ = classify_linkage_automated(
        target_nct_id="NCT04000104",
        pmid="50000104",
        article_title="Phase 3 Randomized Trial of Drug W in Rheumatoid Arthritis.",
        abstract_text=(
            "In this phase 3, double-blind, placebo-controlled trial (ClinicalTrials.gov NCT04000104), "
            "360 adults were randomized to Drug W or placebo for 24 weeks; the primary ACR20 endpoint was met, "
            "and patients may enter an optional five-year follow-up. " * 3
        ),
        pubmed_databank_ncts=["NCT04000104"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert elig_opt5 is True and cls_opt5 == "primary_report" and st_opt5 == "verified_nct_primary"

    # 2. "we report results from a prespecified interim analysis" -> substudy_or_extension
    st_int2, cls_int2, elig_int2, _ = classify_linkage_automated(
        target_nct_id="NCT04000105",
        pmid="50000105",
        article_title="Efficacy of Drug V in Metastatic Renal Cancer.",
        abstract_text=(
            "Here we report results from a prespecified interim analysis of NCT04000105 evaluating "
            "progression-free survival in 420 randomized patients treated with Drug V versus standard care. "
            * 3
        ),
        pubmed_databank_ncts=["NCT04000105"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert elig_int2 is True and cls_int2 == "substudy_or_extension"

    # 3. "a 48-week double-blind extension" (title and purpose framing) -> substudy_or_extension
    st_ext48, cls_ext48, elig_ext48, _ = classify_linkage_automated(
        target_nct_id="NCT04000106",
        pmid="50000106",
        article_title="Drug U in Plaque Psoriasis: A 48-Week Double-Blind Extension.",
        abstract_text=(
            "This study was a 48-week double-blind extension of NCT04000106 evaluating durability of "
            "skin clearance among 260 responders continuing Drug U versus placebo. " * 3
        ),
        pubmed_databank_ncts=["NCT04000106"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2024,
    )
    assert elig_ext48 is True and cls_ext48 == "substudy_or_extension"

    # Body-only "a 48-week double-blind extension" (neutral title) also classified as substudy_or_extension
    st_ext48b, cls_ext48b, elig_ext48b, _ = classify_linkage_automated(
        target_nct_id="NCT04000107",
        pmid="50000107",
        article_title="Durability of Drug U Response in Plaque Psoriasis.",
        abstract_text=(
            "In this 48-week double-blind extension (ClinicalTrials.gov NCT04000107), 260 patients who "
            "completed the initial induction trial were evaluated for maintenance of response. " * 3
        ),
        pubmed_databank_ncts=["NCT04000107"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2024,
    )
    assert elig_ext48b is True and cls_ext48b == "substudy_or_extension"


def test_fourth_pass_false_positive_linkage_guards_and_comparison_nct() -> None:
    # 1. Registration cited for a PREVIOUS study must NOT count as current-study registration!
    st_prev, cls_prev, elig_prev, _ = classify_linkage_automated(
        target_nct_id="NCT01234567",
        pmid="51000001",
        article_title="Prospective Cohort of Novel Biomarkers in Heart Failure.",
        abstract_text=(
            "Building on our previous study registered at ClinicalTrials.gov NCT01234567, we conducted "
            "a randomized phase 2 trial evaluating novel biomarkers in 140 heart failure patients. "
            * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2024,
        ctgov_conditions=["Heart Failure"],
        ctgov_interventions=["Biomarker"],
    )
    assert elig_prev is False and st_prev == "quarantined_unresolved" and cls_prev == "unresolved"

    # 2. Missing CT.gov study-specific metadata without NCT registration routes to adjudication
    st_nometa, cls_nometa, elig_nometa, _ = classify_linkage_automated(
        target_nct_id="NCT02234567",
        pmid="51000002",
        article_title="Randomized Phase 3 Study of Active Therapy Versus Placebo.",
        abstract_text=(
            "This randomized, double-blind, phase 3 clinical trial enrolled 210 patients across 2 arms "
            "comparing active oral therapy versus placebo for 12 weeks. " * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2024,
        ctgov_conditions=None,
        ctgov_interventions=None,
        ctgov_title=None,
    )
    assert (
        elig_nometa is False
        and st_nometa == "quarantined_unresolved"
        and cls_nometa == "unresolved"
    )

    # 3. Generic shared boilerplate word ("evaluation") alone must NOT corroborate an unrelated trial
    st_gen, cls_gen, elig_gen, _ = classify_linkage_automated(
        target_nct_id="NCT03234567",
        pmid="51000003",
        article_title="Evaluation of Orthopedic Bracing in Knee Osteoarthritis.",
        abstract_text=(
            "This randomized, double-blind, phase 3 clinical trial performed an evaluation of orthopedic "
            "bracing versus sham device in 180 knee osteoarthritis patients. " * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2024,
        ctgov_conditions=["Glaucoma"],
        ctgov_interventions=["Latanoprost"],
        ctgov_title="Evaluation of Latanoprost in Glaucoma",
    )
    assert elig_gen is False and st_gen == "quarantined_unresolved" and cls_gen == "unresolved"

    # 4. Second NCT mentioned strictly for comparison must NOT establish pooled_report,
    # and arm-level "versus placebo" must NOT suppress current-study registration without DataBank
    st_cmp, cls_cmp, elig_cmp, _ = classify_linkage_automated(
        target_nct_id="NCT04234567",
        pmid="51000004",
        article_title="Phase 3 Trial of Drug Q in Type 2 Diabetes.",
        abstract_text=(
            "In this randomized phase 3 trial of Drug Q versus placebo (ClinicalTrials.gov NCT04234567), "
            "320 patients with type 2 diabetes were enrolled. Compared with NCT09998888, our single-trial "
            "cohort showed lower hypoglycemia rates over 24 weeks. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert elig_cmp is True and st_cmp == "verified_nct_primary" and cls_cmp == "primary_report"

    # P0 #2 (fifth-pass) regressions:
    # 5. Historical-control NCT must NOT be accepted as the current trial's registration
    st_hist, cls_hist, elig_hist, _ = classify_linkage_automated(
        target_nct_id="NCT05234567",
        pmid="51000005",
        article_title="Single-Arm Phase 2 Trial of Drug H in Acute Myeloid Leukemia.",
        abstract_text=(
            "This phase 2 clinical trial enrolled 95 patients with acute myeloid leukemia receiving Drug H. "
            "Overall survival was compared against a historical control cohort registered at "
            "ClinicalTrials.gov NCT05234567. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Clinical Trial, Phase II"],
        ctgov_start_year=2018,
        pub_year=2024,
        ctgov_conditions=["Acute Myeloid Leukemia"],
        ctgov_interventions=["Drug H"],
    )
    assert elig_hist is False and st_hist == "quarantined_unresolved" and cls_hist == "unresolved"

    # 6. Breast-carcinoma RCT must NOT join to a lung-carcinoma trial on the single broad word "carcinoma"
    st_carc, cls_carc, elig_carc, _ = classify_linkage_automated(
        target_nct_id="NCT06234567",
        pmid="51000006",
        article_title="Randomized Phase 3 Study of Paclitaxel in Metastatic Breast Carcinoma.",
        abstract_text=(
            "This randomized, double-blind, phase 3 trial enrolled 310 patients with metastatic breast "
            "carcinoma comparing paclitaxel versus standard regimen over 18 months. " * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2024,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Docetaxel"],
        ctgov_title="Phase 3 Trial of Docetaxel in Lung Carcinoma",
    )
    assert elig_carc is False and st_carc == "quarantined_unresolved" and cls_carc == "unresolved"

    # Positive control: matching specific condition ("breast") AND specific intervention ("paclitaxel") succeeds
    st_carc_ok, cls_carc_ok, elig_carc_ok, _ = classify_linkage_automated(
        target_nct_id="NCT06234568",
        pmid="51000007",
        article_title="Randomized Phase 3 Study of Paclitaxel in Metastatic Breast Carcinoma.",
        abstract_text=(
            "This randomized, double-blind, phase 3 trial enrolled 310 patients with metastatic breast "
            "carcinoma comparing paclitaxel versus standard regimen over 18 months. " * 4
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2024,
        ctgov_conditions=["Breast Carcinoma"],
        ctgov_interventions=["Paclitaxel"],
        ctgov_title="Phase 3 Trial of Paclitaxel in Breast Carcinoma",
    )
    assert (
        elig_carc_ok is True
        and st_carc_ok == "corroborated_metadata_primary"
        and cls_carc_ok == "primary_report"
    )

    # 7. Valid current registration with "previously untreated" (and "compared with placebo") MUST be accepted
    st_untreated, cls_untreated, elig_untreated, _ = classify_linkage_automated(
        target_nct_id="NCT07234567",
        pmid="51000008",
        article_title="Drug M in Previously Untreated Metastatic Melanoma.",
        abstract_text=(
            "In this randomized phase 3 trial of previously untreated melanoma patients receiving "
            "Drug M compared with placebo (ClinicalTrials.gov NCT07234567), 410 patients were enrolled "
            "and overall survival significantly improved at 24 months. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_untreated is True
        and st_untreated == "verified_nct_primary"
        and cls_untreated == "primary_report"
    )

    # 8. Valid current registration followed by a separate historical-control NCT MUST remain primary
    hist_ctrl_abstract = (
        "In this phase 2 clinical trial (ClinicalTrials.gov NCT08234567), 120 patients with previously "
        "untreated lymphoma received Drug L; remission rates were evaluated against a historical control "
        "cohort (ClinicalTrials.gov NCT09997777). " * 3
    )
    st_cur_hist, cls_cur_hist, elig_cur_hist, _ = classify_linkage_automated(
        target_nct_id="NCT08234567",
        pmid="51000009",
        article_title="Phase 2 Study of Drug L in Lymphoma.",
        abstract_text=hist_ctrl_abstract,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Clinical Trial, Phase II"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert (
        elig_cur_hist is True
        and st_cur_hist == "verified_nct_primary"
        and cls_cur_hist == "primary_report"
    )
    # Negative counterpart: evaluating the SAME abstract against the historical-control NCT conflicts!
    st_hist_neg, cls_hist_neg, elig_hist_neg, _ = classify_linkage_automated(
        target_nct_id="NCT09997777",
        pmid="51000009",
        article_title="Phase 2 Study of Drug L in Lymphoma.",
        abstract_text=hist_ctrl_abstract,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Clinical Trial, Phase II"],
        ctgov_start_year=2016,
        pub_year=2025,
    )
    assert (
        elig_hist_neg is False
        and st_hist_neg == "quarantined_conflict"
        and cls_hist_neg == "conflicting_trial"
    )

    # Positive control: genuine multi-NCT pooled registration remains pooled_report
    st_pool, cls_pool, elig_pool, _ = classify_linkage_automated(
        target_nct_id="NCT09234567",
        pmid="51000010",
        article_title="Integrated Efficacy of Drug P Across Two Phase 3 Trials.",
        abstract_text=(
            "We evaluated combined outcomes across two identical randomized phase 3 trials "
            "(ClinicalTrials.gov identifiers NCT09234567 and NCT09234568) enrolling 900 patients "
            "with severe asthma. " * 3
        ),
        pubmed_databank_ncts=["NCT09234567", "NCT09234568"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2024,
    )
    assert (
        elig_pool is True
        and st_pool == "verified_nct_pooled_or_substudy"
        and cls_pool == "pooled_report"
    )


def test_pmid_collision_intake_and_deterministic_alternate_resolution(monkeypatch) -> None:
    # Build two CT.gov study payloads where Trial A lists [10001] and Trial B lists [10001, 10003]
    def _study(nct: str, pmids: list[str], title: str) -> dict:
        return {
            "protocolSection": {
                "identificationModule": {"nctId": nct, "briefTitle": title},
                "statusModule": {"startDateStruct": {"date": "2018-01"}},
                "designModule": {
                    "phases": ["PHASE3"],
                    "enrollmentInfo": {"count": 200, "type": "ACTUAL"},
                    "designInfo": {
                        "allocation": "RANDOMIZED",
                        "maskingInfo": {
                            "masking": "DOUBLE",
                            "whoMasked": ["PARTICIPANT", "INVESTIGATOR"],
                        },
                    },
                },
                "armsInterventionsModule": {
                    "armGroups": [{"label": "A"}, {"label": "B"}],
                    "interventions": [{"type": "DRUG", "name": "TestDrug"}],
                },
                "conditionsModule": {"conditions": ["Hypertension"]},
                "referencesModule": {"references": [{"type": "RESULT", "pmid": p} for p in pmids]},
            }
        }

    payload = {
        "studies": [
            _study("NCT00001111", ["10001"], "Hypertension Drug Trial A"),
            _study("NCT00002222", ["10001", "10003"], "Hypertension Drug Trial B"),
        ]
    }
    monkeypatch.setattr(
        "trial_extract_bench.fetch_data._http_get",
        lambda _url, timeout=30: json.dumps(payload).encode("utf-8"),
    )

    # Collision path 1: intake deduplicates by NCT only, keeping Trial B despite shared first PMID 10001
    cands = fetch_ctgov_candidates(max_candidates=10)
    assert [c["nct_id"] for c in cands] == ["NCT00001111", "NCT00002222"]
    assert cands[1]["result_pmids"] == ["10001", "10003"]

    # Collision path 2: Trial B's highest-ranked PMID (10001) collides with Trial A,
    # so assign_unique_result_pmids resolves deterministically to Trial B's eligible alternate 10003
    pubmed = {
        "10001": {
            "pmid": "10001",
            "pub_year": 2021,
            "article_title": "Randomized Phase 3 Trial of TestDrug in Hypertension (Trial A & B)",
            "abstract_text": (
                "This randomized, double-blind, phase 3 clinical trial evaluated TestDrug in 200 "
                "patients with hypertension. Registered at ClinicalTrials.gov NCT00001111. " * 3
            ),
            "pubmed_databank_ncts": ["NCT00001111"],
            "pubmed_publication_types": ["Randomized Controlled Trial"],
        },
        "10003": {
            "pmid": "10003",
            "pub_year": 2022,
            "article_title": "Randomized Phase 3 Trial of TestDrug in Hypertension (Trial B)",
            "abstract_text": (
                "This randomized, double-blind, phase 3 clinical trial evaluated TestDrug in 200 "
                "patients with hypertension. Registered at ClinicalTrials.gov NCT00002222. " * 3
            ),
            "pubmed_databank_ncts": ["NCT00002222"],
            "pubmed_publication_types": ["Randomized Controlled Trial"],
        },
    }
    # Even if 10001 were eligible for BOTH trials (rank 4 for both) while 10003 is rank 3 for B:
    pubmed_both_shared = {
        "10001": {
            "pmid": "10001",
            "pub_year": 2021,
            "article_title": "Pooled Analysis of Two Phase 3 Trials of TestDrug in Hypertension",
            "abstract_text": (
                "We pooled efficacy results across two randomized double-blind phase 3 clinical "
                "trials of TestDrug in hypertension patients. "
                "Trial registration: NCT00001111 and NCT00002222. " * 3
            ),
            "pubmed_databank_ncts": ["NCT00001111", "NCT00002222"],
            "pubmed_publication_types": ["Randomized Controlled Trial"],
        },
        "10003": pubmed["10003"],
    }
    assigned = assign_unique_result_pmids(cands, pubmed_both_shared)
    assert [(c["nct_id"], p) for c, p, _ in assigned] == [
        ("NCT00001111", "10001"),
        ("NCT00002222", "10003"),
    ]
    # Also check select_best_result_pmid skips protocol 24345099 and selects primary 27514319
    arise_cand = {
        "nct_id": "NCT01653587",
        "pmid": "24345099",
        "result_pmids": ["24345099", "27514319"],
        "ctgov_start_year": 2012,
    }
    arise_pm = {
        "24345099": {
            "pmid": "24345099",
            "pub_year": 2013,
            "article_title": "Design and rationale of the ARISE trial",
            "abstract_text": "Protocol of NCT01653587 without results. " * 10,
            "pubmed_databank_ncts": ["NCT01653587"],
            "pubmed_publication_types": ["Journal Article"],
        },
        "27514319": {
            "pmid": "27514319",
            "pub_year": 2016,
            "article_title": "Randomized Comparison of Vascular Closure Device vs Radial Access (ARISE)",
            "abstract_text": "We randomized 240 patients in NCT01653587 and report primary endpoints. "
            * 6,
            "pubmed_databank_ncts": ["NCT01653587"],
            "pubmed_publication_types": ["Journal Article", "Randomized Controlled Trial"],
        },
    }
    chosen = select_best_result_pmid(arise_cand, arise_pm)
    assert chosen is not None and chosen[0] == "27514319"

    # P1 #4 bipartite matching regression: A:[1], B:[2,3], C:[1,2] must assign ALL THREE (A->1, B->3, C->2)
    bipartite_cands = [
        {
            "nct_id": "NCT00000001",
            "pmid": "1",
            "result_pmids": ["1"],
            "ctgov_start_year": 2018,
            "conditions": ["Hypertension"],
            "interventions": ["TestDrug"],
            "ctgov_title": "Trial A",
        },
        {
            "nct_id": "NCT00000002",
            "pmid": "2",
            "result_pmids": ["2", "3"],
            "ctgov_start_year": 2018,
            "conditions": ["Hypertension"],
            "interventions": ["TestDrug"],
            "ctgov_title": "Trial B",
        },
        {
            "nct_id": "NCT00000003",
            "pmid": "1",
            "result_pmids": ["1", "2"],
            "ctgov_start_year": 2018,
            "conditions": ["Hypertension"],
            "interventions": ["TestDrug"],
            "ctgov_title": "Trial C",
        },
    ]

    def _pm(pmid: str, ncts: list[str]) -> dict:
        if len(ncts) > 1:
            title = (
                f"Pooled Analysis of Two Phase 3 Trials of TestDrug in Hypertension (PMID {pmid})"
            )
            body = (
                "We pooled efficacy results across two randomized double-blind phase 3 clinical "
                f"trials of TestDrug in 200 hypertension patients. Trial registration: {', '.join(ncts)}. "
                * 3
            )
        else:
            title = f"Randomized Phase 3 Trial of TestDrug in Hypertension (PMID {pmid})"
            body = (
                "A randomized double-blind phase 3 clinical trial of TestDrug in 200 hypertension "
                f"patients. Trial registration: {', '.join(ncts)}. " * 3
            )
        return {
            "pmid": pmid,
            "pub_year": 2022,
            "article_title": title,
            "abstract_text": body,
            "pubmed_databank_ncts": ncts,
            "pubmed_publication_types": ["Randomized Controlled Trial"],
        }

    bipartite_pm = {
        "1": _pm("1", ["NCT00000001", "NCT00000003"]),
        "2": _pm("2", ["NCT00000002", "NCT00000003"]),
        "3": _pm("3", ["NCT00000002"]),
    }
    bipartite_assigned = assign_unique_result_pmids(bipartite_cands, bipartite_pm)
    assert [(c["nct_id"], p) for c, p, _ in bipartite_assigned] == [
        ("NCT00000001", "1"),
        ("NCT00000002", "3"),
        ("NCT00000003", "2"),
    ]

    # P2 #3 regression: among equal-cardinality matchings, total evidence rank breaks ties globally
    # regardless of candidate input order (A:[101(9), 102(1)], B:[101(10), 102(8)] -> total 17 vs 11)
    rank_cands = [
        {"nct_id": "NCT00000010", "pmid": "101", "result_pmids": ["101", "102"]},
        {"nct_id": "NCT00000020", "pmid": "101", "result_pmids": ["101", "102"]},
    ]
    fake_ranks = {
        "NCT00000010": [(9, "101", {"pmid": "101"}), (1, "102", {"pmid": "102"})],
        "NCT00000020": [(10, "101", {"pmid": "101"}), (8, "102", {"pmid": "102"})],
    }
    monkeypatch.setattr(
        "trial_extract_bench.fetch_data.rank_eligible_result_pmids",
        lambda cand, _pm: fake_ranks[cand["nct_id"]],
    )
    res_ab = assign_unique_result_pmids(rank_cands, {})
    res_ba = assign_unique_result_pmids(list(reversed(rank_cands)), {})
    expected_rank_opt = [("NCT00000010", "101"), ("NCT00000020", "102")]
    assert [(c["nct_id"], p) for c, p, _ in res_ab] == expected_rank_opt
    assert [(c["nct_id"], p) for c, p, _ in res_ba] == expected_rank_opt

    # Sixth-pass P2 regression: duplicate candidate NCT IDs fail closed at matcher boundary
    dup_cands = [
        {"nct_id": "NCT00000010", "pmid": "101", "result_pmids": ["101"]},
        {"nct_id": "nct00000010", "pmid": "102", "result_pmids": ["102"]},
    ]
    with pytest.raises(ValueError, match="Duplicate candidate NCT ID"):
        assign_unique_result_pmids(dup_cands, {})


def test_sixth_pass_affirmative_linkage_registration_and_role_regressions() -> None:
    # 1. P0 #1: External-control bare NCT without DataBank accession must NOT be accepted
    st_ext_ctrl, cls_ext_ctrl, elig_ext_ctrl, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="61000001",
        article_title="Single-Arm Phase 2 Trial of Drug X in Refractory Lymphoma.",
        abstract_text=(
            "This open-label phase 2 clinical trial enrolled 110 patients with refractory lymphoma "
            "receiving Drug X. We selected NCT00000001 as the external control for progression-free "
            "survival comparisons over 18 months. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Clinical Trial, Phase II"],
        ctgov_start_year=2018,
        pub_year=2025,
        ctgov_conditions=["Lymphoma"],
        ctgov_interventions=["Drug X"],
    )
    assert elig_ext_ctrl is False
    assert st_ext_ctrl == "quarantined_unresolved" and cls_ext_ctrl == "unresolved"

    # Unframed bare NCT mention with no registration or current-study self-ID routes to adjudication
    st_bare, cls_bare, elig_bare, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="61000002",
        article_title="Randomized Phase 3 Study of Drug Y in Severe Asthma.",
        abstract_text=(
            "This randomized phase 3 trial enrolled 220 patients with severe asthma receiving Drug Y "
            "versus placebo over 24 weeks. Additional historical context is available under "
            "NCT00000002 for reference. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert elig_bare is False and st_bare == "quarantined_unresolved" and cls_bare == "unresolved"

    # 2. P0 #1: Carboplatin trial mentioning "Cisplatin was excluded." must NOT match Cisplatin registration
    st_excl, cls_excl, elig_excl, _ = classify_linkage_automated(
        target_nct_id="NCT00000003",
        pmid="61000003",
        article_title="Randomized Phase 3 Study of Carboplatin in Ovarian Carcinoma.",
        abstract_text=(
            "This randomized, double-blind, phase 3 clinical trial enrolled 280 patients with "
            "metastatic ovarian carcinoma comparing carboplatin versus standard therapy for 12 cycles. "
            "Cisplatin was excluded because of nephrotoxicity risk in this cohort. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
        ctgov_conditions=["Ovarian Carcinoma"],
        ctgov_interventions=["Cisplatin"],
        ctgov_title="Phase 3 Trial of Cisplatin in Ovarian Carcinoma",
    )
    assert elig_excl is False and st_excl == "quarantined_unresolved" and cls_excl == "unresolved"

    # Positive control: genuine Carboplatin trial in Ovarian Carcinoma matches Carboplatin registration
    st_carb_ok, cls_carb_ok, elig_carb_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000004",
        pmid="61000004",
        article_title="Randomized Phase 3 Study of Carboplatin in Ovarian Carcinoma.",
        abstract_text=(
            "This randomized, double-blind, phase 3 clinical trial enrolled 280 patients with "
            "metastatic ovarian carcinoma comparing carboplatin versus standard therapy for 12 cycles. "
            "Cisplatin was excluded because of nephrotoxicity risk in this cohort. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
        ctgov_conditions=["Ovarian Carcinoma"],
        ctgov_interventions=["Carboplatin"],
        ctgov_title="Phase 3 Trial of Carboplatin in Ovarian Carcinoma",
    )
    assert (
        elig_carb_ok is True
        and st_carb_ok == "corroborated_metadata_primary"
        and cls_carb_ok == "primary_report"
    )

    # 3. P0 #1: Distinct diagnosis (Acute Lymphoblastic Leukemia vs Acute Myeloid Leukemia) sharing
    #    "leukemia" and a common drug ("Cytarabine") must NOT auto-join
    st_all_aml, cls_all_aml, elig_all_aml, _ = classify_linkage_automated(
        target_nct_id="NCT00000005",
        pmid="61000005",
        article_title="Randomized Phase 3 Trial of Cytarabine in Acute Lymphoblastic Leukemia.",
        abstract_text=(
            "This randomized, open-label, phase 3 clinical trial enrolled 310 patients with acute "
            "lymphoblastic leukemia comparing high-dose cytarabine versus standard induction over "
            "18 months. Event-free survival improved significantly. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
        ctgov_conditions=["Acute Myeloid Leukemia"],
        ctgov_interventions=["Cytarabine"],
        ctgov_title="Phase 3 Trial of Cytarabine in Acute Myeloid Leukemia",
    )
    assert (
        elig_all_aml is False
        and st_all_aml == "quarantined_unresolved"
        and cls_all_aml == "unresolved"
    )

    # Positive control: Acute Myeloid Leukemia + Cytarabine corroborates cleanly
    st_aml_ok, cls_aml_ok, elig_aml_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000006",
        pmid="61000006",
        article_title="Randomized Phase 3 Trial of Cytarabine in Acute Myeloid Leukemia.",
        abstract_text=(
            "This randomized, open-label, phase 3 clinical trial enrolled 310 patients with acute "
            "myeloid leukemia comparing high-dose cytarabine versus standard induction over "
            "18 months. Event-free survival improved significantly. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
        ctgov_conditions=["Acute Myeloid Leukemia"],
        ctgov_interventions=["Cytarabine"],
        ctgov_title="Phase 3 Trial of Cytarabine in Acute Myeloid Leukemia",
    )
    assert (
        elig_aml_ok is True
        and st_aml_ok == "corroborated_metadata_primary"
        and cls_aml_ok == "primary_report"
    )

    # 4. P1 #2: Valid registration following a historical-cohort clause with "in our trial" MUST pass
    st_our, cls_our, elig_our, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="61000007",
        article_title="Phase 3 Randomized Evaluation of Drug Z in Psoriasis.",
        abstract_text=(
            "Compared with participants in a historical cohort, participants in our trial "
            "(ClinicalTrials.gov NCT00000001) were randomized 1:1 to Drug Z or placebo across "
            "260 adults with moderate-to-severe psoriasis for 24 weeks. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert elig_our is True and st_our == "verified_nct_primary" and cls_our == "primary_report"

    # 5. P1 #2: Generic title + "The present study was a 48-week double-blind extension" -> substudy_or_extension
    st_pres_ext, cls_pres_ext, elig_pres_ext, _ = classify_linkage_automated(
        target_nct_id="NCT00000008",
        pmid="61000008",
        article_title="Durability of Drug Z Outcomes in Moderate-to-Severe Psoriasis.",
        abstract_text=(
            "The present study was a 48-week double-blind extension evaluating sustained skin "
            "clearance in 210 responders registered under ClinicalTrials.gov NCT00000008. " * 3
        ),
        pubmed_databank_ncts=["NCT00000008"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pres_ext is True
        and st_pres_ext == "verified_nct_pooled_or_substudy"
        and cls_pres_ext == "substudy_or_extension"
    )

    # 6. P1 #2: Primary report mentioning participants later entering an open-label extension stays primary_report
    st_prim_ext, cls_prim_ext, elig_prim_ext, _ = classify_linkage_automated(
        target_nct_id="NCT00000009",
        pmid="61000009",
        article_title="Efficacy and Safety of Drug Z in Moderate-to-Severe Psoriasis.",
        abstract_text=(
            "In this phase 3, randomized, double-blind, placebo-controlled trial "
            "(ClinicalTrials.gov NCT00000009), 340 adults were assigned 1:1 to Drug Z or placebo "
            "for 24 weeks. The primary PASI 75 endpoint was achieved at week 24 (72% vs 8%, P<.001). "
            "After completing week 24, eligible participants entered the ABC-2 open-label extension. "
            * 2
        ),
        pubmed_databank_ncts=["NCT00000009"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert (
        elig_prim_ext is True
        and st_prim_ext == "verified_nct_primary"
        and cls_prim_ext == "primary_report"
    )


def test_seventh_pass_affirmative_linkage_pooled_and_role_regressions() -> None:
    # 1. P0 #1: Comparison-only NCT must NOT be accepted as the primary trial
    st_cmp_only, cls_cmp_only, elig_cmp_only, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="71000001",
        article_title="Randomized Phase 3 Study of Drug A in Severe Asthma.",
        abstract_text=(
            "This phase 3 trial enrolled 220 adults with severe asthma receiving Drug A over 24 weeks. "
            "Outcomes were compared against ClinicalTrials.gov NCT00000001 for benchmark efficacy. "
            * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
    )
    assert elig_cmp_only is False and st_cmp_only == "quarantined_unresolved"
    assert cls_cmp_only == "unresolved"

    # Even if PubMed DataBank scraped the comparison-only NCT from the abstract, reject it
    st_cmp_db, _, elig_cmp_db, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="71000002",
        article_title="Randomized Phase 3 Study of Drug A in Severe Asthma.",
        abstract_text=(
            "In this phase 3 study of Drug A in 220 severe asthma patients, exacerbation rates were "
            "compared with comparator ClinicalTrials.gov NCT00000001. " * 3
        ),
        pubmed_databank_ncts=["NCT00000001"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
    )
    assert elig_cmp_db is False and st_cmp_db == "quarantined_unresolved"

    # 2. P0 #1: Current registration + comparator NCT must stay primary_report (NOT pooled!)
    #    for the current trial, and quarantine the comparator NCT as conflicting_trial
    cur_and_cmp_abs = (
        "This randomized phase 3 trial (ClinicalTrials.gov NCT00000002) enrolled 240 adults with "
        "severe asthma receiving Drug A versus placebo and compared outcomes against "
        "ClinicalTrials.gov NCT00000001 over 24 weeks. " * 3
    )
    st_cur, cls_cur, elig_cur, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="71000003",
        article_title="Phase 3 Trial of Drug A in Severe Asthma.",
        abstract_text=cur_and_cmp_abs,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert elig_cur is True and st_cur == "verified_nct_primary" and cls_cur == "primary_report"

    st_cmp_neg, cls_cmp_neg, elig_cmp_neg, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="71000003",
        article_title="Phase 3 Trial of Drug A in Severe Asthma.",
        abstract_text=cur_and_cmp_abs,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
    )
    assert (
        elig_cmp_neg is False
        and st_cmp_neg == "quarantined_conflict"
        and cls_cmp_neg == "conflicting_trial"
    )

    # Pooled report requires affirmative evidence for EVERY reported study (unverified extra NCT routes to adjudication)
    st_pool_unv, cls_pool_unv, elig_pool_unv, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="71000004",
        article_title="Pooled Analysis of Two Phase 3 Asthma Trials.",
        abstract_text=(
            "This pooled analysis of two phase 3 trials (ClinicalTrials.gov NCT00000002) evaluated "
            "Drug A across 600 adults; NCT00000099 is also noted in the background discussion. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pool_unv is False
        and st_pool_unv == "quarantined_unresolved"
        and cls_pool_unv == "unresolved"
    )

    # Positive control: genuine multi-NCT pooled registration with affirmative evidence for both trials
    st_pool_ok, cls_pool_ok, elig_pool_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="71000005",
        article_title="Pooled Analysis of Two Phase 3 Asthma Trials.",
        abstract_text=(
            "We pooled efficacy outcomes across two randomized phase 3 trials "
            "(ClinicalTrials.gov NCT00000002 and NCT00000003) enrolling 800 asthma patients. " * 3
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pool_ok is True
        and st_pool_ok == "verified_nct_pooled_or_substudy"
        and cls_pool_ok == "pooled_report"
    )

    # 3. P0 #1: Carboplatin reports mentioning "None of the participants received cisplatin",
    #    "none received cisplatin", or "after progression on cisplatin" must NOT match Cisplatin
    for idx, cisplatin_clause in enumerate(
        (
            "None of the participants received cisplatin during the study period.",
            "Enrolled cohorts received carboplatin or paclitaxel; none received cisplatin.",
            "Patients with ovarian carcinoma were enrolled after progression on cisplatin and randomized to carboplatin.",
        ),
        start=6,
    ):
        st_cis, cls_cis, elig_cis, _ = classify_linkage_automated(
            target_nct_id=f"NCT0000001{idx}",
            pmid=f"7100000{idx}",
            article_title="Randomized Phase 3 Trial of Carboplatin in Ovarian Carcinoma.",
            abstract_text=(
                "This randomized, double-blind, phase 3 trial enrolled 260 patients with metastatic "
                f"ovarian carcinoma receiving carboplatin versus standard therapy. {cisplatin_clause} "
                * 3
            ),
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Ovarian Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Ovarian Carcinoma",
        )
        assert elig_cis is False and st_cis == "quarantined_unresolved" and cls_cis == "unresolved"

    # 4. P0 #1: Type 1 diabetes trial explicitly excluding Type 2 patients must NOT match Type 2 registration
    for idx, excl_text in enumerate(
        (
            "This randomized phase 3 trial enrolled 300 adults with type 1 diabetes (excluding patients with type 2 diabetes) receiving insulin degludec versus insulin glargine.",
            "This randomized phase 3 trial enrolled 300 adults with type 1 diabetes, and patients with type 2 diabetes were excluded, comparing insulin degludec versus insulin glargine.",
            "Patients with type 2 diabetes were not eligible for this randomized phase 3 type 1 diabetes trial comparing insulin degludec versus insulin glargine across 300 adults.",
        ),
        start=10,
    ):
        st_t2, cls_t2, elig_t2, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"710000{idx}",
            article_title="Randomized Phase 3 Trial of Insulin Degludec in Type 1 Diabetes.",
            abstract_text=f"{excl_text} " * 3,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Type 2 Diabetes"],
            ctgov_interventions=["Insulin Degludec"],
            ctgov_title="Phase 3 Trial of Insulin Degludec in Type 2 Diabetes",
        )
        assert elig_t2 is False and st_t2 == "quarantined_unresolved" and cls_t2 == "unresolved"

        # Positive control: the SAME abstract corroborates a genuine Type 1 Diabetes registration
        st_t1, cls_t1, elig_t1, _ = classify_linkage_automated(
            target_nct_id=f"NCT000001{idx}",
            pmid=f"710001{idx}",
            article_title="Randomized Phase 3 Trial of Insulin Degludec in Type 1 Diabetes.",
            abstract_text=f"{excl_text} " * 3,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Type 1 Diabetes"],
            ctgov_interventions=["Insulin Degludec"],
            ctgov_title="Phase 3 Trial of Insulin Degludec in Type 1 Diabetes",
        )
        assert (
            elig_t1 is True
            and st_t1 == "corroborated_metadata_primary"
            and cls_t1 == "primary_report"
        )

    # 5. P1 #4: Generic title + "The present study was an extension of the initial randomized trial" -> substudy_or_extension
    st_ext_gen, cls_ext_gen, elig_ext_gen, _ = classify_linkage_automated(
        target_nct_id="NCT00000020",
        pmid="71000020",
        article_title="Long-Term Outcomes of Drug Z in Psoriasis.",
        abstract_text=(
            "The present study was an extension of the initial randomized trial "
            "(ClinicalTrials.gov NCT00000020) enrolling 210 responders to assess durable remission. "
            * 3
        ),
        pubmed_databank_ncts=["NCT00000020"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_ext_gen is True
        and st_ext_gen == "verified_nct_pooled_or_substudy"
        and cls_ext_gen == "substudy_or_extension"
    )

    # 6. P1 #4: "The phase 3 primary analysis followed the phase 2 component" must remain primary_report
    st_p3_main, cls_p3_main, elig_p3_main, _ = classify_linkage_automated(
        target_nct_id="NCT00000021",
        pmid="71000021",
        article_title="Phase 3 Efficacy of Molnupiravir in Nonhospitalized Adults.",
        abstract_text=(
            "In this randomized, double-blind, placebo-controlled trial "
            "(ClinicalTrials.gov NCT00000021), 1,433 adults were assigned 1:1 to active therapy or "
            "placebo. The phase 3 primary analysis followed the phase 2 component and demonstrated a "
            "significant reduction in hospitalization or death at day 29. " * 2
        ),
        pubmed_databank_ncts=["NCT00000021"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert (
        elig_p3_main is True
        and st_p3_main == "verified_nct_primary"
        and cls_p3_main == "primary_report"
    )

    # Positive control: when the phase 2 component IS the main analysis, classify as substudy_or_extension
    st_p2_sub, cls_p2_sub, elig_p2_sub, _ = classify_linkage_automated(
        target_nct_id="NCT00000022",
        pmid="71000022",
        article_title="Phase 2/3 Trial of Drug X in Nonhospitalized Adults.",
        abstract_text=(
            "RESULTS: The phase 2 component randomly assigned 302 participants to Drug X or placebo "
            "(ClinicalTrials.gov NCT00000022). Baseline characteristics were balanced across groups. "
            * 3
        ),
        pubmed_databank_ncts=["NCT00000022"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2020,
        pub_year=2025,
    )
    assert (
        elig_p2_sub is True
        and st_p2_sub == "verified_nct_pooled_or_substudy"
        and cls_p2_sub == "substudy_or_extension"
    )


def test_eighth_pass_linkage_attribution_and_publication_role_regressions() -> None:
    # 1. P0 #1: Current registration NCT00000002 + placebo-response estimate retrieved from
    #    ClinicalTrials.gov NCT00000001 must NOT admit NCT00000001 as a pooled report.
    retrieved_variants = (
        (
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000002), 260 adults with "
            "rheumatoid arthritis received Drug A versus placebo. A placebo-response estimate was "
            "retrieved from ClinicalTrials.gov NCT00000001 for sensitivity modeling. "
        ),
        (
            "This phase 3 trial (ClinicalTrials.gov NCT00000002) enrolled 260 adults receiving "
            "Drug A; we retrieved a placebo-response estimate from ClinicalTrials.gov NCT00000001. "
        ),
        (
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000002), 260 adults received "
            "Drug A; baseline control rates were extracted from ClinicalTrials.gov NCT00000001. "
        ),
    )
    for idx, abs_body in enumerate(retrieved_variants, start=1):
        st_cur, cls_cur, elig_cur, _ = classify_linkage_automated(
            target_nct_id="NCT00000002",
            pmid=f"8100000{idx}",
            article_title="Phase 3 Trial of Drug A in Rheumatoid Arthritis.",
            abstract_text=abs_body * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_cur is True and st_cur == "verified_nct_primary" and cls_cur == "primary_report"

        st_ext, cls_ext, elig_ext, _ = classify_linkage_automated(
            target_nct_id="NCT00000001",
            pmid=f"8100000{idx}",
            article_title="Phase 3 Trial of Drug A in Rheumatoid Arthritis.",
            abstract_text=abs_body * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
        )
        assert (
            elig_ext is False
            and st_ext == "quarantined_conflict"
            and cls_ext == "conflicting_trial"
        )

    # Also reject retrieved-only NCT when no second trial is registered
    st_ret_only, cls_ret_only, elig_ret_only, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="81000009",
        article_title="Phase 3 Trial of Drug A in Rheumatoid Arthritis.",
        abstract_text=(
            "In this randomized phase 3 trial of Drug A in 260 adults with rheumatoid arthritis, "
            "a placebo-response estimate was retrieved from ClinicalTrials.gov NCT00000001. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2018,
        pub_year=2025,
    )
    assert (
        elig_ret_only is False
        and st_ret_only == "quarantined_unresolved"
        and cls_ret_only == "unresolved"
    )

    # 2. P0 #2: Carboplatin study stating participants received cisplatin before entering this study
    #    (and nearby pre-study wording variants) must NOT match a Cisplatin registration.
    pre_study_clauses = (
        "Participants received cisplatin before entering this study.",
        "Before entering this study, participants received cisplatin therapy.",
        "Eligible patients had received cisplatin prior to randomization.",
        "Participants received cisplatin prior to enrollment.",
    )
    for idx, pre_clause in enumerate(pre_study_clauses, start=10):
        abs_text = (
            "This randomized, double-blind, phase 3 trial enrolled 240 patients with ovarian "
            f"carcinoma assigned to carboplatin or paclitaxel. {pre_clause} " * 3
        )
        st_cis, cls_cis, elig_cis, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"810000{idx}",
            article_title="Randomized Phase 3 Study of Carboplatin in Ovarian Carcinoma.",
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Ovarian Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Ovarian Carcinoma",
        )
        assert elig_cis is False and st_cis == "quarantined_unresolved" and cls_cis == "unresolved"

        # Positive control: genuine Carboplatin registration corroborates cleanly
        st_carb, cls_carb, elig_carb, _ = classify_linkage_automated(
            target_nct_id=f"NCT000001{idx}",
            pmid=f"810001{idx}",
            article_title="Randomized Phase 3 Study of Carboplatin in Ovarian Carcinoma.",
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Ovarian Carcinoma"],
            ctgov_interventions=["Carboplatin"],
            ctgov_title="Phase 3 Trial of Carboplatin in Ovarian Carcinoma",
        )
        assert (
            elig_carb is True
            and st_carb == "corroborated_metadata_primary"
            and cls_carb == "primary_report"
        )

    # 3. P0 #3: Historical comparator cohort had AML while current ALL participants received
    #    vincristine -> must NOT combine cross-cohort AML + vincristine!
    cross_cohort_abstracts = (
        (
            "This randomized phase 3 trial enrolled 220 patients over 18 months. "
            "A historical comparator cohort had acute myeloid leukemia, while current acute "
            "lymphoblastic leukemia participants received vincristine versus standard therapy. "
        ),
        (
            "Compared with a historical comparator cohort of patients with acute myeloid leukemia, "
            "participants in this randomized phase 3 trial with acute lymphoblastic leukemia "
            "received vincristine across 220 patients. "
        ),
        (
            "An external control cohort had acute myeloid leukemia and received cytarabine. "
            "In this randomized phase 3 trial, 220 current participants with acute lymphoblastic "
            "leukemia were randomized to vincristine or standard induction. "
        ),
    )
    for idx, cross_abs in enumerate(cross_cohort_abstracts, start=20):
        st_aml_vinc, cls_aml_vinc, elig_aml_vinc, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"810000{idx}",
            article_title="Randomized Phase 3 Trial of Vincristine.",
            abstract_text=cross_abs * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Acute Myeloid Leukemia"],
            ctgov_interventions=["Vincristine"],
            ctgov_title="Phase 3 Trial of Vincristine in Acute Myeloid Leukemia",
        )
        assert (
            elig_aml_vinc is False
            and st_aml_vinc == "quarantined_unresolved"
            and cls_aml_vinc == "unresolved"
        )

        # Positive control: current ALL population + vincristine corroborates cleanly
        st_all_vinc, cls_all_vinc, elig_all_vinc, _ = classify_linkage_automated(
            target_nct_id=f"NCT000001{idx}",
            pmid=f"810001{idx}",
            article_title="Randomized Phase 3 Trial of Vincristine.",
            abstract_text=cross_abs * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2018,
            pub_year=2025,
            ctgov_conditions=["Acute Lymphoblastic Leukemia"],
            ctgov_interventions=["Vincristine"],
            ctgov_title="Phase 3 Trial of Vincristine in Acute Lymphoblastic Leukemia",
        )
        assert (
            elig_all_vinc is True
            and st_all_vinc == "corroborated_metadata_primary"
            and cls_all_vinc == "primary_report"
        )

    # Positive control: genuine multi-trial pooling remains pooled_report
    st_pool_gen, cls_pool_gen, elig_pool_gen, _ = classify_linkage_automated(
        target_nct_id="NCT00000029",
        pmid="81000029",
        article_title="Pooled Analysis of Two Phase 3 Trials in Rheumatoid Arthritis.",
        abstract_text=(
            "We pooled efficacy data across two randomized phase 3 trials "
            "(ClinicalTrials.gov NCT00000029 and NCT00000030) enrolling 740 adults. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pool_gen is True
        and st_pool_gen == "verified_nct_pooled_or_substudy"
        and cls_pool_gen == "pooled_report"
    )

    # 4. P1 #3: Report of prespecified primary endpoint alongside a post-hoc analysis stays primary_report
    for idx, ph_abs in enumerate(
        (
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000031), we report the "
            "prespecified primary endpoint alongside a post-hoc analysis of subgroups in 410 adults.",
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000032), the prespecified "
            "primary endpoint was met at week 24 (P<.001). We present results of a post-hoc "
            "analysis of baseline biomarker subsets in 410 adults.",
        ),
        start=31,
    ):
        st_ph, cls_ph, elig_ph, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"810000{idx}",
            article_title="Efficacy and Safety of Drug X in Severe Asthma.",
            abstract_text=f"{ph_abs} " * 2,
            pubmed_databank_ncts=[f"NCT000000{idx}"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_ph is True and st_ph == "verified_nct_primary" and cls_ph == "primary_report"

    # 5. P1 #3: "We conducted a nested substudy of this randomized trial" -> substudy_or_extension
    st_nest, cls_nest, elig_nest, _ = classify_linkage_automated(
        target_nct_id="NCT00000033",
        pmid="81000033",
        article_title="Airway Remodeling With Drug X in Severe Asthma.",
        abstract_text=(
            "We conducted a nested substudy of this randomized trial "
            "(ClinicalTrials.gov NCT00000033) in 85 participants to evaluate imaging outcomes. " * 2
        ),
        pubmed_databank_ncts=["NCT00000033"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_nest is True
        and st_nest == "verified_nct_pooled_or_substudy"
        and cls_nest == "substudy_or_extension"
    )


def test_ninth_pass_linkage_population_binding_and_secondary_role_regressions() -> None:
    # 1a. P0 #1 variant A: Current registration NCT00000002 + "NCT00000001 supplied a benchmark
    #     response rate" (and passive variant) must NOT admit NCT00000001 as pooled.
    benchmark_supply_variants = (
        (
            "This randomized phase 3 trial is registered at ClinicalTrials.gov (NCT00000002) and "
            "enrolled 260 adults with lung carcinoma receiving carboplatin. NCT00000001 supplied a "
            "benchmark response rate for sample size calculations. "
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000002. A benchmark response rate was "
            "supplied by ClinicalTrials.gov NCT00000001. We randomized 260 adults with lung "
            "carcinoma to carboplatin versus standard therapy. "
        ),
    )
    for idx, abs_body in enumerate(benchmark_supply_variants, start=1):
        for db_ncts in ([], ["NCT00000001", "NCT00000002"]):
            st_cur, cls_cur, elig_cur, _ = classify_linkage_automated(
                target_nct_id="NCT00000002",
                pmid=f"9100000{idx}",
                article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
                abstract_text=abs_body * 2,
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert (
                elig_cur is True
                and st_cur == "verified_nct_primary"
                and cls_cur == "primary_report"
            )

            st_ext, cls_ext, elig_ext, _ = classify_linkage_automated(
                target_nct_id="NCT00000001",
                pmid=f"9100000{idx}",
                article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
                abstract_text=abs_body * 2,
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2018,
                pub_year=2025,
            )
            assert (
                elig_ext is False
                and st_ext == "quarantined_conflict"
                and cls_ext == "conflicting_trial"
            )

    # 1b. P0 #1 variant B: Current registration NCT00000002 + separately registered follow-up study
    #     NCT00000001 must NOT admit NCT00000001 as pooled; separate unpooled registrations route to adjudication.
    followup_variants = (
        (
            "This randomized phase 3 trial is registered at ClinicalTrials.gov (NCT00000002) in "
            "260 adults with lung carcinoma. A separate follow-up study is registered as "
            "ClinicalTrials.gov NCT00000001. "
        ),
        (
            "This randomized phase 3 trial is registered at ClinicalTrials.gov NCT00000002 in "
            "260 adults with lung carcinoma; NCT00000001 was separately registered as a follow-up study. "
        ),
        (
            "This randomized phase 3 trial is registered at ClinicalTrials.gov NCT00000002 in "
            "260 adults with lung carcinoma. We separately registered NCT00000001 as a follow-up study. "
        ),
    )
    for idx, abs_body in enumerate(followup_variants, start=3):
        for db_ncts in ([], ["NCT00000001", "NCT00000002"]):
            st_cur, cls_cur, elig_cur, _ = classify_linkage_automated(
                target_nct_id="NCT00000002",
                pmid=f"9100000{idx}",
                article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
                abstract_text=abs_body * 2,
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert (
                elig_cur is True
                and st_cur == "verified_nct_primary"
                and cls_cur == "primary_report"
            )

            st_fu, cls_fu, elig_fu, _ = classify_linkage_automated(
                target_nct_id="NCT00000001",
                pmid=f"9100000{idx}",
                article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
                abstract_text=abs_body * 2,
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert (
                elig_fu is False
                and st_fu == "quarantined_conflict"
                and cls_fu == "conflicting_trial"
            )

    # Unresolved two-registration case without co-registration list or pooled framing -> adjudication
    st_sep_unres, cls_sep_unres, elig_sep_unres, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="91000009",
        article_title="Randomized Phase 3 Trial of Carboplatin.",
        abstract_text=(
            "This randomized phase 3 trial is registered at ClinicalTrials.gov NCT00000002 in 260 adults. "
            "A biomarker registry is registered at ClinicalTrials.gov NCT00000001. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_sep_unres is False
        and st_sep_unres == "quarantined_unresolved"
        and cls_sep_unres == "unresolved"
    )

    # Positive control: genuine multi-trial pooling with co-registered NCTs AND affirmative
    # abstract pooling execution stays pooled_report; a title-only cue without abstract pooling
    # routes to adjudication under the shared admission rule.
    st_pool_title_only, cls_pool_title_only, elig_pool_title_only, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="91000010",
        article_title="Pooled Phase 3 Analysis of Carboplatin in Lung Carcinoma.",
        abstract_text=(
            "These randomized phase 3 trials are registered with ClinicalTrials.gov, numbers "
            "NCT00000001 and NCT00000002, enrolling 620 adults with lung carcinoma. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pool_title_only is False
        and st_pool_title_only == "quarantined_unresolved"
        and cls_pool_title_only == "unresolved"
    )

    st_pool_ok, cls_pool_ok, elig_pool_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="91000010",
        article_title="Pooled Phase 3 Analysis of Carboplatin in Lung Carcinoma.",
        abstract_text=(
            "These randomized phase 3 trials are registered with ClinicalTrials.gov, numbers "
            "NCT00000001 and NCT00000002, enrolling 620 adults with lung carcinoma. "
            "We pooled efficacy data across both trials. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_pool_ok is True
        and st_pool_ok == "verified_nct_pooled_or_substudy"
        and cls_pool_ok == "pooled_report"
    )

    # 2. P0 #2: Lung-carcinoma patients received carboplatin, while ovarian-carcinoma patients
    #    received cisplatin -> must NOT corroborate Lung Carcinoma + Cisplatin!
    split_cohort_variants = (
        (
            "In this randomized phase 3 trial of 240 participants, lung-carcinoma patients "
            "received carboplatin, while ovarian-carcinoma patients received cisplatin. "
            "Outcomes were evaluated at 12 months. "
        ),
        (
            "In this randomized phase 3 trial of 240 participants, lung-carcinoma patients "
            "received carboplatin and ovarian-carcinoma patients received cisplatin. "
            "Outcomes were evaluated at 12 months. "
        ),
        (
            "This randomized phase 3 trial enrolled 240 adults. Patients with lung carcinoma "
            "received carboplatin. Those with ovarian carcinoma received cisplatin. "
        ),
    )
    for idx, split_abs in enumerate(split_cohort_variants, start=11):
        st_bad, cls_bad, elig_bad, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"910000{idx}",
            article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
            abstract_text=split_abs * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
        )
        assert elig_bad is False and st_bad == "quarantined_unresolved" and cls_bad == "unresolved"

        # Positive controls on the exact same text: Lung+Carboplatin and Ovarian+Cisplatin both corroborate
        for cond, tx in (("Lung Carcinoma", "Carboplatin"), ("Ovarian Carcinoma", "Cisplatin")):
            st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
                target_nct_id=f"NCT000001{idx}",
                pmid=f"910001{idx}",
                article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
                abstract_text=split_abs * 2,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[cond],
                ctgov_interventions=[tx],
                ctgov_title=f"Phase 3 Trial of {tx} in {cond}",
            )
            assert (
                elig_ok is True
                and st_ok == "corroborated_metadata_primary"
                and cls_ok == "primary_report"
            )

    # 3. P0 #3: Lung-carcinoma participants received carboplatin. Patients eligible for enrollment
    #    had received cisplatin -> prior exposure / eligibility criteria must NOT corroborate Cisplatin!
    prior_eligibility_variants = (
        (
            "This randomized phase 3 trial enrolled 240 adults. Lung-carcinoma participants "
            "received carboplatin. Patients eligible for enrollment had received cisplatin. "
        ),
        (
            "This randomized phase 3 trial enrolled 240 adults. Lung-carcinoma participants "
            "received carboplatin. Eligible patients had received cisplatin. "
        ),
        (
            "This randomized phase 3 trial enrolled 240 adults. Lung-carcinoma participants "
            "received carboplatin. Inclusion criteria required cisplatin exposure at baseline. "
        ),
    )
    for idx, prior_abs in enumerate(prior_eligibility_variants, start=20):
        st_bad, cls_bad, elig_bad, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"910000{idx}",
            article_title="Randomized Phase 3 Trial in Lung Carcinoma.",
            abstract_text=prior_abs * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
        )
        assert elig_bad is False and st_bad == "quarantined_unresolved" and cls_bad == "unresolved"

        # Positive control: Carboplatin corroborates cleanly
        st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
            target_nct_id=f"NCT000001{idx}",
            pmid=f"910001{idx}",
            article_title="Randomized Phase 3 Trial in Lung Carcinoma.",
            abstract_text=prior_abs * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Carboplatin"],
            ctgov_title="Phase 3 Trial of Carboplatin in Lung Carcinoma",
        )
        assert (
            elig_ok is True
            and st_ok == "corroborated_metadata_primary"
            and cls_ok == "primary_report"
        )

    # Positive control: genuine cross-sentence condition + intervention corroboration remains accepted
    st_x_ok, cls_x_ok, elig_x_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000029",
        pmid="91000029",
        article_title="Randomized Phase 3 Clinical Trial.",
        abstract_text=(
            "This randomized, double-blind, phase 3 trial enrolled 240 adults with lung carcinoma "
            "across 15 centers. Eligible patients were randomly assigned to receive cisplatin or "
            "standard therapy for 16 weeks. " * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Cisplatin"],
        ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
    )
    assert (
        elig_x_ok is True
        and st_x_ok == "corroborated_metadata_primary"
        and cls_x_ok == "primary_report"
    )

    # 4. P1 #1: Explicit secondary-analysis purpose must NOT be overridden by a parent trial's
    #    prespecified primary endpoint in Methods; genuine primary paper + supplementary post-hoc stays primary.
    st_sec, cls_sec, elig_sec, _ = classify_linkage_automated(
        target_nct_id="NCT00000030",
        pmid="91000030",
        article_title="Biomarker Correlates in Advanced Lung Carcinoma.",
        abstract_text=(
            "We report a secondary analysis of the trial (ClinicalTrials.gov NCT00000030). "
            "Methods: The prespecified primary endpoint for the parent trial was overall survival. "
            "Here we evaluated circulating biomarker subsets in 240 adults. " * 2
        ),
        pubmed_databank_ncts=["NCT00000030"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_sec is True
        and st_sec == "verified_nct_pooled_or_substudy"
        and cls_sec == "substudy_or_extension"
    )

    st_prim_ph, cls_prim_ph, elig_prim_ph, _ = classify_linkage_automated(
        target_nct_id="NCT00000031",
        pmid="91000031",
        article_title="Carboplatin Efficacy in Advanced Lung Carcinoma.",
        abstract_text=(
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000031), we report the "
            "prespecified primary endpoint of overall survival alongside a supplementary post-hoc "
            "analysis of biomarker subgroups in 240 adults. " * 2
        ),
        pubmed_databank_ncts=["NCT00000031"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_prim_ph is True
        and st_prim_ph == "verified_nct_primary"
        and cls_prim_ph == "primary_report"
    )


def test_tenth_pass_pooling_exclusions_named_cohorts_and_exploratory_role_regressions() -> None:
    # 1a. P0 #1: Co-registering NCT00000002 and NCT00000001 while explicitly stating
    #     "Results for NCT00000001 are not reported here." must NOT admit NCT00000001 as pooled.
    not_reported_abs = (
        "This randomized, double-blind, phase 3 trial enrolled 260 adults with lung carcinoma "
        "assigned to carboplatin or standard therapy. Trial registration: ClinicalTrials.gov "
        "NCT00000002 and NCT00000001. Results for NCT00000001 are not reported here. " * 2
    )
    for db_ncts in ([], ["NCT00000001", "NCT00000002"]):
        st_excl, cls_excl, elig_excl, _ = classify_linkage_automated(
            target_nct_id="NCT00000001",
            pmid="10100001",
            article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
            abstract_text=not_reported_abs,
            pubmed_databank_ncts=db_ncts,
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_excl is False and st_excl == "quarantined_unresolved" and cls_excl == "unresolved"
        )

        # Target NCT00000002 is NOT pooled with the excluded NCT00000001
        st_rep, cls_rep, elig_rep, _ = classify_linkage_automated(
            target_nct_id="NCT00000002",
            pmid="10100001",
            article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
            abstract_text=not_reported_abs,
            pubmed_databank_ncts=db_ncts,
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_rep is True and st_rep == "verified_nct_primary" and cls_rep == "primary_report"

    # Contradictory pooled title + explicit exclusion of NCT00000001 routes BOTH trials to adjudication
    for target_nct in ("NCT00000001", "NCT00000002"):
        st_contra, cls_contra, elig_contra, _ = classify_linkage_automated(
            target_nct_id=target_nct,
            pmid="10100002",
            article_title="Pooled Analysis of Two Phase 3 Trials of Carboplatin.",
            abstract_text=not_reported_abs,
            pubmed_databank_ncts=["NCT00000001", "NCT00000002"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_contra is False
            and st_contra == "quarantined_unresolved"
            and cls_contra == "unresolved"
        )

    # 1b. P0 #1 separate-publication variant: co-registered NCTs with "the pooled analysis was
    #     reserved for another publication" must route BOTH trials to adjudication.
    deferred_variants = (
        (
            "This randomized phase 3 trial enrolled 260 adults with lung carcinoma receiving "
            "carboplatin. Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "The pooled analysis was reserved for another publication. "
        ),
        (
            "This randomized phase 3 study enrolled 260 adults with lung carcinoma. "
            "Registered at ClinicalTrials.gov as NCT00000002 and NCT00000001. "
            "A pooled analysis of both trials will be reported separately. "
        ),
        (
            "This randomized phase 3 trial enrolled 260 adults with lung carcinoma. "
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "We reserved the pooled analysis for another publication. "
        ),
    )
    for idx, def_abs in enumerate(deferred_variants, start=3):
        for db_ncts in ([], ["NCT00000001", "NCT00000002"]):
            for target_nct in ("NCT00000001", "NCT00000002"):
                st_def, cls_def, elig_def, _ = classify_linkage_automated(
                    target_nct_id=target_nct,
                    pmid=f"1010000{idx}",
                    article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
                    abstract_text=def_abs * 2,
                    pubmed_databank_ncts=db_ncts,
                    pubmed_publication_types=["Randomized Controlled Trial"],
                    ctgov_start_year=2019,
                    pub_year=2025,
                )
                assert (
                    elig_def is False
                    and st_def == "quarantined_unresolved"
                    and cls_def == "unresolved"
                )

    # 1c. Bare co-registration without affirmative evidence that multiple trials contributed results
    #     to this publication is insufficient to auto-admit as pooled.
    for target_nct in ("NCT00000001", "NCT00000002"):
        st_bare_co, cls_bare_co, elig_bare_co, _ = classify_linkage_automated(
            target_nct_id=target_nct,
            pmid="10100005",
            article_title="Randomized Phase 3 Trial of Carboplatin in Lung Carcinoma.",
            abstract_text=(
                "In this randomized phase 3 trial, 260 adults with lung carcinoma received "
                "carboplatin versus standard therapy for 16 weeks. Trial registration: "
                "ClinicalTrials.gov NCT00000002 and NCT00000001. " * 2
            ),
            pubmed_databank_ncts=["NCT00000001", "NCT00000002"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_bare_co is False
            and st_bare_co == "quarantined_unresolved"
            and cls_bare_co == "unresolved"
        )

    # Positive control: true multi-trial pooling with affirmative reporting evidence stays pooled_report
    for target_nct in ("NCT00000001", "NCT00000002"):
        st_tp, cls_tp, elig_tp, _ = classify_linkage_automated(
            target_nct_id=target_nct,
            pmid="10100006",
            article_title="Pooled Efficacy of Carboplatin Across Two Phase 3 Lung Carcinoma Trials.",
            abstract_text=(
                "We pooled efficacy outcomes across two randomized phase 3 trials "
                "(ClinicalTrials.gov NCT00000002 and NCT00000001) enrolling 620 adults with lung "
                "carcinoma receiving carboplatin versus standard therapy. " * 2
            ),
            pubmed_databank_ncts=["NCT00000001", "NCT00000002"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_tp is True
            and st_tp == "verified_nct_pooled_or_substudy"
            and cls_tp == "pooled_report"
        )

    # 2a. P0 #2: Named cohorts linked across sentences — Codex exact failure and nearby structures
    named_cohort_cases = (
        (
            "Randomized Phase 3 Platinum Chemotherapy Trial.",
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Cohort A received carboplatin. Cohort B received cisplatin. ",
        ),
        (
            "Randomized Phase 3 Platinum Trial in Lung Carcinoma and Ovarian Carcinoma.",
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Cohort A received carboplatin. Cohort B received cisplatin. ",
        ),
        (
            "Randomized Phase 3 Platinum Chemotherapy Trial.",
            "This randomized phase 3 trial evaluated platinum regimens in 240 adults. "
            "Cohort A enrolled lung carcinoma and cohort B enrolled ovarian carcinoma. "
            "Cohort A received carboplatin. Cohort B received cisplatin. ",
        ),
        (
            "Randomized Phase 3 Platinum Chemotherapy Trial.",
            "This randomized phase 3 trial evaluated 240 adults. "
            "Patients with lung carcinoma (Cohort A) and ovarian carcinoma (Cohort B) were enrolled. "
            "Cohort A received carboplatin. Cohort B received cisplatin. ",
        ),
    )
    for idx, (title, body) in enumerate(named_cohort_cases, start=10):
        # Cross-cohort mismatches MUST fail closed to adjudication
        for bad_cond, bad_tx in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_bad, cls_bad, elig_bad, _ = classify_linkage_automated(
                target_nct_id=f"NCT000000{idx}",
                pmid=f"101000{idx}",
                article_title=title,
                abstract_text=body * 2,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[bad_cond],
                ctgov_interventions=[bad_tx],
                ctgov_title=f"Phase 3 Trial of {bad_tx} in {bad_cond}",
            )
            assert (
                elig_bad is False and st_bad == "quarantined_unresolved" and cls_bad == "unresolved"
            )

        # Same-cohort positive controls MUST pass
        for ok_cond, ok_tx in (
            ("Lung Carcinoma", "Carboplatin"),
            ("Ovarian Carcinoma", "Cisplatin"),
        ):
            st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
                target_nct_id=f"NCT000001{idx}",
                pmid=f"101001{idx}",
                article_title=title,
                abstract_text=body * 2,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[ok_cond],
                ctgov_interventions=[ok_tx],
                ctgov_title=f"Phase 3 Trial of {ok_tx} in {ok_cond}",
            )
            assert (
                elig_ok is True
                and st_ok == "corroborated_metadata_primary"
                and cls_ok == "primary_report"
            )

    # 2b. Ambiguous cohort references route to adjudication
    ambiguous_cohort_bodies = (
        (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Participants received cisplatin over 12 cycles. "
        ),
        (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Cohort C received cisplatin over 12 cycles. "
        ),
    )
    for idx, amb_body in enumerate(ambiguous_cohort_bodies, start=20):
        st_amb, cls_amb, elig_amb, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"101000{idx}",
            article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
            abstract_text=amb_body * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
        )
        assert elig_amb is False and st_amb == "quarantined_unresolved" and cls_amb == "unresolved"

    # 2c. Positive controls: single-disease multi-arm & explicit shared-cohort treatment remain accepted
    for idx, ok_multi_body in enumerate(
        (
            "This randomized phase 3 trial enrolled 240 adults with lung carcinoma over 18 months. "
            "Arm A received carboplatin. Arm B received cisplatin. ",
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Both cohorts received cisplatin over 12 cycles. ",
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Cohorts A and B received cisplatin over 12 cycles. ",
        ),
        start=25,
    ):
        st_ok2, cls_ok2, elig_ok2, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"101000{idx}",
            article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
            abstract_text=ok_multi_body * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
        )
        assert (
            elig_ok2 is True
            and st_ok2 == "corroborated_metadata_primary"
            and cls_ok2 == "primary_report"
        )

    # 3a. P1 #2: Exploratory analysis + prespecified primary endpoint reported elsewhere -> substudy_or_extension
    exploratory_elsewhere_cases = (
        (
            "In this exploratory analysis of ClinicalTrials.gov NCT00000030, we assessed biomarker "
            "trajectories across 240 adults with lung carcinoma. The prespecified primary endpoint "
            "was reported elsewhere. "
        ),
        (
            "We report an exploratory analysis of ClinicalTrials.gov NCT00000031 evaluating cytokine "
            "signatures in 240 adults. The prespecified primary endpoint was reported elsewhere. "
        ),
        (
            "This report describes an exploratory analysis of ClinicalTrials.gov NCT00000032. "
            "The prespecified primary endpoint was previously published in the primary report. "
        ),
    )
    for idx, exp_abs in enumerate(exploratory_elsewhere_cases, start=30):
        st_exp, cls_exp, elig_exp, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"101000{idx}",
            article_title="Biomarker Signatures in Advanced Lung Carcinoma.",
            abstract_text=exp_abs * 2,
            pubmed_databank_ncts=[f"NCT000000{idx}"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_exp is True
            and st_exp == "verified_nct_pooled_or_substudy"
            and cls_exp == "substudy_or_extension"
        )

    # 3b. P1 #2 positive control: current article reports its primary result alongside supplementary analyses
    primary_with_supp_cases = (
        (
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000040), we report the "
            "prespecified primary endpoint of overall survival alongside supplementary exploratory "
            "and post-hoc biomarker analyses in 320 adults with lung carcinoma. "
        ),
        (
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000041), the prespecified "
            "primary endpoint of progression-free survival was met (P<.001). We also performed an "
            "exploratory analysis of baseline subgroup signatures in 320 adults. "
        ),
    )
    for idx, prim_abs in enumerate(primary_with_supp_cases, start=40):
        st_pr, cls_pr, elig_pr, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"101000{idx}",
            article_title="Carboplatin Efficacy in Advanced Lung Carcinoma.",
            abstract_text=prim_abs * 2,
            pubmed_databank_ncts=[f"NCT000000{idx}"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_pr is True and st_pr == "verified_nct_primary" and cls_pr == "primary_report"


def test_eleventh_pass_trial_contribution_binding_and_ordered_cohort_regressions() -> None:
    # 1a. P0 1 exact repro: co-registered NCT00000002 + NCT00000001 with generic pooling phrase,
    #     then explicit non-contribution "NCT00000001 did not contribute any data to the analysis."
    for non_contrib_sentence in (
        "NCT00000001 did not contribute any data to the analysis.",
        "NCT00000001 contributed zero participants to the reported outcomes.",
        "No patients from NCT00000001 were included in the pooled analysis.",
        "NCT00000001 was excluded from the pooled analysis.",
    ):
        for db_ncts in ([], ["NCT00000001", "NCT00000002"]):
            st_nc, cls_nc, elig_nc, _ = classify_linkage_automated(
                target_nct_id="NCT00000001",
                pmid="11100001",
                article_title="Randomized Phase 3 Clinical Trial.",
                abstract_text=(
                    "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
                    "We pooled outcomes across two randomized phase 3 trials. "
                    f"{non_contrib_sentence} "
                ),
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert elig_nc is False and st_nc == "quarantined_unresolved" and cls_nc == "unresolved"

    # 1b. P0 1: Three NCTs co-registered, paper explicitly pools data from only NCT00000002 and
    #     NCT00000003 (and variant without "only", plus count-mismatch "two trials" with 3 NCTs).
    for subset_abs, expect_nct2_pooled in (
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled data from only NCT00000002 and NCT00000003 in this randomized phase 3 report. ",
            True,
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "The pooled analysis combined efficacy data from NCT00000002 and NCT00000003. ",
            False,  # NCT00000001 not explicitly excluded, so 3rd NCT still makes pooled set unresolved
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled outcomes across two randomized phase 3 trials. ",
            False,
        ),
    ):
        st_1, cls_1, elig_1, _ = classify_linkage_automated(
            target_nct_id="NCT00000001",
            pmid="11100002",
            article_title="Randomized Phase 3 Clinical Trial.",
            abstract_text=subset_abs,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_1 is False and st_1 == "quarantined_unresolved" and cls_1 == "unresolved"

        if expect_nct2_pooled:
            for included_nct in ("NCT00000002", "NCT00000003"):
                st_in, cls_in, elig_in, _ = classify_linkage_automated(
                    target_nct_id=included_nct,
                    pmid="11100002",
                    article_title="Randomized Phase 3 Clinical Trial.",
                    abstract_text=subset_abs,
                    pubmed_databank_ncts=[],
                    pubmed_publication_types=["Randomized Controlled Trial"],
                    ctgov_start_year=2019,
                    pub_year=2025,
                )
                assert (
                    elig_in is True
                    and st_in == "verified_nct_pooled_or_substudy"
                    and cls_in == "pooled_report"
                )

    # 1c. P0 1: Planned or deferred pooling MUST route co-registered NCTs to adjudication.
    for planned_abs in (
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
        "A pooled analysis across two randomized phase 3 trials is planned once follow-up completes. ",
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
        "We plan to pool outcomes across both trials after study completion. ",
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
        "Pooling across both trials is deferred to a future publication. ",
    ):
        st_pl, cls_pl, elig_pl, _ = classify_linkage_automated(
            target_nct_id="NCT00000001",
            pmid="11100003",
            article_title="Randomized Phase 3 Clinical Trial.",
            abstract_text=planned_abs,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_pl is False and st_pl == "quarantined_unresolved" and cls_pl == "unresolved"

    # 1d. P0 1: Pooling across patient strata/subgroups in a single trial MUST NOT establish
    #     multi-trial pooling across co-registered NCTs, and single-trial strata pooling stays primary.
    for strata_abs in (
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
        "We evaluated pooled outcomes across biomarker strata in this randomized phase 3 trial. ",
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
        "In this randomized phase 3 trial, we pooled safety data across patient subgroups and dose arms. ",
    ):
        st_str, cls_str, elig_str, _ = classify_linkage_automated(
            target_nct_id="NCT00000001",
            pmid="11100004",
            article_title="Randomized Phase 3 Clinical Trial.",
            abstract_text=strata_abs,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_str is False and st_str == "quarantined_unresolved" and cls_str == "unresolved"

    # Single-trial positive control: pooling across patient strata within one trial stays primary_report
    st_single_str, cls_single_str, elig_single_str, _ = classify_linkage_automated(
        target_nct_id="NCT00000002",
        pmid="11100005",
        article_title="Randomized Phase 3 Trial of Drug A in Severe Asthma.",
        abstract_text=(
            "In this randomized phase 3 trial (ClinicalTrials.gov NCT00000002), we evaluated "
            "pooled outcomes across biomarker strata in 260 adults receiving Drug A or placebo. "
        ),
        pubmed_databank_ncts=["NCT00000002"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_single_str is True
        and st_single_str == "verified_nct_primary"
        and cls_single_str == "primary_report"
    )

    # Positive controls for genuine multi-trial pooling (including unambiguous "both trials")
    # and genuine extension classification preserved.
    for target_nct in ("NCT00000001", "NCT00000002"):
        st_both, cls_both, elig_both, _ = classify_linkage_automated(
            target_nct_id=target_nct,
            pmid="11100006",
            article_title="Randomized Phase 3 Clinical Trials of Drug A.",
            abstract_text=(
                "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
                "Both trials met their primary efficacy endpoint across 640 randomized adults. "
            ),
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert (
            elig_both is True
            and st_both == "verified_nct_pooled_or_substudy"
            and cls_both == "pooled_report"
        )

    st_ext_ok, cls_ext_ok, elig_ext_ok, _ = classify_linkage_automated(
        target_nct_id="NCT00000008",
        pmid="11100007",
        article_title="Open-Label Extension Outcomes of Drug A.",
        abstract_text=(
            "This open-label extension study (ClinicalTrials.gov NCT00000008) followed 180 "
            "completers from the parent phase 3 trial for 52 additional weeks. "
        ),
        pubmed_databank_ncts=["NCT00000008"],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_ext_ok is True
        and st_ext_ok == "verified_nct_pooled_or_substudy"
        and cls_ext_ok == "substudy_or_extension"
    )

    # 2a. P0 2 exact repro: ordered treatment assignment with "respectively"
    # 2b. P0 2 reverse construction: ordered disease assignment with "respectively" + separate treatment sentences
    # 2c. P0 2 compound cohort labels (A-1 and A-2, both separate sentences and combined with "respectively")
    ordered_cohort_cases = (
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Cohorts A and B received carboplatin and cisplatin, respectively. "
        ),
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "Cohorts A and B enrolled patients with lung carcinoma and ovarian carcinoma, respectively. "
            "Cohort A received carboplatin. Cohort B received cisplatin. "
        ),
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled patients with lung carcinoma and ovarian carcinoma in cohorts A and B, respectively. "
            "Cohort A received carboplatin. Cohort B received cisplatin. "
        ),
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A-1 and ovarian carcinoma in cohort A-2. "
            "Cohort A-1 received carboplatin. Cohort A-2 received cisplatin. "
        ),
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "Cohorts A-1 and A-2 enrolled lung carcinoma and ovarian carcinoma, respectively. "
            "Cohorts A-1 and A-2 received carboplatin and cisplatin, respectively. "
        ),
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A/1 and ovarian carcinoma in cohort A/2. "
            "Cohort A/1 received carboplatin. Cohort A/2 received cisplatin. "
        ),
    )
    for idx, body in enumerate(ordered_cohort_cases, start=10):
        # Mismatched ordered pairs MUST route to adjudication
        for bad_cond, bad_tx in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_bad, cls_bad, elig_bad, _ = classify_linkage_automated(
                target_nct_id=f"NCT000000{idx}",
                pmid=f"111000{idx}",
                article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
                abstract_text=body * 2,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[bad_cond],
                ctgov_interventions=[bad_tx],
                ctgov_title=f"Phase 3 Trial of {bad_tx} in {bad_cond}",
            )
            assert (
                elig_bad is False and st_bad == "quarantined_unresolved" and cls_bad == "unresolved"
            )

        # Correct ordered pairs MUST remain corroborated
        for ok_cond, ok_tx in (
            ("Lung Carcinoma", "Carboplatin"),
            ("Ovarian Carcinoma", "Cisplatin"),
        ):
            st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
                target_nct_id=f"NCT000001{idx}",
                pmid=f"111001{idx}",
                article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
                abstract_text=body * 2,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[ok_cond],
                ctgov_interventions=[ok_tx],
                ctgov_title=f"Phase 3 Trial of {ok_tx} in {ok_cond}",
            )
            assert (
                elig_ok is True
                and st_ok == "corroborated_metadata_primary"
                and cls_ok == "primary_report"
            )

    # Ambiguous "respectively" mapping (3 cohorts vs 2 drugs) MUST route to adjudication
    st_amb_resp, cls_amb_resp, elig_amb_resp, _ = classify_linkage_automated(
        target_nct_id="NCT00000025",
        pmid="11100025",
        article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
        abstract_text=(
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A, ovarian carcinoma in cohort B, and breast "
            "carcinoma in cohort C. Cohorts A, B, and C received carboplatin and cisplatin, respectively. "
            * 2
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Cisplatin"],
        ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
    )
    assert (
        elig_amb_resp is False
        and st_amb_resp == "quarantined_unresolved"
        and cls_amb_resp == "unresolved"
    )

    # Positive controls: explicit shared treatment ("Both cohorts received cisplatin") and
    # ordinary single-disease multi-arm trial remain corroborated.
    for idx, pos_body in enumerate(
        (
            "This randomized, double-blind, phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            "Both cohorts received cisplatin over 12 cycles. ",
            "This randomized, double-blind, phase 3 trial enrolled 240 adults with lung carcinoma "
            "across 15 centers. Arm A received carboplatin. Arm B received cisplatin over 12 cycles. ",
        ),
        start=26,
    ):
        st_pos, cls_pos, elig_pos, _ = classify_linkage_automated(
            target_nct_id=f"NCT000000{idx}",
            pmid=f"111000{idx}",
            article_title="Randomized Phase 3 Platinum Chemotherapy Trial.",
            abstract_text=pos_body * 2,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Cisplatin"],
            ctgov_title="Phase 3 Trial of Cisplatin in Lung Carcinoma",
        )
        assert (
            elig_pos is True
            and st_pos == "corroborated_metadata_primary"
            and cls_pos == "primary_report"
        )


def test_twelfth_pass_clause_role_pooling_and_respectively_context_preservation() -> None:
    # 1a. P0 1: Same-sentence, separate-sentence, and reversed comparator-first pooling clauses must
    #     bind each NCT strictly to its clause role: NCT00000001 (comparator) is ineligible while
    #     NCT00000002 and NCT00000003 (pooled contributors) remain eligible pooled reports.
    comparator_pooling_variants = (
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003, then compared pooled "
            "outcomes with NCT00000001."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003. "
            "We then compared pooled outcomes with NCT00000001."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "Compared with NCT00000001, we pooled efficacy data from NCT00000002 and NCT00000003."
        ),
    )
    for idx, abs_text in enumerate(comparator_pooling_variants, start=1):
        for db_ncts in ([], ["NCT00000001", "NCT00000002", "NCT00000003"]):
            st_cmp, cls_cmp, elig_cmp, _ = classify_linkage_automated(
                target_nct_id="NCT00000001",
                pmid=f"1210000{idx}",
                article_title="Randomized Phase 3 Clinical Trial.",
                abstract_text=abs_text,
                pubmed_databank_ncts=db_ncts,
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert (
                elig_cmp is False and st_cmp == "quarantined_unresolved" and cls_cmp == "unresolved"
            )

            for pooled_nct in ("NCT00000002", "NCT00000003"):
                st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
                    target_nct_id=pooled_nct,
                    pmid=f"1210000{idx}",
                    article_title="Randomized Phase 3 Clinical Trial.",
                    abstract_text=abs_text,
                    pubmed_databank_ncts=db_ncts,
                    pubmed_publication_types=["Randomized Controlled Trial"],
                    ctgov_start_year=2019,
                    pub_year=2025,
                )
                assert (
                    elig_ok is True
                    and st_ok == "verified_nct_pooled_or_substudy"
                    and cls_ok == "pooled_report"
                )

    # 1b. P0 1 nearby failures: "We planned a pooled analysis across both trials" and
    #     "Results from both trials will be pooled after the second trial completes follow-up"
    for idx, future_abs in enumerate(
        (
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "We planned a pooled analysis across both trials, and here we report results from the first trial.",
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "We planned a pooled analysis across both trials.",
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "Results from both trials will be pooled after the second trial completes follow-up.",
        ),
        start=4,
    ):
        for target_nct in ("NCT00000001", "NCT00000002"):
            st_fut, cls_fut, elig_fut, _ = classify_linkage_automated(
                target_nct_id=target_nct,
                pmid=f"1210000{idx}",
                article_title="Randomized Phase 3 Clinical Trial.",
                abstract_text=future_abs,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
            )
            assert (
                elig_fut is False and st_fut == "quarantined_unresolved" and cls_fut == "unresolved"
            )

    # Positive control: completed planned pooled analysis stays pooled_report
    st_done_pl, cls_done_pl, elig_done_pl, _ = classify_linkage_automated(
        target_nct_id="NCT00000001",
        pmid="12100009",
        article_title="Randomized Phase 3 Clinical Trials.",
        abstract_text=(
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000001. "
            "We conducted a planned pooled analysis across both trials in 620 randomized adults."
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )
    assert (
        elig_done_pl is True
        and st_done_pl == "verified_nct_pooled_or_substudy"
        and cls_done_pl == "pooled_report"
    )

    # 2. P0 2: Preserve temporal, negation, eligibility, and prior-study attribution when resolving
    #    ordered "respectively" clauses — check both the "respectively" form and separate-sentence form.
    context_preserving_cases = (
        ("Before enrollment, cohorts A and B received cisplatin and carboplatin, respectively."),
        (
            "Before enrollment, cohort A received cisplatin. Before enrollment, cohort B received carboplatin."
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively, before entering this study."
        ),
        (
            "Before enrollment, cisplatin and carboplatin were administered to cohorts A and B, respectively."
        ),
        ("Cohorts A and B did not receive cisplatin and carboplatin, respectively."),
        ("No patients in cohorts A and B received cisplatin and carboplatin, respectively."),
        ("Cohorts A and B had received cisplatin and carboplatin, respectively."),
        (
            "In a historical comparator study, cohorts A and B received cisplatin and carboplatin, respectively."
        ),
        ("Cisplatin and carboplatin had been administered to cohorts A and B, respectively."),
        ("Historically, cohorts A and B received cisplatin and carboplatin, respectively."),
        (
            "In an earlier phase 2 trial, cisplatin and carboplatin were given to cohorts A and B, respectively."
        ),
        (
            "Patients who had received cisplatin and carboplatin were assigned to cohorts A and B, respectively."
        ),
        (
            "Patients pretreated with cisplatin and carboplatin were assigned to cohorts A and B, respectively."
        ),
        (
            "Patients ineligible for cisplatin and carboplatin were enrolled in cohorts A and B, respectively."
        ),
    )
    for idx, prior_or_neg_clause in enumerate(context_preserving_cases, start=10):
        abs_body = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{prior_or_neg_clause} During the trial, both cohorts received oxaliplatin."
        )
        # Prior/negated/historical Cisplatin (cohort A) AND Carboplatin (cohort B) MUST be ineligible
        for cond, drug, offset in (
            ("Lung Carcinoma", "Cisplatin", 0),
            ("Ovarian Carcinoma", "Carboplatin", 200),
        ):
            st_prior, cls_prior, elig_prior, _ = classify_linkage_automated(
                target_nct_id=f"NCT000{offset + idx:05d}",
                pmid=f"1210{offset + idx:04d}",
                article_title="Randomized Phase 3 Platinum Trial.",
                abstract_text=abs_body,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[cond],
                ctgov_interventions=[drug],
            )
            assert (
                elig_prior is False
                and st_prior == "quarantined_unresolved"
                and cls_prior == "unresolved"
            )

        # Active shared Oxaliplatin join MUST remain eligible
        st_ox, cls_ox, elig_ox, _ = classify_linkage_automated(
            target_nct_id=f"NCT000001{idx}",
            pmid=f"121001{idx}",
            article_title="Randomized Phase 3 Platinum Trial.",
            abstract_text=abs_body,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Oxaliplatin"],
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
        )

    # Excluded diseases with "respectively" must NOT corroborate excluded condition
    st_excl_d, cls_excl_d, elig_excl_d, _ = classify_linkage_automated(
        target_nct_id="NCT00000025",
        pmid="12100025",
        article_title="Randomized Phase 3 Platinum Trial.",
        abstract_text=(
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "Cohorts A and B excluded patients with lung carcinoma and ovarian carcinoma, respectively. "
            "Cohorts A and B enrolled patients with gastric carcinoma and pancreatic carcinoma, respectively. "
            "During the trial, both cohorts received oxaliplatin."
        ),
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Oxaliplatin"],
    )
    assert (
        elig_excl_d is False
        and st_excl_d == "quarantined_unresolved"
        and cls_excl_d == "unresolved"
    )


def test_thirteenth_pass_occurrence_pooling_roles_and_qualifier_clause_splitting() -> None:
    """Verify thirteenth-pass P0 1, P1, and P0 2 regressions and positive controls."""
    common = dict(
        pmid="13100001",
        article_title="Randomized Phase 3 Clinical Trials.",
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )

    # 1. P0 1: Exclude comparators embedded in a pooling statement (parenthetical & inline benchmark),
    #    while preserving positive controls and genuine pooled contributors.
    p0_1_variants = (
        # Exact P0 1 parenthetical external benchmark repro
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 (external benchmark: NCT00000001)."
        ),
        # Exact P0 1 inline benchmarked-against variant
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "and benchmarked them against the published results of NCT00000001."
        ),
        # Positive control ending after NCT00000003
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003."
        ),
        # Mixed parenthetical with contributors and comparator separated by semicolon
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from two randomized trials "
            "(NCT00000002 and NCT00000003; external benchmark: NCT00000001)."
        ),
        # Bracketed external benchmark & inline "using ... as an external control"
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 [external benchmark: NCT00000001]."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 using NCT00000001 as an external control."
        ),
    )
    for abs_text in p0_1_variants:
        st1, cls1, elig1, _ = classify_linkage_automated(
            target_nct_id="NCT00000001", abstract_text=abs_text, **common
        )
        assert elig1 is False and st1 == "quarantined_unresolved" and cls1 == "unresolved"
        for contrib_nct in ("NCT00000002", "NCT00000003"):
            st_c, cls_c, elig_c, _ = classify_linkage_automated(
                target_nct_id=contrib_nct, abstract_text=abs_text, **common
            )
            assert (
                elig_c is True
                and st_c == "verified_nct_pooled_or_substudy"
                and cls_c == "pooled_report"
            )

    # Positive control: arm-level "drug A versus placebo across NCT2 and NCT3" must NOT flag contributors
    abs_arm_vs = (
        "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000003. "
        "In a pooled analysis of drug A versus placebo across NCT00000002 and NCT00000003, "
        "primary outcomes improved."
    )
    for contrib_nct in ("NCT00000002", "NCT00000003"):
        st_v, cls_v, elig_v, _ = classify_linkage_automated(
            target_nct_id=contrib_nct, abstract_text=abs_arm_vs, **common
        )
        assert (
            elig_v is True
            and st_v == "verified_nct_pooled_or_substudy"
            and cls_v == "pooled_report"
        )

    # 2. P1: Keep a genuine pooled contributor eligible when it also appears in a separate,
    #    same-sentence, parenthetical, or preceding comparison (occurrence-level role tracking).
    p1_variants = (
        # Exact P1 repro (separate comparison sentence)
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003. "
            "We also made a separate comparison with the published interim analysis of NCT00000002."
        ),
        # Same-sentence comparison against interim analysis of contributor NCT00000002
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "and also compared them with the published interim analysis of NCT00000002."
        ),
        # Parenthetical comparison against interim report of contributor NCT00000002
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "(compared with the interim report of NCT00000002)."
        ),
        # Comparison sentence appearing BEFORE the pooling sentence
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We compared outcomes with the published interim analysis of NCT00000002. "
            "We pooled efficacy data from NCT00000002 and NCT00000003."
        ),
    )
    for abs_text in p1_variants:
        st1, cls1, elig1, _ = classify_linkage_automated(
            target_nct_id="NCT00000001", abstract_text=abs_text, **common
        )
        assert elig1 is False and st1 == "quarantined_unresolved" and cls1 == "unresolved"
        for contrib_nct in ("NCT00000002", "NCT00000003"):
            st_c, cls_c, elig_c, _ = classify_linkage_automated(
                target_nct_id=contrib_nct, abstract_text=abs_text, **common
            )
            assert (
                elig_c is True
                and st_c == "verified_nct_pooled_or_substudy"
                and cls_c == "pooled_report"
            )

    # P1 with PubMed DataBank accessions instead of a Trial registration footer
    p1_db_abs = (
        "We pooled efficacy data from NCT00000002 and NCT00000003. "
        "We also made a separate comparison with the published interim analysis of NCT00000002."
    )
    for nct, exp_elig in (("NCT00000001", False), ("NCT00000002", True), ("NCT00000003", True)):
        st_db, cls_db, elig_db, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="13100002",
            article_title="Randomized Phase 3 Clinical Trials.",
            abstract_text=p1_db_abs,
            pubmed_databank_ncts=["NCT00000001", "NCT00000002", "NCT00000003"],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
        )
        assert elig_db is exp_elig
        assert cls_db == ("pooled_report" if exp_elig else "unresolved")

    # 3. P0 2: Preserve temporal, negation, eligibility, and prior-study qualifiers across clause
    #    splitting and ordered "respectively" assignment (routing unbound qualifiers fail-closed).
    p0_2_prior_or_neg_clauses = (
        # Exact P0 2 repro ("but only before enrollment")
        "Cohorts A and B received cisplatin and carboplatin, respectively, but only before enrollment.",
        # Control without "but only"
        "Cohorts A and B received cisplatin and carboplatin, respectively, before enrollment.",
        # Negation, prior-study, parenthetical, em-dash, Pattern 2, single-cohort, and ambiguous tails
        "Cohorts A and B received cisplatin and carboplatin, respectively, but not during this trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, although only in a prior phase 2 trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, but none received either drug during this trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively (only before enrollment).",
        "Cohorts A and B received cisplatin and carboplatin, respectively — but only before enrollment.",
        "Cisplatin and carboplatin were administered to cohorts A and B, respectively, but only before enrollment.",
        "Cisplatin and carboplatin were administered to cohorts A and B, respectively, but not during this trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, but only if screening biomarkers exceeded threshold.",
        "Cohort A received cisplatin, but only before enrollment.",
    )
    for idx, qual_clause in enumerate(p0_2_prior_or_neg_clauses, start=10):
        abs_body = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{qual_clause} During the trial, both cohorts received oxaliplatin."
        )
        # Cisplatin (Cohort A) — and Carboplatin (Cohort B) when mentioned — MUST be ineligible
        checks = [("Lung Carcinoma", "Cisplatin", 0)]
        if "carboplatin" in qual_clause.lower():
            checks.append(("Ovarian Carcinoma", "Carboplatin", 100))
        for cond, drug, off in checks:
            st_p, cls_p, elig_p, _ = classify_linkage_automated(
                target_nct_id=f"NCT0013{off + idx:04d}",
                pmid=f"1320{off + idx:04d}",
                article_title="Randomized Phase 3 Platinum Trial.",
                abstract_text=abs_body,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[cond],
                ctgov_interventions=[drug],
            )
            assert elig_p is False and st_p == "quarantined_unresolved" and cls_p == "unresolved"

        # Active in-trial Oxaliplatin join MUST remain eligible
        st_ox, cls_ox, elig_ox, _ = classify_linkage_automated(
            target_nct_id=f"NCT0013{200 + idx:04d}",
            pmid=f"1320{200 + idx:04d}",
            article_title="Randomized Phase 3 Platinum Trial.",
            abstract_text=abs_body,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=["Lung Carcinoma"],
            ctgov_interventions=["Oxaliplatin"],
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
        )

    # Same-sentence prior qualifier followed by active current-trial shift ("whereas during the trial")
    abs_same_sent_shift = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
        "Cohorts A and B received cisplatin and carboplatin, respectively, but only before enrollment, "
        "whereas during the trial both cohorts received oxaliplatin."
    )
    st_cs, cls_cs, elig_cs, _ = classify_linkage_automated(
        target_nct_id="NCT00139001",
        pmid="13209001",
        article_title="Randomized Phase 3 Platinum Trial.",
        abstract_text=abs_same_sent_shift,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Cisplatin"],
    )
    assert elig_cs is False and st_cs == "quarantined_unresolved" and cls_cs == "unresolved"
    st_oxs, cls_oxs, elig_oxs, _ = classify_linkage_automated(
        target_nct_id="NCT00139002",
        pmid="13209002",
        article_title="Randomized Phase 3 Platinum Trial.",
        abstract_text=abs_same_sent_shift,
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
        ctgov_conditions=["Lung Carcinoma"],
        ctgov_interventions=["Oxaliplatin"],
    )
    assert (
        elig_oxs is True
        and st_oxs == "corroborated_metadata_primary"
        and cls_oxs == "primary_report"
    )

    # Positive controls: in-trial ordered "respectively" with benign trailing clauses stay eligible
    for pos_clause in (
        "Cohorts A and B received cisplatin and carboplatin, respectively, during the 18-month trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, but dose reductions were permitted.",
    ):
        abs_pos = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{pos_clause}"
        )
        for cond, drug in (("Lung Carcinoma", "Cisplatin"), ("Ovarian Carcinoma", "Carboplatin")):
            st_ok, cls_ok, elig_ok, _ = classify_linkage_automated(
                target_nct_id="NCT00139003",
                pmid="13209003",
                article_title="Randomized Phase 3 Platinum Trial.",
                abstract_text=abs_pos,
                pubmed_databank_ncts=[],
                pubmed_publication_types=["Randomized Controlled Trial"],
                ctgov_start_year=2019,
                pub_year=2025,
                ctgov_conditions=[cond],
                ctgov_interventions=[drug],
            )
            assert (
                elig_ok is True
                and st_ok == "corroborated_metadata_primary"
                and cls_ok == "primary_report"
            )


def test_fourteenth_pass_positive_pooling_binding_and_leading_qualifier_splitting() -> None:
    """Verify fourteenth-pass P0 1 and P0 2 through both classifier and rank_eligible_result_pmids."""
    common = dict(
        pmid="14100001",
        article_title="Randomized Phase 3 Clinical Trials.",
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )

    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, dict[str, object]]]]:
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            abstract_text=abs_text,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
            **common,
        )
        cand = {
            "nct_id": nct,
            "pmid": common["pmid"],
            "result_pmids": [common["pmid"]],
            "ctgov_start_year": common["ctgov_start_year"],
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed = {
            common["pmid"]: {
                "article_title": common["article_title"],
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": common["pubmed_publication_types"],
                "pub_year": common["pub_year"],
            }
        }
        ranked = rank_eligible_result_pmids(cand, pubmed)
        return st, cls, elig, ranked

    # 1. P0 1: Require positive contributor binding (comparators and unrecognized/nested mentions
    #    must never default to pooled contributors and must stay out of rank_eligible_result_pmids).
    p0_1_cases = (
        # Exact P0 1 "point of comparison" repro
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "and used NCT00000001 only as a point of comparison."
        ),
        # Exact P0 1 nested parenthetical repro
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "(using only aggregate outcomes as a reference value (NCT00000001))."
        ),
        # Unrecognized mention outside any comparator pattern routes fail-closed to adjudication
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "and also noted NCT00000001 in the discussion."
        ),
        # Nested non-ID prose parenthetical without comparator keywords still stays unresolved
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003 "
            "(methodology note (NCT00000001))."
        ),
        # Thirteenth-pass P1 dual-role control: NCT00000002 contributes AND is compared separately
        (
            "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003. "
            "We also made a separate comparison with the published interim analysis of NCT00000002."
        ),
    )
    for abs_text in p0_1_cases:
        st1, cls1, elig1, ranked1 = _eval_with_ranking("NCT00000001", abs_text)
        assert (
            elig1 is False
            and st1 == "quarantined_unresolved"
            and cls1 == "unresolved"
            and ranked1 == []
        )
        for contrib_nct in ("NCT00000002", "NCT00000003"):
            st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(contrib_nct, abs_text)
            assert (
                elig_c is True
                and st_c == "verified_nct_pooled_or_substudy"
                and cls_c == "pooled_report"
                and len(ranked_c) == 1
                and ranked_c[0][1] == "14100001"
            )

    # Positive controls: unambiguous two-trial pooling (direct list, pure-ID parenthetical, passive subject)
    for pos_abs in (
        (
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000003. "
            "We pooled efficacy data from NCT00000002 and NCT00000003."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000003. "
            "We pooled efficacy data from two randomized trials (NCT00000002 and NCT00000003)."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000003. "
            "NCT00000002 and NCT00000003 were pooled for efficacy."
        ),
    ):
        for contrib_nct in ("NCT00000002", "NCT00000003"):
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(contrib_nct, pos_abs)
            assert (
                elig_p is True
                and st_p == "verified_nct_pooled_or_substudy"
                and cls_p == "pooled_report"
                and len(ranked_p) == 1
            )

    # 2. P0 2: Preserve leading qualifiers across intervening discourse adverbs ("however", "though")
    #    through both clause splitting and ordered-cohort rewriting, and keep out of ranking.
    p0_2_prior_clauses = (
        # Exact P0 2 repro ("Before enrollment, however, ...")
        "Before enrollment, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        # Control without "however"
        "Before enrollment, cohorts A and B received cisplatin and carboplatin, respectively.",
        # Pattern 2 with intervening "however"
        "Before enrollment, however, cisplatin and carboplatin were administered to cohorts A and B, respectively.",
        # Mid-clause "however" after cohort list
        "Before enrollment, cohorts A and B, however, received cisplatin and carboplatin, respectively.",
        # Additional leading qualifiers (temporal, historical, negation, prior-study, subordinating)
        "Prior to randomization, though, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Historically, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "No patients in cohorts A and B, however, received cisplatin and carboplatin, respectively.",
        "In a prior phase 2 study, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "When prior therapy failed, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Before patients received oxaliplatin, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        # Prior thirteenth-pass trailing qualifier regression
        "Cohorts A and B received cisplatin and carboplatin, respectively, but only before enrollment.",
        # Single-cohort leading qualifier with "however"
        "Before enrollment, however, cohort A received cisplatin.",
    )
    for clause in p0_2_prior_clauses:
        abs_body = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{clause} During the trial, both cohorts received oxaliplatin."
        )
        checks = [("Lung Carcinoma", "Cisplatin")]
        if "carboplatin" in clause.lower():
            checks.append(("Ovarian Carcinoma", "Carboplatin"))
        for cond, drug in checks:
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_p is False
                and st_p == "quarantined_unresolved"
                and cls_p == "unresolved"
                and ranked_p == []
            )
        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Positive control: in-trial ordered assignment with "however" stays eligible and ranked
    abs_pos_in_trial = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
        "During the trial, however, cohorts A and B received cisplatin and carboplatin, respectively."
    )
    for cond, drug in (("Lung Carcinoma", "Cisplatin"), ("Ovarian Carcinoma", "Carboplatin")):
        st_ok, cls_ok, elig_ok, ranked_ok = _eval_with_ranking(
            "NCT00000093", abs_pos_in_trial, conditions=[cond], interventions=[drug]
        )
        assert (
            elig_ok is True
            and st_ok == "corroborated_metadata_primary"
            and cls_ok == "primary_report"
            and len(ranked_ok) == 1
        )


def test_fifteenth_pass_pooling_polarity_and_out_of_trial_treatment_scope() -> None:
    """Verify fifteenth-pass P0 1 and P0 2 through both classifier and rank_eligible_result_pmids."""
    common = dict(
        pmid="15100001",
        article_title="Randomized Phase 3 Clinical Trials.",
        pubmed_databank_ncts=[],
        pubmed_publication_types=["Randomized Controlled Trial"],
        ctgov_start_year=2019,
        pub_year=2025,
    )

    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, dict[str, object]]]]:
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            abstract_text=abs_text,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
            **common,
        )
        cand = {
            "nct_id": nct,
            "pmid": common["pmid"],
            "result_pmids": [common["pmid"]],
            "ctgov_start_year": common["ctgov_start_year"],
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed = {
            common["pmid"]: {
                "article_title": common["article_title"],
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": common["pubmed_publication_types"],
                "pub_year": common["pub_year"],
            }
        }
        ranked = rank_eligible_result_pmids(cand, pubmed)
        return st, cls, elig, ranked

    # 1. P0 1: Denied, hypothetical, counterfactual, or separate-trial pooling statements must NOT
    #    bind contributors or enter rank_eligible_result_pmids.
    denied_or_hypothetical_cases = (
        # Exact P0 1 denied-pooling repro
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We never pooled efficacy data from NCT00000001 and NCT00000002. "
            "The findings are presented separately in this report."
        ),
        # Exact P0 1 hypothetical-pooling repro
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "If outcomes from NCT00000001 and NCT00000002 were pooled, power would increase. "
            "The current report presents only individual-trial results."
        ),
        # Standalone negated/hypothetical sentences without second disclaimer sentence
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We never pooled efficacy data from NCT00000001 and NCT00000002."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "If outcomes from NCT00000001 and NCT00000002 were pooled, power would increase."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We did not combine efficacy data from NCT00000001 and NCT00000002."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We chose not to pool efficacy data from NCT00000001 and NCT00000002."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Rather than pooling efficacy data from NCT00000001 and NCT00000002, "
            "we evaluated each study independently."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Had efficacy data from NCT00000001 and NCT00000002 been pooled, precision would have improved."
        ),
        (
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Efficacy data from NCT00000001 and NCT00000002 could be pooled in future work."
        ),
    )
    for abs_text in denied_or_hypothetical_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            )

    # Positive controls: genuine affirmative pooling, dual-role contributor + separate comparison,
    # and affirmative pooling accompanied by a hypothetical note about a future trial.
    for pos_abs, expected in (
        (
            (
                "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
                "We pooled efficacy data from NCT00000001 and NCT00000002."
            ),
            (("NCT00000001", True), ("NCT00000002", True)),
        ),
        (
            (
                "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
                "We pooled efficacy data from NCT00000002 and NCT00000003. "
                "We also made a separate comparison with the published interim analysis of NCT00000002."
            ),
            (("NCT00000001", False), ("NCT00000002", True), ("NCT00000003", True)),
        ),
        (
            (
                "Trial registration: ClinicalTrials.gov NCT00000002 and NCT00000003. "
                "We pooled efficacy data from NCT00000002 and NCT00000003. "
                "If a future trial were pooled, power would increase."
            ),
            (("NCT00000002", True), ("NCT00000003", True)),
        ),
    ):
        for nct, exp_elig in expected:
            st, cls, elig, ranked = _eval_with_ranking(nct, pos_abs)
            assert elig is exp_elig
            assert cls == ("pooled_report" if exp_elig else "unresolved")
            assert bool(ranked) is exp_elig

    # 2. P0 2: Exclude explicit out-of-trial and pre-study-start treatments from study intervention
    #    corroboration and intake ranking, while preserving active in-trial assignments (including a
    #    drug with both prior/out-of-trial exposure and a separate affirmative in-trial assignment).
    out_of_trial_or_pre_start_clauses = (
        # Exact P0 2 out-of-trial repro
        "Outside the trial, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Outside the trial, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Outside the trial, however, cisplatin and carboplatin were administered to cohorts A and B, respectively.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, outside the trial.",
        "Off-study, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "In routine clinical practice, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        # Exact P0 2 pre-study-start repro
        "Before this study began, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Before this study began, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Before the trial started, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Prior to the start of this study, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, before this study began.",
        # Single-cohort out-of-trial form
        "Outside the trial, however, cohort A received cisplatin.",
    )
    for clause in out_of_trial_or_pre_start_clauses:
        abs_body = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{clause} During the trial, both cohorts received oxaliplatin."
        )
        checks = [("Lung Carcinoma", "Cisplatin")]
        if "carboplatin" in clause.lower():
            checks.append(("Ovarian Carcinoma", "Carboplatin"))
        for cond, drug in checks:
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_p is False
                and st_p == "quarantined_unresolved"
                and cls_p == "unresolved"
                and ranked_p == []
            )
        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Positive controls: drug with BOTH prior/out-of-trial exposure AND separate affirmative in-trial assignment
    for prior_clause in (
        "Before enrollment, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Outside the trial, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Before this study began, cohorts A and B received cisplatin and carboplatin, respectively.",
    ):
        abs_both = (
            "This randomized phase 3 trial enrolled 240 adults over 18 months. "
            "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
            f"{prior_clause} During the trial, both cohorts received cisplatin."
        )
        st_ok, cls_ok, elig_ok, ranked_ok = _eval_with_ranking(
            "NCT00000093", abs_both, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_ok is True
            and st_ok == "corroborated_metadata_primary"
            and cls_ok == "primary_report"
            and len(ranked_ok) == 1
        )


def test_sixteenth_pass_executed_pooling_outcome_scoping_and_post_trial_scope() -> None:
    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        title: str = "Randomized Phase 3 Trial of Study Therapy.",
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, str, str, str]]]:
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="16100001",
            article_title=title,
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
        )
        candidate = {
            "nct_id": nct,
            "pmid": "16100001",
            "result_pmids": ["16100001"],
            "ctgov_start_year": 2019,
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed_map = {
            "16100001": {
                "article_title": title,
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": ["Randomized Controlled Trial"],
                "pub_year": 2025,
            }
        }
        ranked = rank_eligible_result_pmids(candidate, pubmed_map)
        return st, cls, elig, ranked

    # 1. P0 1: Require positive evidence that pooling actually occurred in the reported analysis
    #    (active, passive, proposed-only, novel non-executed verbs, two-sentence abandonment,
    #    and ensuring title cues and implicit contributor fallback cannot re-admit rejected pooling).
    non_executed_pooling_cases = (
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "The pooled analysis of NCT00000001 and NCT00000002 was abandoned because of heterogeneity.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "The pooled analysis of NCT00000001 and NCT00000002, however, was abandoned because of heterogeneity.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "The pooled analysis of NCT00000001 and NCT00000002 was mothballed due to heterogeneity.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "The pooled analysis of NCT00000001 and NCT00000002 was called off because investigators found high heterogeneity.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We pondered a pooled analysis of NCT00000001 and NCT00000002, which enrolled 400 patients.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We considered a pooled analysis of NCT00000001 and NCT00000002 but decided against it.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We considered a pooled analysis of NCT00000001 and NCT00000002, but decided against it.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "A pooled analysis of NCT00000001 and NCT00000002 was considered, then dropped.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "A proposed pooled analysis of NCT00000001 and NCT00000002 is under discussion.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We considered a pooled analysis of NCT00000001 and NCT00000002. "
            "Because of heterogeneity, that pooled analysis was abandoned.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "If outcomes from NCT00000001 and NCT00000002 were pooled, power would increase.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We reported results from two trials. "
            "If outcomes from NCT00000001 and NCT00000002 were pooled, power would increase.",
        ),
    )
    for title, abs_text in non_executed_pooling_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text, title=title)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Paired positive controls: completed / conducted pooling remain eligible pooled_report
    executed_pooling_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "The pooled analysis of NCT00000001 and NCT00000002 was completed and demonstrated improved survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We conducted a pooled analysis of NCT00000001 and NCT00000002 and found improved survival.",
    )
    for abs_text in executed_pooling_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            )

    # Single-NCT abandoned pooling must not classify a primary report as pooled_report
    st_s1, cls_s1, elig_s1, ranked_s1 = _eval_with_ranking(
        "NCT00000001",
        "Trial registration: ClinicalTrials.gov NCT00000001. "
        "The pooled analysis of two phase 3 trials was abandoned because of heterogeneity. "
        "Primary endpoint results for this trial are reported.",
    )
    assert (
        elig_s1 is True
        and st_s1 == "verified_nct_primary"
        and cls_s1 == "primary_report"
        and len(ranked_s1) == 1
    )

    # 2. P1: Scope separate reporting to the named outcome domain rather than applying an
    #    abstract-wide veto; preserve separate safety alongside pooled efficacy while rejecting
    #    same-outcome contradictions and whole-report separate presentation.
    outcome_scoped_positive_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002. "
        "Safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002, "
        "whereas safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002; "
        "safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002, "
        "and safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Although safety results were reported separately by trial, "
        "we pooled efficacy data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled safety data from NCT00000001 and NCT00000002. "
        "Efficacy results were reported separately by trial.",
    )
    for abs_text in outcome_scoped_positive_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            ), f"Expected pooled_report for {nct} on: {abs_text}"

    outcome_scoped_reject_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002. "
        "Efficacy results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002, "
        "whereas efficacy results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled safety data from NCT00000001 and NCT00000002. "
        "Safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002. "
        "The findings are presented separately in this report.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We never pooled efficacy data from NCT00000001 and NCT00000002. "
        "The findings are presented separately in this report.",
    )
    for abs_text in outcome_scoped_reject_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Preserve genuine dual-role contributor separately cited as comparator
    dual_role_abs = (
        "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
        "We pooled efficacy data from NCT00000001 and NCT00000002, "
        "then made a separate comparison with NCT00000001 and NCT00000003."
    )
    for nct, exp_elig, exp_cls in (
        ("NCT00000001", True, "pooled_report"),
        ("NCT00000002", True, "pooled_report"),
        ("NCT00000003", False, "unresolved"),
    ):
        st, cls, elig, ranked = _eval_with_ranking(nct, dual_role_abs)
        assert elig is exp_elig and cls == exp_cls and (bool(ranked) is exp_elig)

    # 3. P0 2: Require treatment to fall within the reported study (exclude explicit post-trial /
    #    after-study-end treatment across leading, trailing, two-sentence, Pattern 2, and shared
    #    non-respectively multi-cohort clauses; preserve genuine in-trial treatment).
    cohort_intro = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
    )
    post_trial_clauses = (
        # Exact P0 2 repro
        "After the trial ended, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        # Trailing qualifiers
        "Cohorts A and B received cisplatin and carboplatin, respectively, after the trial ended.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, after the trial.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, but only after the trial ended.",
        # Bare/alternate post-trial leads and Pattern 2
        "Following the trial, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "Once the trial ended, cohorts A and B received cisplatin and carboplatin, respectively.",
        "During post-trial follow-up, however, cohorts A and B received cisplatin and carboplatin, respectively.",
        "After the trial ended, however, cisplatin and carboplatin were administered to cohorts A and B, respectively.",
        # Two-sentence and non-respectively shared-scope forms
        "After the trial ended, cohort A received cisplatin. After the trial ended, cohort B received carboplatin.",
        "After the trial ended, cohort A received cisplatin and cohort B received carboplatin.",
        "Cohort A received cisplatin and cohort B received carboplatin after the trial ended.",
    )
    for clause in post_trial_clauses:
        abs_body = f"{cohort_intro}{clause} During the trial, both cohorts received oxaliplatin."
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_p is False
                and st_p == "quarantined_unresolved"
                and cls_p == "unresolved"
                and ranked_p == []
            ), f"Expected post-trial rejection for {cond}/{drug} on: {clause}"

        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Paired positive controls: in-trial treatment ("During the trial", "After the trial began")
    # and same drug appearing both post-trial/prior AND affirmatively during the trial.
    for in_trial_body, exp_carbo in (
        (
            "During the trial, however, cohorts A and B received cisplatin and carboplatin, respectively. "
            "During the trial, both cohorts received oxaliplatin.",
            True,
        ),
        (
            "After the trial began, cohorts A and B received cisplatin and carboplatin, respectively. "
            "During the trial, both cohorts received oxaliplatin.",
            True,
        ),
        (
            "Before enrollment, cohorts A and B received cisplatin and carboplatin, respectively. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
        (
            "After the trial ended, however, cohorts A and B received cisplatin and carboplatin, respectively. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
    ):
        abs_ok = cohort_intro + in_trial_body
        st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(
            "NCT00000093", abs_ok, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_c is True
            and st_c == "corroborated_metadata_primary"
            and cls_c == "primary_report"
            and len(ranked_c) == 1
        )
        st_ov, cls_ov, elig_ov, ranked_ov = _eval_with_ranking(
            "NCT00000094", abs_ok, conditions=["Ovarian Carcinoma"], interventions=["Carboplatin"]
        )
        assert elig_ov is exp_carbo and (bool(ranked_ov) is exp_carbo)


def test_seventeenth_pass_prospective_pooling_cross_clause_treatment_and_endpoint_scoping() -> None:
    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        title: str = "Randomized Phase 3 Trial of Study Therapy.",
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, str, str, str]]]:
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="17100001",
            article_title=title,
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
        )
        candidate = {
            "nct_id": nct,
            "pmid": "17100001",
            "result_pmids": ["17100001"],
            "ctgov_start_year": 2019,
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed_map = {
            "17100001": {
                "article_title": title,
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": ["Randomized Controlled Trial"],
                "pub_year": 2025,
            }
        }
        ranked = rank_eligible_result_pmids(candidate, pubmed_map)
        return st, cls, elig, ranked

    # 1. P0 1: Describing a pooling plan or unstarted/prospective analysis must NOT admit pooling,
    #    even with pooling title cues or across semicolon/sentence boundaries.
    prospective_pooling_cases = (
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002 for which enrollment has yet to begin.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002 for which enrollment has yet to begin.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002 that will be performed next year.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002 that will be performed next year.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002; enrollment has yet to begin.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002. Enrollment has yet to begin.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We describe a pooled analysis of NCT00000001 and NCT00000002 awaiting regulatory clearance.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We present a pooled analysis of NCT00000001 and NCT00000002 for which enrollment is still pending.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We present a pooled analysis of NCT00000001 and NCT00000002. "
            "Recruitment is still ongoing and no results are available yet.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Two randomized trials are registered. The pooled analysis will be performed next year.",
        ),
    )
    for title, abs_text in prospective_pooling_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text, title=title)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Paired positive controls: completed / conducted pooling and results-describing pooling stay eligible
    completed_pooling_controls = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We conducted a pooled analysis of NCT00000001 and NCT00000002 and found improved survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "The pooled analysis of NCT00000001 and NCT00000002 was completed and demonstrated improved survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We describe the efficacy results of a pooled analysis of NCT00000001 and NCT00000002.",
    )
    for abs_text in completed_pooling_controls:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            )

    # 2. P1: Compare specific clinical endpoints (including OS/PFS aliases and open-vocabulary
    #    measures) before applying a separate-reporting veto.
    distinct_endpoint_positive_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Progression-free survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "PFS was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002, "
        "whereas progression-free survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002; "
        "progression-free survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival (OS) from NCT00000001 and NCT00000002. "
        "Progression-free survival (PFS) was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival and response rate data from NCT00000001 and NCT00000002. "
        "Progression-free survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002. "
        "Safety results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Secondary endpoints were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled hemoglobin A1c data from NCT00000001 and NCT00000002. "
        "Fasting plasma glucose was reported separately by trial.",
    )
    for abs_text in distinct_endpoint_positive_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            ), f"Expected pooled_report for {nct} on: {abs_text}"

    same_endpoint_contradiction_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "OS was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled OS data from NCT00000001 and NCT00000002. "
        "Overall survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Overall survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002; "
        "OS was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Efficacy results were reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled systolic blood pressure data from NCT00000001 and NCT00000002. "
        "Systolic blood pressure was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "The findings are presented separately in this report.",
    )
    for abs_text in same_endpoint_contradiction_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected contradiction rejection for {nct} on: {abs_text}"

    # Preserve contributor also cited in a separate comparison
    dual_os_abs = (
        "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
        "We pooled overall survival data from NCT00000001 and NCT00000002, "
        "then made a separate comparison with NCT00000001 and NCT00000003."
    )
    for nct, exp_elig, exp_cls in (
        ("NCT00000001", True, "pooled_report"),
        ("NCT00000002", True, "pooled_report"),
        ("NCT00000003", False, "unresolved"),
    ):
        st, cls, elig, ranked = _eval_with_ranking(nct, dual_os_abs)
        assert elig is exp_elig and cls == exp_cls and (bool(ranked) is exp_elig)

    # 3. P0 2: Preserve following cross-clause / cross-sentence qualifiers modifying treatment
    #    timing (semicolon, period, em-dash, parenthetical, leading, trailing, single-cohort,
    #    non-respectively multi-cohort, and explicit re-mention across an intervening sentence).
    cohort_intro = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
    )
    cross_clause_post_trial_bodies = (
        # Exact P0 2 semicolon repro
        "Cohorts A and B received cisplatin and carboplatin, respectively; "
        "these treatments were confined to the period after both cohorts had finished the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        # Period (two-sentence) variant
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "These treatments were confined to the period after both cohorts had finished the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        # Em-dash and parenthetical punctuation variants
        "Cohorts A and B received cisplatin and carboplatin, respectively — "
        "these treatments were confined to the period after both cohorts had finished the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively "
        "(both given only after the trial ended). "
        "During the trial, both cohorts received oxaliplatin.",
        # Leading and trailing positions of the same qualifier
        "Confined to the period after both cohorts had finished the trial, "
        "cohorts A and B received cisplatin and carboplatin, respectively. "
        "During the trial, both cohorts received oxaliplatin.",
        "Confined to the period after both cohorts had finished the trial, "
        "cisplatin and carboplatin were administered to cohorts A and B, respectively. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, "
        "confined to the period after both cohorts had finished the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        # Alternate anaphoric / restrictive forms and non-respectively multi-cohort
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Administration of these agents was restricted to the post-trial period. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively; "
        "neither treatment was administered during the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively; "
        "these treatments were restricted to compassionate access. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohort A received cisplatin and cohort B received carboplatin; "
        "these treatments were confined to the period after both cohorts had finished the trial. "
        "During the trial, both cohorts received oxaliplatin.",
        # Explicit drug re-mention across an intervening sentence
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "During the trial, both cohorts received oxaliplatin. "
        "Cisplatin and carboplatin were confined to the period after both cohorts had finished the trial.",
    )
    for body in cross_clause_post_trial_bodies:
        abs_body = cohort_intro + body
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_p is False
                and st_p == "quarantined_unresolved"
                and cls_p == "unresolved"
                and ranked_p == []
            ), f"Expected post-trial rejection for {cond}/{drug} on: {body}"

        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Single-cohort semicolon variant
    st_sc, cls_sc, elig_sc, ranked_sc = _eval_with_ranking(
        "NCT00000095",
        cohort_intro
        + "Cohort A received cisplatin; this therapy was confined to the period after the trial ended. "
        "During the trial, both cohorts received oxaliplatin.",
        conditions=["Lung Carcinoma"],
        interventions=["Cisplatin"],
    )
    assert elig_sc is False and st_sc == "quarantined_unresolved" and ranked_sc == []

    # Paired positive controls: in-trial semicolon qualifier and same drug as both prior/post-trial
    # exposure AND separate affirmative in-trial assignment.
    for in_trial_body, exp_carbo in (
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively; "
            "these treatments were confined to the active treatment period during the trial. "
            "During the trial, both cohorts received oxaliplatin.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively; "
            "these treatments were confined to the period before enrollment. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively; "
            "these treatments were confined to the period after both cohorts had finished the trial. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
        (
            "During the trial, both cohorts received cisplatin. "
            "Before enrollment, patients had previously received cisplatin.",
            False,
        ),
    ):
        abs_ok = cohort_intro + in_trial_body
        st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(
            "NCT00000093", abs_ok, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_c is True
            and st_c == "corroborated_metadata_primary"
            and cls_c == "primary_report"
            and len(ranked_c) == 1
        )
        st_ov, cls_ov, elig_ov, ranked_ov = _eval_with_ranking(
            "NCT00000094", abs_ok, conditions=["Ovarian Carcinoma"], interventions=["Carboplatin"]
        )
        assert elig_ov is exp_carbo and (bool(ranked_ov) is exp_carbo)


def test_eighteenth_pass_conservative_pooling_exclusion_and_prior_report_scope() -> None:
    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        title: str = "Randomized Phase 3 Trial of Study Therapy.",
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, str, str, str]]]:
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="18100001",
            article_title=title,
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=["Randomized Controlled Trial"],
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
        )
        candidate = {
            "nct_id": nct,
            "pmid": "18100001",
            "result_pmids": ["18100001"],
            "ctgov_start_year": 2019,
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed_map = {
            "18100001": {
                "article_title": title,
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": ["Randomized Controlled Trial"],
                "pub_year": 2025,
            }
        }
        ranked = rank_eligible_result_pmids(candidate, pubmed_map)
        return st, cls, elig, ranked

    # 1. P0 1: Conditional, future-conditional, and unanchored timeless present-tense pooling
    #    must route conservatively to adjudication (and cannot be rescued by title/fallback).
    conditional_pooling_cases = (
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "When data from NCT00000001 and NCT00000002 are pooled, the analysis will have more power.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "When data from NCT00000001 and NCT00000002 are pooled, the analysis will have more power.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Once data from NCT00000001 and NCT00000002 are pooled, the analysis will have greater precision.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "If data from NCT00000001 and NCT00000002 are pooled, the analysis will have more power.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "The analysis will have more power when data from NCT00000001 and NCT00000002 are pooled.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "When data from NCT00000001 and NCT00000002 are pooled, statistical power increases.",
        ),
        (
            "Pooled Analysis of Two Randomized Phase 3 Trials.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Data from NCT00000001 and NCT00000002 are pooled to increase statistical power.",
        ),
        (
            "Randomized Phase 3 Trial of Study Therapy.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We reported results from two trials. "
            "When data from NCT00000001 and NCT00000002 are pooled, the analysis will have more power.",
        ),
    )
    for title, abs_text in conditional_pooling_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text, title=title)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Paired positive controls: completed past-tense pooling and current-report-anchored pooling stay eligible
    completed_controls = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Data from NCT00000001 and NCT00000002 were pooled and demonstrated improved overall survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002 and observed improved survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Here, data from NCT00000001 and NCT00000002 are pooled and show improved survival.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Data from NCT00000001 and NCT00000002 are pooled in this report.",
    )
    for abs_text in completed_controls:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            )

    # 2. P1: Separate reporting attributed to earlier/original trial publications must NOT veto
    #    pooling of the same endpoint in the current report; true current-report contradictions still veto.
    prior_pub_positive_cases = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Overall survival was reported separately in the original trial publications. "
        "We pooled overall survival data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "In each trial's primary publication, overall survival was reported separately. "
        "We pooled overall survival data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Overall survival was previously reported separately for each trial. "
        "In this report, we pooled overall survival data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Although overall survival was reported separately in the original trial publications, "
        "we pooled overall survival data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002; "
        "overall survival was originally reported separately in earlier publications.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Progression-free survival was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002. "
        "Safety results were reported separately by trial.",
    )
    for abs_text in prior_pub_positive_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            ), f"Expected pooled_report for {nct} on: {abs_text}"

    current_report_contradictions = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Overall survival was reported separately in the original trial publications.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Overall survival was reported separately by trial in this report.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "OS was reported separately by trial.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
        "Overall survival was reported separately in the original trial publications "
        "and is also reported separately here.",
    )
    for abs_text in current_report_contradictions:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(nct, abs_text)
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Dual-role contributor separately cited as comparator remains eligible alongside prior-pub note
    dual_prior_abs = (
        "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
        "Overall survival was reported separately in the original trial publications. "
        "We pooled overall survival data from NCT00000001 and NCT00000002, "
        "then made a separate comparison with NCT00000001 and NCT00000003."
    )
    for nct, exp_elig, exp_cls in (
        ("NCT00000001", True, "pooled_report"),
        ("NCT00000002", True, "pooled_report"),
        ("NCT00000003", False, "unresolved"),
    ):
        st, cls, elig, ranked = _eval_with_ranking(nct, dual_prior_abs)
        assert elig is exp_elig and cls == exp_cls and (bool(ranked) is exp_elig)

    # 3. P0 2: Follow-up study-treatment exclusions bind to the preceding assignment across
    #    sentence boundaries, semicolons, commas, em-dashes, parentheses, and exclusive-therapy statements.
    cohort_intro = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
    )
    excluded_tx_bodies = (
        # Exact P0 2 repro
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Neither of these drugs was a study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        # Punctuation variants
        "Cohorts A and B received cisplatin and carboplatin, respectively; "
        "neither of these drugs was a study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, "
        "neither of which was a study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively — "
        "neither of these drugs was a study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively "
        "(neither was a study treatment). "
        "During the trial, both cohorts received oxaliplatin.",
        # Paraphrases of non-study / background / exclusive therapy / explicit drug re-mention
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Neither agent was an investigational agent. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "These drugs were not study treatments. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Both drugs were non-study treatments. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Both agents were background treatments. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Neither of these drugs belongs to the protocol regimen. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Their use predated randomization. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Only oxaliplatin was evaluated as study therapy. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "During the trial, both cohorts received oxaliplatin. "
        "Neither cisplatin nor carboplatin was a study treatment.",
        "Cohort A received cisplatin and cohort B received carboplatin. "
        "Neither of these drugs was a study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
    )
    for body in excluded_tx_bodies:
        abs_body = cohort_intro + body
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_p, cls_p, elig_p, ranked_p = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_p is False
                and st_p == "quarantined_unresolved"
                and cls_p == "unresolved"
                and ranked_p == []
            ), f"Expected exclusion for {cond}/{drug} on: {body}"

        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Paired positive controls: affirmative study-treatment confirmation, negative clinical-outcome
    # statements ("Neither drug improved overall survival"), and prior exposure + in-trial assignment.
    for ok_body, exp_carbo in (
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "Both of these drugs were study treatments. "
            "During the trial, both cohorts received oxaliplatin.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "Neither of these drugs improved overall survival.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "Neither drug was associated with serious toxicity.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "Neither of these prior drugs was a study treatment. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
    ):
        abs_ok = cohort_intro + ok_body
        st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(
            "NCT00000093", abs_ok, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_c is True
            and st_c == "corroborated_metadata_primary"
            and cls_c == "primary_report"
            and len(ranked_c) == 1
        )
        st_ov, cls_ov, elig_ov, ranked_ov = _eval_with_ranking(
            "NCT00000094", abs_ok, conditions=["Ovarian Carcinoma"], interventions=["Carboplatin"]
        )
        assert elig_ov is exp_carbo and (bool(ranked_ov) is exp_carbo)


def test_nineteenth_pass_title_pooling_protocol_exclusions_and_cohort_exclusivity() -> None:
    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        title: str = "Randomized Phase 3 Clinical Trial in Solid Tumors.",
        pub_types: list[str] | None = None,
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, str, str, str]]]:
        pts = pub_types or ["Randomized Controlled Trial", "Clinical Trial, Phase III"]
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="19100001",
            article_title=title,
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=pts,
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
        )
        candidate = {
            "nct_id": nct,
            "pmid": "19100001",
            "result_pmids": ["19100001"],
            "ctgov_start_year": 2019,
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed_map = {
            "19100001": {
                "article_title": title,
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": pts,
                "pub_year": 2025,
            }
        }
        ranked = rank_eligible_result_pmids(candidate, pubmed_map)
        return st, cls, elig, ranked

    # 1. P0 1: Title-only pooling cue vs affirmative abstract pooling & contributor binding
    # Exact P0 1 repro: NCT00000001 stays out of ranking, and NCT00000002 is NOT labeled pooled_report.
    p01_title = "Efficacy across two randomized trials"
    p01_abstract = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "This manuscript analyzes efficacy data exclusively from NCT00000002. "
        "Outcomes for NCT00000001 remain unavailable."
    )
    for nct in ("NCT00000001", "NCT00000002"):
        st, cls, elig, ranked = _eval_with_ranking(
            nct, p01_abstract, title=p01_title, pub_types=["Randomized Controlled Trial"]
        )
        assert cls != "pooled_report"
        assert (
            elig is False
            and st == "quarantined_unresolved"
            and cls == "unresolved"
            and ranked == []
        )

    # Single-dimension variation: remove the contradictory multi-trial title -> NCT00000002 is
    # evaluated cleanly under single-trial rules while NCT00000001 stays excluded.
    st_s1, cls_s1, elig_s1, ranked_s1 = _eval_with_ranking(
        "NCT00000001",
        p01_abstract,
        title="Randomized phase 3 trial of active therapy",
        pub_types=["Randomized Controlled Trial"],
    )
    assert elig_s1 is False and st_s1 == "quarantined_unresolved" and ranked_s1 == []
    st_s2, cls_s2, elig_s2, ranked_s2 = _eval_with_ranking(
        "NCT00000002",
        p01_abstract,
        title="Randomized phase 3 trial of active therapy",
        pub_types=["Randomized Controlled Trial"],
    )
    assert (
        elig_s2 is True
        and st_s2 == "verified_nct_primary"
        and cls_s2 == "primary_report"
        and len(ranked_s2) == 1
    )

    # Paired single-dimension variations: title-only cue (no abstract pooling) & implicit fallback
    # traps route to adjudication; affirmative executed abstract pooling & dual-role contributor pass.
    title_or_implicit_reject_cases = (
        (
            p01_title,
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Efficacy outcomes were evaluated in 400 randomized adults.",
        ),
        (
            p01_title,
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "This paper presents efficacy outcomes from NCT00000002 alone; "
            "data from NCT00000001 are pending.",
        ),
        (
            p01_title,
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We pooled efficacy data across both trials. "
            "This manuscript analyzes efficacy data from NCT00000002.",
        ),
        (
            p01_title,
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Both trials enrolled adults with lung cancer. "
            "NCT00000001 remains ongoing without results.",
        ),
        (
            p01_title,
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "Both trials enrolled adults with lung cancer, and NCT00000001 is still recruiting.",
        ),
    )
    for title, abs_text in title_or_implicit_reject_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(
                nct, abs_text, title=title, pub_types=["Randomized Controlled Trial"]
            )
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected rejection for {nct} on: {abs_text}"

    # Paired genuine pooling positives (explicit NCT binding and clean implicit fallback)
    for abs_ok in (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data from NCT00000001 and NCT00000002.",
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled efficacy data across both trials.",
    ):
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(
                nct, abs_ok, title=p01_title, pub_types=["Randomized Controlled Trial"]
            )
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            )

    # Preserve genuine dual-role contributor separately cited as comparator + ordinary single trial
    dual_role_abs = (
        "Trial registration: ClinicalTrials.gov NCT00000001, NCT00000002, and NCT00000003. "
        "We pooled efficacy data from NCT00000001 and NCT00000002, "
        "then compared pooled outcomes with NCT00000001 and NCT00000003."
    )
    for nct, exp_elig, exp_cls in (
        ("NCT00000001", True, "pooled_report"),
        ("NCT00000002", True, "pooled_report"),
        ("NCT00000003", False, "unresolved"),
    ):
        st, cls, elig, ranked = _eval_with_ranking(
            nct, dual_role_abs, title=p01_title, pub_types=["Randomized Controlled Trial"]
        )
        assert elig is exp_elig and cls == exp_cls and (bool(ranked) is exp_elig)

    st_ord, cls_ord, elig_ord, ranked_ord = _eval_with_ranking(
        "NCT00000002",
        "Trial registration: ClinicalTrials.gov NCT00000002. "
        "Primary efficacy outcomes showed improved progression-free survival.",
        title="Randomized phase 3 trial of active therapy",
        pub_types=["Randomized Controlled Trial"],
    )
    assert (
        elig_ord is True
        and st_ord == "verified_nct_primary"
        and cls_ord == "primary_report"
        and len(ranked_ord) == 1
    )

    # 2. P0 2: Bind explicit protocol exclusions (including object-position "either drug"),
    #    unresolved study-period scope, and whole-study "Oxaliplatin was the only study treatment"
    #    before accepting assignments as study-treatment evidence.
    cohort_intro = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
    )
    p02_reject_bodies = (
        # Exact P0 2 repro
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        # Exact P0 2 adjacent whole-study exclusivity repro
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Oxaliplatin was the only study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        # Two-sentence split, intervening sentence, punctuation variants, and active/unresolved forms
        "Cohort A received cisplatin. Cohort B received carboplatin. "
        "The protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Patients were followed for 12 months. "
        "The protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively "
        "(the protocol did not include either drug). "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively, "
        "although the protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively — "
        "the protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The study excluded both drugs. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "We did not evaluate either agent in this trial. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "No protocol arm included either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Their timing relative to the trial was not specified. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The protocol included only oxaliplatin. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Across the entire trial, oxaliplatin was the only study treatment. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "For both cohorts, the only study treatment was oxaliplatin. "
        "During the trial, both cohorts received oxaliplatin.",
    )
    for body in p02_reject_bodies:
        abs_body = cohort_intro + body
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_r, cls_r, elig_r, ranked_r = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_r is False
                and st_r == "quarantined_unresolved"
                and cls_r == "unresolved"
                and ranked_r == []
            ), f"Expected exclusion for {cond}/{drug} on: {body}"

        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Paired positive controls: affirmative protocol inclusion, unrelated exclusion (placebo),
    # and prior-exposure exclusion paired with separate in-trial assignment of cisplatin.
    for ok_body, exp_carbo in (
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "The protocol included both drugs.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "The protocol did not include placebo.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "The protocol did not include either prior drug. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
    ):
        abs_ok = cohort_intro + ok_body
        st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(
            "NCT00000093", abs_ok, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_c is True
            and st_c == "corroborated_metadata_primary"
            and cls_c == "primary_report"
            and len(ranked_c) == 1
        )
        st_ov, cls_ov, elig_ov, ranked_ov = _eval_with_ranking(
            "NCT00000094", abs_ok, conditions=["Ovarian Carcinoma"], interventions=["Carboplatin"]
        )
        assert elig_ov is exp_carbo and (bool(ranked_ov) is exp_carbo)

    # 3. P1 regression: restrict "only study treatment" to the cohort (or population) it describes
    #    while preserving whole-study restrictions when report-wide scope is stated.
    cohort_scoped_exclusivity_bodies = (
        # Exact P1 repro
        "Cohort A received cisplatin during the trial. "
        "For cohort B, the only study treatment was carboplatin.",
        # Predicate-nominative & preposition-order paraphrases
        "Cohort A received cisplatin during the trial. "
        "For cohort B, carboplatin was the only study treatment.",
        "Cohort A received cisplatin during the trial. "
        "Carboplatin was the only study treatment in cohort B.",
        "Cohort A received cisplatin during the trial. "
        "The only study treatment for cohort B was carboplatin.",
        # Disease-scoped restriction
        "Cohort A received cisplatin during the trial. "
        "For ovarian carcinoma, the only study treatment was carboplatin.",
    )
    for body in cohort_scoped_exclusivity_bodies:
        abs_body = cohort_intro + body
        # Both valid cohort-treatment pairs remain eligible
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_ok, cls_ok, elig_ok, ranked_ok = _eval_with_ranking(
                "NCT00000095", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_ok is True
                and st_ok == "corroborated_metadata_primary"
                and cls_ok == "primary_report"
                and len(ranked_ok) == 1
            ), f"Expected eligible {cond}/{drug} on: {body}"
        # Both crossed cohort-treatment pairs are rejected
        for cond, drug in (
            ("Lung Carcinoma", "Carboplatin"),
            ("Ovarian Carcinoma", "Cisplatin"),
        ):
            st_x, cls_x, elig_x, ranked_x = _eval_with_ranking(
                "NCT00000096", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_x is False
                and st_x == "quarantined_unresolved"
                and cls_x == "unresolved"
                and ranked_x == []
            ), f"Expected crossed rejection for {cond}/{drug} on: {body}"

    # Cohort B's exclusivity still blocks another unqualified drug in Cohort B without harming Cohort A
    override_abs = (
        cohort_intro
        + "Cohorts A and B received cisplatin and paclitaxel, respectively. "
        + "For cohort B, the only study treatment was carboplatin."
    )
    for cond, drug, exp_ok in (
        ("Lung Carcinoma", "Cisplatin", True),
        ("Ovarian Carcinoma", "Carboplatin", True),
        ("Ovarian Carcinoma", "Paclitaxel", False),
        ("Lung Carcinoma", "Carboplatin", False),
    ):
        st_o, cls_o, elig_o, ranked_o = _eval_with_ranking(
            "NCT00000097", override_abs, conditions=[cond], interventions=[drug]
        )
        assert elig_o is exp_ok and (bool(ranked_o) is exp_ok)


def test_twentieth_pass_pooling_contradictions_and_adverb_protocol_exclusions() -> None:
    def _eval_with_ranking(
        nct: str,
        abs_text: str,
        *,
        title: str = "Randomized Phase 3 Clinical Trial in Solid Tumors.",
        pub_types: list[str] | None = None,
        conditions: list[str] | None = None,
        interventions: list[str] | None = None,
    ) -> tuple[str, str, bool, list[tuple[int, str, str, str, str]]]:
        pts = pub_types or ["Randomized Controlled Trial", "Clinical Trial, Phase III"]
        st, cls, elig, _ = classify_linkage_automated(
            target_nct_id=nct,
            pmid="20100001",
            article_title=title,
            abstract_text=abs_text,
            pubmed_databank_ncts=[],
            pubmed_publication_types=pts,
            ctgov_start_year=2019,
            pub_year=2025,
            ctgov_conditions=conditions,
            ctgov_interventions=interventions,
        )
        candidate = {
            "nct_id": nct,
            "pmid": "20100001",
            "result_pmids": ["20100001"],
            "ctgov_start_year": 2019,
            "conditions": conditions or [],
            "interventions": interventions or [],
        }
        pubmed_map = {
            "20100001": {
                "article_title": title,
                "abstract_text": abs_text,
                "pubmed_databank_ncts": [],
                "pubmed_publication_types": pts,
                "pub_year": 2025,
            }
        }
        ranked = rank_eligible_result_pmids(candidate, pubmed_map)
        return st, cls, elig, ranked

    # 1. P0 1: Resolve direct same-analysis / same-endpoint non-contribution contradictions
    #    before explicit binding, implicit fallback, or title cues can authorize a pooled join.
    base_pool = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "We pooled overall survival data from NCT00000001 and NCT00000002. "
    )
    contradictory_pooling_cases = (
        # Exact P0 1 repro
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool
            + "None of the participants in NCT00000001 contributed any outcomes to this analysis.",
        ),
        # Same-endpoint, same-domain, passive, possessive, pre-modifier, never, and adverb forms
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "No patients in NCT00000001 contributed OS data to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool
            + "Zero subjects enrolled in NCT00000001 supplied efficacy outcomes to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "No patients from NCT00000001 were included in the pooled analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool
            + "None of NCT00000001's participants contributed any outcomes to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool
            + "Neither participants nor data from NCT00000001 contributed to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "No NCT00000001 participants contributed any outcomes to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "Outcomes from NCT00000001 were never included in this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "NCT00000001 never contributed any outcomes to this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "We never included outcomes from NCT00000001 in this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "NCT00000001 was expressly excluded from this analysis.",
        ),
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            base_pool + "None of the participants in NCT00000001 were evaluable for this analysis.",
        ),
        # Implicit fallback and title-cue paths must enforce the same contradiction rule
        (
            "Randomized Phase 3 Clinical Trial in Solid Tumors.",
            "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
            "We pooled overall survival data across both trials. "
            "None of the participants in NCT00000001 contributed any outcomes to this analysis.",
        ),
        (
            "Pooled overall survival across two randomized trials",
            base_pool
            + "None of the participants in NCT00000001 contributed any outcomes to this analysis.",
        ),
    )
    for title, abs_text in contradictory_pooling_cases:
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(
                nct, abs_text, title=title, pub_types=["Randomized Controlled Trial"]
            )
            assert (
                elig is False
                and st == "quarantined_unresolved"
                and cls == "unresolved"
                and ranked == []
            ), f"Expected adjudication for {nct} on: {abs_text}"

    # Single-trial evaluation when NO pooling is claimed: NCT00000001 excluded, NCT00000002 primary
    single_no_pool_abs = (
        "Trial registration: ClinicalTrials.gov NCT00000001 and NCT00000002. "
        "Overall survival results for NCT00000002 are reported here. "
        "None of the participants in NCT00000001 contributed any outcomes to this analysis."
    )
    st_ex, cls_ex, elig_ex, ranked_ex = _eval_with_ranking(
        "NCT00000001", single_no_pool_abs, pub_types=["Randomized Controlled Trial"]
    )
    assert elig_ex is False and st_ex == "quarantined_unresolved" and ranked_ex == []
    st_ok, cls_ok, elig_ok, ranked_ok = _eval_with_ranking(
        "NCT00000002", single_no_pool_abs, pub_types=["Randomized Controlled Trial"]
    )
    assert (
        elig_ok is True
        and st_ok == "verified_nct_primary"
        and cls_ok == "primary_report"
        and len(ranked_ok) == 1
    )

    # Paired genuine pooling positives: separate analysis, distinct endpoint, distinct domain,
    # earlier publication, or non-denying comparison preserve pooled_report for both trials.
    non_contradictory_pooling_tails = (
        "None of the participants in NCT00000001 contributed outcomes to a separate biomarker substudy.",
        "None of the participants in NCT00000001 contributed quality-of-life outcomes to this analysis.",
        "None of the participants in NCT00000001 contributed progression-free survival data to this analysis.",
        "None of the participants in NCT00000001 contributed safety data to this analysis.",
        "None of the participants in NCT00000001 contributed outcomes to an earlier interim publication.",
        "Compared with NCT00000001, NCT00000002 had longer median follow-up.",
    )
    for tail in non_contradictory_pooling_tails:
        abs_ok = base_pool + tail
        for nct in ("NCT00000001", "NCT00000002"):
            st, cls, elig, ranked = _eval_with_ranking(
                nct, abs_ok, pub_types=["Randomized Controlled Trial"]
            )
            assert (
                elig is True
                and st == "verified_nct_pooled_or_substudy"
                and cls == "pooled_report"
                and len(ranked) == 1
            ), f"Expected preserved pooled_report for {nct} on: {tail}"

    # 2. P0 2: Bind protocol exclusions across intervening adverbs, protocol prepositions,
    #    and leading prepositional inversions while preserving genuine in-study assignments
    #    and cohort-specific scoping.
    cohort_intro = (
        "This randomized phase 3 trial enrolled 240 adults over 18 months. "
        "We enrolled lung carcinoma in cohort A and ovarian carcinoma in cohort B. "
    )
    p02_excl_bodies = (
        # Exact P0 2 repro
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The study protocol expressly excluded both drugs. "
        "During the trial, both cohorts received oxaliplatin.",
        # Audit-noted variant
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Neither agent was administered under the protocol. "
        "During the trial, both cohorts received oxaliplatin.",
        # Already-fixed Pass 19 variant preserved
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The protocol did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        # Structural paraphrases (adverbs, never+past, per protocol, passive, leading prep, assigned therapy)
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The study protocol never included either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The study protocol did not expressly include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "The trial protocol explicitly prohibited both agents. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Our protocol had strictly barred both treatments. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Neither drug was ever given per protocol. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Both drugs were expressly excluded by the protocol. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Under the protocol, neither agent was administered. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Per the study protocol, both drugs were excluded. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Protocol-assigned therapy expressly excluded both drugs. "
        "During the trial, both cohorts received oxaliplatin.",
        "Cohorts A and B received cisplatin and carboplatin, respectively. "
        "Assigned study therapy did not include either drug. "
        "During the trial, both cohorts received oxaliplatin.",
    )
    for body in p02_excl_bodies:
        abs_body = cohort_intro + body
        for cond, drug in (
            ("Lung Carcinoma", "Cisplatin"),
            ("Ovarian Carcinoma", "Carboplatin"),
        ):
            st_r, cls_r, elig_r, ranked_r = _eval_with_ranking(
                "NCT00000091", abs_body, conditions=[cond], interventions=[drug]
            )
            assert (
                elig_r is False
                and st_r == "quarantined_unresolved"
                and cls_r == "unresolved"
                and ranked_r == []
            ), f"Expected exclusion for {cond}/{drug} on: {body}"

        st_ox, cls_ox, elig_ox, ranked_ox = _eval_with_ranking(
            "NCT00000092", abs_body, conditions=["Lung Carcinoma"], interventions=["Oxaliplatin"]
        )
        assert (
            elig_ox is True
            and st_ox == "corroborated_metadata_primary"
            and cls_ox == "primary_report"
            and len(ranked_ox) == 1
        )

    # Paired positive controls: affirmative protocol inclusion, prior exclusion + separate in-study
    # assignment, and cohort-B-only or single-drug-only exclusion not suppressing Cohort A.
    for ok_body, exp_carbo in (
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "The study protocol expressly included both drugs.",
            True,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "The study protocol expressly excluded both prior drugs. "
            "During the trial, both cohorts received cisplatin.",
            False,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "For cohort B, the study protocol expressly excluded carboplatin.",
            False,
        ),
        (
            "Cohorts A and B received cisplatin and carboplatin, respectively. "
            "Carboplatin was not administered under the protocol.",
            False,
        ),
        (
            "Cohort A received cisplatin during the trial. "
            "For cohort B, the only study treatment was carboplatin.",
            True,
        ),
    ):
        abs_ok = cohort_intro + ok_body
        st_c, cls_c, elig_c, ranked_c = _eval_with_ranking(
            "NCT00000093", abs_ok, conditions=["Lung Carcinoma"], interventions=["Cisplatin"]
        )
        assert (
            elig_c is True
            and st_c == "corroborated_metadata_primary"
            and cls_c == "primary_report"
            and len(ranked_c) == 1
        ), f"Expected Cohort A Lung/Cisplatin eligible on: {ok_body}"
        st_ov, cls_ov, elig_ov, ranked_ov = _eval_with_ranking(
            "NCT00000094", abs_ok, conditions=["Ovarian Carcinoma"], interventions=["Carboplatin"]
        )
        assert elig_ov is exp_carbo and (bool(ranked_ov) is exp_carbo)


def test_fail_closed_live_bytes_title_tamper_duplicates_and_gold_uniqueness() -> None:
    # 1. Missing adjudication quarantines NCT02553915
    bad_trial = _make_trial(
        "NCT02553915",
        "25272149",
        "Trial registration: ClinicalTrials.gov NCT00517036. " * 20,
    )
    eligible, excluded = filter_eligible_trials([bad_trial], [])
    assert eligible == [] and len(excluded) == 1
    assert "Missing linkage adjudication" in excluded[0].reason

    # 2. Stale PMID adjudication rejected for NCT00205179 / 26401779
    replaced_trial = _make_trial(
        "NCT00205179",
        "26401779",
        "Of the sixty-five participants enrolled in Alzheimer's disease, two groups received soy isoflavones or placebo. "
        * 6,
        title="Cognitive Effects of Soy Isoflavones in Alzheimer's Disease",
    )
    valid_adj = TrialLinkageRecord(
        nct_id="NCT00205179",
        pmid="26401779",
        abstract_sha256=compute_abstract_sha256(replaced_trial.abstract_text),
        article_title_sha256=compute_title_sha256(replaced_trial.article_title),
        linkage_status="corroborated_metadata_primary",
        article_class="primary_report",
        eligible_for_silver=True,
        eligible_for_gold=True,
        reason="Exact match.",
    )
    stale_pmid = valid_adj.model_copy(update={"pmid": "19054783"})
    eligible, excluded = filter_eligible_trials([replaced_trial], [stale_pmid])
    assert eligible == [] and "19054783" in excluded[0].reason

    # 3. P0 #2 regression: in-memory abstract tampering while keeping stored abstract_sha256 fails closed!
    tampered_abs = replaced_trial.model_copy(
        update={"abstract_text": "Tampered abstract text with old stored hash! " * 10}
    )
    assert tampered_abs.abstract_sha256 == valid_adj.abstract_sha256  # Old hash preserved
    eligible, excluded = filter_eligible_trials([tampered_abs], [valid_adj])
    assert eligible == [] and "live abstract_text bytes" in excluded[0].reason

    pred_orig = run_regex_baseline([replaced_trial])[0]
    assert prediction_matches_trial(pred_orig, replaced_trial, require_digest=True) is True
    assert prediction_matches_trial(pred_orig, tampered_abs, require_digest=True) is False

    # 4. P0 #2 regression: title-only change fails closed in BOTH linkage and prediction_matches_trial!
    tampered_title = replaced_trial.model_copy(
        update={"article_title": "Modified Title Only — Prompt Changed"}
    )
    eligible, excluded = filter_eligible_trials([tampered_title], [valid_adj])
    assert eligible == [] and "article_title_sha256" in excluded[0].reason
    assert pred_orig.input_sha256 == compute_input_sha256(replaced_trial, "rules-v1")
    assert prediction_matches_trial(pred_orig, tampered_title, require_digest=True) is False

    # 5. Duplicate adjudications fail closed
    eligible, excluded = filter_eligible_trials([replaced_trial], [valid_adj, valid_adj])
    assert eligible == [] and "Duplicate" in excluded[0].reason

    # 6. Independent eligible_for_silver vs eligible_for_gold + unique digest-bound gold audits
    silver_only = valid_adj.model_copy(
        update={"eligible_for_silver": True, "eligible_for_gold": False}
    )
    assert len(filter_eligible_trials([replaced_trial], [silver_only])[0]) == 1
    assert filter_eligible_gold_audits(
        [replaced_trial], [_make_gold(replaced_trial)], [silver_only]
    ) == ([], [])

    # Duplicate gold audits fail closed
    g = _make_gold(replaced_trial)
    assert filter_eligible_gold_audits([replaced_trial], [g, g], [valid_adj]) == ([], [])
    # Missing or stale title/abstract digest on gold audit fails closed
    assert filter_eligible_gold_audits(
        [replaced_trial], [g.model_copy(update={"abstract_sha256": None})], [valid_adj]
    ) == ([], [])
    assert filter_eligible_gold_audits(
        [replaced_trial], [g.model_copy(update={"article_title_sha256": None})], [valid_adj]
    ) == ([], [])


def test_pinned_adjudication_quarantines_bad_joins_and_reclassifies_extensions() -> None:
    adj_list = load_linkage_adjudications(DATA_DIR / "linkage_adjudication_200.jsonl")
    assert len(adj_list) == 200
    adjs = {r.nct_id: r for r in adj_list}

    for bad_nct in (
        "NCT02553915",
        "NCT03213834",
        "NCT02739542",
        "NCT00746811",
        "NCT00777491",
        "NCT02589977",
        "NCT00865969",
        "NCT01158820",
        "NCT04182880",
        "NCT05740332",
    ):
        assert adjs[bad_nct].eligible_for_silver is False
        assert adjs[bad_nct].eligible_for_gold is False

    # Third-pass P0 #1 reclassifications and retention + fourth-pass P0 #1 NCT00834093 pooled reclassification
    for ext_nct in ("NCT00863681", "NCT03221426", "NCT05549726", "NCT00512135"):
        assert adjs[ext_nct].article_class == "substudy_or_extension"
        assert adjs[ext_nct].eligible_for_silver is True
    assert adjs["NCT01107717"].article_class == "primary_report"
    assert (
        adjs["NCT00834093"].linkage_status == "corroborated_metadata_pooled_or_substudy"
        and adjs["NCT00834093"].article_class == "pooled_report"
        and adjs["NCT00834093"].eligible_for_silver is True
    )

    # Six verified replacements
    assert (
        adjs["NCT01653587"].pmid == "27514319"
        and adjs["NCT01653587"].replaced_from_pmid == "24345099"
    )
    assert (
        adjs["NCT03015220"].pmid == "32333876"
        and adjs["NCT03015220"].replaced_from_pmid == "33460016"
    )
    assert adjs["NCT04343261"].abstract_mentioned_ncts == ["NCT04343261"]

    excluded = json.loads((DATA_DIR / "excluded_trials.json").read_text(encoding="utf-8"))
    assert excluded["raw_cohort_n"] == 200
    assert excluded["eligible_cohort_n"] == 182
    assert excluded["excluded_n"] == 18
    assert excluded["pending_replacement_candidates"] == []


def test_evaluator_never_reuses_prediction_from_different_pmid_or_missing_replacement_digest() -> (
    None
):
    trial = _make_trial(
        "NCT00205179",
        "26401779",
        "Of the sixty-five participants enrolled, two treatment groups received soy isoflavones or placebo. "
        * 6,
    )
    stale_pmid_pred = run_regex_baseline([trial.model_copy(update={"pmid": "19054783"})])[0]
    res = evaluate_against_silver([trial], [stale_pmid_pred])
    assert res["n_matched_predictions"] == 0 and res["n_missing_predictions"] == 1

    pred_missing_digest = run_regex_baseline([trial])[0].model_copy(
        update={"abstract_sha256": None, "input_sha256": None}
    )
    res_missing = evaluate_against_silver(
        [trial], [pred_missing_digest], require_digest_ncts={"NCT00205179"}
    )
    assert res_missing["n_matched_predictions"] == 0 and res_missing["n_missing_predictions"] == 1
    assert extract_nct_ids("NCT00106171 and nct00106171") == ["NCT00106171"]
