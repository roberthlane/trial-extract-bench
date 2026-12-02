# Dataset Provenance & Rights Notice

## 1. Public Data Sources

Benchmark metadata and abstracts were fetched from two public federal biomedical APIs:
- **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies`)
- **NCBI PubMed E-utilities** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi`)

## 2. Snapshot & Linkage Adjudication Summary

- **Raw Fetched Snapshot (`data/silver_trials_200.jsonl`):** `200` completed interventional Phase 2–4 trials with posted results (`results:with`), `ACTUAL` enrollment, and 1–2 `RESULT` PMIDs (`SHA-256: b246e80a9c3d380e...`, seed `20261201`).
- **Explicit Trial–Article Linkage Audit (`data/linkage_adjudication_200.jsonl`):** Every `(nct_id, pmid)` pair was verified against PubMed XML `<DataBankList>` ClinicalTrials.gov accessions, `<PublicationTypeList>`, abstract NCT mentions, ClinicalTrials.gov start year, and title/intervention/population alignment:
  - **Quarantined & Excluded (`19` trials; logged in `data/excluded_trials.json`):**
    - `5` conflicting-trial joins (`NCT00746811`, `NCT02553915`, `NCT02589977`, `NCT03213834`, `NCT00205179`)
    - `14` background/non-trial citations (`Review`, `Meta-Analysis`, `Guideline`, pre-start publications, observational/methods/assay/literature citations)
  - **Eligible Linked Cohort (`181` trials, `1,041` evaluatable silver slots):**
    - `159` primary single-trial reports (`91` NCT-verified via PubMed DataBank/abstract + `68` metadata-corroborated post-start trial reports)
    - `13` pooled multi-trial reports
    - `9` substudies / extensions
  - **Pending Replacement Candidates (`4` trials):** `NCT00205179` (`PMID 26401779`), `NCT01672892` (`PMID 29989857`), `NCT03519412` (`PMID 35522273`), and `NCT04343261` (`PMID 32951151`) have candidate primary PMIDs without pinned LLM predictions and are **not** scored against predictions from other abstracts.
- **Eligible AI-Assisted Reference Audit (`data/gold_audit_40.jsonl`, `codebook-v2`):**
  - `40` stratified trials queued (`data/gold_audit_queue_40.jsonl`) → `5` quarantined bad joins excluded → **`35` eligible audited trials** (`210` slots: `157` stated [100% exact-substring verified], `36` unreported, `17` ambiguous excluded from strict scoring; `30/210 = 14.3%` registry–abstract drift). See `docs/AUDIT_CODEBOOK.md`.

## 3. Software License vs. Biomedical Abstract Redistribution Rights

- **Software & Evaluation Code (`MIT License`):** All Python source code, tests, schemas, and evaluation scripts in this repository are licensed under the MIT License (`LICENSE`).
- **ClinicalTrials.gov Structured Registry Metadata:** Prepared by U.S. Government / NIH / NLM systems and public-domain registry submissions (17 U.S.C. § 105 applies to U.S. Government works).
- **PubMed Abstracts (Separate Copyright Notice):** PubMed bibliographic identifiers (`PMID`, `NCTId`, journal, year) are public NLM metadata, whereas **publisher-authored PubMed abstract prose** may remain subject to individual journal/publisher copyright and NLM E-utilities redistribution terms. The MIT software license does **not** grant copyright rights over third-party publisher abstract text. Downstream redistributors requiring strict publisher-text separation should distribute only `(nct_id, pmid, abstract_sha256)` manifests and hydrate abstracts directly via NCBI E-utilities at runtime.
