# Dataset Provenance & Third-Party Rights Notice

## 1. Public Biomedical Data Sources

Benchmark metadata and abstracts were fetched from two public biomedical APIs:
- **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies`)
- **NCBI PubMed E-utilities** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi`)

## 2. Snapshot, Integrity Hashes & Linkage Adjudication Summary

- **Pinned Snapshot (`data/silver_trials_200.jsonl`):** `200` completed interventional Phase 2–4 trials with posted results (`results:with`), `ACTUAL` enrollment, and 1–2 linked `RESULT` PMIDs (seed `20261201`). Six invalid, protocol, or secondary-substudy joins (`NCT00205179`, `NCT01653587`, `NCT01672892`, `NCT03015220`, `NCT03519412`, `NCT04343261`) were replaced with verified CT.gov `RESULT` trial reports and freshly evaluated across all 6 models with verified `(nct_id, pmid, abstract_sha256)` lineage.
- **File Integrity (`SHA-256`):**
  - `data/silver_trials_200.jsonl`: `c89de9d747dd349c239e17f281b7df228213a0aee554ece0e52b0cc79aaef26c`
  - `data/gold_audit_queue_40.jsonl`: `be0bb083d0475bc1aad42aed4c6dd502614b414ac207482ca62509bfe8f8e779`
  - `data/linkage_adjudication_200.jsonl`: `68a1e9564cd13b9f65de57a822a8c01044bca3c15d6b351e950e4e2a557e43d0`
  - `data/gold_audit_40.jsonl`: `5d2941e5a6695f6f3fbc95fbebb51c78bdd4b34729544360a83b40740570d697`
- **Fail-Closed Trial–Article Linkage Audit (`data/linkage_adjudication_200.jsonl`):** Every `(nct_id, pmid, abstract_sha256)` tuple is adjudicated for both **study identity** and **publication role** against PubMed XML `<DataBankList>` accessions, `<PublicationTypeList>`, abstract NCT mentions, ClinicalTrials.gov start/primary-completion dates, enrollment/arms, and full abstracts:
  - **Quarantined & Excluded (`18` trials; logged in `data/excluded_trials.json`):**
    - `5` conflicting-trial joins (`NCT00746811`, `NCT00777491`, `NCT02553915`, `NCT02589977`, `NCT03213834`)
    - `13` background/non-trial citations (`Review`, `Guideline`, pre-start publications, observational/methods/assay/literature citations)
  - **Eligible Linked Cohort (`182` trials, `1,047` evaluatable silver slots):**
    - `149` primary single-trial reports (`84` NCT-verified via PubMed DataBank/abstract + `65` metadata-corroborated post-start trial reports; `860` silver slots)
    - `14` pooled multi-trial reports (`81` silver slots)
    - `19` substudies, interim analyses, or long-term extensions (`106` silver slots)
  - **Pending Replacement Candidates (`0`):** All verified CT.gov `RESULT` primary replacements have been hydrated and freshly evaluated across all 6 models (`NCT01653587` protocol `PMID 24345099` → primary `PMID 27514319`; `NCT03015220` QoL substudy `PMID 33460016` → primary `PMID 32333876`). For `NCT01525901` (`PMID 25685306`, sole CT.gov `RESULT` pilot cohort), CT.gov `DERIVED` reference `PMID 35395866` (2022 Research `Letter` pooling 10 new participants with the 2014 pilot) was reviewed and declined as a replacement.
- **Eligible AI-Assisted Reference Audit (`data/gold_audit_40.jsonl`, `codebook-v2`):**
  - `40` stratified trials queued (`data/gold_audit_queue_40.jsonl`) → `4` quarantined bad joins excluded → **`36` eligible audited trials** (`216` slots: `156` stated [100% exact-substring verified], `40` unreported, `20` ambiguous excluded from strict scoring; `27/156 = 17.3%` strict stated registry–abstract disagreements, `27/216 = 12.5%` of all audited slots). See `docs/AUDIT_CODEBOOK.md`.

## 3. Software License vs. Third-Party Data & Abstract Rights

- **Software & Evaluation Code (`MIT License`):** All Python source code, tests, schemas, evaluation harness logic, and original benchmark metadata annotations in this repository are licensed under the MIT License ([LICENSE](../LICENSE)). The MIT license does **not** grant copyright or redistribution rights over third-party registry text or publisher-copyrighted abstracts.
- **ClinicalTrials.gov Records (`Terms & Conditions`):** ClinicalTrials.gov data are made publicly available by the U.S. National Library of Medicine (NLM/NIH) subject to the [ClinicalTrials.gov Terms and Conditions](https://clinicaltrials.gov/about-site/terms-conditions). Study records are submitted by third-party sponsors and investigators; they are **not** uniformly U.S. Government works in the public domain, and users must comply with ClinicalTrials.gov attribution, accuracy, and disclaimer terms.
- **PubMed Abstracts (Third-Party Publisher Copyright):** PubMed bibliographic identifiers (`PMID`, `NCTId`, journal, year) are NLM bibliographic metadata, whereas **publisher-authored PubMed abstract prose** remains subject to individual journal/publisher copyright and NLM/NCBI E-utilities terms of use.

## 4. Inventory of Abstract Prose Locations (For Policy Review)

No abstract text has been removed or rewritten pending maintainer redistribution-policy sign-off. Abstract prose or verbatim excerpts currently appear in the following locations:

| Location | Content | Volume | In Published History? |
| :--- | :--- | :--- | :---: |
| `data/silver_trials_200.jsonl` | Full PubMed abstract text + structured sections (`200` trials) | `414,262` chars (`1.00 MB`) | Yes (`origin/main` @ `96a1462`) |
| `data/gold_audit_queue_40.jsonl` | Full PubMed abstract text for the 40-trial audit queue | `82,965` chars (`201 KB`) | Yes (`origin/main` @ `96a1462`) |
| `data/gold_audit_40.jsonl` | Verbatim field-level `evidence_quote` snippets (`36` trials) | `176` quotes (`11,096` chars) | Yes (`origin/main` @ `96a1462`) |
| `artifacts/*_predictions.jsonl` (6 files) | Extracted per-field `quote` snippets + `raw_response` JSON payloads (`1,200` rows) | `5,116` quotes (`227,759` chars) + `1,200` raw payloads | Yes (`origin/main` @ `96a1462`) |
| `artifacts/benchmark_summary.json` | `12` inspectable case `abstract_excerpt` fields (truncated ≤480 chars) | `5,796` chars | Yes (`origin/main` @ `96a1462`) |
| Companion portfolio (`sorta-cat-portfolio`) | `src/data/trial-extract-bench.json` (synced `12` `abstract_excerpt` fields, compiled into `/demos/trial-extract-bench`) | `5,796` chars | Yes (`origin/main` @ `25a03bd`) |
