# Dataset Provenance & Third-Party Rights Notice

## 1. Public Biomedical Data Sources

Benchmark metadata and abstracts were fetched from two public biomedical APIs:
- **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies`)
- **NCBI PubMed E-utilities** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi`)

## 2. Snapshot, Integrity Hashes & Linkage Adjudication Summary

- **Pinned Manifest (`data/silver_manifest_200.jsonl` & `data/gold_audit_queue_manifest_40.jsonl`):** `200` completed interventional Phase 2–4 trials with posted results (`results:with`), `ACTUAL` enrollment, and an explicit intake cap of **1–2 unique linked `RESULT` PMIDs** (seed `20261201`). Intake deduplicates strictly by `nct_id`, evaluates all available `RESULT` PMIDs per admitted trial, and resolves PMID collisions deterministically via eligible alternates. Committed manifests contain **zero publisher abstract prose**; running `uv run trial-extract-bench hydrate` fetches the 200 PubMed abstracts locally from NCBI E-utilities into gitignored `data/silver_trials_200.jsonl` and `data/gold_audit_queue_40.jsonl` and verifies exact live `abstract_sha256` and `article_title_sha256` parity for every record.
- **Verified Replacements & Output Quality (`6` replaced trials × `6` models = `36` rows):** Six invalid, protocol, or secondary-substudy joins (`NCT00205179`, `NCT01653587`, `NCT01672892`, `NCT03015220`, `NCT03519412`, `NCT04343261`) were replaced with verified CT.gov `RESULT` trial reports and evaluated without reusing outputs from other abstracts:
  - **Input lineage & legacy snapshot boundary:** `36/36` replacement rows match live `(nct_id, pmid, abstract_sha256)` bytes (`NCT00205179`, `NCT01672892`, `NCT03519412`, `NCT04343261` had `abstract_sha256` and `cost_source` recorded after quote verification in commit `e1c9348`; `NCT01653587` and `NCT03015220` recorded both live at runtime). All new runs additionally stamp versioned complete-input `input_sha256` (`input-v1`, covering live title, abstract, system prompt, serialized user prompt, and `prompt_version`). Pre-`input-v1` historical predictions are preserved unmodified (never backfilled) and accepted **only** under an explicit, timestamp-bounded (`<= 2026-12-02T22:20:00Z`) verified snapshot binding matching live `(abstract_sha256, article_title_sha256)` from `data/linkage_adjudication_200.jsonl`.
  - **Schema validity:** `35/36` schema-valid (`1/36` schema-invalid: `qwen/qwen-2.5-72b-instruct` on `NCT01672892` emitting `'RADIATION'`).
  - **Quote quality (across `145` non-null fields on the `35` valid rows):** `137` exact substring matches, `6` punctuation-normalized-only matches, `2` ungrounded quotes (`claude-sonnet-4-6` on `NCT01653587.intervention_type` quoting title prose; `openai/gpt-4.1-mini` on `NCT03015220.is_randomized` using ellipsis), `0` missing quotes.
- **File Integrity (`SHA-256`):**
  - `data/silver_manifest_200.jsonl` (committed, prose-free): `977f637e0967c4956f30eb0b35cf8107a3f7bddf1d4de0b7e105ecd2137b84a5`
  - `data/gold_audit_queue_manifest_40.jsonl` (committed, prose-free): `55de8b25f22ba170859886e93dfec5beff28bea20ab44adbe07c0f16a3d0d877`
  - `data/silver_trials_200.jsonl` (gitignored; reconstructed locally via `hydrate`): `c89de9d747dd349c239e17f281b7df228213a0aee554ece0e52b0cc79aaef26c`
  - `data/gold_audit_queue_40.jsonl` (gitignored; reconstructed locally via `hydrate`): `be0bb083d0475bc1aad42aed4c6dd502614b414ac207482ca62509bfe8f8e779`
  - `data/linkage_adjudication_200.jsonl`: `737fbf9bfc80ca12766f4d89a80936d56733f9f31d0805f8b87b690fd47ce82f`
  - `data/gold_audit_40.jsonl`: `f2e42dcf36d1a7f61c7a8ca545b9ba4d7909cef8fd71fe026df731cc2c10234a`
- **Fail-Closed Trial–Article Linkage Audit (`data/linkage_adjudication_200.jsonl`):** Every `(nct_id, pmid, abstract_sha256, article_title_sha256)` tuple is bound to live title and abstract bytes and adjudicated separately for **study identity** and **publication role**:
  - **Quarantined & Excluded (`18` trials; logged in `data/excluded_trials.json`):**
    - `5` conflicting-trial joins (`NCT00746811`, `NCT00777491`, `NCT02553915`, `NCT02589977`, `NCT03213834`)
    - `13` background/non-trial citations (`Review`, `Guideline`, pre-start publications, observational/methods/assay/literature citations)
  - **Eligible Linked Cohort (`182` trials, `1,047` evaluatable silver slots):**
    - `143` primary single-trial reports (`80` NCT-verified + `63` metadata-corroborated; `827` silver slots; retains `NCT01107717` / `PMID 33273042` as the registered 3-year primary endpoint of EDICT and `NCT02978326` / `PMID 34190962` [ROBIN] under the documented narrow Part B exception where Part A enrolled `n = 1` with no Part A efficacy analysis—appearing only in descriptive safety results—and all efficacy analysis sets were defined solely for Part B; pinned CT.gov registry labels cover `276` participants and `3` arms, while Part B randomized `153` participants across `2` arms)
    - `15` pooled multi-trial reports (`86` silver slots; includes `NCT00834093` / `PMID 28222215` pooling `NCT00431210` and `NCT00834093` with combined cohort counts)
    - `24` substudies, interim analyses, or long-term/rollover extensions (`134` silver slots; includes `NCT00863681` PATENT-2 extension, `NCT03221426` KEYNOTE-585 interim analysis [pinned `RESULT` `PMID 38134948` retained; separate final analysis is `DERIVED` `PMID 40829093`], `NCT05549726` SEARCH trial extension, `NCT00512135` 2-year repeat-dose rollover from prior trials, and `NCT01927861` / `PMID 32269181` 208-week Noonan extension [separate pivotal 104-week primary report is `PMID 29109363`])
  - **Pending Replacement Candidates (`0`):** All verified CT.gov `RESULT` primary replacements have been evaluated (`NCT01653587` protocol `24345099` → primary `27514319`; `NCT03015220` QoL `33460016` → primary `32333876`). `NCT01525901` (`PMID 25685306`, sole CT.gov `RESULT` pilot) declined replacement by `DERIVED` Research `Letter` `PMID 35395866`.
- **Eligible AI-Assisted Reference Audit (`data/gold_audit_40.jsonl`, `codebook-v2`):**
  - `40` stratified trials queued (`data/gold_audit_queue_40.jsonl`) → `4` quarantined bad joins excluded → **`36` unique, live-digest-bound eligible audited trials** (`216` slots: `156` stated [100% exact-substring verified], `40` unreported, `20` ambiguous excluded from strict scoring; `27/156 = 17.3%` strict stated registry–abstract disagreements, `27/216 = 12.5%` of all audited slots). See `docs/AUDIT_CODEBOOK.md`.

## 3. Software License vs. Third-Party Data & Abstract Rights

- **Software & Evaluation Code (`MIT License`):** All Python source code, tests, schemas, evaluation harness logic, and original benchmark metadata annotations in this repository are licensed under the MIT License ([LICENSE](../LICENSE)). The MIT license does **not** grant copyright or redistribution rights over third-party registry text or publisher-copyrighted abstracts.
- **ClinicalTrials.gov Records (`Terms & Conditions`):** ClinicalTrials.gov data are made publicly available by the U.S. National Library of Medicine (NLM/NIH) subject to the [ClinicalTrials.gov Terms and Conditions](https://clinicaltrials.gov/about-site/terms-conditions). Study records are submitted by third-party sponsors and investigators; they are **not** uniformly U.S. Government works in the public domain, and users must comply with ClinicalTrials.gov attribution, accuracy, and disclaimer terms.
- **PubMed Abstracts (Third-Party Publisher Copyright):** PubMed bibliographic identifiers (`PMID`, `NCTId`, journal, year) are NLM bibliographic metadata, whereas **publisher-authored PubMed abstract prose** remains subject to individual journal/publisher copyright and NLM/NCBI E-utilities terms of use.

## 4. Abstract Redistribution Policy (Option B — Manifest + Local Hydration)

Full publisher-authored PubMed abstracts and website `abstract_excerpt` blocks have been removed from `HEAD` (prior `main` git history is left intact without force-push rewriting):

| Location | Status at `HEAD` | Content / Volume | Prior `main` History? |
| :--- | :--- | :--- | :---: |
| `data/silver_manifest_200.jsonl` | **Committed (prose-free)** | `200` `(NCTId, PMID, title, SHA-256, CT.gov labels)` rows (`0` abstract prose) | New at `HEAD` |
| `data/gold_audit_queue_manifest_40.jsonl` | **Committed (prose-free)** | `40` stratified audit queue manifest rows (`0` abstract prose) | New at `HEAD` |
| `data/silver_trials_200.jsonl` & `data/gold_audit_queue_40.jsonl` | **Removed from `HEAD` & gitignored** | Reconstructed locally via `uv run trial-extract-bench hydrate` from NCBI E-utilities with SHA-256 verification | Yes (`origin/main` @ `96a1462`) |
| `artifacts/benchmark_summary.json` | **Updated (`0` excerpts)** | `12` inspectable cases contain titles, `abstract_sha256`, and direct CT.gov / PubMed URLs (`0` `abstract_excerpt` fields) | Yes (`origin/main` @ `96a1462`) |
| Companion portfolio (`sorta-cat-portfolio`) | **Updated (`0` excerpts)** | `src/data/trial-extract-bench.json` & `/demos/trial-extract-bench` ship titles + direct CT.gov / PubMed links (`0` publisher abstract prose) | Yes (`origin/main` @ `25a03bd`) |
| `data/gold_audit_40.jsonl` | **Retained (short spans only)** | Short verbatim field-level `evidence_quote` snippets (`36` trials; `176` short spans) for audit traceability | Yes (`origin/main` @ `96a1462`) |
| `artifacts/*_predictions.jsonl` (6 files) | **Retained (pinned raw outputs)** | Unmodified pinned model outputs (`1,200` rows) including extracted short `quote` spans for offline reproducibility | Yes (`origin/main` @ `96a1462`) |
