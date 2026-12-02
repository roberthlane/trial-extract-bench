# Reference Audit & Linkage Codebook (`codebook-v2`)

This codebook governs (1) trial-to-article linkage adjudication across the 200 pinned records in `data/silver_trials_200.jsonl`, and (2) abstract-only reference labeling for the eligible audited subset in `data/gold_audit_40.jsonl`.

## 1. Provenance & Audit Scope

- Every record in `data/gold_audit_40.jsonl` records `audit_kind = "ai_assisted_reference"` (an AI-assisted reference audit conducted blind to all evaluated model outputs and verified programmatically for verbatim substring evidence) along with `codebook_version = "codebook-v2"` and an explicit `revision_history` log.
- It is **not** represented as a manually completed human gold standard unless and until each entry is reviewed and signed off by the human author (`audit_kind = "human_verified"` via `uv run trial-extract-bench audit`).

## 2. Trial–Article Linkage Verification & Quarantine

Before scoring, every `(nct_id, pmid)` pair is verified against PubMed XML `<DataBankList>` ClinicalTrials.gov accessions, `<PublicationTypeList>`, abstract NCT mentions, ClinicalTrials.gov study start year, and title/intervention/population alignment:

| Status | Article Class | Eligible? | Rule |
| :--- | :--- | :---: | :--- |
| `verified_nct_primary` | `primary_report` | Yes | Target `NCTId` is the sole NCT in PubMed DataBank / abstract text and the article reports the primary trial. |
| `corroborated_metadata_primary` | `primary_report` | Yes | Linked via CT.gov `RESULT` PMID, `pub_year >= ctgov_start_year`, trial publication type, no conflicting NCT, corroborated intervention/condition/design. |
| `verified_nct_pooled_or_substudy` / `corroborated_metadata_pooled_or_substudy` | `pooled_report` or `substudy_or_extension` | Yes (stratified) | Genuinely includes the target trial, but pools multiple trials or reports a substudy/extension; evaluated in eligible metrics and broken out separately from single-trial primary reports. |
| `quarantined_conflict` | `conflicting_trial` | **No (Excluded)** | PubMed DataBank or abstract explicitly identifies a different NCTId without target `NCTId`, or reports a different study population/pilot where a separate primary PMID exists. |
| `quarantined_background` | `background_citation` | **No (Excluded)** | `pub_year < ctgov_start_year`, non-trial `PublicationType` (`Review`, `Meta-Analysis`, `Guideline`, etc.), or background observational/methods/assay/literature citation mis-tagged as `RESULT`. |
| `quarantined_unresolved` | `background_citation` | **No (Excluded)** | Unverifiable or conflicting join without corroboration. |

- Quarantined rows are recorded in `data/excluded_trials.json` with their exact reason and any candidate `pending_replacement_pmid`.
- **Never reuse predictions across abstracts:** if a quarantined trial has a valid replacement PMID not yet evaluated by the 5 cloud models, it is tracked as pending replacement rather than scored against a different abstract's output.

## 3. Field-Level Reference Coding Rules (`stated` vs. `unreported` vs. `ambiguous`)

Every audited field is assigned one of three mutually exclusive statuses:

- **`stated`**: Unambiguously stated or directly entailed by the PubMed title or abstract. Requires a typed `gold_value` and a verbatim `evidence_quote` that passes exact substring verification against `abstract_text`.
- **`unreported`**: Absent from both title and abstract (`gold_value = null`, `evidence_quote = null`). Models are expected to abstain (`null`); extracting any non-null value counts as an **unsupported extraction** (hallucination on unreported).
- **`ambiguous`**: Genuinely multi-interpretable from the abstract alone (e.g., pooled multi-trial report where target trial is not disambiguated in the prompt, conflicting terminology in the same abstract, or legitimate biomedical-vs.-CT.gov ontology boundary). Requires explanatory `notes` and optional `acceptable_values`. **Scoring treatment:** `ambiguous` slots are excluded from both `stated_exact_accuracy` and `hallucination_rate_on_unreported`, and their exact count (`ambiguous_fields_n`) is reported alongside stated and unreported denominators.

### 3.1 `enrollment_n`
- Count total participants enrolled, randomized, or treated in the trial's concurrent design as explicitly stated in the abstract.
- **Historical / non-concurrent controls:** Historical external controls are **not** combined silently with prospective enrollment into a single strict number. When an abstract reports prospective treated participants alongside non-concurrent historical controls (e.g., `NCT02342171`: 99 plasma-treated + 84 primary-analysis + 418 historical controls vs. 606 in CT.gov), code **`ambiguous`** (`acceptable_values = [99, 517]`) and document both readings.
- **Pooled multi-trial abstracts:** Because the extraction prompt provides only title + abstract without instructing which NCTId in a multi-trial paper to extract (`NCT01706536`, `NCT01722331`, `NCT01956123`), code **`ambiguous`** when multiple trial-specific and combined sample sizes appear.

### 3.2 `study_phase`
- Require explicit phase wording (`Phase 2`, `Phase II`, `Phase IIb`, `Phase 3`, `Phase III`, `Phase 4`, `Phase IV`, `Phase 2/3`).
- **`post-licensure` / `post-marketing` wording (`NCT03546192`):** Regulatory shorthand implying Phase 4 without stating `"Phase 4"` literally is coded **`ambiguous`** (`acceptable_values = ["PHASE4"]`), rather than penalizing either conservative abstention or regulatory mapping.
- `"pilot study"` or `"proof of concept"` without an explicit phase number is coded **`unreported`**.

### 3.3 `is_randomized`
- **`true` (`stated`):** Explicit `"randomized"`, `"randomised"`, `"randomly assigned"`, or `"randomly allocated"`.
- **`false` (`stated`):** Explicit `"nonrandomized"`, `"single-arm"`, single-cohort open-label pilot without control arm, sequential non-randomized dose cohorts, or qualitative interview substudy.
- **`unreported`:** Generic `"controlled trials"` or `"comparative trials"` without explicit statement of randomization (`NCT01956123`).

### 3.4 `masking_level`
- **Explicit `"double-blind"` / `"double-masked"` / `"double-blinded"` alone:** Code **`stated`: `DOUBLE_BLIND`** (with `registry_drift = true` if CT.gov lists `TRIPLE` or `QUADRUPLE`).
- **Explicit `"triple-blind"` or `"quadruple-blind"` (`NCT02197702`):** Code **`stated`: `TRIPLE_OR_QUADRUPLE_BLIND`**.
- **Explicit `"double-blind"` co-occurring with 3+ enumerated masked parties (`NCT01211405`, `NCT01722331`, `NCT03930615`):** Journal terminology labels the trial `"double-blind"` while the enumerated roles match CT.gov's 3-party `TRIPLE` rule. Code **`ambiguous`** (`acceptable_values = ["DOUBLE_BLIND", "TRIPLE_OR_QUADRUPLE_BLIND"]`).
- **Explicit `"open-label"` / `"open label"`:** Code **`stated`: `OPEN_LABEL`**.
- **Outcome-assessor masking stated without participant/clinician masking (`NCT02374060`: `"assessed with OCT by masked readers"`):** Code **`stated`: `SINGLE_BLIND`** (`registry_drift = true` vs. CT.gov `NONE`).
- **Never infer masking when unstated:** Presence of `"or placebo"` or `"single-arm"` without explicit blinding/open-label language is strictly **`unreported`**.

### 3.5 `arm_count`
- Count distinct comparative intervention/control arms explicitly enumerated for the single trial.
- **Pooled multi-trial abstracts (`NCT01706536`, `NCT01722331`):** Code **`ambiguous`** when per-trial arm counts differ across the pooled trials or cannot be separated from the prompt alone.
- **Factorial designs (`NCT01307748`: 3 aroma arms × 2 prime subgroups):** Code **`ambiguous`** (`acceptable_values = [3, 6]`), since both primary intervention arms (`3`) and full factorial cells (`6`) are defensible.
- **Age-stratified single-regimen cohorts (`NCT03546192`: two age groups receiving identical vaccine):** Code **`ambiguous`** (`acceptable_values = [1, 2]`).
- **Single-arm / qualitative single-cohort designs:** Code **`stated`: `1`** when clearly a single-arm trial (`NCT00773292`, `NCT01051960`, `NCT01839877`, `NCT03087955`, `NCT04597918`); code **`unreported`** when no trial arms are defined (e.g., cross-sectional imaging cohort `NCT01548768`).

### 3.6 `intervention_type`
- **Small-molecule drugs, oligonucleotides, and chemotherapy regimens:** **`stated`: `DRUG`**.
- **Vaccines (`NCT02963714`, `NCT03546192`):** **`stated`: `BIOLOGICAL`**.
- **Monoclonal antibodies, recombinant biologic proteins/enzymes, and donor blood products evaluated as primary therapy** where FDA/biomedical ontology (`BIOLOGICAL`) conflicts with sponsor ClinicalTrials.gov tags (`DRUG` or `OTHER`):
  - `tildrakizumab` IgG1 monoclonal antibody (`NCT01722331`), `recombinant Erwinia asparaginase` (`NCT04145531`), `faricimab` bispecific antibody (`NCT04597918`): code **`ambiguous`** (`acceptable_values = ["BIOLOGICAL", "DRUG"]`).
  - `convalescent plasma` (`NCT02342171`): code **`ambiguous`** (`acceptable_values = ["BIOLOGICAL", "OTHER"]`).
  - Note: `soy isoflavones` (`NCT00205179`) was quarantined during linkage review (preliminary nondemented pilot rather than primary Alzheimer's trial). High-dose `vitamin D3` (`NCT02197702`, `"supplemental vitamin D"` / `100,000 IU` oral bolus) is coded **`ambiguous`** (`acceptable_values = ["OTHER", "DRUG"]`) because CT.gov maps dietary supplements to `OTHER` while therapeutic bolus dosing is often classified as `DRUG`.
- **Behavioral / educational decision aids (`NCT05376241`):** **`stated`: `BEHAVIORAL`**.
- **Non-drug aromatherapy (`NCT01307748`):** **`stated`: `OTHER`**.
