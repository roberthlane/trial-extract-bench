# Reference Audit & Linkage Codebook (`codebook-v2`)

This codebook governs (1) trial-to-article linkage adjudication across the 200 pinned records in `data/silver_trials_200.jsonl`, and (2) abstract-only reference labeling for the eligible audited subset in `data/gold_audit_40.jsonl`.

## 1. Provenance & Audit Scope

- Every record in `data/gold_audit_40.jsonl` records `audit_kind = "ai_assisted_reference"` along with `codebook_version = "codebook-v2"`, `abstract_sha256`, and an explicit `revision_history` log.
- **Model-output blindness scope:** The initial first-pass audit (`2026-12-02T17:52:48Z`) was drafted from titles and abstracts before inspecting model outputs, and every stated evidence quote is verified programmatically for verbatim substring presence. However, no independently sealed pre-run blindness artifact was retained, and subsequent codebook-v2 revisions occurred in a repository that already contained model predictions (tracked in `revision_history`).
- This subset is **not** represented as a manually completed human gold standard unless and until each entry is reviewed and signed off by the human author (`audit_kind = "human_verified"` via `uv run trial-extract-bench audit --reviewer "<name>"`).

## 2. Trial–Article Linkage Verification & Fail-Closed Eligibility

Before scoring, every `(nct_id, pmid)` pair is verified against PubMed XML `<DataBankList>` ClinicalTrials.gov accessions, `<PublicationTypeList>`, abstract NCT mentions, ClinicalTrials.gov start/primary-completion dates, enrollment/arms, and publication role (`data/linkage_adjudication_200.jsonl`). **Study identity** (does this article belong to the target `NCTId`?) is adjudicated separately from **publication role** (is it a single-trial primary results report, a protocol, a pooled multi-trial report, or a substudy/interim/extension?).

| Status | Article Class | Eligible? | Rule |
| :--- | :--- | :---: | :--- |
| `verified_nct_primary` | `primary_report` | Yes | Target `NCTId` is the sole NCT in PubMed DataBank / abstract text and the article reports the primary single-trial results. |
| `corroborated_metadata_primary` | `primary_report` | Yes | Linked via CT.gov `RESULT` PMID, `pub_year >= ctgov_start_year`, trial-compatible `PublicationType`, no conflicting NCT, corroborated intervention/condition/population/enrollment as the primary single-trial report. |
| `verified_nct_pooled_or_substudy` / `corroborated_metadata_pooled_or_substudy` | `pooled_report` or `substudy_or_extension` | Yes (stratified) | Genuinely reports results from the target trial, but pools multiple trials (`pooled_report`) or reports a secondary/QoL/subgroup/interim/part-only/extension analysis (`substudy_or_extension`). Evaluated in eligible metrics and reported separately from `primary_report`. |
| `quarantined_protocol` | `protocol_only` | **No (Excluded)** | Trial design / rationale / study protocol publication without study results (e.g., `NCT01653587` / `PMID 24345099`). |
| `quarantined_conflict` | `conflicting_trial` | **No (Excluded)** | PubMed DataBank or abstract identifies a different `NCTId` without the target `NCTId`, or design/timeline/cohort metadata proves the article reports a different study (e.g., `NCT00777491` / `PMID 21205754`). |
| `quarantined_background` | `background_citation` | **No (Excluded)** | `pub_year < ctgov_start_year`, non-trial `PublicationType` (`Review`, `Meta-Analysis`, `Guideline`, etc.), or background observational/methods/assay/literature citation mis-tagged as `RESULT`. |
| `quarantined_unresolved` | `unresolved` | **No (Excluded)** | **Fail-closed default:** missing, duplicate, conflicting, stale-PMID, or stale-`abstract_sha256` adjudication, or insufficient corroborating metadata (`ctgov_start_year`, `pub_year`, or `pubmed_publication_types`) without explicit target-NCT linkage. |

- **Fail-closed enforcement:** `linkage.py` and `compare.py` require **exactly one** adjudication row per current `(nct_id, pmid)` pair bound to the exact `abstract_sha256`. `eligible_for_silver` and `eligible_for_gold` are enforced independently.
- **Candidate selection (`fetch_data.py`):** Evaluates **all** available ClinicalTrials.gov `RESULT` PMIDs per trial and selects the highest-ranked eligible join rather than blindly taking the first `RESULT` PMID.
- **Never reuse predictions across abstracts:** Any trial whose abstract was replaced (`replaced_from_pmid` set) requires verifiable `abstract_sha256` lineage on every scored prediction. Candidate replacements without verified predictions (`pending_replacement_pmid`) are tracked in `data/excluded_trials.json` and left pending.

## 3. Field-Level Reference Coding Rules (`stated` vs. `unreported` vs. `ambiguous`)

Every audited field is assigned one of three mutually exclusive statuses:

- **`stated`**: Unambiguously stated or directly entailed by the PubMed title or abstract. Requires a typed `gold_value` and a verbatim `evidence_quote` that passes exact substring verification against `article_title` or `abstract_text`.
- **`unreported`**: Absent from both title and abstract (`gold_value = null`, `evidence_quote = null`, `registry_drift = false`). Models are expected to abstain (`null`); extracting any non-null value counts as an **unsupported extraction** (hallucination on unreported).
- **`ambiguous`**: Genuinely multi-interpretable from the abstract alone (e.g., pooled multi-trial report where target trial is not disambiguated in the prompt, neuroimaging scanned subsample vs. total trial enrollment, diagnostic imaging report with a minor observational drug-escalation subset, or legitimate biomedical-vs.-CT.gov ontology boundary). Requires explanatory `notes` and optional `acceptable_values`.
- **Strict registry drift separation:** `registry_drift = true` is permitted **only** when `field_status == "stated"` and the unambiguous abstract value disagrees with ClinicalTrials.gov. Ambiguous fields must carry `registry_drift = false` so ontology/framing ambiguity is never conflated with strict registry disagreement.
- **Scoring treatment of `ambiguous`:** Excluded from both `stated_exact_accuracy` and `hallucination_rate_on_unreported`, with `ambiguous_fields_n` reported alongside stated and unreported denominators.

### 3.1 `enrollment_n`
- Count total participants enrolled, randomized, or treated in the trial's concurrent design as explicitly stated in the abstract.
- **Scanned / imaging subsamples without stated total enrollment:** When an abstract reports only the number of scanned/imaged participants rather than total enrolled participants (e.g., `NCT01709695`: `"Twenty-five youth ... were scanned"` vs. CT.gov `27` enrolled), code **`ambiguous`** (`acceptable_values = [25]`, `registry_drift = false`) so the scanned subsample is not treated as strict total trial enrollment or strict registry drift.
- **Historical / non-concurrent controls:** Historical external controls are **not** combined silently with prospective enrollment into a single strict number. When an abstract reports prospective treated participants alongside non-concurrent historical controls (e.g., `NCT02342171`: 99 plasma-treated + 84 primary-analysis + 418 historical controls vs. 606 in CT.gov), code **`ambiguous`** (`acceptable_values = [99, 517]`, `registry_drift = false`).
- **Pooled multi-trial abstracts:** Because the extraction prompt provides only title + abstract without instructing which NCTId in a multi-trial paper to extract (`NCT01706536`, `NCT01722331`, `NCT01956123`), code **`ambiguous`** (`registry_drift = false`) when multiple trial-specific and combined sample sizes appear.

### 3.2 `study_phase`
- Require explicit phase wording (`Phase 2`, `Phase II`, `Phase IIb`, `Phase 3`, `Phase III`, `Phase 4`, `Phase IV`, `Phase 2/3`).
- **`post-licensure` / `post-marketing` wording (`NCT03546192`):** Regulatory shorthand implying Phase 4 without stating `"Phase 4"` literally is coded **`ambiguous`** (`acceptable_values = ["PHASE4"]`, `registry_drift = false`).
- `"pilot study"` or `"proof of concept"` without an explicit phase number is coded **`unreported`**.

### 3.3 `is_randomized`
- **`true` (`stated`):** Explicit `"randomized"`, `"randomised"`, `"randomly assigned"`, or `"randomly allocated"`.
- **`false` (`stated`):** Explicit `"nonrandomized"`, `"single-arm"`, single-cohort open-label pilot without control arm, or qualitative interview substudy.
- **`unreported`:** Generic `"controlled trials"` or `"comparative trials"` (`NCT01956123`), or listing multiple dose regimens/cohorts without explicitly stating whether allocation was randomized or nonrandomized (`NCT04145531`: `"Three regimens were evaluated: cohort 1a ... cohort 1b ... cohort 1c"`).

### 3.4 `masking_level`
- **Explicit `"double-blind"` / `"double-masked"` / `"double-blinded"` alone:** Code **`stated`: `DOUBLE_BLIND`** (with `registry_drift = true` if CT.gov lists `TRIPLE` or `QUADRUPLE`).
- **Explicit `"triple-blind"` or `"quadruple-blind"` (`NCT02197702`):** Code **`stated`: `TRIPLE_OR_QUADRUPLE_BLIND`**.
- **Explicit `"double-blind"` co-occurring with 3+ enumerated masked parties (`NCT01211405`, `NCT01722331`, `NCT03930615`):** Code **`ambiguous`** (`acceptable_values = ["DOUBLE_BLIND", "TRIPLE_OR_QUADRUPLE_BLIND"]`, `registry_drift = false`).
- **Explicit `"open-label"` / `"open label"`:** Code **`stated`: `OPEN_LABEL`**.
- **Outcome-assessor masking stated without participant/clinician masking (`NCT02374060`):** Code **`stated`: `SINGLE_BLIND`** (`registry_drift = true` vs. CT.gov `NONE`).
- **Never infer masking when unstated:** Presence of `"or placebo"` or `"single-arm"` without explicit blinding/open-label language is strictly **`unreported`**.

### 3.5 `arm_count`
- Count distinct comparative intervention/control arms explicitly enumerated for the single trial.
- **Pooled multi-trial abstracts (`NCT01706536`, `NCT01722331`):** Code **`ambiguous`** (`registry_drift = false`).
- **Factorial designs (`NCT01307748`: 3 aroma arms × 2 prime subgroups):** Code **`ambiguous`** (`acceptable_values = [3, 6]`, `registry_drift = false`).
- **Age-stratified single-regimen cohorts (`NCT03546192`):** Code **`ambiguous`** (`acceptable_values = [1, 2]`, `registry_drift = false`).
- **Single-arm / qualitative single-cohort designs:** Code **`stated`: `1`** when clearly a single-arm trial (`NCT00773292`, `NCT01051960`, `NCT01839877`, `NCT03087955`, `NCT04597918`); code **`unreported`** when no trial arms are defined (`NCT01548768`).

### 3.6 `intervention_type`
- **Small-molecule drugs, oligonucleotides, and chemotherapy regimens:** **`stated`: `DRUG`**.
- **Vaccines (`NCT02963714`, `NCT03546192`):** **`stated`: `BIOLOGICAL`**.
- **Diagnostic imaging reports with minor observational drug-escalation subsets (`NCT01548768`):** When the primary study activity across all `n=119` patients is cardiac 18-FDG PET-CT imaging (`PROCEDURE`/`OTHER` diagnostic imaging) and DMARD escalation occurs only in an observational `n=8` longitudinal subset, code **`ambiguous`** (`acceptable_values = ["PROCEDURE", "OTHER"]`, `registry_drift = false`) rather than treating DMARD escalation as the unambiguous primary `DRUG` intervention.
- **Monoclonal antibodies, recombinant biologic proteins/enzymes, and donor blood products** where FDA/biomedical ontology (`BIOLOGICAL`) conflicts with sponsor CT.gov tags (`DRUG` or `OTHER`):
  - `tildrakizumab` (`NCT01722331`), `recombinant Erwinia asparaginase` (`NCT04145531`), `faricimab` (`NCT04597918`): **`ambiguous`** (`acceptable_values = ["BIOLOGICAL", "DRUG"]`, `registry_drift = false`).
  - `convalescent plasma` (`NCT02342171`): **`ambiguous`** (`acceptable_values = ["BIOLOGICAL", "OTHER"]`, `registry_drift = false`).
  - Dietary/botanical supplements dosed therapeutically (`soy isoflavones` `NCT00205179`, high-dose `vitamin D3` `NCT02197702`): **`ambiguous`** (`acceptable_values = ["OTHER", "DRUG"]`, `registry_drift = false`).
- **Behavioral / educational decision aids (`NCT05376241`):** **`stated`: `BEHAVIORAL`**.
- **Non-drug aromatherapy (`NCT01307748`):** **`stated`: `OTHER`**.
