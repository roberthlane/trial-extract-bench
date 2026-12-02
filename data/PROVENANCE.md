# Dataset Provenance

All benchmark records are 100% public federal biomedical records fetched from:
- **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies`)
- **NCBI PubMed E-utilities** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi`)

## Snapshot Metadata
- **Fetched (UTC):** `2026-12-02T01:08:00Z`
- **Deterministic Sampling Seed:** `20261201`
- **ClinicalTrials.gov Filter:** Completed interventional trials (`PHASE2`, `PHASE3`, `PHASE4`, `PHASE2_3`) with posted results (`results:with`), `ACTUAL` enrollment counts, and 1–2 linked `RESULT` PMIDs posted between `2018-01-01` and `2026-12-01`.
- **PubMed Filter:** Abstract length >= 450 characters; excludes errata, corrigenda, protocols, commentaries, secondary/post-hoc analyses, and meta-analyses by title.
- **Candidates Fetched:** `480` -> **Joined with Valid PubMed Abstract:** `468`
- **Pinned Silver Benchmark (`silver_trials_200.jsonl`):** `200` trials (`SHA-256: b246e80a9c3d380e...`)
- **Stratified Human Audit Queue (`gold_audit_queue_40.jsonl`):** `40` trials

## Silver Dataset Distribution (N = 200)

### Study Phase
- `PHASE2`: 62
- `PHASE2_3`: 16
- `PHASE3`: 61
- `PHASE4`: 61

### Masking Level (ClinicalTrials.gov Registry)
- `DOUBLE_BLIND`: 23
- `OPEN_LABEL`: 98
- `SINGLE_BLIND`: 8
- `TRIPLE_OR_QUADRUPLE_BLIND`: 71

### Randomization Allocation
- `False`: 14
- `None`: 49
- `True`: 137

### Primary Intervention Type
- `BEHAVIORAL`: 2
- `BIOLOGICAL`: 16
- `DEVICE`: 2
- `DRUG`: 173
- `OTHER`: 7

## Known Registry-vs.-Abstract Caveats (Why Tier B Gold Audit Matters)
1. **Planned/Total vs. Analyzed Enrollment:** ClinicalTrials.gov records total `ACTUAL` enrolled participants, whereas PubMed abstracts sometimes report the efficacy-evaluable or primary-cohort subset.
2. **Double-Blind vs. Triple/Quadruple Masking:** ClinicalTrials.gov encodes masking by number of masked parties (`TRIPLE`, `QUADRUPLE`), whereas clinical journals routinely refer to the same designs as `double-blind`.
3. **Omitted Fields:** Abstracts frequently omit arm count, study phase, or blinding details entirely; a well-calibrated extractor should return `null` rather than hallucinate.
