# Benchmark Report — `trial-extract-bench`

- **Raw Snapshot Trials:** `200` → **Quarantined Joins:** `18` → **Eligible Linked Trials:** `182` (`144` primary single-trial reports, `15` pooled multi-trial reports, `23` substudies/extensions)
- **AI-Assisted Reference Audit Trials (Eligible):** `36` (Antigravity AI-Assisted Verbatim Reference Audit (codebook-v2; initial pass blind to model outputs, later revisions after model runs tracked in history))
- **Models Evaluated:** `6`
- **Cost Provenance (Row-Level `cost_source`):** Verified `provider_reported` `18` rows (`$0.01` raw / `$0.01` eligible); verified `rate_card_estimate` `12` rows (`$0.10` raw / `$0.10` eligible); legacy untagged API `970` rows (`$3.52` raw / `$3.22` eligible); combined `$3.63` raw / `$3.33` eligible; regex baseline `$0.00` local Python.
- **Replacement Lineage vs. Output Quality (6 replaced trials):** Input lineage `36/36` rows matched on live `(nct_id, pmid, abstract_sha256)`; schema validity `35/36` (`1` schema-invalid); quote quality across `145` non-null fields on valid rows = `137` exact, `6` normalized-only, `2` ungrounded, `0` missing.
- **Latency Boundary:** Elapsed client-side time for the final successful provider call, including response decoding and excluding prior retry backoff and disk writes.
- **Quote & Masking Scope:** Prompt requests quotes while Pydantic permits `quote: null` on non-null answers (audited separately for verbatim abstract text presence, not semantic entailment). Masking column reports agreement after coarsening `DOUBLE_BLIND` and `TRIPLE_OR_QUADRUPLE_BLIND` into `DOUBLE_PLUS_BLIND`.

## Eligible Silver Leaderboard (N = 182 Trials)

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Masking (Coarsened) | Quote Substring Match | ECE | p50 Call Time | Cost / 1k (Basis) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.6% | **67.0%** (63.6%–69.9%) | 71.5% | 91.5% | 91.9% | 0.165 | 3997.3 ms | $15.51 (est.+legacy) |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 81.0% | **63.7%** (60.2%–67.0%) | 68.8% | 91.4% | 86.4% | 0.184 | 4047.9 ms | $0.82 (prov.+legacy) |
| `gemini-3.5-flash` | frontier | 100.0% | 80.2% | **63.1%** (59.6%–66.4%) | 68.3% | 93.7% | 95.2% | 0.170 | 6552.7 ms | $1.04 (est.+legacy) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.2% | 78.3% | **61.7%** (57.8%–65.3%) | 67.2% | 91.7% | 89.9% | 0.176 | 2914.7 ms | $0.39 (prov.+legacy) |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.6% | **61.1%** (57.2%–64.8%) | 65.9% | 93.8% | 92.9% | 0.148 | 48329.9 ms | $0.52 (prov.+legacy) |
| `regex-baseline-v1` | baseline | 100.0% | 50.3% | **38.4%** (35.3%–41.4%) | 40.6% | 93.3% | 100.0% | 0.108 | 0.3 ms | $0.00 (local) |

## 36-Trial AI-Assisted Reference Audit (`codebook-v2`)

- **Audited Slots:** `216` = `156` stated + `40` unreported + `20` ambiguous (excluded from strict scoring and kept separate from strict registry drift).
- **Strict Stated Registry–Abstract Disagreements:** `27/156` stated slots (`17.3%`; `27/216` = `12.5%` of all audited slots).
- **Paired Same-Slot Comparison:** Evaluated strictly on the `151` common stated slots where both ClinicalTrials.gov and abstract truth are defined (single-pass rounding from raw counts).

| Model | Tier | Stated Exact Acc. (95% CI) | Paired Silver Acc. (Same Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **97.4%** (94.8%–99.4%) | 79.5% | +17.9 pp (+11.7 to +24.5) | 20.0% (10.0%–30.6%) | 8 removed / 7 lost |
| `openai/gpt-4.1-mini` | frontier | **96.8%** (91.8%–100.0%) | 79.5% | +17.9 pp (+11.7 to +24.5) | 7.5% (0.0%–15.6%) | 0 removed / 0 lost |
| `gemini-3.5-flash` | frontier | **94.9%** (90.5%–98.2%) | 78.1% | +17.2 pp (+11.0 to +24.0) | 0.0% (0.0%–12.9%†) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **94.2%** (87.1%–99.4%) | 77.5% | +17.2 pp (+11.0 to +24.0) | 2.5% (0.0%–7.7%) | 0 removed / 8 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **96.8%** (93.1%–99.4%) | 79.5% | +17.2 pp (+11.0 to +24.0) | 0.0% (0.0%–12.9%†) | 0 removed / 2 lost |
| `regex-baseline-v1` | baseline | **51.3%** (43.9%–57.9%) | 42.4% | +9.3 pp (+5.1 to +14.4) | 0.0% (0.0%–12.9%†) | 0 removed / 22 lost |

*† Zero-event or all-event cluster-count Wilson fallback 95% CI (used instead of degenerate `[0%, 0%]` / `[100%, 100%]` percentile bootstrap bounds).*

## Pairwise Trial-Clustered Permutation Tests (Holm-Bonferroni Adjusted, 15 Pairs)

| Model A | Model B | Paired Trials / Slots | A-Only / B-Only | Cluster p (raw) | Cluster p (Holm) | Slot McNemar p (raw) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4-6` | `gemini-3.5-flash` | 182 / 1047 | 54 / 14 | `5.00e-05` | `0.0007` | `1.11e-06` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `meta-llama/llama-3.3-70b-instruct` | 182 / 1047 | 68 / 13 | `5.00e-05` | `0.0007` | `3.81e-10` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `openai/gpt-4.1-mini` | 182 / 1047 | 49 / 15 | `5.00e-05` | `0.0007` | `2.44e-05` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `qwen/qwen-2.5-72b-instruct` | 182 / 1047 | 74 / 13 | `5.00e-05` | `0.0007` | `1.59e-11` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `regex-baseline-v1` | 182 / 1047 | 311 / 12 | `5.00e-05` | `0.0007` | `2.66e-76` | Significant (Holm p < 0.05) |
| `gemini-3.5-flash` | `meta-llama/llama-3.3-70b-instruct` | 182 / 1047 | 41 / 26 | `0.1657` | `0.4972` | `0.0864` | No difference detected |
| `gemini-3.5-flash` | `openai/gpt-4.1-mini` | 182 / 1047 | 29 / 35 | `0.5441` | `1.0000` | `0.5323` | No difference detected |
| `gemini-3.5-flash` | `qwen/qwen-2.5-72b-instruct` | 182 / 1047 | 53 / 32 | `0.0975` | `0.3900` | `0.0295` | No difference detected |
| `gemini-3.5-flash` | `regex-baseline-v1` | 182 / 1047 | 280 / 21 | `5.00e-05` | `0.0007` | `5.70e-59` | Significant (Holm p < 0.05) |
| `meta-llama/llama-3.3-70b-instruct` | `openai/gpt-4.1-mini` | 182 / 1047 | 13 / 34 | `0.0267` | `0.1337` | `0.0031` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `qwen/qwen-2.5-72b-instruct` | 182 / 1047 | 35 / 29 | `0.6704` | `1.0000` | `0.5323` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `regex-baseline-v1` | 182 / 1047 | 272 / 28 | `5.00e-05` | `0.0007` | `2.24e-51` | Significant (Holm p < 0.05) |
| `openai/gpt-4.1-mini` | `qwen/qwen-2.5-72b-instruct` | 182 / 1047 | 48 / 21 | `0.0208` | `0.1251` | `0.0016` | No difference detected |
| `openai/gpt-4.1-mini` | `regex-baseline-v1` | 182 / 1047 | 281 / 16 | `5.00e-05` | `0.0007` | `9.67e-64` | Significant (Holm p < 0.05) |
| `qwen/qwen-2.5-72b-instruct` | `regex-baseline-v1` | 182 / 1047 | 263 / 25 | `5.00e-05` | `0.0007` | `2.99e-51` | Significant (Holm p < 0.05) |
