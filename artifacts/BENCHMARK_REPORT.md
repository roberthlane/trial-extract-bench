# Benchmark Report — `trial-extract-bench`

- **Raw Snapshot Trials:** `200` → **Quarantined Joins:** `19` → **Eligible Linked Trials:** `181` (`147` primary single-trial reports, `14` pooled multi-trial reports, `20` substudies/extensions)
- **AI-Assisted Reference Audit Trials (Eligible):** `36` (Antigravity AI-Assisted Verbatim Reference Audit (codebook-v2; initial pass blind to model outputs, subsequent codebook revisions tracked in history))
- **Models Evaluated:** `6`
- **Cost Basis:** OpenRouter models (`prov.`) record provider-reported `usage.cost` (`$0.34` raw / `$0.31` eligible); Anthropic/Gemini (`est.`) use `MODEL_PRESETS` token rate-card estimates (`$3.28` raw / `$2.99` eligible); regex baseline is `$0.00` local Python.
- **Latency Boundary:** Client-side HTTP round-trip time of the final timed successful attempt (excludes prior retry backoff and local disk I/O).
- **Quote Check Scope:** Verbatim substring presence in abstract text only (does not verify semantic entailment).

## Eligible Silver Leaderboard (N = 181 Trials)

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Clinical Masking | Quote Substring Match | ECE | p50 RTT | Cost / 1k (Basis) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.4% | **66.6%** (63.5%–69.7%) | 71.3% | 91.5% | 91.8% | 0.168 | 3995.1 ms | $15.50 (est.) |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.8% | **63.3%** (59.7%–66.7%) | 68.4% | 91.3% | 86.2% | 0.186 | 4015.6 ms | $0.82 (prov.) |
| `gemini-3.5-flash` | frontier | 100.0% | 80.0% | **62.7%** (59.4%–66.1%) | 67.9% | 93.6% | 95.2% | 0.173 | 6551.6 ms | $1.04 (est.) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.1% | 78.1% | **61.3%** (57.7%–65.1%) | 66.6% | 91.7% | 89.8% | 0.177 | 2991.3 ms | $0.39 (prov.) |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.4% | **60.7%** (57.1%–64.3%) | 65.3% | 93.7% | 92.8% | 0.151 | 48434.0 ms | $0.52 (prov.) |
| `regex-baseline-v1` | baseline | 100.0% | 50.1% | **38.2%** (35.3%–41.3%) | 40.2% | 93.3% | 100.0% | 0.107 | 0.3 ms | $0.00 (local) |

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
| `claude-sonnet-4-6` | `gemini-3.5-flash` | 181 / 1041 | 54 / 14 | `5.00e-05` | `0.0007` | `1.11e-06` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `meta-llama/llama-3.3-70b-instruct` | 181 / 1041 | 68 / 13 | `5.00e-05` | `0.0007` | `3.81e-10` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `openai/gpt-4.1-mini` | 181 / 1041 | 49 / 15 | `1.00e-04` | `0.0007` | `2.44e-05` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 74 / 13 | `5.00e-05` | `0.0007` | `1.59e-11` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `regex-baseline-v1` | 181 / 1041 | 307 / 12 | `5.00e-05` | `0.0007` | `3.66e-75` | Significant (Holm p < 0.05) |
| `gemini-3.5-flash` | `meta-llama/llama-3.3-70b-instruct` | 181 / 1041 | 41 / 26 | `0.1657` | `0.4972` | `0.0864` | No difference detected |
| `gemini-3.5-flash` | `openai/gpt-4.1-mini` | 181 / 1041 | 29 / 35 | `0.5441` | `1.0000` | `0.5323` | No difference detected |
| `gemini-3.5-flash` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 53 / 32 | `0.0975` | `0.3900` | `0.0295` | No difference detected |
| `gemini-3.5-flash` | `regex-baseline-v1` | 181 / 1041 | 276 / 21 | `5.00e-05` | `0.0007` | `6.83e-58` | Significant (Holm p < 0.05) |
| `meta-llama/llama-3.3-70b-instruct` | `openai/gpt-4.1-mini` | 181 / 1041 | 13 / 34 | `0.0267` | `0.1337` | `0.0031` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 35 / 29 | `0.6704` | `1.0000` | `0.5323` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `regex-baseline-v1` | 181 / 1041 | 268 / 28 | `5.00e-05` | `0.0007` | `2.42e-50` | Significant (Holm p < 0.05) |
| `openai/gpt-4.1-mini` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 48 / 21 | `0.0208` | `0.1251` | `0.0016` | No difference detected |
| `openai/gpt-4.1-mini` | `regex-baseline-v1` | 181 / 1041 | 277 / 16 | `5.00e-05` | `0.0007` | `1.24e-62` | Significant (Holm p < 0.05) |
| `qwen/qwen-2.5-72b-instruct` | `regex-baseline-v1` | 181 / 1041 | 259 / 25 | `5.00e-05` | `0.0007` | `3.33e-50` | Significant (Holm p < 0.05) |
