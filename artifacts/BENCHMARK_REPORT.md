# Benchmark Report — `trial-extract-bench`

- **Raw Snapshot Trials:** `200` → **Quarantined Bad Joins:** `19` → **Eligible Linked Trials:** `181` (`159` primary single-trial reports, `13` pooled multi-trial reports, `9` substudies/extensions)
- **AI-Assisted Reference Audit Trials (Eligible):** `35` (Antigravity AI-Assisted Verbatim Reference Audit (codebook-v2, blind to model outputs))
- **Models Evaluated:** `6`
- **Cost Basis:** Estimated from recorded API token counts × published pricing table (not invoice totals); regex baseline `$0.00` local Python.
- **Quote Check Scope:** Verbatim substring presence in abstract text only (does not verify semantic entailment).

## Eligible Silver Leaderboard (N = 181 Trials)

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Clinical Masking | Quote Substring Match | ECE | p50 Latency | Est. Cost / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.3% | **66.3%** (63.1%–69.3%) | 69.4% | 91.4% | 91.8% | 0.172 | 3992.4 ms | $15.49 |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.5% | **62.9%** (59.4%–66.2%) | 66.0% | 91.2% | 86.2% | 0.188 | 4047.0 ms | $0.82 |
| `gemini-3.5-flash` | frontier | 100.0% | 79.9% | **62.3%** (58.9%–65.6%) | 65.6% | 93.6% | 95.2% | 0.178 | 6553.8 ms | $1.04 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.1% | 77.8% | **60.8%** (56.9%–64.3%) | 64.1% | 91.6% | 89.8% | 0.180 | 2991.3 ms | $0.39 |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.5% | **60.6%** (56.9%–64.2%) | 63.5% | 93.6% | 92.6% | 0.150 | 49048.6 ms | $0.52 |
| `regex-baseline-v1` | baseline | 100.0% | 49.9% | **37.8%** (34.7%–40.8%) | 38.9% | 93.2% | 100.0% | 0.109 | 0.3 ms | $0.00 |

## 35-Trial AI-Assisted Reference Audit (`codebook-v2`)

- **Audited Slots:** `210` = `157` stated + `36` unreported + `17` ambiguous (excluded from strict scoring) | **Registry–Abstract Drift:** `30/210` (`14.3%`)
- **Paired Same-Slot Comparison:** Evaluated strictly on the `151` common stated slots where both ClinicalTrials.gov and abstract truth are defined (no cross-denominator mixing).

| Model | Tier | Stated Exact Acc. (Cluster 95% CI) | Paired Silver Acc. (Same Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (Cluster 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **96.8%** (93.9%–98.8%) | 78.8% | +17.9 pp (+11.8 to +23.8) | 16.7% (6.1%–28.2%) | 6 removed / 8 lost |
| `openai/gpt-4.1-mini` | frontier | **96.2%** (91.3%–99.4%) | 79.5% | +17.9 pp (+11.8 to +23.8) | 5.6% (0.0%–14.0%) | 0 removed / 0 lost |
| `gemini-3.5-flash` | frontier | **93.6%** (88.8%–97.6%) | 77.5% | +17.2 pp (+11.0 to +23.2) | 0.0% (0.0%–13.3%) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **93.0%** (85.2%–98.6%) | 76.8% | +17.2 pp (+11.0 to +23.2) | 0.0% (0.0%–13.3%) | 0 removed / 8 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **95.5%** (91.5%–98.7%) | 78.8% | +17.2 pp (+11.0 to +23.2) | 0.0% (0.0%–13.3%) | 0 removed / 2 lost |
| `regex-baseline-v1` | baseline | **51.0%** (44.0%–57.7%) | 42.4% | +9.3 pp (+5.0 to +13.8) | 0.0% (0.0%–13.3%) | 0 removed / 22 lost |

## Pairwise Trial-Clustered Permutation Tests (Holm-Bonferroni Adjusted, 15 Pairs)

| Model A | Model B | Paired Trials / Slots | A-Only / B-Only | Cluster p (raw) | Cluster p (Holm) | Slot McNemar p (raw) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4-6` | `gemini-3.5-flash` | 181 / 1041 | 55 / 14 | `5.00e-05` | `0.0007` | `6.92e-07` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `meta-llama/llama-3.3-70b-instruct` | 181 / 1041 | 69 / 12 | `5.00e-05` | `0.0007` | `7.03e-11` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `openai/gpt-4.1-mini` | 181 / 1041 | 50 / 15 | `5.00e-05` | `0.0007` | `1.57e-05` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 72 / 13 | `5.00e-05` | `0.0007` | `4.63e-11` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `regex-baseline-v1` | 181 / 1041 | 309 / 12 | `5.00e-05` | `0.0007` | `9.88e-76` | Significant (Holm p < 0.05) |
| `gemini-3.5-flash` | `meta-llama/llama-3.3-70b-instruct` | 181 / 1041 | 42 / 26 | `0.1406` | `0.5624` | `0.0681` | No difference detected |
| `gemini-3.5-flash` | `openai/gpt-4.1-mini` | 181 / 1041 | 30 / 36 | `0.5452` | `1.0000` | `0.5386` | No difference detected |
| `gemini-3.5-flash` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 51 / 33 | `0.1507` | `0.5624` | `0.0630` | No difference detected |
| `gemini-3.5-flash` | `regex-baseline-v1` | 181 / 1041 | 277 / 21 | `5.00e-05` | `0.0007` | `3.67e-58` | Significant (Holm p < 0.05) |
| `meta-llama/llama-3.3-70b-instruct` | `openai/gpt-4.1-mini` | 181 / 1041 | 13 / 35 | `0.0206` | `0.1239` | `0.0021` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 31 / 29 | `0.9284` | `1.0000` | `0.8974` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `regex-baseline-v1` | 181 / 1041 | 268 / 28 | `5.00e-05` | `0.0007` | `2.42e-50` | Significant (Holm p < 0.05) |
| `openai/gpt-4.1-mini` | `qwen/qwen-2.5-72b-instruct` | 181 / 1041 | 45 / 21 | `0.0341` | `0.1705` | `0.0043` | No difference detected |
| `openai/gpt-4.1-mini` | `regex-baseline-v1` | 181 / 1041 | 278 / 16 | `5.00e-05` | `0.0007` | `6.55e-63` | Significant (Holm p < 0.05) |
| `qwen/qwen-2.5-72b-instruct` | `regex-baseline-v1` | 181 / 1041 | 261 / 23 | `5.00e-05` | `0.0007` | `2.91e-52` | Significant (Holm p < 0.05) |
