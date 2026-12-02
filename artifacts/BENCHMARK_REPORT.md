# Benchmark Report — `trial-extract-bench`

- **Raw Snapshot Trials:** `200` → **Quarantined Bad Joins:** `17` → **Eligible Linked Trials:** `183` (`162` primary single-trial reports, `13` pooled multi-trial reports, `8` substudies/extensions)
- **AI-Assisted Reference Audit Trials (Eligible):** `36` (Antigravity AI-Assisted Verbatim Reference Audit (codebook-v2, blind to model outputs))
- **Models Evaluated:** `6`
- **Cost Basis:** Estimated from recorded API token counts × published pricing table (not invoice totals); regex baseline `$0.00` local Python.
- **Quote Check Scope:** Verbatim substring presence in abstract text only (does not verify semantic entailment).

## Eligible Silver Leaderboard (N = 183 Trials)

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Clinical Masking | Quote Substring Match | ECE | p50 Latency | Est. Cost / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.4% | **66.4%** (63.4%–69.5%) | 69.2% | 91.5% | 91.9% | 0.170 | 3992.4 ms | $15.49 |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.6% | **63.1%** (59.7%–66.4%) | 65.9% | 91.3% | 86.3% | 0.188 | 4008.3 ms | $0.82 |
| `gemini-3.5-flash` | frontier | 100.0% | 80.0% | **62.4%** (59.2%–65.8%) | 65.4% | 93.6% | 95.2% | 0.176 | 6553.8 ms | $1.04 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.2% | 78.0% | **61.1%** (57.3%–64.9%) | 64.0% | 91.7% | 89.9% | 0.178 | 2838.2 ms | $0.39 |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.4% | **60.5%** (56.6%–64.4%) | 63.0% | 93.7% | 92.7% | 0.150 | 48434.0 ms | $0.52 |
| `regex-baseline-v1` | baseline | 100.0% | 50.0% | **37.9%** (34.8%–41.0%) | 38.8% | 93.3% | 100.0% | 0.109 | 0.3 ms | $0.00 |

## 36-Trial AI-Assisted Reference Audit (`codebook-v2`)

- **Audited Slots:** `216` = `159` stated + `39` unreported + `18` ambiguous (excluded from strict scoring) | **Registry–Abstract Drift:** `31/216` (`14.4%`)
- **Paired Same-Slot Comparison:** Evaluated strictly on the `153` common stated slots where both ClinicalTrials.gov and abstract truth are defined (no cross-denominator mixing).

| Model | Tier | Stated Exact Acc. (Cluster 95% CI) | Paired Silver Acc. (Same Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (Cluster 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **96.9%** (94.0%–99.4%) | 78.4% | +18.3 pp (+12.3 to +24.8) | 17.9% (7.9%–28.6%) | 7 removed / 8 lost |
| `openai/gpt-4.1-mini` | frontier | **96.2%** (91.2%–99.4%) | 79.1% | +18.3 pp (+12.3 to +24.8) | 7.7% (0.0%–16.2%) | 0 removed / 0 lost |
| `gemini-3.5-flash` | frontier | **93.7%** (89.0%–97.6%) | 77.1% | +17.6 pp (+11.6 to +24.2) | 0.0% (0.0%–12.9%) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **93.1%** (85.4%–98.7%) | 76.5% | +17.6 pp (+11.6 to +24.2) | 2.6% (0.0%–7.9%) | 0 removed / 8 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **95.6%** (91.5%–98.8%) | 78.4% | +17.6 pp (+11.6 to +24.2) | 0.0% (0.0%–12.9%) | 0 removed / 2 lost |
| `regex-baseline-v1` | baseline | **50.3%** (42.9%–56.8%) | 41.8% | +9.2 pp (+5.0 to +14.2) | 0.0% (0.0%–12.9%) | 0 removed / 22 lost |

## Pairwise Trial-Clustered Permutation Tests (Holm-Bonferroni Adjusted, 15 Pairs)

| Model A | Model B | Paired Trials / Slots | A-Only / B-Only | Cluster p (raw) | Cluster p (Holm) | Slot McNemar p (raw) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4-6` | `gemini-3.5-flash` | 183 / 1053 | 56 / 14 | `5.00e-05` | `0.0007` | `4.30e-07` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `meta-llama/llama-3.3-70b-instruct` | 183 / 1053 | 69 / 13 | `5.00e-05` | `0.0007` | `2.26e-10` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `openai/gpt-4.1-mini` | 183 / 1053 | 50 / 15 | `0.0001` | `0.0010` | `1.57e-05` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `qwen/qwen-2.5-72b-instruct` | 183 / 1053 | 75 / 13 | `5.00e-05` | `0.0007` | `9.33e-12` | Significant (Holm p < 0.05) |
| `claude-sonnet-4-6` | `regex-baseline-v1` | 183 / 1053 | 312 / 12 | `5.00e-05` | `0.0007` | `1.38e-76` | Significant (Holm p < 0.05) |
| `gemini-3.5-flash` | `meta-llama/llama-3.3-70b-instruct` | 183 / 1053 | 41 / 27 | `0.2014` | `0.6043` | `0.1143` | No difference detected |
| `gemini-3.5-flash` | `openai/gpt-4.1-mini` | 183 / 1053 | 29 / 36 | `0.4705` | `0.9411` | `0.4570` | No difference detected |
| `gemini-3.5-flash` | `qwen/qwen-2.5-72b-instruct` | 183 / 1053 | 53 / 33 | `0.1177` | `0.4708` | `0.0399` | No difference detected |
| `gemini-3.5-flash` | `regex-baseline-v1` | 183 / 1053 | 279 / 21 | `5.00e-05` | `0.0007` | `1.06e-58` | Significant (Holm p < 0.05) |
| `meta-llama/llama-3.3-70b-instruct` | `openai/gpt-4.1-mini` | 183 / 1053 | 13 / 34 | `0.0267` | `0.1337` | `0.0031` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `qwen/qwen-2.5-72b-instruct` | 183 / 1053 | 35 / 29 | `0.6704` | `0.9411` | `0.5323` | No difference detected |
| `meta-llama/llama-3.3-70b-instruct` | `regex-baseline-v1` | 183 / 1053 | 272 / 28 | `5.00e-05` | `0.0007` | `2.24e-51` | Significant (Holm p < 0.05) |
| `openai/gpt-4.1-mini` | `qwen/qwen-2.5-72b-instruct` | 183 / 1053 | 48 / 21 | `0.0208` | `0.1251` | `0.0016` | No difference detected |
| `openai/gpt-4.1-mini` | `regex-baseline-v1` | 183 / 1053 | 281 / 16 | `5.00e-05` | `0.0007` | `9.67e-64` | Significant (Holm p < 0.05) |
| `qwen/qwen-2.5-72b-instruct` | `regex-baseline-v1` | 183 / 1053 | 263 / 25 | `5.00e-05` | `0.0007` | `2.99e-51` | Significant (Holm p < 0.05) |
