# Benchmark Report — `trial-extract-bench`

- **Silver Trials:** `200` (ClinicalTrials.gov v2 + NCBI PubMed)
- **Audited Reference Trials:** `40` (Antigravity AI-Assisted Verbatim Reference Audit (blind to model outputs))
- **Models Evaluated:** `6`

## Leaderboard (Silver Benchmark)

| Model | Tier | Coverage | Exact Acc. | Precision (Answered) | Masking (Clinical) | Grounded | ECE | p50 Latency | Cost / 1k Trials |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 81.6% | **62.2%** | 76.2% | 90.9% | 92.0% | 0.180 | 3963.7 ms | $15.37 |
| `openai/gpt-4.1-mini` | frontier | 76.7% | **59.0%** | 76.9% | 91.5% | 86.5% | 0.199 | 3996.5 ms | $0.80 |
| `gemini-3.5-flash` | frontier | 75.8% | **58.4%** | 77.0% | 93.8% | 95.2% | 0.187 | 6552.7 ms | $1.02 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 74.1% | **56.7%** | 76.5% | 91.8% | 89.7% | 0.191 | 2786.8 ms | $0.39 |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 72.6% | **56.7%** | 78.1% | 93.0% | 92.8% | 0.159 | 48638.6 ms | $0.51 |
| `regex-baseline-v1` | baseline | 46.8% | **35.4%** | 75.5% | 93.4% | 100.0% | 0.110 | 0.3 ms | $0.00 |

## 40-Trial Verbatim Reference Audit (Abstract Truth & Null Discipline)

- **Stated Abstract Slots:** `185` | **Unreported Slots:** `55` | **Registry–Abstract Drift Rate:** `15.8%`

| Model | Tier | Stated Exact Acc. (95% CI) | Hallucination Rate on Unreported (95% CI) |
| :--- | :--- | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **92.4%** (87.7%–95.4%) | 14.5% (7.6%–26.2%) |
| `openai/gpt-4.1-mini` | frontier | **90.8%** (85.8%–94.2%) | 5.5% (1.9%–14.8%) |
| `gemini-3.5-flash` | frontier | **88.6%** (83.3%–92.5%) | 0.0% (0.0%–6.5%) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **88.6%** (83.3%–92.5%) | 1.8% (0.3%–9.6%) |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **90.3%** (85.2%–93.8%) | 0.0% (0.0%–6.5%) |
| `regex-baseline-v1` | baseline | **48.6%** (41.5%–55.8%) | 0.0% (0.0%–6.5%) |

## Pairwise Exact McNemar Significance Tests

| Model A | Model B | Paired Slots | A-Only Correct | B-Only Correct | Exact p-value | Significant (p < 0.05) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | `gemini-3.5-flash` | 1151 | 58 | 14 | 0.000000 | Yes |
| `claude-sonnet-4-6` | `meta-llama/llama-3.3-70b-instruct` | 1151 | 75 | 12 | 0.000000 | Yes |
| `claude-sonnet-4-6` | `openai/gpt-4.1-mini` | 1151 | 53 | 16 | 0.000009 | Yes |
| `claude-sonnet-4-6` | `qwen/qwen-2.5-72b-instruct` | 1151 | 77 | 14 | 0.000000 | Yes |
| `claude-sonnet-4-6` | `regex-baseline-v1` | 1151 | 321 | 12 | 0.000000 | Yes |
| `gemini-3.5-flash` | `meta-llama/llama-3.3-70b-instruct` | 1151 | 46 | 27 | 0.034416 | Yes |
| `gemini-3.5-flash` | `openai/gpt-4.1-mini` | 1151 | 31 | 38 | 0.470369 | No |
| `gemini-3.5-flash` | `qwen/qwen-2.5-72b-instruct` | 1151 | 53 | 34 | 0.053003 | No |
| `gemini-3.5-flash` | `regex-baseline-v1` | 1151 | 286 | 21 | 0.000000 | Yes |
| `meta-llama/llama-3.3-70b-instruct` | `openai/gpt-4.1-mini` | 1151 | 14 | 40 | 0.000535 | Yes |
| `meta-llama/llama-3.3-70b-instruct` | `qwen/qwen-2.5-72b-instruct` | 1151 | 32 | 32 | 1.000000 | No |
| `meta-llama/llama-3.3-70b-instruct` | `regex-baseline-v1` | 1151 | 275 | 29 | 0.000000 | Yes |
| `openai/gpt-4.1-mini` | `qwen/qwen-2.5-72b-instruct` | 1151 | 48 | 22 | 0.002548 | Yes |
| `openai/gpt-4.1-mini` | `regex-baseline-v1` | 1151 | 288 | 16 | 0.000000 | Yes |
| `qwen/qwen-2.5-72b-instruct` | `regex-baseline-v1` | 1151 | 269 | 23 | 0.000000 | Yes |
