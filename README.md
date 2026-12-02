# trial-extract-bench

Real-data benchmark evaluating **structured clinical trial extraction**, **verbatim quote-substring checks**, **calibration**, and **selective abstention** across a deterministic regex baseline, open-weight 70B+ LLMs (via OpenRouter), and frontier API models (Anthropic, OpenAI, Google Gemini) using public **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Cohort & Linkage Hygiene

Every `(NCTId, PMID)` join in the raw 200-trial snapshot (`data/silver_trials_200.jsonl`) is verified against PubMed XML `<DataBankList>` accessions, `<PublicationTypeList>`, abstract NCT mentions, and ClinicalTrials.gov start dates (`data/linkage_adjudication_200.jsonl`):

- **Raw fetched snapshot:** `200` trials (`1,200` pinned raw predictions across 6 models)
- **Quarantined & excluded bad joins:** `19` trials (`5` conflicting-trial joins, `14` background/review/guideline/pre-start citations — logged in [data/excluded_trials.json](data/excluded_trials.json))
- **Eligible linked benchmark cohort:** **`181` trials** (`1,041` evaluatable silver slots): **`159` primary single-trial reports** (`91` NCT-verified + `68` metadata-corroborated), **`13` pooled multi-trial reports**, and **`9` substudies/extensions**
- **Eligible AI-assisted reference audit:** **`35` trials** (`210` slots: `157` stated [100% exact-substring verified], `36` unreported, `17` ambiguous excluded from strict scoring; governed by [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md))

## Eligible Silver Leaderboard (N = 181 Trials, 1,041 Slots)

Primary 95% confidence intervals use **trial-clustered percentile bootstrap** (`2,000` whole-trial resamples, `seed=20261202`). Costs are **estimated from recorded API token counts × published per-1M-token provider pricing** (`MODEL_PRESETS`, not reconciled provider invoices): `\$3.62` estimated across all `1,000` raw calls (`\$3.30` on the `181` eligible trials). Latency is client-side wall-clock HTTP round-trip time (includes network RTT, provider queueing, generation, and retry backoff; excludes local disk I/O).

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact (159) | Clinical Masking | Quote Substring Match\* | ECE | p50 Latency | Est. Cost / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.3% | **66.3%** (63.1–69.3%) | 69.4% | 91.4% | 91.8% | 0.172 | 3,992 ms | \$15.49 |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.5% | **62.9%** (59.4–66.2%) | 66.0% | 91.2% | 86.2% | 0.188 | 4,047 ms | \$0.82 |
| `gemini-3.5-flash` | frontier | 100.0% | 79.9% | **62.3%** (58.9–65.6%) | 65.6% | **93.6%** | **95.2%** | 0.178 | 6,554 ms | \$1.04 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.1% | 77.8% | **60.8%** (56.9–64.3%) | 64.1% | 91.6% | 89.8% | 0.180 | **2,991 ms** | **\$0.39** |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.5% | **60.6%** (56.9–64.2%) | 63.5% | **93.6%** | 92.6% | **0.150** | 49,049 ms | \$0.52 |
| `regex-baseline-v1` | baseline | 100.0% | 49.9% | **37.8%** (34.7–40.8%) | 38.9% | 93.2% | 100.0% | 0.109 | 0.3 ms | \$0.00 |

*\*Quote Substring Match checks verbatim text presence (exact or punctuation-normalized substring) in the source abstract only; it does not verify semantic entailment.*

## 35-Trial AI-Assisted Reference Audit (`codebook-v2`)

To separate registry–abstract drift from true extraction errors without mixing denominators, all `35` eligible trials from the stratified 40-trial queue were adjudicated blind to model outputs under [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md) (`audit_kind = "ai_assisted_reference"`). **Paired Silver vs. Reference comparisons use the exact same `151` common stated slots** where both ClinicalTrials.gov and abstract truth are defined (`14.3%` overall registry–abstract drift across `210` audited slots).

| Model | Tier | Stated Exact Acc. (157 slots, Cluster 95% CI) | Paired Silver Acc. (Same 151 Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (36 slots, Cluster 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **96.8%** (93.9–98.8%) | 78.8% | +17.9 pp (+11.8 to +23.8) | 16.7% (6.1–28.2%) | 6 removed / 8 lost |
| `openai/gpt-4.1-mini` | frontier | **96.2%** (91.3–99.4%) | 79.5% | +17.9 pp (+11.8 to +23.8) | 5.6% (0.0–14.0%) | 0 removed / 0 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **95.5%** (91.5–98.7%) | 78.8% | +17.2 pp (+11.0 to +23.2) | **0.0%** (0.0–13.3%) | 0 removed / 2 lost |
| `gemini-3.5-flash` | frontier | **93.6%** (88.8–97.6%) | 77.5% | +17.2 pp (+11.0 to +23.2) | **0.0%** (0.0–13.3%) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **93.0%** (85.2–98.6%) | 76.8% | +17.2 pp (+11.0 to +23.2) | **0.0%** (0.0–13.3%) | 0 removed / 8 lost |
| `regex-baseline-v1` | baseline | **51.0%** (44.0–57.7%) | 42.4% | +9.3 pp (+5.0 to +13.8) | **0.0%** (0.0–13.3%) | 0 removed / 22 lost |

Full trial-clustered paired permutation + Holm-Bonferroni tables (`15` pairs), mutually exclusive slot dispositions, and orthogonal quote-audit flags are in [artifacts/BENCHMARK_REPORT.md](artifacts/BENCHMARK_REPORT.md) and [artifacts/benchmark_summary.json](artifacts/benchmark_summary.json).

## Key Empirical Findings

1. **Paired registry-drift lift (`+17.2` to `+17.9` pp on identical slots):**
   - Comparing strictly on the `151` common stated slots (avoiding cross-denominator comparisons between the 181-trial cohort and the 35-trial audit), LLM accuracy improves from `76.8%–79.5%` (against CT.gov silver labels) to `93.0%–96.8%` (against verbatim abstract truth)—driven primarily by blinding granularity (`TRIPLE`/`QUADRUPLE` in CT.gov vs. `"double-blind"` in abstracts) and screened-vs.-analyzed enrollment differences.
2. **Trial-clustered Holm-Bonferroni inference prevents false-positive significance:**
   - Across `181` paired trials (`1,041` slots) with Holm-Bonferroni FWER adjustment across all `15` pairwise tests (`α = 0.05`), `claude-sonnet-4-6` significantly outperforms every other model (`p_holm = 0.0007`), and all five LLMs decisively outperform `regex-baseline-v1` (`p_holm = 0.0007`).
   - Among `openai/gpt-4.1-mini` (`62.9%`), `gemini-3.5-flash` (`62.3%`), `meta-llama/llama-3.3-70b-instruct` (`60.8%`), and `qwen/qwen-2.5-72b-instruct` (`60.6%`), **no statistically significant difference in silver accuracy is detected** (`p_holm = 0.1239–1.0000`), shifting model selection to secondary reliability axes: verbatim quote-substring match (`95.2%` Gemini vs. `86.2%` GPT-4.1 mini), schema validity (`100.0%` Gemini vs. `95.6%–96.1%` open-weight), latency (`2.99 s` Llama vs. `49.05 s` Qwen), calibration (`ECE 0.150` Qwen), and estimated cost (`$0.39/1k` Llama).
3. **Selective abstention trades unsupported extractions against valid recall:**
   - On the 35-trial reference audit, `claude-sonnet-4-6` commits `6/36` (`16.7%`) unsupported extractions on unreported fields (vs. `0/36` for Gemini 3.5 Flash, Llama 3.3 70B, Qwen 2.5 72B, and regex). Raising the confidence threshold to `τ = 0.85` removes **`6/6` (`100%`)** of Claude Sonnet's unsupported extractions **while also filtering out `8` valid correct stated answers (`152 → 144`)** into human review.
   - On the 181-trial silver cohort, thresholding `claude-sonnet-4-6` at `τ = 0.95` lowers automated error rate from `22.3%` (at `85.3%` coverage) to `16.4%` (at `65.5%` coverage, routing `34.5%` of slots to human review).

## Reproduce Offline (No API Keys Required)

```bash
uv sync --extra dev
uv run ruff format --check src tests && uv run ruff check src tests
uv run pytest -v
uv run trial-extract-bench baseline --check
uv run trial-extract-bench compare
```

## License & Data Rights

Software code is MIT-licensed ([LICENSE](LICENSE)). ClinicalTrials.gov registry records are public U.S. Government works; publisher-authored PubMed abstract text may carry separate publisher copyright terms—see [data/PROVENANCE.md](data/PROVENANCE.md) for the full provenance and redistribution notice.
