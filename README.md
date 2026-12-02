# trial-extract-bench

Real-data benchmark evaluating **structured clinical trial extraction**, **verbatim quote-substring checks**, **calibration**, and **selective abstention** across a deterministic regex baseline, open-weight 70B+ LLMs (via OpenRouter), and frontier API models (Anthropic, OpenAI, Google Gemini) using public **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Cohort & Linkage Hygiene

Every `(NCTId, PMID)` join in the 200-trial snapshot (`data/silver_trials_200.jsonl`) is verified against PubMed XML `<DataBankList>` accessions, `<PublicationTypeList>`, abstract NCT mentions, and ClinicalTrials.gov start dates (`data/linkage_adjudication_200.jsonl`):

- **Raw fetched snapshot:** `200` trials (`1,200` pinned predictions across 6 models, strictly verified on `(nct_id, pmid)` parity; 4 bad/substudy PMIDs were replaced with verified CT.gov `RESULT` trial reports and freshly evaluated without reusing old predictions)
- **Quarantined & excluded bad joins:** `17` trials (`4` conflicting-trial joins, `13` background/review/guideline/pre-start citations — logged in [data/excluded_trials.json](data/excluded_trials.json))
- **Eligible linked benchmark cohort:** **`183` trials** (`1,053` evaluatable silver slots): **`162` primary single-trial reports** (`93` NCT-verified + `69` metadata-corroborated), **`13` pooled multi-trial reports**, and **`8` substudies/extensions**
- **Eligible AI-assisted reference audit:** **`36` trials** (`216` slots: `159` stated [100% exact-substring verified], `39` unreported, `18` ambiguous excluded from strict scoring; governed by [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md))

## Eligible Silver Leaderboard (N = 183 Trials, 1,053 Slots)

Primary 95% confidence intervals use **trial-clustered percentile bootstrap** (`2,000` whole-trial resamples, `seed=20261202`). Costs are **estimated from recorded API token counts × published per-1M-token provider pricing** (`MODEL_PRESETS`, not reconciled provider invoices): `$3.62` estimated across all `1,000` pinned raw calls (`$3.34` on the `183` eligible trials). Latency is client-side wall-clock HTTP round-trip time (includes network RTT, provider queueing, generation, and retry backoff; excludes local disk I/O).

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact (162) | Clinical Masking | Quote Substring Match\* | ECE | p50 Latency | Est. Cost / 1k |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.4% | **66.4%** (63.4–69.5%) | 69.2% | 91.5% | 91.9% | 0.170 | 3,992 ms | $15.49 |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.6% | **63.1%** (59.7–66.4%) | 65.9% | 91.3% | 86.3% | 0.188 | 4,008 ms | $0.82 |
| `gemini-3.5-flash` | frontier | 100.0% | 80.0% | **62.4%** (59.2–65.8%) | 65.4% | **93.6%** | **95.2%** | 0.176 | 6,554 ms | $1.04 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.2% | 78.0% | **61.1%** (57.3–64.9%) | 64.0% | 91.7% | 89.9% | 0.178 | **2,838 ms** | **$0.39** |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.4% | **60.5%** (56.6–64.4%) | 63.0% | **93.7%** | 92.7% | **0.150** | 48,434 ms | $0.52 |
| `regex-baseline-v1` | baseline | 100.0% | 50.0% | **37.9%** (34.8–41.0%) | 38.8% | 93.3% | 100.0% | 0.109 | 0.3 ms | $0.00 |

*\*Quote Substring Match checks verbatim text presence (exact or punctuation-normalized substring) in the source abstract only; it does not verify semantic entailment.*

## 36-Trial AI-Assisted Reference Audit (`codebook-v2`)

To separate registry–abstract drift from true extraction errors without mixing denominators, all `36` eligible trials from the stratified 40-trial queue were adjudicated blind to model outputs under [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md) (`audit_kind = "ai_assisted_reference"`). **Paired Silver vs. Reference comparisons use the exact same `153` common stated slots** where both ClinicalTrials.gov and abstract truth are defined (`14.4%` overall registry–abstract drift across `216` audited slots).

| Model | Tier | Stated Exact Acc. (159 slots, Cluster 95% CI) | Paired Silver Acc. (Same 153 Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (39 slots, Cluster 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **96.9%** (94.0–99.4%) | 78.4% | +18.3 pp (+12.3 to +24.8) | 17.9% (7.9–28.6%) | 7 removed / 8 lost |
| `openai/gpt-4.1-mini` | frontier | **96.2%** (91.2–99.4%) | 79.1% | +18.3 pp (+12.3 to +24.8) | 7.7% (0.0–16.2%) | 0 removed / 0 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **95.6%** (91.5–98.8%) | 78.4% | +17.7 pp (+11.6 to +24.2) | **0.0%** (0.0–12.9%) | 0 removed / 2 lost |
| `gemini-3.5-flash` | frontier | **93.7%** (89.0–97.6%) | 77.1% | +17.7 pp (+11.6 to +24.2) | **0.0%** (0.0–12.9%) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **93.1%** (85.4–98.7%) | 76.5% | +17.7 pp (+11.6 to +24.2) | 2.6% (0.0–7.9%) | 0 removed / 8 lost |
| `regex-baseline-v1` | baseline | **50.3%** (42.9–56.8%) | 41.8% | +9.2 pp (+5.0 to +14.2) | **0.0%** (0.0–12.9%) | 0 removed / 22 lost |

Full trial-clustered paired permutation + Holm-Bonferroni tables (`15` pairs), mutually exclusive slot dispositions, and orthogonal quote-audit flags are in [artifacts/BENCHMARK_REPORT.md](artifacts/BENCHMARK_REPORT.md) and [artifacts/benchmark_summary.json](artifacts/benchmark_summary.json).

## Key Empirical Findings

1. **Paired registry-drift lift (`+17.7` to `+18.3` pp on identical slots):**
   - Comparing strictly on the `153` common stated slots (avoiding cross-denominator comparisons between the 183-trial cohort and the 36-trial audit), LLM accuracy improves from `76.5%–79.1%` (against CT.gov silver labels) to `94.1%–97.4%` (against verbatim abstract truth)—driven primarily by blinding granularity (`TRIPLE`/`QUADRUPLE` in CT.gov vs. `"double-blind"` in abstracts) and screened-vs.-analyzed enrollment differences.
2. **Trial-clustered Holm-Bonferroni inference prevents false-positive significance:**
   - Across `183` paired trials (`1,053` slots) with Holm-Bonferroni FWER adjustment across all `15` pairwise tests (`α = 0.05`), `claude-sonnet-4-6` significantly outperforms every other model (`p_holm = 0.0007–0.0010`), and all five LLMs decisively outperform `regex-baseline-v1` (`p_holm = 0.0007`).
   - Among `openai/gpt-4.1-mini` (`63.1%`), `gemini-3.5-flash` (`62.4%`), `meta-llama/llama-3.3-70b-instruct` (`61.1%`), and `qwen/qwen-2.5-72b-instruct` (`60.5%`), **no statistically significant difference in silver accuracy is detected** (`p_holm = 0.1251–0.9411`), shifting model selection to secondary reliability axes: verbatim quote-substring match (`95.2%` Gemini vs. `86.3%` GPT-4.1 mini), schema validity (`100.0%` Gemini vs. `95.6%–96.2%` open-weight), latency (`2.84 s` Llama vs. `48.43 s` Qwen), calibration (`ECE 0.150` Qwen), and estimated cost (`$0.39/1k` Llama).
3. **Selective abstention trades unsupported extractions against valid recall:**
   - On the 36-trial reference audit, `claude-sonnet-4-6` commits `7/39` (`17.9%`) unsupported extractions on unreported fields (vs. `0/39` for Gemini 3.5 Flash, Qwen 2.5 72B, and regex; `1/39` for Llama 3.3 70B; `3/39` for GPT-4.1 mini). Raising the confidence threshold to `τ = 0.85` removes **`7/7` (`100%`)** of Claude Sonnet's unsupported extractions **while also filtering out `8` valid correct stated answers (`154 → 146`)** into human review.
   - On the 183-trial silver cohort, thresholding `claude-sonnet-4-6` at `τ = 0.95` lowers automated error rate from `22.2%` (at `85.4%` coverage) to `16.4%` (at `65.6%` coverage, routing `34.4%` of slots to human review).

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
