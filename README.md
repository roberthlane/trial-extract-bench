# trial-extract-bench

Real-data benchmark evaluating **structured clinical trial extraction**, **verbatim quote-substring checks**, **calibration**, and **selective abstention** across a deterministic regex baseline, open-weight 70B+ LLMs (via OpenRouter), and frontier API models (Anthropic, OpenAI, Google Gemini) using **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Cohort & Fail-Closed Linkage Hygiene

Every `(NCTId, PMID, abstract_sha256)` join in the 200-trial snapshot (`data/silver_trials_200.jsonl`) is adjudicated separately for **study identity** and **publication role** against PubMed XML `<DataBankList>` accessions, `<PublicationTypeList>`, abstract NCT mentions, ClinicalTrials.gov start/primary-completion dates, and full abstracts (`data/linkage_adjudication_200.jsonl`). Scoring fails closed on missing, duplicate, stale-PMID, or stale-digest adjudications, and enforces `eligible_for_silver` and `eligible_for_gold` independently:

- **Raw fetched snapshot:** `200` trials (`1,200` pinned predictions across 6 models; 4 replaced trials enforce `(nct_id, pmid, abstract_sha256)` lineage on freshly run predictions without reusing old outputs)
- **Quarantined & excluded bad joins:** `19` trials (`5` conflicting-trial joins, `13` background/review/guideline/pre-start citations, `1` protocol-only design paper `NCT01653587` — logged in [data/excluded_trials.json](data/excluded_trials.json))
- **Eligible linked benchmark cohort:** **`181` trials** (`1,041` evaluatable silver slots): **`147` primary single-trial reports** (`83` NCT-verified + `64` metadata-corroborated; `848` slots), **`14` pooled multi-trial reports** (`81` slots), and **`20` substudies/extensions** (`112` slots)
- **Pending replacement candidates:** `3` trials (`NCT01653587 → PMID 27514319` quarantined protocol, `NCT03015220 → PMID 32333876` PIONEER 10 QoL substudy, `NCT01525901 → PMID 35395866` pilot cohort) tracked in `data/excluded_trials.json` without unverified predictions
- **Eligible AI-assisted reference audit:** **`36` trials** (`216` slots: `156` stated [100% exact-substring verified], `40` unreported, `20` ambiguous excluded from strict scoring; governed by [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md))

## Eligible Silver Leaderboard (N = 181 Trials, 1,041 Slots)

- **Confidence intervals:** Trial-clustered percentile bootstrap (`2,000` whole-trial resamples, `seed=20261202`), falling back to cluster-count Wilson intervals (`†`) when an observed rate is exactly `0%` or `100%`.
- **Cost basis (separated):** OpenRouter models (`prov.`) record provider-reported `usage.cost` (`$0.34` raw / `$0.31` eligible across 3 models); Anthropic and Gemini (`est.`) use `MODEL_PRESETS` token rate-card estimates (`$3.28` raw / `$2.99` eligible across 2 models); regex baseline is `$0.00` local Python (combined `$3.62` raw / `$3.31` eligible).
- **Latency boundary:** Client-side HTTP round-trip time of the **final timed successful attempt** (excludes prior retry backoff and local disk I/O).
- **Schema & confidence scope:** Pydantic validation permits standard coercion (e.g., numeric strings like `"120"` to `int`) rather than strict non-coercing JSON types; confidence values are **self-reported by the model** (not logprob-calibrated probabilities).

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact (147) | Clinical Masking | Quote Substring Match\* | ECE | p50 RTT | Cost / 1k (Basis) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.4% | **66.6%** (63.5–69.7%) | **71.3%** | 91.5% | 91.8% | 0.168 | 3,995 ms | $15.50 (est.) |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 80.8% | **63.3%** (59.7–66.7%) | 68.4% | 91.3% | 86.2% | 0.186 | 4,016 ms | $0.82 (prov.) |
| `gemini-3.5-flash` | frontier | 100.0% | 80.0% | **62.7%** (59.4–66.1%) | 67.9% | **93.6%** | **95.2%** | 0.173 | 6,552 ms | $1.04 (est.) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.1% | 78.1% | **61.3%** (57.7–65.1%) | 66.6% | 91.7% | 89.8% | 0.177 | **2,991 ms** | **$0.39 (prov.)** |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.4% | **60.7%** (57.1–64.3%) | 65.3% | **93.7%** | 92.8% | **0.151** | 48,434 ms | $0.52 (prov.) |
| `regex-baseline-v1` | baseline | 100.0% | 50.1% | **38.2%** (35.3–41.3%) | 40.2% | 93.3% | 100.0% | 0.107 | 0.3 ms | $0.00 (local) |

*\*Quote Substring Match checks verbatim text presence (exact or punctuation-normalized substring) in the source abstract only; it does not verify semantic entailment.*

## 36-Trial AI-Assisted Reference Audit (`codebook-v2`)

All `36` eligible trials from the stratified 40-trial queue were adjudicated under [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md) (`audit_kind = "ai_assisted_reference"`). The initial pass was drafted blind to model outputs, while subsequent codebook revisions occurred after model runs existed and are logged in `revision_history` (no independently sealed pre-run blindness transcript is retained).

- **Audited slots (`216`):** `156` stated + `40` unreported + `20` ambiguous (excluded from strict scoring and kept separate from strict registry drift).
- **Strict stated registry–abstract disagreements:** `27/156` stated slots (`17.3%`; `27/216 = 12.5%` of all audited slots).
- **Paired Silver vs. Reference comparisons** use the exact same **`151` common stated slots** where both ClinicalTrials.gov and abstract truth are defined, with single-pass rounding from underlying counts.

| Model | Tier | Stated Exact Acc. (156 slots, 95% CI) | Paired Silver Acc. (Same 151 Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (40 slots, 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **97.4%** (94.8–99.4%) | 79.5% | +17.9 pp (+11.7 to +24.5) | 20.0% (10.0–30.6%) | 8 removed / 7 lost |
| `openai/gpt-4.1-mini` | frontier | **96.8%** (91.8–100.0%) | 79.5% | +17.9 pp (+11.7 to +24.5) | 7.5% (0.0–15.6%) | 0 removed / 0 lost |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **96.8%** (93.1–99.4%) | 79.5% | +17.2 pp (+11.0 to +24.0) | **0.0%** (0.0–12.9%†) | 0 removed / 2 lost |
| `gemini-3.5-flash` | frontier | **94.9%** (90.5–98.2%) | 78.1% | +17.2 pp (+11.0 to +24.0) | **0.0%** (0.0–12.9%†) | 0 removed / 0 lost |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **94.2%** (87.1–99.4%) | 77.5% | +17.2 pp (+11.0 to +24.0) | 2.5% (0.0–7.7%) | 0 removed / 8 lost |
| `regex-baseline-v1` | baseline | **51.3%** (43.9–57.9%) | 42.4% | +9.3 pp (+5.1 to +14.4) | **0.0%** (0.0–12.9%†) | 0 removed / 22 lost |

*† Zero-event cluster-count Wilson fallback 95% CI (used when 0 events make percentile bootstrap `[0%, 0%]` degenerate).*

Full trial-clustered paired permutation + Holm-Bonferroni tables (`15` pairs), mutually exclusive slot dispositions, and orthogonal quote-audit flags are in [artifacts/BENCHMARK_REPORT.md](artifacts/BENCHMARK_REPORT.md) and [artifacts/benchmark_summary.json](artifacts/benchmark_summary.json).

## Key Empirical Findings

1. **Publication-role stratification & paired registry-drift lift (`+17.2` to `+17.9` pp on identical slots):**
   - Separating publication roles across the `181` eligible trials reveals a sharp accuracy gradient against registry labels: LLM exact accuracy averages **`65.3%–71.3%`** on `147` primary single-trial reports (`848` slots), drops to **`46.9%–51.9%`** on `14` pooled multi-trial reports (`81` slots), and falls to **`31.2%–41.1%`** on `20` substudies/extensions (`112` slots).
   - Comparing strictly on the **`151` common stated slots** of the 36-trial reference audit, LLM accuracy rises from `77.5%–79.5%` (against CT.gov silver labels) to `94.7%–97.4%` (against verbatim abstract truth)—a paired lift of **`+17.2` to `+17.9` pp** (`26/151` to `27/151` slots), driven mainly by blinding granularity (`TRIPLE`/`QUADRUPLE` in CT.gov vs. `"double-blind"` in abstracts) and cohort-vs.-total enrollment differences.
2. **Trial-clustered Holm-Bonferroni inference prevents false-positive significance:**
   - Across `181` paired trials (`1,041` slots) with Holm-Bonferroni FWER adjustment across all `15` pairwise tests (`α = 0.05`), `claude-sonnet-4-6` significantly outperforms every other model (`p_holm = 0.0007`), and all five LLMs decisively outperform `regex-baseline-v1` (`p_holm = 0.0007`).
   - Among `openai/gpt-4.1-mini` (`63.3%`), `gemini-3.5-flash` (`62.7%`), `meta-llama/llama-3.3-70b-instruct` (`61.3%`), and `qwen/qwen-2.5-72b-instruct` (`60.7%`), **no statistically significant difference in silver accuracy is detected** (`p_holm = 0.1251–1.0000`), shifting selection to quote-substring match (`95.2%` Gemini vs. `86.2%` GPT-4.1 mini), schema validity (`100.0%` Gemini vs. `95.6%–96.1%` open-weight), latency (`2.99 s` Llama vs. `48.43 s` Qwen), calibration (`ECE 0.151` Qwen), and cost (`$0.39/1k` prov. Llama).
3. **Selective abstention trades unsupported extractions against valid recall:**
   - On the 36-trial reference audit, `claude-sonnet-4-6` commits `8/40` (`20.0%`) unsupported extractions on unreported fields (vs. `0/40` for Gemini 3.5 Flash, Qwen 2.5 72B, and regex; `1/40` for Llama 3.3 70B; `3/40` for GPT-4.1 mini). Raising the model-reported confidence threshold to `τ = 0.85` removes **`8/8` (`100%`)** of Claude Sonnet's unsupported extractions **while also filtering out `7` correct stated answers (`152 → 145`)** into human review.
   - On the 181-trial silver cohort, thresholding `claude-sonnet-4-6` at `τ = 0.95` lowers automated error rate from `22.0%` (at `85.4%` coverage) to `16.3%` (at `65.9%` coverage, routing `34.1%` of slots to human review: `152` explicit abstentions + `203` threshold-routed).

## Reproduce Offline (No API Keys Required)

```bash
uv sync --extra dev
uv run ruff format --check src tests && uv run ruff check src tests
uv run pytest -v
uv run trial-extract-bench baseline --check
uv run trial-extract-bench compare
```

## License & Third-Party Data Rights

Software code, schemas, tests, and original evaluation annotations are MIT-licensed ([LICENSE](LICENSE)). The MIT license does **not** relicense third-party registry content or publisher-copyrighted abstracts. ClinicalTrials.gov records are governed by the [ClinicalTrials.gov Terms and Conditions](https://clinicaltrials.gov/about-site/terms-conditions) (sponsor-submitted records are not uniformly U.S. Government works), and PubMed abstract prose remains subject to publisher copyright and NCBI/NLM terms of use—see [data/PROVENANCE.md](data/PROVENANCE.md) for the complete provenance record and abstract-prose inventory.
