# trial-extract-bench

Real-data benchmark evaluating **structured clinical trial extraction**, **verbatim quote-substring checks**, **calibration**, and **selective abstention** across a deterministic regex baseline, open-weight 70B+ LLMs (via OpenRouter), and frontier API models (Anthropic, OpenAI, Google Gemini) using **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Cohort & Fail-Closed Linkage Hygiene

Every `(NCTId, PMID)` join in the 200-trial snapshot (distributed as prose-free ID + SHA-256 manifests in `data/silver_manifest_200.jsonl` and `data/gold_audit_queue_manifest_40.jsonl`, sampled under an explicit **1–2 unique `RESULT` PMID** intake cap deduplicated by `nct_id`, and hydrated locally via `uv run trial-extract-bench hydrate`) is bound to live title and abstract SHA-256 bytes (`article_title_sha256`, `abstract_sha256`) and adjudicated separately for **study identity** and **publication role** (`data/linkage_adjudication_200.jsonl`). Scoring and resume share the same live-byte lineage predicate (`prediction_matches_trial`), fail closed on tampered bytes or missing/duplicate/stale adjudications, and enforce `eligible_for_silver` and `eligible_for_gold` independently:

- **Raw fetched snapshot:** `200` trials (`1,200` pinned predictions across 6 models; `6` replaced trials enforce live `(nct_id, pmid, abstract_sha256)` lineage — `36/36` lineage-verified, `35/36` schema-valid [`1` Qwen `'RADIATION'` enum error on `NCT01672892`], `137` exact + `6` normalized-only + `2` ungrounded quotes across `145` non-null valid fields; new runs stamp versioned complete-input `input_sha256` covering title, abstract, system prompt, serialized user prompt, and prompt version, while historical pre-`input-v1` rows are never backfilled and are accepted only under explicit verified snapshot bindings `<= 2026-12-02T22:20:00Z`)
- **Quarantined & excluded bad joins:** `18` trials (`5` conflicting-trial joins, `13` background/review/guideline/pre-start citations — logged in [data/excluded_trials.json](data/excluded_trials.json))
- **Eligible linked benchmark cohort:** **`182` trials** (`1,047` evaluatable silver slots): **`145` primary single-trial reports** (`81` NCT-verified + `64` metadata-corroborated; `838` slots), **`14` pooled multi-trial reports** (`81` slots), and **`23` substudies, interim analyses, or extensions** (`128` slots)
- **Pending replacement candidates:** `0`
- **Eligible AI-assisted reference audit:** **`36` unique, live-digest-bound trials** (`216` slots: `156` stated [100% exact-substring verified], `40` unreported, `20` ambiguous excluded from strict scoring; governed by [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md))

## Eligible Silver Leaderboard (N = 182 Trials, 1,047 Slots)

- **Confidence intervals:** Trial-clustered percentile bootstrap (`2,000` whole-trial resamples, `seed=20261202`), falling back to cluster-count Wilson intervals (`†`) when an observed rate is `0%` or `100%`.
- **Cost provenance (row-level `cost_source`):** Aggregated strictly per row so OpenRouter rate-card fallbacks cannot count as provider-reported. Across `1,000` raw LLM calls: `18` verified `provider_reported` rows (`$0.01` raw / `$0.01` eligible), `12` verified `rate_card_estimate` rows (`$0.10` raw / `$0.10` eligible), and `970` legacy untagged API rows (`$3.52` raw / `$3.22` eligible: `$0.33` OpenRouter legacy + `$3.19` direct Anthropic/Gemini legacy); combined **`$3.63` raw / `$3.33` eligible**; regex baseline is `$0.00` local Python.
- **Latency boundary:** Elapsed client-side time for the **final successful provider call**, including HTTP round-trip and JSON response decoding, and excluding prior retry backoff and local disk writes.
- **Schema, quotes, confidence & masking scope:** The prompt requests verbatim quotes while Pydantic allows `quote: null` on non-null answers (with standard primitive coercion enabled); missing or non-matching quotes are tracked separately via `quote_audit_flags`. Confidence scores are **model-reported `[0, 1]` values** (not calibrated probabilities). **Masking (Coarsened)** reports agreement after coarsening `DOUBLE_BLIND` and `TRIPLE_OR_QUADRUPLE_BLIND` into `DOUBLE_PLUS_BLIND`.

| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact (145) | Masking (Coarsened) | Quote Substring Match\* | ECE | p50 Call Time | Cost / 1k (Basis) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 85.6% | **67.0%** (63.6–69.9%) | **71.4%** | 91.5% | 91.9% | 0.165 | 3,997 ms | $15.51 (est.+legacy) |
| `openai/gpt-4.1-mini` | frontier | 98.9% | 81.0% | **63.7%** (60.2–67.0%) | 68.7% | 91.4% | 86.4% | 0.184 | 4,048 ms | $0.82 (prov.+legacy) |
| `gemini-3.5-flash` | frontier | 100.0% | 80.2% | **63.1%** (59.6–66.4%) | 68.0% | **93.7%** | **95.2%** | 0.170 | 6,553 ms | $1.04 (est.+legacy) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.2% | 78.3% | **61.7%** (57.8–65.3%) | 66.8% | 91.7% | 89.9% | 0.176 | **2,915 ms** | **$0.39 (prov.+legacy)** |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 95.6% | 76.6% | **61.1%** (57.2–64.8%) | 65.5% | **93.8%** | 92.9% | **0.148** | 48,330 ms | $0.52 (prov.+legacy) |
| `regex-baseline-v1` | baseline | 100.0% | 50.3% | **38.4%** (35.3–41.4%) | 40.5% | 93.3% | 100.0% | 0.108 | 0.3 ms | $0.00 (local) |

*\*Quote Substring Match checks verbatim text presence (exact or punctuation-normalized substring) in the source abstract only; it does not verify semantic entailment.*

## 36-Trial AI-Assisted Reference Audit (`codebook-v2`)

All `36` eligible trials from the stratified 40-trial queue were adjudicated under [docs/AUDIT_CODEBOOK.md](docs/AUDIT_CODEBOOK.md) (`audit_kind = "ai_assisted_reference"`). **Model-output blindness applies only to the initial first pass** (`2026-12-02T17:52:48Z`); later codebook revisions occurred after model predictions existed in the repository and are logged in `revision_history` (no independently sealed pre-run blindness artifact is retained). To revise or upgrade an existing completed row via the human audit CLI, pass `--revise <NCTId> --reviewer "<Your Name>"`.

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
   - Separating publication roles across the `182` eligible trials reveals a sharp accuracy gradient against registry labels: LLM exact accuracy averages **`65.5%–71.4%`** on `145` primary single-trial reports (`838` slots), drops to **`46.9%–51.9%`** on `14` pooled multi-trial reports (`81` slots), and falls to **`37.5%–47.7%`** on `23` substudies, interim analyses, or extensions (`128` slots).
   - Comparing strictly on the **`151` common stated slots** of the 36-trial reference audit, LLM accuracy rises from `77.5%–79.5%` (against CT.gov silver labels) to `94.7%–97.4%` (against verbatim abstract truth)—a paired lift of **`+17.2` to `+17.9` pp** (`26/151` to `27/151` slots), driven mainly by blinding label coarsening (`TRIPLE`/`QUADRUPLE` in CT.gov vs. `"double-blind"` in abstracts) and cohort-vs.-total enrollment differences.
2. **Trial-clustered Holm-Bonferroni inference prevents false-positive significance:**
   - Across `182` paired trials (`1,047` slots) with Holm-Bonferroni FWER adjustment across all `15` pairwise tests (`α = 0.05`), `claude-sonnet-4-6` significantly outperforms every other model (`p_holm = 0.0007`), and all five LLMs decisively outperform `regex-baseline-v1` (`p_holm = 0.0007`).
   - Among `openai/gpt-4.1-mini` (`63.7%`), `gemini-3.5-flash` (`63.1%`), `meta-llama/llama-3.3-70b-instruct` (`61.7%`), and `qwen/qwen-2.5-72b-instruct` (`61.1%`), **no statistically significant difference in silver accuracy is detected** (`p_holm = 0.1251–1.0000`), shifting selection to quote-substring match (`95.2%` Gemini vs. `86.4%` GPT-4.1 mini), schema validity (`100.0%` Gemini vs. `95.6%–96.2%` open-weight), call time (`2.91 s` Llama vs. `48.33 s` Qwen), calibration (`ECE 0.148` Qwen), and cost (`$0.39/1k` prov.+legacy Llama).
3. **Selective abstention trades unsupported extractions against valid recall:**
   - On the 36-trial reference audit, `claude-sonnet-4-6` commits `8/40` (`20.0%`) unsupported extractions on unreported fields (vs. `0/40` for Gemini 3.5 Flash, Qwen 2.5 72B, and regex; `1/40` for Llama 3.3 70B; `3/40` for GPT-4.1 mini). Raising the model-reported confidence threshold to `τ = 0.85` removes **`8/8` (`100%`)** of Claude Sonnet's unsupported extractions **while also filtering out `7` correct stated answers (`152 → 145`)** into human review.
   - On the 182-trial silver cohort, thresholding `claude-sonnet-4-6` at `τ = 0.95` lowers automated error rate from `21.8%` (at `85.6%` coverage) to `16.2%` (at `66.2%` coverage, routing `33.8%` of slots to human review: `151` explicit abstentions + `203` threshold-routed).

## Reproduce (No LLM API Keys Required)

```bash
uv sync --extra dev
uv run ruff format --check src tests && uv run ruff check src tests

# 1. Pure offline unit & manifest integrity checks (no network required)
uv run pytest -v

# 2. One-time local PubMed hydration from public NCBI E-utilities (verifies exact SHA-256 parity)
uv run trial-extract-bench hydrate

# 3. Full-text hydrated integrity checks, regex baseline parity, and report regeneration
uv run pytest -v
uv run trial-extract-bench baseline --check
uv run trial-extract-bench compare

# Human audit revision of a completed AI-assisted trial:
uv run trial-extract-bench audit --revise NCT00106171 --reviewer "Your Name"
```

## License & Third-Party Data Rights

Software code, schemas, tests, and original evaluation annotations are MIT-licensed ([LICENSE](LICENSE)). The MIT license does **not** relicense third-party registry content or publisher-copyrighted abstracts. To avoid redistributing full publisher-copyrighted PubMed abstracts, `HEAD` distributes **prose-free ID + SHA-256 manifests** (`data/silver_manifest_200.jsonl`, `data/gold_audit_queue_manifest_40.jsonl`) plus `uv run trial-extract-bench hydrate` (fetching into gitignored local files with live SHA-256 verification), and omits `abstract_excerpt` prose from `artifacts/benchmark_summary.json` and the companion portfolio demo. ClinicalTrials.gov records remain governed by the [ClinicalTrials.gov Terms and Conditions](https://clinicaltrials.gov/about-site/terms-conditions) (sponsor-submitted records are not uniformly U.S. Government works), and short field-level verbatim quotes in `data/gold_audit_40.jsonl` and pinned prediction JSONLs are inventoried in [data/PROVENANCE.md](data/PROVENANCE.md).
