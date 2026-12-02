# trial-extract-bench

Real-data benchmark evaluating **structured clinical trial extraction**, **verbatim quote grounding**, **confidence calibration**, and **selective abstention** across a deterministic regex baseline, open-weight 70B+ LLMs (via OpenRouter), and frontier API models (Anthropic, OpenAI, Google Gemini) using **200 real public ClinicalTrials.gov v2 + NCBI PubMed records** (`1,151` evaluatable trial-field slots).

## Headline Results (200 Real Trials, 6 Models)

| Model | Tier | Schema Valid | Coverage | Exact Acc. (95% CI) | Precision (Answered) | Masking (Clinical) | Quote Grounded | ECE (10-bin) | p50 Latency | Cost / 1k Trials |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-4-6` | frontier | 100.0% | 81.6% | **62.2%** (59.4–65.0%) | 76.2% | 90.9% | 92.0% | 0.180 | 3,964 ms | \$15.37 |
| `openai/gpt-4.1-mini` | frontier | 99.0% | 76.7% | **59.0%** (56.1–61.8%) | 76.9% | 91.5% | 86.5% | 0.199 | 3,997 ms | \$0.80 |
| `gemini-3.5-flash` | frontier | 100.0% | 75.8% | **58.4%** (55.5–61.2%) | 77.0% | **93.8%** | **95.2%** | 0.187 | 6,553 ms | \$1.02 |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | 96.0% | 74.1% | **56.7%** (53.8–59.6%) | 76.5% | 91.8% | 89.7% | 0.191 | **2,787 ms** | **\$0.39** |
| `qwen/qwen-2.5-72b-instruct` | open_weight | 96.0% | 72.6% | **56.7%** (53.8–59.6%) | **78.1%** | 93.0% | 92.8% | **0.159** | 48,639 ms | \$0.51 |
| `regex-baseline-v1` | baseline | 100.0% | 46.8% | **35.4%** (32.7–38.2%) | 75.5% | 93.4% | 100.0% | 0.110 | 0.3 ms | \$0.00 |

Full pairwise exact McNemar significance tables and pinned artifacts are in [artifacts/BENCHMARK_REPORT.md](artifacts/BENCHMARK_REPORT.md) and [artifacts/benchmark_summary.json](artifacts/benchmark_summary.json). Total actual API spend for all 1,000 live LLM extractions was **\$3.62**.

## 40-Trial Verbatim Reference Audit (Abstract Truth & Null Discipline)

To separate true extraction errors from **ClinicalTrials.gov-vs.-PubMed registry drift** and measure **hallucination rate on unreported fields**, all `40` stratified trials in `data/gold_audit_queue_40.jsonl` (`240` slots) were audited blind to model outputs with programmatic exact-substring verification (`185/185` stated slots verified verbatim in the PubMed abstract; `55` unreported slots; `15.8%` true registry–abstract drift; recorded in [data/gold_audit_40.jsonl](data/gold_audit_40.jsonl) as an AI-assisted verbatim reference audit open to author override via `audit`).

| Model | Tier | Stated Exact Acc. (95% CI) | Hallucination Rate on Unreported (95% CI) |
| :--- | :--- | :---: | :---: |
| `claude-sonnet-4-6` | frontier | **92.4%** (87.7–95.4%) | 14.5% (7.6–26.2%) |
| `openai/gpt-4.1-mini` | frontier | **90.8%** (85.8–94.2%) | 5.5% (1.9–14.8%) |
| `qwen/qwen-2.5-72b-instruct` | open_weight | **90.3%** (85.2–93.8%) | **0.0%** (0.0–6.5%) |
| `gemini-3.5-flash` | frontier | **88.6%** (83.3–92.5%) | **0.0%** (0.0–6.5%) |
| `meta-llama/llama-3.3-70b-instruct` | open_weight | **88.6%** (83.3–92.5%) | 1.8% (0.3–9.6%) |
| `regex-baseline-v1` | baseline | **48.6%** (41.5–55.8%) | **0.0%** (0.0–6.5%) |

## Key Empirical Findings

1. **Silver accuracy understates true abstract extraction by ~30 points—and hides over-inference:**
   - Against verbatim abstract truth (`185` stated slots), LLM exact accuracy jumps from `56.7%–62.2%` (silver) to **`88.6%–92.4%`**, because `15.8%` of registry slots genuinely differ from the linked PubMed abstract (blinding granularity drift, screened-vs.-analyzed `N`, interim/substudy reports, pooled multi-trial papers, and non-primary background citations) and `22.9%` of fields are omitted from abstracts altogether.
   - `claude-sonnet-4-6` leads on stated accuracy (`92.4%`), but achieves part of its silver-coverage lead via **over-inference on unreported fields (`14.5%`, `8/55` slots)**—such as inferring `DOUBLE_BLIND` from `"or placebo"` or `is_randomized=True` from `"controlled trials"` on a non-randomized trial (`NCT01956123`). Crucially, **all `8/8` of those over-inferences carry confidence `≤ 0.82`**, so thresholding at `τ = 0.85` eliminates `100%` of them.
   - Meanwhile, `qwen/qwen-2.5-72b-instruct` (`90.3%` stated accuracy, `0.0%` hallucination rate, `$0.51/1k`) and `gemini-3.5-flash` (`88.6%` stated accuracy, `0.0%` hallucination rate, `95.2%` quote grounding, `100.0%` schema validity, `$1.02/1k`) exhibit zero unstated hallucinations.

2. **Frontier vs. open-weight Pareto frontier (paired McNemar tests, `n = 1,151` slots):**
   - `claude-sonnet-4-6` leads significantly over every comparator (`p = 0.000009` vs. `gpt-4.1-mini`; `p < 1e-6` vs. `gemini-3.5-flash`, both open-weight models, and regex), at ~19× the cost of `gpt-4.1-mini`.
   - `openai/gpt-4.1-mini` (`59.0%`) and `gemini-3.5-flash` (`58.4%`) are statistically tied on exact accuracy (`p = 0.470`), but `gemini-3.5-flash` achieves substantially stronger verbatim quote grounding (`95.2%` vs. `86.5%`, `42` vs. `119` ungrounded quotes) and `100.0%` schema validity.
   - `meta-llama/llama-3.3-70b-instruct` and `qwen/qwen-2.5-72b-instruct` tie identically on exact accuracy (`56.7%`, `p = 1.000`), revealing a clear speed-vs.-calibration split: Llama 3.3 70B is 17× faster (`2.8s` vs. `48.6s` p50) and cheapest (`$0.39/1k`), while Qwen 2.5 72B delivers the highest precision when answered (`78.1%`) and best LLM calibration (`ECE = 0.159`).
   - All five LLMs decisively outperform the deterministic regex baseline (`p < 1e-6`), raising exact accuracy by `+21.3` to `+26.8` percentage points—driven primarily by `arm_count` (`67.0%–80.0%` vs. `8.0%`) and `enrollment_n` (`51.5%–54.0%` vs. `18.5%`).

3. **Strict schema enforcement catches real domain enum drift:**
   - `claude-sonnet-4-6` and `gemini-3.5-flash` passed strict Pydantic v2 validation on `200/200` trials (`100.0%`).
   - `openai/gpt-4.1-mini` (`99.0%`, `2/200` failures), `llama-3.3-70b` (`96.0%`, `8/200`), and `qwen-2.5-72b` (`96.0%`, `8/200`) failed primarily by inventing out-of-schema clinical labels (e.g., `PHASE1`, `PHASE1_2`, `PHASE3_4`, `VACCINE`, `RADIATION`, `CELL_THERAPY`, `TRIPLE_BLIND`) when abstracts described substudies or finer concepts rather than abstaining (`null`).

4. **Registry-vs.-abstract granularity drift dominates blinding errors:**
   - ClinicalTrials.gov records `71/200` trials as `TRIPLE` or `QUADRUPLE` masking while their published PubMed abstracts describe them as *"double-blind"*. Strict 4-class masking precision sits at `44.6%–51.0%`, jumping to `90.9%–93.8%` under clinically collapsed blinding (`DOUBLE_PLUS_BLIND`), accounting for `50–57` apparent mismatches per LLM.
   - Similarly, on `enrollment_n`, allowing ±5% tolerance (screened vs. randomized vs. ITT analyzed counts) lifts LLM precision when answered from `59.3%–61.3%` to `69.4%–71.4%`.

5. **Selective abstention cuts error rates on high-confidence automation:**
   - All LLMs remain somewhat overconfident (`ECE 0.159–0.199`), yet thresholding confidence at `τ = 0.95` drops `claude-sonnet-4-6` error rate from `23.7%` (at `81.6%` coverage) to `16.9%` (at `61.1%` coverage, routing `38.9%` of slots to human review)—and thresholding at `τ = 0.85` eliminates `8/8` (`100%`) of Claude Sonnet's unstated-field over-inferences on the 40-trial audit.

## Reproduce Offline (No API Keys Required)

All 200 real trial records and all 1,200 model predictions (`6 × 200`) are pinned in-repo so anyone can verify tests, deterministic baseline parity, and aggregate metrics offline:

```bash
uv sync --extra dev
uv run ruff format --check src tests && uv run ruff check src tests
uv run pytest -v
uv run trial-extract-bench baseline --check
uv run trial-extract-bench compare
```

## Running Models Live

1. Copy `.env.example` to `.env` (gitignored) and populate API keys (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`; optional `OPENAI_API_KEY`).
2. Inspect configured presets, API key readiness, and estimated one-time token cost:
   ```bash
   uv run trial-extract-bench models
   ```
3. Run one preset (or `--all`) with resumable per-`NCTId` checkpoints and worker concurrency:
   ```bash
   uv run trial-extract-bench run --preset qwen-2.5-72b --limit 5
   uv run trial-extract-bench run --all --workers 6
   uv run trial-extract-bench compare
   ```

## Human Gold Audit (40 Stratified Trials)

```bash
uv run trial-extract-bench audit
```

Progress appends safely to `data/gold_audit_40.jsonl` so you can audit in short sessions and resume anytime. Re-running `uv run trial-extract-bench compare` automatically folds human-audited `hallucination_rate_on_unreported` and `registry_abstract_drift_rate` into `artifacts/benchmark_summary.json` at `$0`.

## Public Data Provenance

See [data/PROVENANCE.md](data/PROVENANCE.md) for exact ClinicalTrials.gov v2 and PubMed E-utilities query criteria, snapshot timestamp, SHA-256 digest, and class distributions. All data are public federal biomedical records; no private or proprietary clinical records are used.
