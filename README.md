# trial-extract-bench

Real-data benchmark evaluating structured clinical trial extraction, quote grounding, calibration, and selective abstention across deterministic regex baselines, open-weight LLMs (via OpenRouter), and frontier API models (OpenAI, Anthropic, Google Gemini) using public **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Quickstart

```bash
uv sync --extra dev
uv run ruff format --check src tests && uv run ruff check src tests
uv run pytest
uv run trial-extract-bench baseline --check
```

## Running Frontier + Open-Weight Models

1. Copy `.env.example` to `.env` (gitignored) and add your API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`).
2. Preview configured presets, API key readiness, and estimated one-time token cost:
   ```bash
   uv run trial-extract-bench models
   ```
3. Smoke-test 5 trials before running the full 200-trial benchmark (runs are resumable—completed `NCTId`s are never re-queried):
   ```bash
   uv run trial-extract-bench run --preset qwen-2.5-72b --limit 5
   ```
4. Run all models and regenerate the leaderboard, pairwise McNemar tests, and error taxonomy:
   ```bash
   uv run trial-extract-bench run --all
   uv run trial-extract-bench compare
   ```

## Human Gold Audit (40 Stratified Trials)

```bash
uv run trial-extract-bench audit
```

Progress appends safely to `data/gold_audit_40.jsonl` so you can audit in short sessions and resume anytime.

## Public Data Provenance

See [data/PROVENANCE.md](data/PROVENANCE.md) for exact ClinicalTrials.gov v2 and PubMed E-utilities query criteria, snapshot timestamp, SHA-256 digest, and class distributions. All data are public federal biomedical records; no private or proprietary clinical records are used.
