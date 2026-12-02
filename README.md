# trial-extract-bench

Real-data benchmark evaluating structured clinical trial extraction, quote grounding, calibration, and selective abstention across deterministic regex baselines, local open-weight LLMs, and frontier API models using public **ClinicalTrials.gov v2** and **NCBI PubMed** records.

## Status

- **Phase 1 (Complete):** Public dataset ingestion (`200` pinned completed Phase 2–4 trials + `40`-trial stratified gold-audit queue), strict Pydantic v2 extraction contract, verbatim/normalized quote-grounding verifier, deterministic regex baseline, statistical evaluation suite (Wilson 95% CIs, Cohen's κ, macro-F1, exact McNemar's test, ECE, Brier score, risk–coverage curves), and offline CI.
- **Phase 2 (Next):** 40-trial human gold audit (`uv run trial-extract-bench audit`) separating abstract-stated ground truth, unreported fields (`null`-discipline), and abstract-vs.-registry drift.
- **Phase 3–4 (Planned):** Multi-model pinned runs comparing local open-weight models and frontier APIs, error taxonomy, and cost–latency–accuracy Pareto analysis.

## Quickstart

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest
uv run trial-extract-bench baseline --check
```

## Public Data Provenance

See [data/PROVENANCE.md](data/PROVENANCE.md) for exact ClinicalTrials.gov v2 and PubMed E-utilities query criteria, snapshot timestamp, SHA-256 digest, and class distributions. All data are public federal biomedical records; no private or proprietary clinical records are used.
