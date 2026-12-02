# Benchmark Report — `trial-extract-bench`

- **Silver Trials:** `200` (ClinicalTrials.gov v2 + NCBI PubMed)
- **Human-Audited Gold Trials:** `0`
- **Models Evaluated:** `1`

## Leaderboard (Silver Benchmark)

| Model | Tier | Coverage | Exact Acc. | Precision (Answered) | Masking (Clinical) | Grounded | ECE | p50 Latency | Cost / 1k Trials |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `regex-baseline-v1` | baseline | 46.8% | **35.4%** | 75.5% | 93.4% | 100.0% | 0.110 | 0.3 ms | $0.00 |
