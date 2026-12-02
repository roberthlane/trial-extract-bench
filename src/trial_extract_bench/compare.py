"""Cross-model benchmark aggregation, pairwise McNemar tests, and error taxonomy."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from .audit_cli import load_jsonl_models
from .grounding import verify_quote
from .metrics import (
    evaluate_against_gold,
    evaluate_against_silver,
    field_matches,
    mcnemar_exact_p,
)
from .runner import MODEL_PRESETS
from .schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    ModelPredictionRecord,
    TrialRecord,
    collapse_masking_clinical,
)

_TIER_BY_MODEL_ID = {spec.model_id: spec.tier for spec in MODEL_PRESETS.values()}


def infer_tier(model_id: str, provider: str) -> str:
    if provider == "deterministic-python" or "regex" in model_id:
        return "baseline"
    if model_id in _TIER_BY_MODEL_ID:
        return _TIER_BY_MODEL_ID[model_id]
    if provider == "openrouter":
        return "open_weight"
    return "frontier"


def compute_error_taxonomy(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
) -> dict[str, int]:
    """Categorize every non-exact trial-field slot into mutually exclusive error buckets."""
    by_nct = {p.nct_id: p for p in predictions}
    counts: Counter[str] = Counter()

    for trial in trials:
        pred_rec = by_nct.get(trial.nct_id)
        for fname in EXTRACTION_FIELDS:
            truth = getattr(trial.registry_labels, fname)
            if truth is None:
                continue
            if not pred_rec or not pred_rec.schema_valid or pred_rec.extraction is None:
                counts["schema_invalid"] += 1
                continue
            ef = pred_rec.extraction.get_field(fname)
            if ef.value is None:
                counts["abstention"] += 1
                continue

            gres = verify_quote(trial.abstract_text, ef.value, ef.quote)
            if gres.status == "ungrounded":
                counts["ungrounded_quote"] += 1
            elif gres.status == "missing_quote":
                counts["missing_quote"] += 1

            if field_matches(fname, truth, ef.value):
                continue

            if fname == "masking_level" and collapse_masking_clinical(
                truth
            ) == collapse_masking_clinical(ef.value):  # type: ignore[arg-type]
                counts["masking_granularity_drift"] += 1
            elif fname == "enrollment_n" and field_matches(
                fname, truth, ef.value, enrollment_tol=0.05
            ):
                counts["enrollment_within_5pct_drift"] += 1
            elif fname == "enrollment_n":
                counts["enrollment_major_mismatch"] += 1
            else:
                counts["wrong_category"] += 1

    return dict(sorted(counts.items()))


def compute_pairwise_mcnemar(
    trials: list[TrialRecord],
    preds_by_model: dict[str, list[ModelPredictionRecord]],
) -> list[dict[str, Any]]:
    """Run exact two-sided McNemar tests over all model pairs on shared trial-field slots."""
    maps = {mid: {p.nct_id: p for p in plist} for mid, plist in preds_by_model.items()}
    results: list[dict[str, Any]] = []
    for m_a, m_b in combinations(sorted(preds_by_model.keys()), 2):
        n_paired = 0
        a_only = 0
        b_only = 0
        for trial in trials:
            pa = maps[m_a].get(trial.nct_id)
            pb = maps[m_b].get(trial.nct_id)
            if not pa or not pb:
                continue
            for fname in EXTRACTION_FIELDS:
                truth = getattr(trial.registry_labels, fname)
                if truth is None:
                    continue
                n_paired += 1
                ok_a = bool(
                    pa.schema_valid
                    and pa.extraction is not None
                    and field_matches(fname, truth, pa.extraction.get_field(fname).value)
                )
                ok_b = bool(
                    pb.schema_valid
                    and pb.extraction is not None
                    and field_matches(fname, truth, pb.extraction.get_field(fname).value)
                )
                if ok_a and not ok_b:
                    a_only += 1
                elif ok_b and not ok_a:
                    b_only += 1
        p_val = mcnemar_exact_p(a_only, b_only)
        results.append(
            {
                "model_a": m_a,
                "model_b": m_b,
                "n_paired_slots": n_paired,
                "a_only_correct": a_only,
                "b_only_correct": b_only,
                "p_value": p_val,
                "significant_p05": p_val < 0.05,
            }
        )
    return results


def sample_inspectable_cases(
    trials: list[TrialRecord],
    preds_by_model: dict[str, list[ModelPredictionRecord]],
    max_cases: int = 12,
) -> list[dict[str, Any]]:
    """Select real NCTId/PMID examples highlighting interesting model disagreements or drift."""
    maps = {mid: {p.nct_id: p for p in plist} for mid, plist in preds_by_model.items()}
    scored: list[tuple[int, TrialRecord]] = []
    for trial in trials:
        disagreements = 0
        for fname in ("enrollment_n", "masking_level", "arm_count", "study_phase"):
            vals = set()
            for mid in preds_by_model:
                rec = maps[mid].get(trial.nct_id)
                if rec and rec.schema_valid and rec.extraction:
                    vals.add(rec.extraction.get_field(fname).value)
            if len(vals) > 1:
                disagreements += 1
            truth = getattr(trial.registry_labels, fname)
            if vals and truth not in vals:
                disagreements += 1
        scored.append((disagreements, trial))

    scored.sort(key=lambda item: (-item[0], item[1].nct_id))
    cases: list[dict[str, Any]] = []
    for _, trial in scored[:max_cases]:
        model_outputs: dict[str, Any] = {}
        for mid in sorted(preds_by_model):
            rec = maps[mid].get(trial.nct_id)
            if rec and rec.schema_valid and rec.extraction:
                model_outputs[mid] = {
                    f: {
                        "value": rec.extraction.get_field(f).value,
                        "confidence": rec.extraction.get_field(f).confidence,
                    }
                    for f in EXTRACTION_FIELDS
                }
        cases.append(
            {
                "nct_id": trial.nct_id,
                "pmid": trial.pmid,
                "journal": trial.journal,
                "pub_year": trial.pub_year,
                "article_title": trial.article_title,
                "abstract_excerpt": trial.abstract_text[:480]
                + ("..." if len(trial.abstract_text) > 480 else ""),
                "registry_labels": {
                    f: getattr(trial.registry_labels, f) for f in EXTRACTION_FIELDS
                },
                "model_outputs": model_outputs,
            }
        )
    return cases


def build_benchmark_report(
    data_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Aggregate all pinned model predictions into benchmark_summary.json and BENCHMARK_REPORT.md."""
    trials: list[TrialRecord] = load_jsonl_models(data_dir / "silver_trials_200.jsonl", TrialRecord)
    if not trials:
        raise RuntimeError(f"Missing silver dataset in {data_dir}")

    gold_path = data_dir / "gold_audit_40.jsonl"
    gold_audits: list[GoldAuditRecord] = (
        load_jsonl_models(gold_path, GoldAuditRecord) if gold_path.exists() else []
    )

    pred_files = sorted(artifacts_dir.glob("*_predictions.jsonl"))
    if not pred_files:
        raise RuntimeError(f"No *_predictions.jsonl files found in {artifacts_dir}")

    preds_by_model: dict[str, list[ModelPredictionRecord]] = {}
    model_reports: list[dict[str, Any]] = []

    for pf in pred_files:
        preds: list[ModelPredictionRecord] = load_jsonl_models(pf, ModelPredictionRecord)
        if not preds:
            continue
        mid = preds[0].model_id
        preds_by_model[mid] = preds
        silver_eval = evaluate_against_silver(trials, preds)
        silver_eval["tier"] = infer_tier(mid, preds[0].provider)
        silver_eval["prediction_file"] = pf.name
        silver_eval["n_predicted_trials"] = len({p.nct_id for p in preds})
        silver_eval["cost_per_1k_trials_usd"] = round(
            (silver_eval["total_cost_usd"] / max(1, len(preds))) * 1000.0, 3
        )
        silver_eval["error_taxonomy"] = compute_error_taxonomy(trials, preds)
        if gold_audits:
            silver_eval["gold_audit"] = evaluate_against_gold(trials, gold_audits, preds)
        model_reports.append(silver_eval)

    model_reports.sort(key=lambda r: (-r["overall_exact_accuracy"], r["total_cost_usd"]))
    pairwise = compute_pairwise_mcnemar(trials, preds_by_model)
    cases = sample_inspectable_cases(trials, preds_by_model)

    summary = {
        "n_silver_trials": len(trials),
        "n_gold_audited_trials": len(gold_audits),
        "gold_audit_auditor": gold_audits[0].auditor if gold_audits else None,
        "models_evaluated": len(model_reports),
        "leaderboard": model_reports,
        "pairwise_mcnemar": pairwise,
        "inspectable_cases": cases,
    }

    (artifacts_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (artifacts_dir / "BENCHMARK_REPORT.md").write_text(
        render_markdown_report(summary), encoding="utf-8"
    )
    return summary


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise GitHub-ready markdown leaderboard and Pareto table."""
    auditor_note = (
        f" ({summary['gold_audit_auditor']})" if summary.get("gold_audit_auditor") else ""
    )
    lines = [
        "# Benchmark Report — `trial-extract-bench`",
        "",
        f"- **Silver Trials:** `{summary['n_silver_trials']}` (ClinicalTrials.gov v2 + NCBI PubMed)",
        f"- **Audited Reference Trials:** `{summary['n_gold_audited_trials']}`{auditor_note}",
        f"- **Models Evaluated:** `{summary['models_evaluated']}`",
        "",
        "## Leaderboard (Silver Benchmark)",
        "",
        "| Model | Tier | Coverage | Exact Acc. | Precision (Answered) | Masking (Clinical) | Grounded | ECE | p50 Latency | Cost / 1k Trials |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in summary["leaderboard"]:
        mask_clin = m["fields"]["masking_level"].get("clinical_collapsed_when_answered")
        mask_str = f"{mask_clin:.1%}" if mask_clin is not None else "—"
        prec_str = (
            f"{m['precision_when_answered']:.1%}"
            if m["precision_when_answered"] is not None
            else "—"
        )
        grd_str = f"{m['quote_grounded_rate']:.1%}" if m["quote_grounded_rate"] is not None else "—"
        ece_str = f"{m['ece_10bin']:.3f}" if m["ece_10bin"] is not None else "—"
        lines.append(
            f"| `{m['model_id']}` | {m['tier']} | {m['overall_coverage']:.1%} | "
            f"**{m['overall_exact_accuracy']:.1%}** | {prec_str} | {mask_str} | "
            f"{grd_str} | {ece_str} | {m['latency_ms_p50']:.1f} ms | "
            f"${m['cost_per_1k_trials_usd']:.2f} |"
        )

    gold_rows = [m for m in summary["leaderboard"] if m.get("gold_audit")]
    if gold_rows:
        sample_g = gold_rows[0]["gold_audit"]
        drift_pct = (
            f"{sample_g['registry_abstract_drift_rate']:.1%}"
            if sample_g.get("registry_abstract_drift_rate") is not None
            else "—"
        )
        lines.extend(
            [
                "",
                f"## {sample_g['n_gold_trials']}-Trial Verbatim Reference Audit (Abstract Truth & Null Discipline)",
                "",
                f"- **Stated Abstract Slots:** `{sample_g['stated_fields_n']}` | **Unreported Slots:** `{sample_g['unreported_fields_n']}` | **Registry–Abstract Drift Rate:** `{drift_pct}`",
                "",
                "| Model | Tier | Stated Exact Acc. (95% CI) | Hallucination Rate on Unreported (95% CI) |",
                "| :--- | :--- | :---: | :---: |",
            ]
        )
        for m in gold_rows:
            g = m["gold_audit"]
            s_acc = (
                f"**{g['stated_exact_accuracy']:.1%}** ({g['stated_exact_accuracy_ci95'][0]:.1%}–{g['stated_exact_accuracy_ci95'][1]:.1%})"
                if g.get("stated_exact_accuracy") is not None
                else "—"
            )
            h_rate = (
                f"{g['hallucination_rate_on_unreported']:.1%} ({g['hallucination_rate_ci95'][0]:.1%}–{g['hallucination_rate_ci95'][1]:.1%})"
                if g.get("hallucination_rate_on_unreported") is not None
                else "—"
            )
            lines.append(f"| `{m['model_id']}` | {m['tier']} | {s_acc} | {h_rate} |")

    if summary["pairwise_mcnemar"]:
        lines.extend(
            [
                "",
                "## Pairwise Exact McNemar Significance Tests",
                "",
                "| Model A | Model B | Paired Slots | A-Only Correct | B-Only Correct | Exact p-value | Significant (p < 0.05) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in summary["pairwise_mcnemar"]:
            lines.append(
                f"| `{row['model_a']}` | `{row['model_b']}` | {row['n_paired_slots']} | "
                f"{row['a_only_correct']} | {row['b_only_correct']} | "
                f"{row['p_value']:.6f} | {'Yes' if row['significant_p05'] else 'No'} |"
            )

    lines.append("")
    return "\n".join(lines)
