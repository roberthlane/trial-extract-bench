"""Cross-model benchmark aggregation, trial-clustered significance tests, and disposition taxonomy."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from .audit_cli import load_jsonl_models
from .grounding import verify_quote
from .linkage import filter_eligible_trials, load_linkage_adjudications
from .metrics import (
    evaluate_against_gold,
    evaluate_against_silver,
    field_matches,
    holm_bonferroni_adjust,
    mcnemar_exact_p,
    trial_cluster_paired_permutation_p,
)
from .runner import MODEL_PRESETS
from .schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    ModelPredictionRecord,
    TrialLinkageRecord,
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


def compute_slot_dispositions_and_quote_flags(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
) -> tuple[dict[str, int], dict[str, int]]:
    """Return (mutually_exclusive_slot_dispositions, orthogonal_quote_audit_flags).

    ``slot_dispositions`` partitions EVERY evaluatable silver slot into exactly one bucket so the
    sum equals ``total_evaluatable_slots``. ``quote_audit_flags`` tracks verbatim substring presence
    orthogonally over answered slots (text presence only — does not verify semantic entailment).
    """
    by_key = {(p.nct_id, p.pmid): p for p in predictions}
    dispositions: Counter[str] = Counter(
        {
            "exact_match": 0,
            "masking_granularity_drift": 0,
            "enrollment_within_5pct_drift": 0,
            "enrollment_major_mismatch": 0,
            "wrong_category": 0,
            "explicit_abstention": 0,
            "schema_invalid": 0,
            "missing_prediction": 0,
        }
    )
    quote_flags: Counter[str] = Counter(
        {
            "exact_substring": 0,
            "normalized_substring": 0,
            "ungrounded_quote": 0,
            "missing_quote": 0,
        }
    )

    for trial in trials:
        pred_rec = by_key.get((trial.nct_id, trial.pmid))
        for fname in EXTRACTION_FIELDS:
            truth = getattr(trial.registry_labels, fname)
            if truth is None:
                continue
            if pred_rec is None:
                dispositions["missing_prediction"] += 1
                continue
            if not pred_rec.schema_valid or pred_rec.extraction is None:
                dispositions["schema_invalid"] += 1
                continue

            ef = pred_rec.extraction.get_field(fname)
            if ef.value is None:
                dispositions["explicit_abstention"] += 1
                continue

            gres = verify_quote(trial.abstract_text, ef.value, ef.quote)
            if gres.status == "exact":
                quote_flags["exact_substring"] += 1
            elif gres.status == "normalized":
                quote_flags["normalized_substring"] += 1
            elif gres.status == "ungrounded":
                quote_flags["ungrounded_quote"] += 1
            elif gres.status == "missing_quote":
                quote_flags["missing_quote"] += 1

            if field_matches(fname, truth, ef.value):
                dispositions["exact_match"] += 1
            elif fname == "masking_level" and collapse_masking_clinical(
                truth
            ) == collapse_masking_clinical(ef.value):  # type: ignore[arg-type]
                dispositions["masking_granularity_drift"] += 1
            elif fname == "enrollment_n" and field_matches(
                fname, truth, ef.value, enrollment_tol=0.05
            ):
                dispositions["enrollment_within_5pct_drift"] += 1
            elif fname == "enrollment_n":
                dispositions["enrollment_major_mismatch"] += 1
            else:
                dispositions["wrong_category"] += 1

    return dict(dispositions), dict(quote_flags)


def compute_error_taxonomy(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
) -> dict[str, int]:
    """Return mutually exclusive non-exact slot counts (excluding exact_match and quote flags)."""
    dispositions, _ = compute_slot_dispositions_and_quote_flags(trials, predictions)
    return {k: v for k, v in sorted(dispositions.items()) if k != "exact_match" and v > 0}


def compute_pairwise_comparisons(
    trials: list[TrialRecord],
    preds_by_model: dict[str, list[ModelPredictionRecord]],
) -> list[dict[str, Any]]:
    """Run trial-clustered paired permutation tests + Holm-Bonferroni correction across all pairs.

    Also computes exact two-sided slot-level McNemar p-values (full precision) as a secondary
    diagnostic sensitivity check.
    """
    maps = {mid: {(p.nct_id, p.pmid): p for p in plist} for mid, plist in preds_by_model.items()}
    raw_rows: list[dict[str, Any]] = []

    for pair_idx, (m_a, m_b) in enumerate(combinations(sorted(preds_by_model.keys()), 2)):
        n_paired_trials = 0
        n_paired_slots = 0
        a_only = 0
        b_only = 0
        trial_diffs: list[int] = []

        for trial in trials:
            pa = maps[m_a].get((trial.nct_id, trial.pmid))
            pb = maps[m_b].get((trial.nct_id, trial.pmid))
            if pa is None or pb is None:
                continue
            n_paired_trials += 1
            t_diff = 0
            for fname in EXTRACTION_FIELDS:
                truth = getattr(trial.registry_labels, fname)
                if truth is None:
                    continue
                n_paired_slots += 1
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
                    t_diff += 1
                elif ok_b and not ok_a:
                    b_only += 1
                    t_diff -= 1
            trial_diffs.append(t_diff)

        p_cluster, cluster_exact = trial_cluster_paired_permutation_p(
            trial_diffs, seed=20261202 + pair_idx
        )
        p_mcnemar = mcnemar_exact_p(a_only, b_only)
        raw_rows.append(
            {
                "model_a": m_a,
                "model_b": m_b,
                "n_paired_trials": n_paired_trials,
                "n_paired_slots": n_paired_slots,
                "a_only_correct": a_only,
                "b_only_correct": b_only,
                "trial_cluster_p_value": p_cluster,
                "trial_cluster_p_exact": cluster_exact,
                "slot_mcnemar_exact_p": p_mcnemar,
            }
        )

    holm_cluster = holm_bonferroni_adjust([r["trial_cluster_p_value"] for r in raw_rows])
    holm_mcnemar = holm_bonferroni_adjust([r["slot_mcnemar_exact_p"] for r in raw_rows])

    results: list[dict[str, Any]] = []
    for row, p_hc, p_hm in zip(raw_rows, holm_cluster, holm_mcnemar, strict=True):
        sig_holm = p_hc < 0.05
        results.append(
            {
                **row,
                "trial_cluster_p_holm": p_hc,
                "slot_mcnemar_p_holm": p_hm,
                "significant_holm_p05": sig_holm,
                "verdict": "Significant (Holm p < 0.05)" if sig_holm else "No difference detected",
                # Backwards-compatible summary keys with full precision
                "p_value": row["trial_cluster_p_value"],
                "significant_p05": sig_holm,
            }
        )
    return results


# Keep alias for existing callers/tests
compute_pairwise_mcnemar = compute_pairwise_comparisons


def sample_inspectable_cases(
    trials: list[TrialRecord],
    preds_by_model: dict[str, list[ModelPredictionRecord]],
    adjudications: dict[str, TrialLinkageRecord] | None = None,
    max_cases: int = 12,
) -> list[dict[str, Any]]:
    """Select eligible real NCTId/PMID examples highlighting interesting model disagreements or drift."""
    maps = {mid: {(p.nct_id, p.pmid): p for p in plist} for mid, plist in preds_by_model.items()}
    scored: list[tuple[int, TrialRecord]] = []
    for trial in trials:
        disagreements = 0
        for fname in ("enrollment_n", "masking_level", "arm_count", "study_phase"):
            vals = set()
            for mid in preds_by_model:
                rec = maps[mid].get((trial.nct_id, trial.pmid))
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
        adj = (adjudications or {}).get(trial.nct_id)
        model_outputs: dict[str, Any] = {}
        for mid in sorted(preds_by_model):
            rec = maps[mid].get((trial.nct_id, trial.pmid))
            if rec is None:
                model_outputs[mid] = {
                    f: {"value": None, "confidence": None, "status": "missing_prediction"}
                    for f in EXTRACTION_FIELDS
                }
            elif not rec.schema_valid or rec.extraction is None:
                model_outputs[mid] = {
                    f: {
                        "value": None,
                        "confidence": None,
                        "status": "schema_invalid",
                        "error": rec.schema_error,
                    }
                    for f in EXTRACTION_FIELDS
                }
            else:
                model_outputs[mid] = {
                    f: {
                        "value": rec.extraction.get_field(f).value,
                        "confidence": rec.extraction.get_field(f).confidence,
                        "status": (
                            "answered"
                            if rec.extraction.get_field(f).value is not None
                            else "explicit_abstention"
                        ),
                    }
                    for f in EXTRACTION_FIELDS
                }
        cases.append(
            {
                "nct_id": trial.nct_id,
                "pmid": trial.pmid,
                "journal": trial.journal,
                "pub_year": trial.pub_year,
                "linkage_status": adj.linkage_status if adj else "unadjudicated",
                "article_class": adj.article_class if adj else "primary_report",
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


def _format_p_display(p_val: float) -> str:
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def build_benchmark_report(
    data_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Aggregate all pinned model predictions on eligible trials into JSON and Markdown reports."""
    raw_trials: list[TrialRecord] = load_jsonl_models(
        data_dir / "silver_trials_200.jsonl", TrialRecord
    )
    if not raw_trials:
        raise RuntimeError(f"Missing silver dataset in {data_dir}")

    adjudications = load_linkage_adjudications(data_dir / "linkage_adjudication_200.jsonl")
    eligible_trials, excluded_records = filter_eligible_trials(raw_trials, adjudications)
    eligible_ncts = {t.nct_id for t in eligible_trials}
    eligible_keys = {(t.nct_id, t.pmid) for t in eligible_trials}

    article_class_counts = Counter(
        adjudications[t.nct_id].article_class if t.nct_id in adjudications else "primary_report"
        for t in eligible_trials
    )
    linkage_status_counts = Counter(
        adjudications[t.nct_id].linkage_status if t.nct_id in adjudications else "unadjudicated"
        for t in raw_trials
    )
    primary_trials = [
        t
        for t in eligible_trials
        if (
            adjudications[t.nct_id].article_class if t.nct_id in adjudications else "primary_report"
        )
        == "primary_report"
    ]
    pooled_trials = [
        t
        for t in eligible_trials
        if t.nct_id in adjudications and adjudications[t.nct_id].article_class == "pooled_report"
    ]
    substudy_trials = [
        t
        for t in eligible_trials
        if t.nct_id in adjudications
        and adjudications[t.nct_id].article_class == "substudy_or_extension"
    ]

    gold_path = data_dir / "gold_audit_40.jsonl"
    raw_gold_audits: list[GoldAuditRecord] = (
        load_jsonl_models(gold_path, GoldAuditRecord) if gold_path.exists() else []
    )
    gold_audits = [g for g in raw_gold_audits if g.nct_id in eligible_ncts]

    pred_files = sorted(artifacts_dir.glob("*_predictions.jsonl"))
    if not pred_files:
        raise RuntimeError(f"No *_predictions.jsonl files found in {artifacts_dir}")

    preds_by_model: dict[str, list[ModelPredictionRecord]] = {}
    model_reports: list[dict[str, Any]] = []

    for pf in pred_files:
        all_preds: list[ModelPredictionRecord] = load_jsonl_models(pf, ModelPredictionRecord)
        if not all_preds:
            continue
        mid = all_preds[0].model_id
        eligible_preds = [p for p in all_preds if (p.nct_id, p.pmid) in eligible_keys]
        preds_by_model[mid] = eligible_preds

        silver_eval = evaluate_against_silver(eligible_trials, eligible_preds)
        silver_eval["tier"] = infer_tier(mid, all_preds[0].provider)
        silver_eval["prediction_file"] = pf.name
        silver_eval["n_predicted_trials_raw"] = len({(p.nct_id, p.pmid) for p in all_preds})
        silver_eval["n_predicted_trials"] = len({(p.nct_id, p.pmid) for p in eligible_preds})
        silver_eval["cost_basis"] = (
            "zero_cost_local_regex"
            if silver_eval["tier"] == "baseline"
            else "estimated_from_token_pricing_table"
        )
        silver_eval["total_cost_raw_200_usd"] = round(sum(p.cost_usd or 0.0 for p in all_preds), 6)
        silver_eval["cost_per_1k_trials_usd"] = round(
            (silver_eval["total_cost_usd"] / max(1, len(eligible_preds))) * 1000.0, 4
        )
        dispositions, quote_flags = compute_slot_dispositions_and_quote_flags(
            eligible_trials, eligible_preds
        )
        silver_eval["slot_dispositions"] = dispositions
        silver_eval["quote_audit_flags"] = quote_flags
        silver_eval["error_taxonomy"] = {
            k: v for k, v in sorted(dispositions.items()) if k != "exact_match" and v > 0
        }

        # Stratified article-class silver slices
        by_class: dict[str, Any] = {}
        for cls_name, cls_trials in (
            ("primary_report", primary_trials),
            ("pooled_report", pooled_trials),
            ("substudy_or_extension", substudy_trials),
        ):
            if not cls_trials:
                continue
            cls_eval = evaluate_against_silver(cls_trials, eligible_preds)
            by_class[cls_name] = {
                "n_trials": len(cls_trials),
                "evaluatable_slots": cls_eval["total_evaluatable_slots"],
                "coverage": cls_eval["overall_coverage"],
                "exact_accuracy": cls_eval["overall_exact_accuracy"],
                "precision_when_answered": cls_eval["precision_when_answered"],
            }
        silver_eval["by_article_class"] = by_class

        if gold_audits:
            silver_eval["gold_audit"] = evaluate_against_gold(
                eligible_trials, gold_audits, eligible_preds
            )
        model_reports.append(silver_eval)

    model_reports.sort(key=lambda r: (-r["overall_exact_accuracy"], r["total_cost_usd"]))
    pairwise = compute_pairwise_comparisons(eligible_trials, preds_by_model)
    cases = sample_inspectable_cases(eligible_trials, preds_by_model, adjudications=adjudications)

    pending_replacements = [
        {
            "nct_id": rec.nct_id,
            "current_pmid": rec.pmid,
            "current_linkage_status": rec.linkage_status,
            "pending_replacement_pmid": rec.pending_replacement_pmid,
            "reason": rec.reason,
        }
        for rec in adjudications.values()
        if rec.pending_replacement_pmid is not None
    ]

    summary: dict[str, Any] = {
        "n_raw_fetched_trials": len(raw_trials),
        "n_quarantined_trials": len(excluded_records),
        "n_silver_trials": len(eligible_trials),
        "n_primary_report_trials": len(primary_trials),
        "n_pooled_report_trials": len(pooled_trials),
        "n_substudy_trials": len(substudy_trials),
        "n_gold_audited_trials": len(gold_audits),
        "gold_audit_kind": gold_audits[0].audit_kind if gold_audits else None,
        "gold_audit_codebook_version": gold_audits[0].codebook_version if gold_audits else None,
        "gold_audit_auditor": gold_audits[0].auditor if gold_audits else None,
        "models_evaluated": len(model_reports),
        "cohort_linkage_counts": dict(sorted(linkage_status_counts.items())),
        "eligible_article_class_counts": dict(sorted(article_class_counts.items())),
        "pending_replacement_candidates": pending_replacements,
        "excluded_trials": [
            {
                "nct_id": rec.nct_id,
                "pmid": rec.pmid,
                "linkage_status": rec.linkage_status,
                "article_class": rec.article_class,
                "pending_replacement_pmid": rec.pending_replacement_pmid,
                "reason": rec.reason,
            }
            for rec in excluded_records
        ],
        "methodology": {
            "inference_policy": (
                "Primary 95% CIs use deterministic trial-clustered percentile bootstrap "
                "(2,000 resamples of whole trials, seed=20261202) to account for within-trial "
                "correlation across six fields. Slot-level Wilson CIs are retained alongside as "
                "descriptive secondary bounds."
            ),
            "multiple_comparison_policy": (
                "All 15 pairwise model comparisons use two-sided trial-clustered paired sign-flip "
                "permutation tests (exact for <=18 discordant trials, 20,000 Monte Carlo resamples "
                "otherwise) with Holm-Bonferroni FWER adjustment at alpha=0.05. Non-significant "
                "pairs are labeled 'No difference detected' (never 'statistically tied')."
            ),
            "quote_verification_scope": (
                "quote_substring_match_rate verifies verbatim text presence (exact or punctuation-"
                "normalized substring) in the source PubMed abstract only; it does not verify "
                "semantic entailment or logical support."
            ),
            "cost_basis": (
                "Estimated from recorded API prompt/completion token counts multiplied by published "
                "per-1M-token provider pricing in MODEL_PRESETS (not reconciled provider invoice "
                "totals). Regex baseline is $0.00 local Python."
            ),
            "latency_timing_boundary": (
                "Client-side wall-clock HTTP round-trip time around each provider call (includes "
                "network RTT, provider queueing/TTFT, generation, and retry backoff; excludes "
                "local JSONL disk I/O)."
            ),
            "abstract_redistribution_rights": (
                "Repository code is MIT-licensed. ClinicalTrials.gov registry records are U.S. "
                "Government works (17 U.S.C. 105); PubMed bibliographic metadata is public via "
                "NCBI/NLM, while publisher-authored abstract prose may carry separate journal "
                "copyright restrictions."
            ),
        },
        "leaderboard": model_reports,
        "pairwise_comparisons": pairwise,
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
    """Render a concise GitHub-ready markdown leaderboard, paired reference audit, and Holm tests."""
    auditor_note = (
        f" ({summary['gold_audit_auditor']})" if summary.get("gold_audit_auditor") else ""
    )
    lines = [
        "# Benchmark Report — `trial-extract-bench`",
        "",
        f"- **Raw Snapshot Trials:** `{summary['n_raw_fetched_trials']}` → **Quarantined Bad Joins:** `{summary['n_quarantined_trials']}` → **Eligible Linked Trials:** `{summary['n_silver_trials']}` (`{summary['n_primary_report_trials']}` primary single-trial reports, `{summary['n_pooled_report_trials']}` pooled multi-trial reports, `{summary['n_substudy_trials']}` substudies/extensions)",
        f"- **AI-Assisted Reference Audit Trials (Eligible):** `{summary['n_gold_audited_trials']}`{auditor_note}",
        f"- **Models Evaluated:** `{summary['models_evaluated']}`",
        "- **Cost Basis:** Estimated from recorded API token counts × published pricing table (not invoice totals); regex baseline `$0.00` local Python.",
        "- **Quote Check Scope:** Verbatim substring presence in abstract text only (does not verify semantic entailment).",
        "",
        f"## Eligible Silver Leaderboard (N = {summary['n_silver_trials']} Trials)",
        "",
        "| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Clinical Masking | Quote Substring Match | ECE | p50 Latency | Est. Cost / 1k |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in summary["leaderboard"]:
        mask_clin = m["fields"]["masking_level"].get("clinical_collapsed_when_answered")
        mask_str = f"{mask_clin:.1%}" if mask_clin is not None else "—"
        grd = m.get("quote_substring_match_rate")
        grd_str = f"{grd:.1%}" if grd is not None else "—"
        ece_str = f"{m['ece_10bin']:.3f}" if m["ece_10bin"] is not None else "—"
        ci = m["overall_exact_accuracy_ci95"]
        prim = (m.get("by_article_class") or {}).get("primary_report", {}).get("exact_accuracy")
        prim_str = f"{prim:.1%}" if prim is not None else "—"
        lines.append(
            f"| `{m['model_id']}` | {m['tier']} | {m['schema_valid_rate']:.1%} | "
            f"{m['overall_coverage']:.1%} | **{m['overall_exact_accuracy']:.1%}** ({ci[0]:.1%}–{ci[1]:.1%}) | "
            f"{prim_str} | {mask_str} | {grd_str} | {ece_str} | "
            f"{m['latency_ms_p50']:.1f} ms | ${m['cost_per_1k_trials_usd']:.2f} |"
        )

    gold_rows = [m for m in summary["leaderboard"] if m.get("gold_audit")]
    if gold_rows:
        g0 = gold_rows[0]["gold_audit"]
        drift_pct = (
            f"{g0['registry_abstract_drift_rate']:.1%}"
            if g0.get("registry_abstract_drift_rate") is not None
            else "—"
        )
        lines.extend(
            [
                "",
                f"## {g0['n_gold_trials']}-Trial AI-Assisted Reference Audit (`{summary.get('gold_audit_codebook_version')}`)",
                "",
                f"- **Audited Slots:** `{g0['total_audited_slots']}` = `{g0['stated_fields_n']}` stated + `{g0['unreported_fields_n']}` unreported + `{g0['ambiguous_fields_n']}` ambiguous (excluded from strict scoring) | **Registry–Abstract Drift:** `{g0['registry_drift_slots_n']}/{g0['total_audited_slots']}` (`{drift_pct}`)",
                f"- **Paired Same-Slot Comparison:** Evaluated strictly on the `{g0['paired_common_stated_slots_n']}` common stated slots where both ClinicalTrials.gov and abstract truth are defined (no cross-denominator mixing).",
                "",
                "| Model | Tier | Stated Exact Acc. (Cluster 95% CI) | Paired Silver Acc. (Same Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (Cluster 95% CI) | τ=0.85 Unsupported Removed / Correct Lost |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in gold_rows:
            g = m["gold_audit"]
            s_ci = g["stated_exact_accuracy_ci95"]
            s_acc = (
                f"**{g['stated_exact_accuracy']:.1%}** ({s_ci[0]:.1%}–{s_ci[1]:.1%})"
                if g.get("stated_exact_accuracy") is not None and s_ci
                else "—"
            )
            p_sil = (
                f"{g['paired_silver_exact_on_common_stated']:.1%}"
                if g.get("paired_silver_exact_on_common_stated") is not None
                else "—"
            )
            lift_ci = g.get("paired_drift_lift_ci95_pp")
            lift_str = (
                f"+{g['paired_drift_lift_pp']:.1f} pp ({lift_ci[0]:+.1f} to {lift_ci[1]:+.1f})"
                if g.get("paired_drift_lift_pp") is not None and lift_ci
                else "—"
            )
            h_ci = g["hallucination_rate_ci95"]
            h_rate = (
                f"{g['hallucination_rate_on_unreported']:.1%} ({h_ci[0]:.1%}–{h_ci[1]:.1%})"
                if g.get("hallucination_rate_on_unreported") is not None and h_ci
                else "—"
            )
            pt85 = next(
                (p for p in g["gold_risk_coverage_curve"] if abs(p["threshold"] - 0.85) < 1e-6),
                None,
            )
            t85_str = (
                f"{pt85['unreported_false_extractions_removed']} removed / {pt85['stated_correct_filtered_out']} lost"
                if pt85
                else "—"
            )
            lines.append(
                f"| `{m['model_id']}` | {m['tier']} | {s_acc} | {p_sil} | {lift_str} | {h_rate} | {t85_str} |"
            )

    if summary["pairwise_comparisons"]:
        lines.extend(
            [
                "",
                "## Pairwise Trial-Clustered Permutation Tests (Holm-Bonferroni Adjusted, 15 Pairs)",
                "",
                "| Model A | Model B | Paired Trials / Slots | A-Only / B-Only | Cluster p (raw) | Cluster p (Holm) | Slot McNemar p (raw) | Verdict |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for row in summary["pairwise_comparisons"]:
            lines.append(
                f"| `{row['model_a']}` | `{row['model_b']}` | "
                f"{row['n_paired_trials']} / {row['n_paired_slots']} | "
                f"{row['a_only_correct']} / {row['b_only_correct']} | "
                f"`{_format_p_display(row['trial_cluster_p_value'])}` | "
                f"`{_format_p_display(row['trial_cluster_p_holm'])}` | "
                f"`{_format_p_display(row['slot_mcnemar_exact_p'])}` | "
                f"{row['verdict']} |"
            )

    lines.append("")
    return "\n".join(lines)
