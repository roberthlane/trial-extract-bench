"""Statistical evaluation metrics, calibration, selective abstention, and paired tests."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .grounding import verify_quote
from .schema import (
    EXTRACTION_FIELDS,
    GoldAuditRecord,
    ModelPredictionRecord,
    TrialRecord,
    collapse_masking_clinical,
)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa across paired categorical labels."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        return None
    observed = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    labels = set(true_counts) | set(pred_counts)
    expected = sum((true_counts[lbl] / n) * (pred_counts[lbl] / n) for lbl in labels)
    if math.isclose(1.0 - expected, 0.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    """Compute macro-averaged F1 across classes observed in y_true."""
    if not y_true or len(y_true) != len(y_pred):
        return None
    classes = sorted(set(y_true))
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test p-value for paired discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def brier_score(confidences: list[float], outcomes: list[int]) -> float | None:
    """Compute Brier score on answered predictions with binary correctness outcomes."""
    if not confidences or len(confidences) != len(outcomes):
        return None
    val = sum((c - y) ** 2 for c, y in zip(confidences, outcomes, strict=True)) / len(confidences)
    return round(val, 4)


def expected_calibration_error(
    confidences: list[float],
    outcomes: list[int],
    n_bins: int = 10,
) -> float | None:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    n = len(confidences)
    if n == 0 or n != len(outcomes):
        return None
    ece = 0.0
    for idx in range(n_bins):
        low = idx / n_bins
        high = (idx + 1) / n_bins
        items = [
            (c, y)
            for c, y in zip(confidences, outcomes, strict=True)
            if (low <= c <= high if idx == n_bins - 1 else low <= c < high)
        ]
        if not items:
            continue
        avg_conf = sum(c for c, _ in items) / len(items)
        avg_acc = sum(y for _, y in items) / len(items)
        ece += (len(items) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def risk_coverage_curve(
    confidences: list[float],
    outcomes: list[int],
    total_slots: int,
    thresholds: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95),
) -> list[dict[str, Any]]:
    """Compute selective abstention coverage and error rate across confidence thresholds."""
    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        kept = [y for c, y in zip(confidences, outcomes, strict=True) if c >= tau]
        n_kept = len(kept)
        cov = round(n_kept / total_slots, 4) if total_slots > 0 else 0.0
        err = round(1.0 - (sum(kept) / n_kept), 4) if n_kept > 0 else None
        curve.append(
            {
                "threshold": tau,
                "answered": n_kept,
                "coverage": cov,
                "error_rate": err,
                "human_review_rate": round(1.0 - cov, 4),
            }
        )
    return curve


def field_matches(
    field_name: str,
    truth: object | None,
    pred: object | None,
    *,
    enrollment_tol: float = 0.0,
    clinical_masking: bool = False,
) -> bool:
    """Compare one predicted field value against a ground-truth value."""
    if truth is None or pred is None:
        return truth is None and pred is None
    if field_name == "enrollment_n":
        if not isinstance(truth, int) or not isinstance(pred, int):
            return False
        if enrollment_tol <= 0.0:
            return truth == pred
        return abs(pred - truth) / max(1, truth) <= enrollment_tol
    if field_name == "masking_level" and clinical_masking:
        return collapse_masking_clinical(truth) == collapse_masking_clinical(pred)  # type: ignore[arg-type]
    return truth == pred


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(sorted_vals[lo], 3)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo), 3)


def evaluate_against_silver(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
) -> dict[str, Any]:
    """Evaluate one model's pinned predictions against ClinicalTrials.gov silver labels."""
    by_nct = {p.nct_id: p for p in predictions}
    if not predictions:
        raise ValueError("predictions must be non-empty")

    model_id = predictions[0].model_id
    provider = predictions[0].provider

    latencies = sorted(p.latency_ms for p in predictions)
    schema_valid_count = sum(1 for p in predictions if p.schema_valid and p.extraction is not None)
    total_cost = round(sum(p.cost_usd or 0.0 for p in predictions), 6)

    field_reports: dict[str, Any] = {}
    all_conf: list[float] = []
    all_outcomes: list[int] = []
    total_evaluatable_slots = 0
    total_strict_correct = 0
    total_answered = 0
    total_grounded = 0
    total_grounding_checked = 0

    for fname in EXTRACTION_FIELDS:
        evaluatable = 0
        answered = 0
        exact_correct = 0
        relaxed_correct = 0
        grounded_ok = 0
        grounding_checked = 0
        y_true_ans: list[str] = []
        y_pred_ans: list[str] = []

        for trial in trials:
            truth = getattr(trial.registry_labels, fname)
            if truth is None:
                continue
            evaluatable += 1
            total_evaluatable_slots += 1

            pred_rec = by_nct.get(trial.nct_id)
            if not pred_rec or not pred_rec.schema_valid or pred_rec.extraction is None:
                continue

            ef = pred_rec.extraction.get_field(fname)
            if ef.value is None:
                continue

            answered += 1
            total_answered += 1

            is_exact = field_matches(fname, truth, ef.value)
            is_relaxed = (
                field_matches(fname, truth, ef.value, enrollment_tol=0.05)
                if fname == "enrollment_n"
                else (
                    field_matches(fname, truth, ef.value, clinical_masking=True)
                    if fname == "masking_level"
                    else is_exact
                )
            )
            if is_exact:
                exact_correct += 1
                total_strict_correct += 1
            if is_relaxed:
                relaxed_correct += 1

            all_conf.append(ef.confidence)
            all_outcomes.append(1 if is_exact else 0)

            y_true_ans.append(str(truth))
            y_pred_ans.append(str(ef.value))

            gres = verify_quote(trial.abstract_text, ef.value, ef.quote)
            if gres.grounded is not None:
                grounding_checked += 1
                total_grounding_checked += 1
                if gres.grounded:
                    grounded_ok += 1
                    total_grounded += 1

        acc_overall = round(exact_correct / evaluatable, 4) if evaluatable else 0.0
        acc_answered = round(exact_correct / answered, 4) if answered else None
        relaxed_overall = round(relaxed_correct / evaluatable, 4) if evaluatable else 0.0
        relaxed_answered = round(relaxed_correct / answered, 4) if answered else None
        cov = round(answered / evaluatable, 4) if evaluatable else 0.0

        report: dict[str, Any] = {
            "evaluatable_n": evaluatable,
            "answered_n": answered,
            "coverage": cov,
            "exact_correct_n": exact_correct,
            "overall_accuracy": acc_overall,
            "overall_accuracy_ci95": list(wilson_ci(exact_correct, evaluatable)),
            "precision_when_answered": acc_answered,
            "precision_when_answered_ci95": list(wilson_ci(exact_correct, answered))
            if answered
            else None,
            "quote_grounded_rate": round(grounded_ok / grounding_checked, 4)
            if grounding_checked
            else None,
        }
        if fname in ("study_phase", "is_randomized", "masking_level", "intervention_type"):
            report["cohens_kappa_answered"] = cohens_kappa(y_true_ans, y_pred_ans)
            report["macro_f1_answered"] = macro_f1(y_true_ans, y_pred_ans)
        if fname == "enrollment_n":
            report["within_5pct_overall"] = relaxed_overall
            report["within_5pct_when_answered"] = relaxed_answered
        if fname == "masking_level":
            report["clinical_collapsed_overall"] = relaxed_overall
            report["clinical_collapsed_when_answered"] = relaxed_answered
        field_reports[fname] = report

    return {
        "model_id": model_id,
        "provider": provider,
        "n_trials": len(trials),
        "schema_valid_rate": round(schema_valid_count / len(trials), 4),
        "overall_coverage": round(total_answered / total_evaluatable_slots, 4)
        if total_evaluatable_slots
        else 0.0,
        "overall_exact_accuracy": round(total_strict_correct / total_evaluatable_slots, 4)
        if total_evaluatable_slots
        else 0.0,
        "overall_exact_accuracy_ci95": list(
            wilson_ci(total_strict_correct, total_evaluatable_slots)
        ),
        "precision_when_answered": round(total_strict_correct / total_answered, 4)
        if total_answered
        else None,
        "precision_when_answered_ci95": list(wilson_ci(total_strict_correct, total_answered))
        if total_answered
        else None,
        "quote_grounded_rate": round(total_grounded / total_grounding_checked, 4)
        if total_grounding_checked
        else None,
        "brier_score": brier_score(all_conf, all_outcomes),
        "ece_10bin": expected_calibration_error(all_conf, all_outcomes),
        "risk_coverage_curve": risk_coverage_curve(all_conf, all_outcomes, total_evaluatable_slots),
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "total_cost_usd": total_cost,
        "fields": field_reports,
    }


def evaluate_against_gold(
    trials: list[TrialRecord],
    gold_audits: list[GoldAuditRecord],
    predictions: list[ModelPredictionRecord],
) -> dict[str, Any]:
    """Evaluate predictions against human-audited abstract truth, measuring null-discipline."""
    trial_by_nct = {t.nct_id: t for t in trials}
    pred_by_nct = {p.nct_id: p for p in predictions}

    stated_total = 0
    stated_correct = 0
    unreported_total = 0
    false_extractions = 0
    drift_total = 0
    total_fields = 0

    for audit in gold_audits:
        trial = trial_by_nct.get(audit.nct_id)
        pred_rec = pred_by_nct.get(audit.nct_id)
        if not trial:
            continue
        for fname in EXTRACTION_FIELDS:
            ga = audit.fields.get(fname)
            if not ga:
                continue
            total_fields += 1
            if ga.registry_drift:
                drift_total += 1

            pred_val = (
                pred_rec.extraction.get_field(fname).value
                if pred_rec and pred_rec.schema_valid and pred_rec.extraction
                else None
            )
            if ga.stated_in_abstract:
                stated_total += 1
                if field_matches(fname, ga.gold_value, pred_val):
                    stated_correct += 1
            else:
                unreported_total += 1
                if pred_val is not None:
                    false_extractions += 1

    return {
        "n_gold_trials": len(gold_audits),
        "stated_fields_n": stated_total,
        "stated_exact_accuracy": round(stated_correct / stated_total, 4) if stated_total else None,
        "stated_exact_accuracy_ci95": list(wilson_ci(stated_correct, stated_total))
        if stated_total
        else None,
        "unreported_fields_n": unreported_total,
        "hallucination_rate_on_unreported": (
            round(false_extractions / unreported_total, 4) if unreported_total else None
        ),
        "hallucination_rate_ci95": (
            list(wilson_ci(false_extractions, unreported_total)) if unreported_total else None
        ),
        "registry_abstract_drift_rate": round(drift_total / total_fields, 4)
        if total_fields
        else None,
    }
