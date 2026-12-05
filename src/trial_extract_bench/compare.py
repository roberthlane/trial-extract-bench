"""Cross-model benchmark aggregation, trial-clustered significance tests, and disposition taxonomy."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from .audit_cli import load_jsonl_models
from .fetch_data import (
    load_and_validate_gold_queue_manifest,
    validate_hydrated_trials_against_manifests,
)
from .grounding import verify_quote
from .linkage import (
    filter_eligible_gold_audits,
    filter_eligible_trials,
    index_valid_adjudications,
    load_linkage_adjudications,
)
from .metrics import (
    LEGACY_SNAPSHOT_CUTOFF_UTC,
    PredictionContext,
    build_legacy_snapshot_digests,
    default_expected_prompt_version,
    evaluate_against_gold,
    evaluate_against_silver,
    field_matches,
    format_context_id,
    holm_bonferroni_adjust,
    index_matched_predictions,
    mcnemar_exact_p,
    trial_cluster_paired_permutation_p,
    validate_single_prediction_identity,
    validate_supported_prediction_context,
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


def _build_report_identities(
    contexts: list[PredictionContext],
) -> tuple[
    dict[PredictionContext, str],
    dict[PredictionContext, str],
    dict[PredictionContext, str],
]:
    """Build strictly collision-free context identities separate from human display labels.

    Returns ``(context_ids, display_labels, report_keys)`` keyed by the full
    ``(model_id, provider, prompt_version)`` tuple:
    - ``context_ids``: mathematically injective JSON 3-array string for every context.
    - ``display_labels``: human-readable label (bare ``model_id`` for unique canonical runs,
      otherwise ``<model_id> (<provider>, <prompt_version>)``).
    - ``report_keys``: guaranteed-unique JSON map key across all contexts (equals
      ``display_labels`` when unambiguous; upgrades any collision to the injective ``context_id``
      so pathological strings such as ``("audit-x", "openrouter", "x (openai, y")`` vs
      ``("audit-x (openrouter, x", "openai", "y")`` can never collide).
    """
    unique_contexts = list(dict.fromkeys(contexts))
    context_ids: dict[PredictionContext, str] = {
        ctx: format_context_id(ctx) for ctx in unique_contexts
    }
    mid_counts = Counter(mid for mid, _, _ in unique_contexts)
    display_labels: dict[PredictionContext, str] = {}
    for ctx in unique_contexts:
        mid, prov, pv = ctx
        if mid_counts[mid] == 1 and pv == default_expected_prompt_version(prov, mid):
            display_labels[ctx] = mid
        else:
            display_labels[ctx] = f"{mid} ({prov}, {pv})"

    report_keys: dict[PredictionContext, str] = dict(display_labels)
    # Pass 1: if a bare model_id collides with a formatted "<mid> (<prov>, <pv>)" label, qualify it.
    counts = Counter(report_keys.values())
    if any(c > 1 for c in counts.values()):
        for ctx, key in list(report_keys.items()):
            if counts[key] > 1:
                mid, prov, pv = ctx
                report_keys[ctx] = f"{mid} ({prov}, {pv})"

    # Pass 2+: upgrade any still-colliding keys to the strictly injective context_id until unique.
    while True:
        counts = Counter(report_keys.values())
        colliding = {k for k, c in counts.items() if c > 1}
        if not colliding:
            break
        for ctx, key in list(report_keys.items()):
            if key in colliding:
                report_keys[ctx] = context_ids[ctx]

    return context_ids, display_labels, report_keys


def _build_report_keys(contexts: list[PredictionContext]) -> dict[PredictionContext, str]:
    """Return guaranteed-unique report keys for all evaluated prediction contexts."""
    _, _, report_keys = _build_report_identities(contexts)
    return report_keys


def infer_tier(model_id: str, provider: str) -> str:
    if provider == "deterministic-python":
        return "baseline"
    if model_id in _TIER_BY_MODEL_ID:
        return _TIER_BY_MODEL_ID[model_id]
    if provider == "openrouter":
        return "open_weight"
    return "frontier"


def compute_slot_dispositions_and_quote_flags(
    trials: list[TrialRecord],
    predictions: list[ModelPredictionRecord],
    *,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    expected_model_id: str | None = None,
    expected_provider: str | None = None,
    expected_prompt_version: str | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return (mutually_exclusive_slot_dispositions, orthogonal_quote_audit_flags).

    ``slot_dispositions`` partitions EVERY evaluatable silver slot into exactly one bucket so the
    sum equals ``total_evaluatable_slots``. ``quote_audit_flags`` tracks verbatim substring presence
    orthogonally over answered slots (text presence only — does not verify semantic entailment).
    """
    eff_model_id = expected_model_id or (predictions[0].model_id if predictions else None)
    eff_provider = expected_provider or (predictions[0].provider if predictions else None)
    eff_prompt_version = expected_prompt_version or (
        default_expected_prompt_version(eff_provider, eff_model_id)
        if eff_model_id and eff_provider
        else None
    )
    matched_by_nct = index_matched_predictions(
        trials,
        predictions,
        require_digest_ncts=require_digest_ncts,
        legacy_snapshot_digests=legacy_snapshot_digests,
        expected_model_id=eff_model_id,
        expected_provider=eff_provider,
        expected_prompt_version=eff_prompt_version,
    )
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
        pred_rec = matched_by_nct.get(trial.nct_id)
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


def _normalize_prediction_map(
    preds_by_model: dict[PredictionContext, list[ModelPredictionRecord]]
    | dict[str, list[ModelPredictionRecord]],
    *,
    contexts_by_key: dict[str, PredictionContext] | None = None,
    report_keys_by_ctx: dict[PredictionContext, str] | None = None,
    display_labels_by_ctx: dict[PredictionContext, str] | None = None,
) -> tuple[
    dict[PredictionContext, list[ModelPredictionRecord]],
    dict[PredictionContext, str],
    dict[PredictionContext, str],
    dict[PredictionContext, str],
]:
    """Normalize prediction mappings to unambiguous ``PredictionContext`` tuples for internal indexing."""
    preds_by_ctx: dict[PredictionContext, list[ModelPredictionRecord]] = {}
    caller_str_key: dict[PredictionContext, str] = {}
    for raw_key, plist in preds_by_model.items():
        if isinstance(raw_key, tuple):
            ctx: PredictionContext = raw_key
        elif contexts_by_key is not None and raw_key in contexts_by_key:
            ctx = contexts_by_key[raw_key]
            caller_str_key[ctx] = raw_key
        elif plist:
            ctx = validate_single_prediction_identity(plist, source_label=raw_key)
            caller_str_key[ctx] = raw_key
        else:
            ctx = (raw_key, "", "")
            caller_str_key[ctx] = raw_key
        if ctx in preds_by_ctx:
            raise ValueError(f"Duplicate prediction context entry for {ctx}")
        preds_by_ctx[ctx] = plist

    ctx_list = list(preds_by_ctx.keys())
    auto_ids, auto_labels, auto_report_keys = _build_report_identities(ctx_list)
    eff_ids = {ctx: auto_ids[ctx] for ctx in ctx_list}
    eff_labels = {
        ctx: (
            display_labels_by_ctx[ctx]
            if display_labels_by_ctx and ctx in display_labels_by_ctx
            else auto_labels[ctx]
        )
        for ctx in ctx_list
    }
    if report_keys_by_ctx is not None:
        eff_keys = {ctx: report_keys_by_ctx[ctx] for ctx in ctx_list}
    elif caller_str_key and len(set(caller_str_key.values())) == len(ctx_list):
        eff_keys = {ctx: caller_str_key[ctx] for ctx in ctx_list}
    else:
        eff_keys = {ctx: auto_report_keys[ctx] for ctx in ctx_list}

    return preds_by_ctx, eff_ids, eff_labels, eff_keys


def compute_pairwise_comparisons(
    trials: list[TrialRecord],
    preds_by_model: dict[PredictionContext, list[ModelPredictionRecord]]
    | dict[str, list[ModelPredictionRecord]],
    *,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    contexts_by_key: dict[str, PredictionContext] | None = None,
    report_keys_by_ctx: dict[PredictionContext, str] | None = None,
    display_labels_by_ctx: dict[PredictionContext, str] | None = None,
) -> list[dict[str, Any]]:
    """Run trial-clustered paired permutation tests + Holm-Bonferroni correction across all pairs.

    Indexes every internal lookup strictly by the full ``(model_id, provider, prompt_version)``
    tuple so colliding display strings can never overwrite entries or drop pairs.
    """
    preds_by_ctx, context_ids, display_labels, report_keys = _normalize_prediction_map(
        preds_by_model,
        contexts_by_key=contexts_by_key,
        report_keys_by_ctx=report_keys_by_ctx,
        display_labels_by_ctx=display_labels_by_ctx,
    )
    matched_by_ctx: dict[PredictionContext, dict[str, ModelPredictionRecord]] = {}
    for ctx, plist in preds_by_ctx.items():
        mid, prov, pv = ctx
        matched_by_ctx[ctx] = index_matched_predictions(
            trials,
            plist,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid if mid else None,
            expected_provider=prov if prov else None,
            expected_prompt_version=pv if pv else None,
        )
    raw_rows: list[dict[str, Any]] = []

    ordered_ctxs = sorted(preds_by_ctx.keys())
    for pair_idx, (ctx_a, ctx_b) in enumerate(combinations(ordered_ctxs, 2)):
        n_paired_trials = 0
        n_paired_slots = 0
        a_only = 0
        b_only = 0
        trial_diffs: list[int] = []

        for trial in trials:
            pa = matched_by_ctx[ctx_a].get(trial.nct_id)
            pb = matched_by_ctx[ctx_b].get(trial.nct_id)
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
        mid_a, prov_a, pv_a = ctx_a
        mid_b, prov_b, pv_b = ctx_b
        raw_rows.append(
            {
                "model_a": report_keys[ctx_a],
                "model_b": report_keys[ctx_b],
                "model_a_id": context_ids[ctx_a],
                "model_b_id": context_ids[ctx_b],
                "model_a_label": display_labels[ctx_a],
                "model_b_label": display_labels[ctx_b],
                "model_a_context": {
                    "model_id": mid_a,
                    "provider": prov_a,
                    "prompt_version": pv_a,
                },
                "model_b_context": {
                    "model_id": mid_b,
                    "provider": prov_b,
                    "prompt_version": pv_b,
                },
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
    preds_by_model: dict[PredictionContext, list[ModelPredictionRecord]]
    | dict[str, list[ModelPredictionRecord]],
    adjudications: dict[str, TrialLinkageRecord] | None = None,
    max_cases: int = 12,
    *,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    contexts_by_key: dict[str, PredictionContext] | None = None,
    report_keys_by_ctx: dict[PredictionContext, str] | None = None,
    display_labels_by_ctx: dict[PredictionContext, str] | None = None,
) -> list[dict[str, Any]]:
    """Select eligible real NCTId/PMID examples highlighting interesting model disagreements or drift."""
    preds_by_ctx, context_ids, _, report_keys = _normalize_prediction_map(
        preds_by_model,
        contexts_by_key=contexts_by_key,
        report_keys_by_ctx=report_keys_by_ctx,
        display_labels_by_ctx=display_labels_by_ctx,
    )
    matched_by_ctx: dict[PredictionContext, dict[str, ModelPredictionRecord]] = {}
    for ctx, plist in preds_by_ctx.items():
        mid, prov, pv = ctx
        matched_by_ctx[ctx] = index_matched_predictions(
            trials,
            plist,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid if mid else None,
            expected_provider=prov if prov else None,
            expected_prompt_version=pv if pv else None,
        )
    ordered_ctxs = sorted(preds_by_ctx.keys())
    scored: list[tuple[int, TrialRecord]] = []
    for trial in trials:
        disagreements = 0
        for fname in ("enrollment_n", "masking_level", "arm_count", "study_phase"):
            vals = set()
            for ctx in ordered_ctxs:
                rec = matched_by_ctx[ctx].get(trial.nct_id)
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
        model_outputs_by_context_id: dict[str, Any] = {}
        for ctx in ordered_ctxs:
            rec = matched_by_ctx[ctx].get(trial.nct_id)
            if rec is None:
                slot_map: dict[str, Any] = {
                    f: {"value": None, "confidence": None, "status": "missing_prediction"}
                    for f in EXTRACTION_FIELDS
                }
            elif not rec.schema_valid or rec.extraction is None:
                slot_map = {
                    f: {
                        "value": None,
                        "confidence": None,
                        "status": "schema_invalid",
                        "error": rec.schema_error,
                    }
                    for f in EXTRACTION_FIELDS
                }
            else:
                slot_map = {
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
            model_outputs[report_keys[ctx]] = slot_map
            model_outputs_by_context_id[context_ids[ctx]] = slot_map
        cases.append(
            {
                "nct_id": trial.nct_id,
                "pmid": trial.pmid,
                "journal": trial.journal,
                "pub_year": trial.pub_year,
                "linkage_status": adj.linkage_status if adj else "unadjudicated",
                "article_class": adj.article_class if adj else "primary_report",
                "article_title": trial.article_title,
                "abstract_sha256": trial.abstract_sha256,
                "ctgov_url": f"https://clinicaltrials.gov/study/{trial.nct_id}",
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{trial.pmid}/",
                "registry_labels": {
                    f: getattr(trial.registry_labels, f) for f in EXTRACTION_FIELDS
                },
                "model_outputs": model_outputs,
                "model_outputs_by_context_id": model_outputs_by_context_id,
            }
        )
    return cases


def _format_p_display(p_val: float) -> str:
    if p_val < 0.0001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def _summarize_row_costs(preds: list[ModelPredictionRecord], tier: str) -> dict[str, Any]:
    """Aggregate spend strictly by recorded row-level ``cost_source``.

    Prevents OpenRouter rate-card fallback rows or legacy untagged API rows from ever being
    misattributed as verified provider-reported usage.
    """
    prov_usd = 0.0
    prov_n = 0
    est_usd = 0.0
    est_n = 0
    local_n = 0
    legacy_usd = 0.0
    legacy_n = 0
    legacy_or_usd = 0.0
    legacy_direct_usd = 0.0

    for p in preds:
        amt = p.cost_usd or 0.0
        if p.cost_source == "provider_reported":
            prov_usd += amt
            prov_n += 1
        elif p.cost_source == "rate_card_estimate":
            est_usd += amt
            est_n += 1
        elif p.cost_source == "zero_cost_local" or (
            tier == "baseline" or p.provider == "deterministic-python"
        ):
            local_n += 1
        else:
            legacy_usd += amt
            legacy_n += 1
            if p.provider == "openrouter":
                legacy_or_usd += amt
            else:
                legacy_direct_usd += amt

    non_zero_buckets = [
        name
        for name, cnt in (
            ("provider_reported", prov_n),
            ("rate_card_estimate", est_n),
            ("legacy_untagged", legacy_n),
            ("zero_cost_local", local_n),
        )
        if cnt > 0
    ]
    if non_zero_buckets == ["zero_cost_local"]:
        cost_basis = "zero_cost_local_python"
    elif non_zero_buckets == ["provider_reported"]:
        cost_basis = "provider_reported_openrouter_usage"
    elif non_zero_buckets == ["rate_card_estimate"]:
        cost_basis = "rate_card_estimate_from_tokens"
    elif set(non_zero_buckets) == {"provider_reported", "legacy_untagged"}:
        cost_basis = "mixed_provider_reported_and_legacy_untagged"
    elif set(non_zero_buckets) == {"rate_card_estimate", "legacy_untagged"}:
        cost_basis = "mixed_rate_card_and_legacy_untagged"
    elif set(non_zero_buckets) == {"provider_reported", "rate_card_estimate"}:
        cost_basis = "mixed_provider_reported_and_rate_card"
    elif non_zero_buckets == ["legacy_untagged"]:
        cost_basis = "legacy_untagged_api"
    else:
        cost_basis = "mixed_cost_sources"

    return {
        "cost_basis": cost_basis,
        "provider_reported_usd": round(prov_usd, 6),
        "provider_reported_rows": prov_n,
        "rate_card_estimated_usd": round(est_usd, 6),
        "rate_card_estimated_rows": est_n,
        "legacy_untagged_usd": round(legacy_usd, 6),
        "legacy_untagged_rows": legacy_n,
        "legacy_untagged_openrouter_usd": round(legacy_or_usd, 6),
        "legacy_untagged_direct_usd": round(legacy_direct_usd, 6),
        "zero_cost_local_rows": local_n,
        "total_usd": round(prov_usd + est_usd + legacy_usd, 6),
    }


def _summarize_replacement_quality(
    trials_by_nct: dict[str, TrialRecord],
    replaced_ncts: set[str],
    all_preds_by_ctx: dict[PredictionContext, list[ModelPredictionRecord]],
    *,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    context_ids_by_ctx: dict[PredictionContext, str] | None = None,
    display_labels_by_ctx: dict[PredictionContext, str] | None = None,
    report_keys_by_ctx: dict[PredictionContext, str] | None = None,
) -> dict[str, Any]:
    """Report input lineage, schema validity, and quote quality separately across replaced trials."""
    if not replaced_ncts:
        return {
            "replaced_trials_n": 0,
            "replaced_ncts": [],
            "expected_prediction_rows_n": 0,
            "input_lineage_verified_rows_n": 0,
            "schema_valid_rows_n": 0,
            "schema_invalid_rows_n": 0,
            "schema_invalid_details": [],
            "non_null_fields_on_valid_rows_n": 0,
            "quote_exact_n": 0,
            "quote_normalized_only_n": 0,
            "quote_ungrounded_n": 0,
            "quote_missing_n": 0,
        }

    ordered_ncts = sorted(replaced_ncts)
    replaced_trials = [trials_by_nct[nct] for nct in ordered_ncts if nct in trials_by_nct]
    lineage_verified = 0
    schema_valid = 0
    schema_invalid = 0
    invalid_details: list[dict[str, str]] = []
    q_counts: Counter[str] = Counter()

    ordered_ctxs = sorted(all_preds_by_ctx.keys())
    auto_ids, auto_labels, auto_keys = _build_report_identities(ordered_ctxs)
    for ctx in ordered_ctxs:
        mid, prov, pv = ctx
        plist = all_preds_by_ctx[ctx]
        ctx_id = (context_ids_by_ctx or auto_ids)[ctx]
        disp_label = (display_labels_by_ctx or auto_labels)[ctx]
        rep_key = (report_keys_by_ctx or auto_keys)[ctx]
        matched_map = index_matched_predictions(
            replaced_trials,
            plist,
            require_digest_ncts=replaced_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid if mid else None,
            expected_provider=prov if prov else None,
            expected_prompt_version=pv if pv else None,
        )
        for nct in ordered_ncts:
            trial = trials_by_nct.get(nct)
            pred = matched_map.get(nct)
            if trial is None or pred is None:
                continue
            lineage_verified += 1
            if not pred.schema_valid or pred.extraction is None:
                schema_invalid += 1
                invalid_details.append(
                    {
                        "context_id": ctx_id,
                        "display_label": disp_label,
                        "model_id": mid,
                        "provider": prov,
                        "prompt_version": pv,
                        "report_key": rep_key,
                        "nct_id": nct,
                        "pmid": trial.pmid,
                        "schema_error": (pred.schema_error or "schema_invalid").splitlines()[0],
                    }
                )
                continue
            schema_valid += 1
            for fname in EXTRACTION_FIELDS:
                ef = pred.extraction.get_field(fname)
                if ef.value is None:
                    continue
                res = verify_quote(trial.abstract_text, ef.value, ef.quote)
                q_counts[res.status] += 1

    return {
        "replaced_trials_n": len(ordered_ncts),
        "replaced_ncts": ordered_ncts,
        "expected_prediction_rows_n": len(ordered_ncts) * len(all_preds_by_ctx),
        "input_lineage_verified_rows_n": lineage_verified,
        "schema_valid_rows_n": schema_valid,
        "schema_invalid_rows_n": schema_invalid,
        "schema_invalid_details": invalid_details,
        "non_null_fields_on_valid_rows_n": sum(q_counts.values()),
        "quote_exact_n": q_counts.get("exact", 0),
        "quote_normalized_only_n": q_counts.get("normalized", 0),
        "quote_ungrounded_n": q_counts.get("ungrounded", 0),
        "quote_missing_n": q_counts.get("missing", 0),
    }


def build_benchmark_report(
    data_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Aggregate all pinned model predictions on fail-closed eligible trials into JSON and Markdown."""
    raw_trials: list[TrialRecord] = load_jsonl_models(
        data_dir / "silver_trials_200.jsonl", TrialRecord
    )
    if not raw_trials:
        raise RuntimeError(
            f"Missing hydrated PubMed corpus in {data_dir}. "
            "Run `uv run trial-extract-bench hydrate` to fetch abstracts locally from NCBI "
            "E-utilities and verify SHA-256 parity."
        )
    validate_hydrated_trials_against_manifests(data_dir, raw_trials, require_manifests=True)

    adjudication_list = load_linkage_adjudications(data_dir / "linkage_adjudication_200.jsonl")
    valid_adjs, invalid_quarantines = index_valid_adjudications(raw_trials, adjudication_list)
    eligible_trials, excluded_records = filter_eligible_trials(raw_trials, adjudication_list)
    if not eligible_trials:
        raise RuntimeError(
            "No eligible trials remain after fail-closed linkage adjudication "
            f"(raw={len(raw_trials)}, excluded={len(excluded_records)})."
        )
    require_digest_ncts = {
        nct for nct, adj in valid_adjs.items() if adj.replaced_from_pmid is not None
    }
    legacy_snapshot_digests = build_legacy_snapshot_digests(valid_adjs)

    article_class_counts = Counter(
        valid_adjs[t.nct_id].article_class for t in eligible_trials if t.nct_id in valid_adjs
    )
    linkage_status_counts: Counter[str] = Counter(
        valid_adjs[t.nct_id].linkage_status for t in raw_trials if t.nct_id in valid_adjs
    )
    for inv in invalid_quarantines:
        linkage_status_counts[inv.linkage_status] += 1

    primary_trials = [
        t
        for t in eligible_trials
        if t.nct_id in valid_adjs and valid_adjs[t.nct_id].article_class == "primary_report"
    ]
    pooled_trials = [
        t
        for t in eligible_trials
        if t.nct_id in valid_adjs and valid_adjs[t.nct_id].article_class == "pooled_report"
    ]
    substudy_trials = [
        t
        for t in eligible_trials
        if t.nct_id in valid_adjs and valid_adjs[t.nct_id].article_class == "substudy_or_extension"
    ]

    gold_path = data_dir / "gold_audit_40.jsonl"
    raw_gold_audits: list[GoldAuditRecord] = (
        load_jsonl_models(gold_path, GoldAuditRecord) if gold_path.exists() else []
    )
    gold_queue_ncts: set[str] | None = None
    if raw_gold_audits:
        # Bind gold scoring strictly to the committed gold queue manifest (required even if the
        # gitignored hydrated gold queue file is absent), and reject duplicates or off-queue rows.
        gold_manifest = load_and_validate_gold_queue_manifest(
            data_dir, require_silver_manifest=True
        )
        gold_queue_ncts = {m.nct_id for m in gold_manifest}
        eligible_gold_trials, gold_audits = filter_eligible_gold_audits(
            raw_trials,
            raw_gold_audits,
            adjudication_list,
            gold_queue_ncts=gold_queue_ncts,
            strict=True,
        )
    else:
        eligible_gold_trials, gold_audits = [], []

    pred_files = sorted(artifacts_dir.glob("*_predictions.jsonl"))
    if not pred_files:
        raise RuntimeError(f"No *_predictions.jsonl files found in {artifacts_dir}")

    loaded_files: list[tuple[Path, PredictionContext, list[ModelPredictionRecord]]] = []
    seen_contexts: dict[PredictionContext, str] = {}
    for pf in pred_files:
        all_preds: list[ModelPredictionRecord] = load_jsonl_models(pf, ModelPredictionRecord)
        if not all_preds:
            continue
        raw_mid, raw_provider, raw_pv = validate_single_prediction_identity(
            all_preds, source_label=pf.name
        )
        ctx = validate_supported_prediction_context(
            raw_mid, raw_provider, raw_pv, source_label=pf.name, predictions=all_preds
        )
        if ctx in seen_contexts:
            raise ValueError(
                f"Duplicate prediction files found for context {ctx} "
                f"({seen_contexts[ctx]} and {pf.name}); each (model_id, provider, prompt_version) "
                "must map to a single prediction file."
            )
        seen_contexts[ctx] = pf.name
        loaded_files.append((pf, ctx, all_preds))

    context_ids_by_ctx, display_labels_by_ctx, report_keys_by_ctx = _build_report_identities(
        [ctx for _, ctx, _ in loaded_files]
    )

    preds_by_ctx: dict[PredictionContext, list[ModelPredictionRecord]] = {}
    all_preds_by_ctx: dict[PredictionContext, list[ModelPredictionRecord]] = {}
    model_reports: list[dict[str, Any]] = []
    raw_cost_breakdowns: list[dict[str, Any]] = []
    elig_cost_breakdowns: list[dict[str, Any]] = []

    for pf, ctx, all_preds in loaded_files:
        mid, provider, eff_prompt_version = ctx
        context_id = context_ids_by_ctx[ctx]
        display_label = display_labels_by_ctx[ctx]
        report_key = report_keys_by_ctx[ctx]
        all_preds_by_ctx[ctx] = all_preds
        matched_eligible_map = index_matched_predictions(
            eligible_trials,
            all_preds,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid,
            expected_provider=provider,
            expected_prompt_version=eff_prompt_version,
        )
        eligible_preds = [
            matched_eligible_map[t.nct_id]
            for t in eligible_trials
            if t.nct_id in matched_eligible_map
        ]
        preds_by_ctx[ctx] = eligible_preds

        silver_eval = evaluate_against_silver(
            eligible_trials,
            all_preds,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid,
            expected_provider=provider,
            expected_prompt_version=eff_prompt_version,
        )
        tier = infer_tier(mid, provider)
        silver_eval["context_id"] = context_id
        silver_eval["display_label"] = display_label
        silver_eval["report_key"] = report_key
        silver_eval["tier"] = tier
        silver_eval["prediction_file"] = pf.name
        silver_eval["n_predicted_trials_raw"] = len({(p.nct_id, p.pmid) for p in all_preds})
        silver_eval["n_predicted_trials"] = len({(p.nct_id, p.pmid) for p in eligible_preds})
        raw_costs = _summarize_row_costs(all_preds, tier)
        elig_costs = _summarize_row_costs(eligible_preds, tier)
        raw_cost_breakdowns.append(raw_costs)
        elig_cost_breakdowns.append(elig_costs)
        silver_eval["cost_basis"] = elig_costs["cost_basis"]
        silver_eval["cost_source_breakdown_raw"] = raw_costs
        silver_eval["cost_source_breakdown_eligible"] = elig_costs
        silver_eval["total_cost_raw_200_usd"] = raw_costs["total_usd"]
        silver_eval["cost_per_1k_trials_usd"] = round(
            (silver_eval["total_cost_usd"] / max(1, len(eligible_preds))) * 1000.0, 4
        )
        dispositions, quote_flags = compute_slot_dispositions_and_quote_flags(
            eligible_trials,
            eligible_preds,
            require_digest_ncts=require_digest_ncts,
            legacy_snapshot_digests=legacy_snapshot_digests,
            expected_model_id=mid,
            expected_provider=provider,
            expected_prompt_version=eff_prompt_version,
        )
        silver_eval["slot_dispositions"] = dispositions
        silver_eval["quote_audit_flags"] = quote_flags
        silver_eval["error_taxonomy"] = {
            k: v for k, v in sorted(dispositions.items()) if k != "exact_match" and v > 0
        }

        by_class: dict[str, Any] = {}
        for cls_name, cls_trials in (
            ("primary_report", primary_trials),
            ("pooled_report", pooled_trials),
            ("substudy_or_extension", substudy_trials),
        ):
            if not cls_trials:
                continue
            cls_eval = evaluate_against_silver(
                cls_trials,
                eligible_preds,
                require_digest_ncts=require_digest_ncts,
                legacy_snapshot_digests=legacy_snapshot_digests,
                expected_model_id=mid,
                expected_provider=provider,
                expected_prompt_version=eff_prompt_version,
            )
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
                eligible_gold_trials,
                gold_audits,
                all_preds,
                require_digest_ncts=require_digest_ncts,
                legacy_snapshot_digests=legacy_snapshot_digests,
                expected_model_id=mid,
                expected_provider=provider,
                expected_prompt_version=eff_prompt_version,
                gold_queue_ncts=gold_queue_ncts,
            )
        model_reports.append(silver_eval)

    model_reports.sort(
        key=lambda r: (
            -r["overall_exact_accuracy"],
            r["total_cost_usd"],
            r["model_id"],
            r["provider"],
            r["prompt_version"],
        )
    )
    pairwise = compute_pairwise_comparisons(
        eligible_trials,
        preds_by_ctx,
        require_digest_ncts=require_digest_ncts,
        legacy_snapshot_digests=legacy_snapshot_digests,
        report_keys_by_ctx=report_keys_by_ctx,
        display_labels_by_ctx=display_labels_by_ctx,
    )
    cases = sample_inspectable_cases(
        eligible_trials,
        preds_by_ctx,
        adjudications=valid_adjs,
        require_digest_ncts=require_digest_ncts,
        legacy_snapshot_digests=legacy_snapshot_digests,
        report_keys_by_ctx=report_keys_by_ctx,
        display_labels_by_ctx=display_labels_by_ctx,
    )

    pending_replacements = [
        {
            "nct_id": rec.nct_id,
            "current_pmid": rec.pmid,
            "current_linkage_status": rec.linkage_status,
            "pending_replacement_pmid": rec.pending_replacement_pmid,
            "reason": rec.reason,
        }
        for rec in sorted(valid_adjs.values(), key=lambda r: r.nct_id)
        if rec.pending_replacement_pmid is not None
    ]

    prov_raw = round(sum(c["provider_reported_usd"] for c in raw_cost_breakdowns), 6)
    prov_elig = round(sum(c["provider_reported_usd"] for c in elig_cost_breakdowns), 6)
    prov_rows_raw = sum(c["provider_reported_rows"] for c in raw_cost_breakdowns)
    prov_rows_elig = sum(c["provider_reported_rows"] for c in elig_cost_breakdowns)

    est_raw = round(sum(c["rate_card_estimated_usd"] for c in raw_cost_breakdowns), 6)
    est_elig = round(sum(c["rate_card_estimated_usd"] for c in elig_cost_breakdowns), 6)
    est_rows_raw = sum(c["rate_card_estimated_rows"] for c in raw_cost_breakdowns)
    est_rows_elig = sum(c["rate_card_estimated_rows"] for c in elig_cost_breakdowns)

    legacy_raw = round(sum(c["legacy_untagged_usd"] for c in raw_cost_breakdowns), 6)
    legacy_elig = round(sum(c["legacy_untagged_usd"] for c in elig_cost_breakdowns), 6)
    legacy_rows_raw = sum(c["legacy_untagged_rows"] for c in raw_cost_breakdowns)
    legacy_rows_elig = sum(c["legacy_untagged_rows"] for c in elig_cost_breakdowns)
    legacy_or_raw = round(sum(c["legacy_untagged_openrouter_usd"] for c in raw_cost_breakdowns), 6)
    legacy_or_elig = round(
        sum(c["legacy_untagged_openrouter_usd"] for c in elig_cost_breakdowns), 6
    )
    legacy_direct_raw = round(sum(c["legacy_untagged_direct_usd"] for c in raw_cost_breakdowns), 6)
    legacy_direct_elig = round(
        sum(c["legacy_untagged_direct_usd"] for c in elig_cost_breakdowns), 6
    )
    local_rows_raw = sum(c["zero_cost_local_rows"] for c in raw_cost_breakdowns)
    local_rows_elig = sum(c["zero_cost_local_rows"] for c in elig_cost_breakdowns)

    raw_trial_by_nct = {t.nct_id: t for t in raw_trials}
    replacement_quality = _summarize_replacement_quality(
        raw_trial_by_nct,
        require_digest_ncts,
        all_preds_by_ctx,
        legacy_snapshot_digests=legacy_snapshot_digests,
        context_ids_by_ctx=context_ids_by_ctx,
        display_labels_by_ctx=display_labels_by_ctx,
        report_keys_by_ctx=report_keys_by_ctx,
    )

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
        "replacement_lineage_and_quality": replacement_quality,
        "cost_summary": {
            "provider_reported_raw_usd": prov_raw,
            "provider_reported_eligible_usd": prov_elig,
            "provider_reported_rows_raw": prov_rows_raw,
            "provider_reported_rows_eligible": prov_rows_elig,
            "rate_card_estimated_raw_usd": est_raw,
            "rate_card_estimated_eligible_usd": est_elig,
            "rate_card_estimated_rows_raw": est_rows_raw,
            "rate_card_estimated_rows_eligible": est_rows_elig,
            "legacy_untagged_raw_usd": legacy_raw,
            "legacy_untagged_eligible_usd": legacy_elig,
            "legacy_untagged_rows_raw": legacy_rows_raw,
            "legacy_untagged_rows_eligible": legacy_rows_elig,
            "legacy_untagged_openrouter_raw_usd": legacy_or_raw,
            "legacy_untagged_openrouter_eligible_usd": legacy_or_elig,
            "legacy_untagged_direct_raw_usd": legacy_direct_raw,
            "legacy_untagged_direct_eligible_usd": legacy_direct_elig,
            "zero_cost_local_rows_raw": local_rows_raw,
            "zero_cost_local_rows_eligible": local_rows_elig,
            "combined_raw_usd": round(prov_raw + est_raw + legacy_raw, 6),
            "combined_eligible_usd": round(prov_elig + est_elig + legacy_elig, 6),
        },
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
                "(2,000 whole-trial resamples, seed=20261202) to preserve within-trial correlation. "
                "When all clusters have 0% or 100% events, intervals fall back to cluster-count "
                "Wilson bounds and are explicitly tagged via *_ci95_method "
                "('wilson_zero_event_fallback' / 'wilson_all_event_fallback'). Slot-level Wilson "
                "CIs are retained alongside as descriptive secondary bounds."
            ),
            "multiple_comparison_policy": (
                "All 15 pairwise model comparisons use two-sided trial-clustered paired sign-flip "
                "permutation tests (exact for <=18 discordant trials, 20,000 Monte Carlo resamples "
                "otherwise) with Holm-Bonferroni FWER adjustment at alpha=0.05. Non-significant "
                "pairs are labeled 'No difference detected' (never 'statistically tied')."
            ),
            "quote_verification_scope": (
                "The extraction prompt requests a short verbatim quote for each non-null value, "
                "while Pydantic allows quote=null on non-null predictions (clearing orphan quotes "
                "only when value=null). quote_substring_match_rate and orthogonal quote_audit_flags "
                "track verbatim text presence (exact or punctuation-normalized substring) and missing "
                "quotes separately in the source PubMed abstract only; they do not verify semantic entailment."
            ),
            "schema_and_confidence_scope": (
                "Outputs are validated with Pydantic v2 (standard primitive coercion enabled on "
                "ints/booleans/floats; strict enum and numeric range checks; quote may be null on "
                "non-null predictions and is audited separately). Per-field confidence values are "
                "model-reported self-assessed scores in [0, 1] (not calibrated probabilities); "
                "calibration error is evaluated via ECE and Brier score. Masking 'clinical' metrics "
                "measure agreement after coarsening DOUBLE_BLIND and TRIPLE_OR_QUADRUPLE_BLIND into DOUBLE_PLUS_BLIND."
            ),
            "audit_provenance_scope": (
                f"The {len(gold_audits)}-trial reference audit is an AI-assisted reference audit under "
                f"{gold_audits[0].codebook_version}. "
                "Model-output blindness applies only to the initial first pass (2026-12-02T17:52:48Z); "
                "later codebook revisions occurred after model predictions existed in the repository "
                "and are logged in revision_history (no independently sealed blindness transcript is retained)."
                if gold_audits
                else "No completed reference audit records were scored in this run."
            ),
            "cost_basis": (
                "Spend is aggregated strictly by recorded row-level cost_source so an OpenRouter "
                "rate-card fallback cannot count as provider-reported. Across the 1,000 raw LLM calls, "
                "explicit row-level tags cover the 30 replacement calls (18 provider_reported, 12 "
                "rate_card_estimate); the 970 legacy API rows lacking a recorded cost_source tag are "
                "reported separately as legacy_untagged (inferred OpenRouter usage.cost-or-fallback vs. "
                "direct token rate-card estimate) rather than verified provider-reported spend. "
                "Regex baseline is $0.00 local Python."
            ),
            "latency_timing_boundary": (
                "Elapsed client-side wall-clock time for the final successful provider call, "
                "including HTTP round-trip and JSON response decoding, and excluding prior failed-"
                "attempt retry backoff and local disk writes."
            ),
            "input_lineage_policy": (
                "Every evaluation and resume gate recomputes live SHA-256 digests from trial "
                "abstract_text and article_title bytes. New runs stamp both abstract_sha256 and "
                "input_sha256 (input-v1 fingerprint of title, abstract, system prompt, serialized "
                "user prompt, and prompt_version). Legacy pre-input-v1 pinned predictions without "
                f"input_sha256 are accepted only under explicit verified snapshot bindings (<= {LEGACY_SNAPSHOT_CUTOFF_UTC}, "
                "matching live abstract_sha256 and article_title_sha256 from linkage_adjudication_200.jsonl, "
                "and mandatory live abstract_sha256 on all replaced trials); historical outputs are never backfilled."
            ),
            "abstract_redistribution_rights": (
                "Repository software code is MIT-licensed. To avoid redistributing full publisher-"
                "copyrighted PubMed abstracts, HEAD commits prose-free ID + SHA-256 manifests "
                "(data/silver_manifest_200.jsonl and data/gold_audit_queue_manifest_40.jsonl) plus "
                "a `trial-extract-bench hydrate` command that fetches abstracts locally from NCBI "
                "E-utilities into gitignored files and verifies exact live SHA-256 parity. "
                "Inspectable cases omit abstract_excerpt prose and link directly to ClinicalTrials.gov "
                "and PubMed. ClinicalTrials.gov records remain subject to NLM Terms & Conditions "
                "(sponsor-submitted records are not uniformly U.S. Government works), and short "
                "field-level verbatim quotes in gold_audit_40.jsonl and pinned predictions are "
                "inventoried in data/PROVENANCE.md (prior main history is preserved without rewrite)."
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


def _cost_tag(cost_basis: str) -> str:
    if cost_basis == "provider_reported_openrouter_usage":
        return "prov."
    if cost_basis == "rate_card_estimate_from_tokens":
        return "est."
    if cost_basis == "mixed_provider_reported_and_legacy_untagged":
        return "prov.+legacy"
    if cost_basis == "mixed_rate_card_and_legacy_untagged":
        return "est.+legacy"
    if cost_basis == "mixed_provider_reported_and_rate_card":
        return "prov.+est."
    if cost_basis == "legacy_untagged_api":
        return "legacy"
    if cost_basis == "zero_cost_local_python":
        return "local"
    return "mixed"


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise GitHub-ready markdown leaderboard, paired reference audit, and Holm tests."""
    auditor_note = (
        f" ({summary['gold_audit_auditor']})" if summary.get("gold_audit_auditor") else ""
    )
    cs = summary.get("cost_summary") or {}
    rq = summary.get("replacement_lineage_and_quality") or {}
    lines = [
        "# Benchmark Report — `trial-extract-bench`",
        "",
        f"- **Raw Snapshot Trials:** `{summary['n_raw_fetched_trials']}` → **Quarantined Joins:** `{summary['n_quarantined_trials']}` → **Eligible Linked Trials:** `{summary['n_silver_trials']}` (`{summary['n_primary_report_trials']}` primary single-trial reports, `{summary['n_pooled_report_trials']}` pooled multi-trial reports, `{summary['n_substudy_trials']}` substudies/extensions)",
        f"- **AI-Assisted Reference Audit Trials (Eligible):** `{summary['n_gold_audited_trials']}`{auditor_note}",
        f"- **Models Evaluated:** `{summary['models_evaluated']}`",
        f"- **Cost Provenance (Row-Level `cost_source`):** Verified `provider_reported` `{cs.get('provider_reported_rows_raw', 0)}` rows (`${cs.get('provider_reported_raw_usd', 0.0):.2f}` raw / `${cs.get('provider_reported_eligible_usd', 0.0):.2f}` eligible); verified `rate_card_estimate` `{cs.get('rate_card_estimated_rows_raw', 0)}` rows (`${cs.get('rate_card_estimated_raw_usd', 0.0):.2f}` raw / `${cs.get('rate_card_estimated_eligible_usd', 0.0):.2f}` eligible); legacy untagged API `{cs.get('legacy_untagged_rows_raw', 0)}` rows (`${cs.get('legacy_untagged_raw_usd', 0.0):.2f}` raw / `${cs.get('legacy_untagged_eligible_usd', 0.0):.2f}` eligible); combined `${cs.get('combined_raw_usd', 0.0):.2f}` raw / `${cs.get('combined_eligible_usd', 0.0):.2f}` eligible; regex baseline `$0.00` local Python.",
        f"- **Replacement Lineage vs. Output Quality ({rq.get('replaced_trials_n', 0)} replaced trials):** Input lineage `{rq.get('input_lineage_verified_rows_n', 0)}/{rq.get('expected_prediction_rows_n', 0)}` rows matched on live `(nct_id, pmid, abstract_sha256)`; schema validity `{rq.get('schema_valid_rows_n', 0)}/{rq.get('input_lineage_verified_rows_n', 0)}` (`{rq.get('schema_invalid_rows_n', 0)}` schema-invalid); quote quality across `{rq.get('non_null_fields_on_valid_rows_n', 0)}` non-null fields on valid rows = `{rq.get('quote_exact_n', 0)}` exact, `{rq.get('quote_normalized_only_n', 0)}` normalized-only, `{rq.get('quote_ungrounded_n', 0)}` ungrounded, `{rq.get('quote_missing_n', 0)}` missing.",
        "- **Latency Boundary:** Elapsed client-side time for the final successful provider call, including response decoding and excluding prior retry backoff and disk writes.",
        "- **Quote & Masking Scope:** Prompt requests quotes while Pydantic permits `quote: null` on non-null answers (audited separately for verbatim abstract text presence, not semantic entailment). Masking column reports agreement after coarsening `DOUBLE_BLIND` and `TRIPLE_OR_QUADRUPLE_BLIND` into `DOUBLE_PLUS_BLIND`.",
        "",
        f"## Eligible Silver Leaderboard (N = {summary['n_silver_trials']} Trials)",
        "",
        "| Model | Tier | Schema Valid | Coverage | Silver Exact (Cluster 95% CI) | Primary-Only Exact | Masking (Coarsened) | Quote Substring Match | ECE | p50 Call Time | Cost / 1k (Basis) |",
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
        label_key = m.get("report_key") or m["model_id"]
        lines.append(
            f"| `{label_key}` | {m['tier']} | {m['schema_valid_rate']:.1%} | "
            f"{m['overall_coverage']:.1%} | **{m['overall_exact_accuracy']:.1%}** ({ci[0]:.1%}–{ci[1]:.1%}) | "
            f"{prim_str} | {mask_str} | {grd_str} | {ece_str} | "
            f"{m['latency_ms_p50']:.1f} ms | ${m['cost_per_1k_trials_usd']:.2f} ({_cost_tag(m['cost_basis'])}) |"
        )

    gold_rows = [m for m in summary["leaderboard"] if m.get("gold_audit")]
    if gold_rows:
        g0 = gold_rows[0]["gold_audit"]
        drift_pct = (
            f"{g0['registry_abstract_drift_rate']:.1%}"
            if g0.get("registry_abstract_drift_rate") is not None
            else "—"
        )
        stated_drift_pct = (
            f"{g0['stated_registry_drift_rate']:.1%}"
            if g0.get("stated_registry_drift_rate") is not None
            else "—"
        )
        lines.extend(
            [
                "",
                f"## {g0['n_gold_trials']}-Trial AI-Assisted Reference Audit (`{summary.get('gold_audit_codebook_version')}`)",
                "",
                f"- **Audited Slots:** `{g0['total_audited_slots']}` = `{g0['stated_fields_n']}` stated + `{g0['unreported_fields_n']}` unreported + `{g0['ambiguous_fields_n']}` ambiguous (excluded from strict scoring and kept separate from strict registry drift).",
                f"- **Strict Stated Registry–Abstract Disagreements:** `{g0['registry_drift_slots_n']}/{g0['stated_fields_n']}` stated slots (`{stated_drift_pct}`; `{g0['registry_drift_slots_n']}/{g0['total_audited_slots']}` = `{drift_pct}` of all audited slots).",
                f"- **Paired Same-Slot Comparison:** Evaluated strictly on the `{g0['paired_common_stated_slots_n']}` common stated slots where both ClinicalTrials.gov and abstract truth are defined (single-pass rounding from raw counts).",
                "",
                "| Model | Tier | Stated Exact Acc. (95% CI) | Paired Silver Acc. (Same Slots) | Paired Drift Lift (95% CI) | Unsupported on Unreported (95% CI) | τ=0.85 Unsupported Removed / Correct Lost |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in gold_rows:
            g = m["gold_audit"]
            s_ci = g["stated_exact_accuracy_ci95"]
            s_dag = (
                "†" if g.get("stated_exact_accuracy_ci95_method", "").startswith("wilson_") else ""
            )
            s_acc = (
                f"**{g['stated_exact_accuracy']:.1%}** ({s_ci[0]:.1%}–{s_ci[1]:.1%}{s_dag})"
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
                f"{g['paired_drift_lift_pp']:+.1f} pp ({lift_ci[0]:+.1f} to {lift_ci[1]:+.1f})"
                if g.get("paired_drift_lift_pp") is not None and lift_ci
                else "—"
            )
            h_ci = g["hallucination_rate_ci95"]
            h_dag = "†" if g.get("hallucination_rate_ci95_method", "").startswith("wilson_") else ""
            h_rate = (
                f"{g['hallucination_rate_on_unreported']:.1%} ({h_ci[0]:.1%}–{h_ci[1]:.1%}{h_dag})"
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
            label_key = m.get("report_key") or m["model_id"]
            lines.append(
                f"| `{label_key}` | {m['tier']} | {s_acc} | {p_sil} | {lift_str} | {h_rate} | {t85_str} |"
            )
        lines.append("")
        lines.append(
            "*† Zero-event or all-event cluster-count Wilson fallback 95% CI (used instead of degenerate `[0%, 0%]` / `[100%, 100%]` percentile bootstrap bounds).*"
        )

    if summary["pairwise_comparisons"]:
        lines.extend(
            [
                "",
                f"## Pairwise Trial-Clustered Permutation Tests (Holm-Bonferroni Adjusted, {len(summary['pairwise_comparisons'])} Pairs)",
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
