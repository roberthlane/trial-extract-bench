"""Unified, resumable multi-provider LLM runner (OpenAI, Anthropic, Gemini, OpenRouter)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from .audit_cli import load_jsonl_models
from .fetch_data import validate_trials_against_manifest
from .linkage import index_valid_adjudications
from .metrics import (
    default_expected_prompt_version,
    index_matched_predictions,
    validate_single_prediction_identity,
    validate_supported_prediction_context,
)
from .prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
    compute_input_sha256,
    extraction_json_schema,
    parse_extraction_json,
)
from .schema import (
    ModelPredictionRecord,
    TrialLinkageRecord,
    TrialManifestRecord,
    TrialRecord,
    compute_abstract_sha256,
)

ProviderName = Literal["openai", "anthropic", "gemini", "openrouter"]
ModelTier = Literal["frontier", "open_weight", "baseline"]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    provider: ProviderName
    tier: ModelTier
    env_var: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    notes: str = ""


# Reference pricing (USD / 1M tokens) used for dry-run estimation & cost tracking when
# provider responses do not include an explicit dollar total.
MODEL_PRESETS: dict[str, ModelSpec] = {
    "claude-sonnet": ModelSpec(
        alias="claude-sonnet",
        model_id="claude-sonnet-4-6",
        provider="anthropic",
        tier="frontier",
        env_var="ANTHROPIC_API_KEY",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        notes="Anthropic frontier reasoning/extraction model",
    ),
    "gpt-4.1-mini": ModelSpec(
        alias="gpt-4.1-mini",
        model_id="openai/gpt-4.1-mini",
        provider="openrouter",
        tier="frontier",
        env_var="OPENROUTER_API_KEY",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
        notes="OpenAI fast structured-output frontier tier routed via OpenRouter",
    ),
    "gemini-3.5-flash": ModelSpec(
        alias="gemini-3.5-flash",
        model_id="gemini-3.5-flash",
        provider="gemini",
        tier="frontier",
        env_var="GEMINI_API_KEY",
        input_usd_per_1m=0.30,
        output_usd_per_1m=2.50,
        notes="Google Gemini fast structured JSON tier",
    ),
    "qwen-2.5-72b": ModelSpec(
        alias="qwen-2.5-72b",
        model_id="qwen/qwen-2.5-72b-instruct",
        provider="openrouter",
        tier="open_weight",
        env_var="OPENROUTER_API_KEY",
        input_usd_per_1m=0.35,
        output_usd_per_1m=0.40,
        notes="Open-weight 72B model routed via OpenRouter",
    ),
    "llama-3.3-70b": ModelSpec(
        alias="llama-3.3-70b",
        model_id="meta-llama/llama-3.3-70b-instruct",
        provider="openrouter",
        tier="open_weight",
        env_var="OPENROUTER_API_KEY",
        input_usd_per_1m=0.23,
        output_usd_per_1m=0.40,
        notes="Open-weight Meta Llama 3.3 70B routed via OpenRouter",
    ),
}


def load_dotenv_if_present(env_path: Path) -> None:
    """Populate os.environ from a local gitignored .env file (non-empty .env values win)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ[key] = value


def estimate_cost_usd(
    spec: ModelSpec, input_tokens: int | None, output_tokens: int | None
) -> float:
    in_tok = input_tokens or 0
    out_tok = output_tokens or 0
    cost = (in_tok / 1_000_000.0) * spec.input_usd_per_1m + (
        out_tok / 1_000_000.0
    ) * spec.output_usd_per_1m
    return round(cost, 6)


def estimate_dry_run_cost(spec: ModelSpec, trials: list[TrialRecord]) -> dict[str, Any]:
    """Estimate input/output token count and rough USD cost before making any API call."""
    # ~4 chars per token heuristic for biomedical English prose + fixed system prompt (~380 tok)
    est_in = sum(380 + max(1, (len(t.article_title) + len(t.abstract_text)) // 4) for t in trials)
    est_out = len(trials) * 210
    return {
        "alias": spec.alias,
        "model_id": spec.model_id,
        "provider": spec.provider,
        "tier": spec.tier,
        "n_trials": len(trials),
        "est_input_tokens": est_in,
        "est_output_tokens": est_out,
        "est_total_cost_usd": round(estimate_cost_usd(spec, est_in, est_out), 4),
    }


def _call_openai_compat(
    client: httpx.Client,
    url: str,
    api_key: str,
    model_id: str,
    user_prompt: str,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, int | None, int | None, float | None]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    body = {
        "model": model_id,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = client.post(url, headers=headers, json=body)
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage") or {}
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    explicit_cost = usage.get("cost")
    return text, in_tok, out_tok, float(explicit_cost) if explicit_cost is not None else None


def _call_anthropic(
    client: httpx.Client,
    api_key: str,
    model_id: str,
    user_prompt: str,
) -> tuple[str, int | None, int | None, float | None]:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": model_id,
        "max_tokens": 1024,
        "temperature": 0,
        "system": SYSTEM_PROMPT,
        "tools": [
            {
                "name": "submit_trial_extraction",
                "description": "Submit the six extracted clinical trial fields with verbatim quotes and confidence.",
                "input_schema": extraction_json_schema(),
            }
        ],
        "tool_choice": {"type": "tool", "name": "submit_trial_extraction"},
        "messages": [{"role": "user", "content": user_prompt}],
    }
    resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=body)
    resp.raise_for_status()
    data = resp.json()
    content_blocks = data.get("content") or []
    raw_text = ""
    for block in content_blocks:
        if block.get("type") == "tool_use" and "input" in block:
            raw_text = json.dumps(block["input"])
            break
    if not raw_text:
        raw_text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
    usage = data.get("usage") or {}
    return raw_text, usage.get("input_tokens"), usage.get("output_tokens"), None


def _call_gemini(
    client: httpx.Client,
    api_key: str,
    model_id: str,
    user_prompt: str,
) -> tuple[str, int | None, int | None, float | None]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    resp = client.post(url, headers=headers, json=body)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    raw_text = "".join(p.get("text", "") for p in parts)
    usage = data.get("usageMetadata") or {}
    return raw_text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount"), None


def invoke_model_once(
    client: httpx.Client,
    spec: ModelSpec,
    api_key: str,
    trial: TrialRecord,
    max_retries: int = 3,
    *,
    prompt_version: str = PROMPT_VERSION,
) -> ModelPredictionRecord:
    """Invoke one provider API with exponential backoff and return a strict ModelPredictionRecord."""
    validate_supported_prediction_context(
        spec.model_id,
        spec.provider,
        prompt_version,
        source_label=f"runner:{spec.alias}",
    )
    actual_abs_sha = compute_abstract_sha256(trial.abstract_text)
    if trial.abstract_sha256 != actual_abs_sha:
        raise ValueError(
            f"TrialRecord {trial.nct_id} stored abstract_sha256 does not match live abstract_text bytes."
        )
    input_sha = compute_input_sha256(trial, prompt_version)
    user_prompt = build_user_prompt(trial)
    last_err: Exception | None = None

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            if spec.provider == "openai":
                raw_text, in_tok, out_tok, explicit_cost = _call_openai_compat(
                    client,
                    "https://api.openai.com/v1/chat/completions",
                    api_key,
                    spec.model_id,
                    user_prompt,
                )
            elif spec.provider == "openrouter":
                raw_text, in_tok, out_tok, explicit_cost = _call_openai_compat(
                    client,
                    "https://openrouter.ai/api/v1/chat/completions",
                    api_key,
                    spec.model_id,
                    user_prompt,
                    extra_headers={
                        "HTTP-Referer": "https://sortacatcompany.com",
                        "X-Title": "trial-extract-bench",
                    },
                )
            elif spec.provider == "anthropic":
                raw_text, in_tok, out_tok, explicit_cost = _call_anthropic(
                    client, api_key, spec.model_id, user_prompt
                )
            elif spec.provider == "gemini":
                raw_text, in_tok, out_tok, explicit_cost = _call_gemini(
                    client, api_key, spec.model_id, user_prompt
                )
            else:
                raise ValueError(f"Unsupported provider: {spec.provider}")

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            extraction, err = parse_extraction_json(raw_text)
            cost_source = "provider_reported" if explicit_cost is not None else "rate_card_estimate"
            cost = (
                round(explicit_cost, 6)
                if explicit_cost is not None
                else estimate_cost_usd(spec, in_tok, out_tok)
            )
            return ModelPredictionRecord(
                nct_id=trial.nct_id,
                pmid=trial.pmid,
                abstract_sha256=actual_abs_sha,
                input_sha256=input_sha,
                model_id=spec.model_id,
                provider=spec.provider,
                prompt_version=prompt_version,
                extraction=extraction,
                schema_valid=extraction is not None,
                schema_error=err,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                cost_source=cost_source,
                raw_response=raw_text,
                timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        except httpx.HTTPStatusError as exc:
            last_err = exc
            if exc.response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(2.0 * (2**attempt))
                continue
            raise
        except httpx.TransportError as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2.0 * (2**attempt))
                continue
            raise

    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


_CANONICAL_PREDICTION_ALIASES: frozenset[str] = frozenset({*MODEL_PRESETS.keys(), "regex_baseline"})


def _sanitize_filename_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("._")
    return cleaned[:48] or "ctx"


def _context_digest(parts: tuple[str, ...]) -> str:
    payload = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _is_canonical_preset_context(spec: ModelSpec, prompt_version: str) -> bool:
    preset = MODEL_PRESETS.get(spec.alias)
    return (
        preset is not None
        and preset.model_id == spec.model_id
        and preset.provider == spec.provider
        and prompt_version == default_expected_prompt_version(spec.provider, spec.model_id)
    )


def prediction_file_for(
    artifacts_dir: Path,
    alias: str,
    *,
    spec: ModelSpec | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> Path:
    """Resolve the prediction cache path, isolating non-canonical model/provider/prompt contexts.

    The six canonical configurations map directly to their historical ``<alias>_predictions.jsonl``
    filenames so existing pinned files remain readable and byte-identical. Any model override,
    provider override, custom non-preset spec, or alternate prompt version is isolated into a
    collision-resistant context-scoped filename suffixed with a SHA-256 digest of the exact raw
    ``(alias, provider, model_id, prompt_version)`` tuple (preventing collisions such as
    ``audit/a`` vs ``audit_a``).
    """
    if spec is None:
        if alias in _CANONICAL_PREDICTION_ALIASES:
            return artifacts_dir / f"{alias}_predictions.jsonl"
        safe_alias = _sanitize_filename_token(alias)
        ctx_hash = _context_digest((alias, "", "", prompt_version))
        return artifacts_dir / f"{safe_alias}__{ctx_hash}_predictions.jsonl"
    if _is_canonical_preset_context(spec, prompt_version):
        return artifacts_dir / f"{spec.alias}_predictions.jsonl"
    safe_alias = _sanitize_filename_token(alias)
    safe_provider = _sanitize_filename_token(spec.provider)
    safe_model = _sanitize_filename_token(spec.model_id)
    safe_pv = _sanitize_filename_token(prompt_version)
    ctx_hash = _context_digest((alias, spec.provider, spec.model_id, prompt_version))
    return (
        artifacts_dir
        / f"{safe_alias}__{safe_provider}__{safe_model}__{safe_pv}__{ctx_hash}_predictions.jsonl"
    )


def run_model_benchmark(
    spec: ModelSpec,
    trials: list[TrialRecord],
    artifacts_dir: Path,
    *,
    api_key: str,
    limit: int | None = None,
    sleep_s: float = 0.15,
    workers: int = 1,
    require_digest_ncts: set[str] | None = None,
    legacy_snapshot_digests: dict[tuple[str, str], tuple[str, str]] | None = None,
    adjudications: list[TrialLinkageRecord] | dict[str, TrialLinkageRecord] | None = None,
    silver_manifest: list[TrialManifestRecord] | None = None,
    expected_prompt_version: str = PROMPT_VERSION,
    client: httpx.Client | None = None,
) -> list[ModelPredictionRecord]:
    """Run resumable inference over trials using the exact same lineage & duplicate rules as scoring.

    Validates all target trials against live abstract bytes, complete committed manifests (when
    supplied), linkage adjudications (when supplied), and single-identity/duplicate cache checks
    BEFORE touching any cached prediction file or invoking a model provider. Non-canonical model,
    provider, or prompt overrides write into isolated context-scoped cache files.
    """
    validate_supported_prediction_context(
        spec.model_id,
        spec.provider,
        expected_prompt_version,
        source_label=f"runner:{spec.alias}",
    )
    target_trials = trials[:limit] if limit is not None else trials

    # Pre-flight input validation BEFORE reading/rewriting cache or sending any provider request.
    for trial in target_trials:
        if not trial.has_valid_abstract_digest():
            raise ValueError(
                f"TrialRecord {trial.nct_id} abstract_sha256 disagrees with live abstract_text bytes."
            )
    if silver_manifest is not None:
        validate_trials_against_manifest(
            target_trials, silver_manifest, allow_subset=True, label="silver"
        )
    if adjudications is not None:
        _, invalid_adjs = index_valid_adjudications(target_trials, adjudications)
        if invalid_adjs:
            first_bad = invalid_adjs[0]
            raise ValueError(
                f"TrialRecord {first_bad.nct_id} failed linkage adjudication before inference: "
                f"{first_bad.reason}"
            )

    req_digests = require_digest_ncts or set()
    out_path = prediction_file_for(
        artifacts_dir, spec.alias, spec=spec, prompt_version=expected_prompt_version
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing: list[ModelPredictionRecord] = load_jsonl_models(out_path, ModelPredictionRecord)
    target_by_nct = {t.nct_id: t for t in target_trials}

    # File-level single-identity guard (pre-flight, before any cache mutation or API call).
    if existing:
        file_mid, file_prov, file_pv = validate_single_prediction_identity(
            existing, source_label=out_path.name
        )
        if (file_mid, file_prov, file_pv) != (
            spec.model_id,
            spec.provider,
            expected_prompt_version,
        ):
            raise ValueError(
                f"Prediction cache {out_path.name} belongs to "
                f"({file_mid}, {file_prov}, {file_pv}), not "
                f"({spec.model_id}, {spec.provider}, {expected_prompt_version}); "
                "refusing to mix identities in one cache file."
            )

    # Unified fail-closed duplicate-prediction & lineage matching (identical to scoring).
    matched_by_nct = index_matched_predictions(
        target_trials,
        existing,
        require_digest_ncts=req_digests,
        legacy_snapshot_digests=legacy_snapshot_digests,
        expected_model_id=spec.model_id,
        expected_provider=spec.provider,
        expected_prompt_version=expected_prompt_version,
    )

    kept_existing: list[ModelPredictionRecord] = []
    for rec in existing:
        if rec.nct_id not in target_by_nct:
            kept_existing.append(rec)
            continue
        matched = matched_by_nct.get(rec.nct_id)
        if matched is not None and rec is matched:
            kept_existing.append(rec)

    if len(kept_existing) != len(existing):
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in kept_existing:
                fh.write(rec.model_dump_json() + "\n")
    existing = kept_existing
    pending = [t for t in target_trials if t.nct_id not in matched_by_nct]

    if not pending:
        return existing

    owns_client = client is None
    active_client = client or httpx.Client(timeout=90.0)
    write_lock = threading.Lock()
    completed_count = len(matched_by_nct)

    def _process(trial: TrialRecord) -> ModelPredictionRecord:
        rec = invoke_model_once(
            active_client,
            spec,
            api_key,
            trial,
            prompt_version=expected_prompt_version,
        )
        nonlocal completed_count
        with write_lock:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(rec.model_dump_json() + "\n")
            existing.append(rec)
            completed_count += 1
            print(
                f"[{spec.alias}] {completed_count}/{len(target_trials)} {trial.nct_id} "
                f"valid={rec.schema_valid} {rec.latency_ms:.0f}ms ${rec.cost_usd or 0.0:.5f}",
                flush=True,
            )
        return rec

    try:
        if workers <= 1:
            for idx, trial in enumerate(pending, start=1):
                _process(trial)
                if sleep_s > 0 and idx < len(pending):
                    time.sleep(sleep_s)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_process, trial) for trial in pending]
                for fut in as_completed(futures):
                    fut.result()
    finally:
        if owns_client:
            active_client.close()

    return existing
