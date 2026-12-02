"""Versioned extraction prompt contract and JSON parsing helpers."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .schema import TrialExtraction, TrialRecord

PROMPT_VERSION = "extract-v1"
INPUT_FINGERPRINT_VERSION = "input-v1"

SYSTEM_PROMPT = """You are a clinical trial data-extraction auditor.
Extract six structured fields strictly from the provided PubMed title and abstract.

CRITICAL RULES:
1. Extract ONLY what is explicitly stated or directly entailed by the text. NEVER guess or infer unstated details from external knowledge of the trial.
2. If a field is not stated in the title or abstract, set "value" to null, "quote" to null, and assign a low confidence (e.g. 0.0 to 0.3).
3. For every non-null "value", provide a short verbatim "quote" copied word-for-word from the abstract supporting that value.
4. Assign a calibrated "confidence" in [0.0, 1.0] reflecting the probability your extracted value matches the trial's true design/sample size as reported in the abstract.
5. Return ONLY valid JSON matching the exact schema below—no markdown fences, no commentary.

FIELD DEFINITIONS:
- enrollment_n: integer > 0 (total participants enrolled/randomized in the trial as reported in the abstract; null if unreported).
- study_phase: one of "PHASE2", "PHASE3", "PHASE4", "PHASE2_3", or null.
- is_randomized: boolean (true if randomized / randomly assigned; false if explicitly non-randomized or single-arm non-randomized; null if unclear).
- masking_level: one of "OPEN_LABEL", "SINGLE_BLIND", "DOUBLE_BLIND", "TRIPLE_OR_QUADRUPLE_BLIND", or null.
- arm_count: integer 1..30 (total number of treatment/control arms described; null if unclear).
- intervention_type: primary intervention category — one of "DRUG", "BIOLOGICAL", "DEVICE", "PROCEDURE", "BEHAVIORAL", "OTHER", or null.

REQUIRED JSON SHAPE:
{
  "enrollment_n": {"value": 458, "quote": "a total of 458 patients", "confidence": 0.92},
  "study_phase": {"value": "PHASE3", "quote": "phase 3 trial", "confidence": 0.95},
  "is_randomized": {"value": true, "quote": "randomly assigned", "confidence": 0.98},
  "masking_level": {"value": "DOUBLE_BLIND", "quote": "double-blind", "confidence": 0.95},
  "arm_count": {"value": 2, "quote": "2:1 ratio", "confidence": 0.88},
  "intervention_type": {"value": "DRUG", "quote": "10 mg daily", "confidence": 0.85}
}"""


def build_user_prompt(trial: TrialRecord) -> str:
    """Format a trial's public title and PubMed abstract for structured extraction."""
    return (
        f"Article Title: {trial.article_title}\n\n"
        f"PubMed Abstract:\n{trial.abstract_text}\n\n"
        "Return only the JSON object matching the required schema."
    )


def compute_input_sha256(trial: TrialRecord, prompt_version: str = PROMPT_VERSION) -> str:
    """Compute a versioned SHA-256 fingerprint of the complete serialized model input.

    Binds ``article_title``, ``abstract_text``, ``prompt_version``, and (for LLM prompts)
    ``SYSTEM_PROMPT`` + ``build_user_prompt(trial)`` directly from live bytes.
    """
    if prompt_version == "rules-v1":
        payload = {
            "fingerprint_version": INPUT_FINGERPRINT_VERSION,
            "prompt_version": prompt_version,
            "article_title": trial.article_title,
            "abstract_text": trial.abstract_text,
        }
    else:
        payload = {
            "fingerprint_version": INPUT_FINGERPRINT_VERSION,
            "prompt_version": prompt_version,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": build_user_prompt(trial),
        }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extraction_json_schema() -> dict[str, Any]:
    """Return the Pydantic JSON Schema for tool/structured-output APIs."""
    return TrialExtraction.model_json_schema()


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def parse_extraction_json(raw_text: str) -> tuple[TrialExtraction | None, str | None]:
    """Parse raw model text (stripping optional code fences) into a strict TrialExtraction."""
    cleaned = raw_text.strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    elif "{" in cleaned and "}" in cleaned:
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        cleaned = cleaned[start:end]

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc.msg}"

    try:
        return TrialExtraction.model_validate(obj), None
    except Exception as exc:  # noqa: BLE001
        return None, f"schema_validation_error: {exc}"
