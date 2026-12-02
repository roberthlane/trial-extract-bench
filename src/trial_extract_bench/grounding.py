"""Programmatic quote-grounding verification against source PubMed abstracts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

GroundingStatus = Literal["exact", "normalized", "missing_quote", "ungrounded", "not_applicable"]

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]+")
_DASH_MAP = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-"}
)


def normalize_text(text: str) -> str:
    """Normalize unicode dashes, case, punctuation, and whitespace for quote matching."""
    ascii_ish = unicodedata.normalize("NFKC", text).translate(_DASH_MAP).lower()
    no_punct = _PUNCT_RE.sub(" ", ascii_ish)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


@dataclass(frozen=True)
class GroundingResult:
    status: GroundingStatus
    grounded: bool | None


def verify_quote(abstract_text: str, value: object | None, quote: str | None) -> GroundingResult:
    """Verify whether an extracted field's supporting quote is grounded in the abstract."""
    if value is None:
        return GroundingResult(status="not_applicable", grounded=None)
    if not quote or not quote.strip():
        return GroundingResult(status="missing_quote", grounded=False)

    clean_quote = quote.strip()
    if clean_quote in abstract_text:
        return GroundingResult(status="exact", grounded=True)

    norm_abs = normalize_text(abstract_text)
    norm_quote = normalize_text(clean_quote)
    if norm_quote and norm_quote in norm_abs:
        return GroundingResult(status="normalized", grounded=True)

    return GroundingResult(status="ungrounded", grounded=False)
