"""Programmatic verbatim quote-substring verification against source PubMed abstracts.

IMPORTANT SCOPE BOUNDARY:
``verify_quote`` checks strictly whether a model-supplied quote appears verbatim (exact or
punctuation/whitespace-normalized) inside the source PubMed abstract text. It verifies
**text presence**, NOT semantic entailment or logical support for the extracted value.
"""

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
    """Normalize unicode dashes, case, punctuation, and whitespace for substring matching."""
    ascii_ish = unicodedata.normalize("NFKC", text).translate(_DASH_MAP).lower()
    no_punct = _PUNCT_RE.sub(" ", ascii_ish)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


@dataclass(frozen=True)
class GroundingResult:
    status: GroundingStatus
    grounded: bool | None

    @property
    def verbatim_text_found(self) -> bool | None:
        """Explicit alias emphasizing text presence rather than semantic entailment."""
        return self.grounded


def verify_quote(abstract_text: str, value: object | None, quote: str | None) -> GroundingResult:
    """Check whether a non-null extracted field's quote appears verbatim in the abstract text."""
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
