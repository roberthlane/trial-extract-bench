"""Strict Pydantic v2 schemas for trial records, extractions, and human gold audits."""

from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

StudyPhase = Literal["PHASE2", "PHASE3", "PHASE4", "PHASE2_3"]
MaskingLevel = Literal[
    "OPEN_LABEL",
    "SINGLE_BLIND",
    "DOUBLE_BLIND",
    "TRIPLE_OR_QUADRUPLE_BLIND",
]
InterventionType = Literal[
    "DRUG",
    "BIOLOGICAL",
    "DEVICE",
    "PROCEDURE",
    "BEHAVIORAL",
    "OTHER",
]

EXTRACTION_FIELDS: tuple[str, ...] = (
    "enrollment_n",
    "study_phase",
    "is_randomized",
    "masking_level",
    "arm_count",
    "intervention_type",
)

T = TypeVar("T")


class ExtractedField(BaseModel, Generic[T]):
    """A single extracted clinical trial field with supporting quote and confidence."""

    model_config = ConfigDict(extra="forbid")

    value: T | None = None
    quote: str | None = Field(
        default=None,
        description="Verbatim quote from the PubMed abstract supporting value; null when abstaining.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence in [0.0, 1.0] for this field.",
    )

    @model_validator(mode="after")
    def validate_quote_consistency(self) -> ExtractedField[T]:
        if self.quote is not None:
            stripped = self.quote.strip()
            self.quote = stripped if stripped else None
        if self.value is None and self.quote is not None:
            # Allow abstention quote only to be cleared cleanly rather than failing hard on nulls
            self.quote = None
        return self


class TrialExtraction(BaseModel):
    """Structured six-field extraction contract evaluated across all models."""

    model_config = ConfigDict(extra="forbid")

    enrollment_n: ExtractedField[int]
    study_phase: ExtractedField[StudyPhase]
    is_randomized: ExtractedField[bool]
    masking_level: ExtractedField[MaskingLevel]
    arm_count: ExtractedField[int]
    intervention_type: ExtractedField[InterventionType]

    @model_validator(mode="after")
    def validate_positive_counts(self) -> TrialExtraction:
        if self.enrollment_n.value is not None and self.enrollment_n.value <= 0:
            raise ValueError("enrollment_n.value must be a positive integer when present.")
        if self.arm_count.value is not None and not (1 <= self.arm_count.value <= 30):
            raise ValueError("arm_count.value must be between 1 and 30 when present.")
        return self

    def get_field(self, name: str) -> ExtractedField[object]:
        return getattr(self, name)


class RegistryLabels(BaseModel):
    """Structured silver ground-truth labels parsed from ClinicalTrials.gov v2."""

    model_config = ConfigDict(extra="forbid")

    enrollment_n: int = Field(gt=0)
    enrollment_type: Literal["ACTUAL", "ESTIMATED"]
    study_phase: StudyPhase
    is_randomized: bool | None
    allocation_raw: str | None = None
    masking_level: MaskingLevel
    masking_raw: str
    who_masked: list[str] = Field(default_factory=list)
    arm_count: int = Field(ge=1)
    intervention_type: InterventionType
    intervention_types_raw: list[str] = Field(default_factory=list)


class AbstractSection(BaseModel):
    """One labeled or unlabeled paragraph from a PubMed XML abstract."""

    model_config = ConfigDict(extra="forbid")

    label: str | None = None
    text: str


class TrialRecord(BaseModel):
    """One pinned real clinical trial record joining ClinicalTrials.gov v2 and PubMed."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    pub_year: int | None = None
    journal: str
    article_title: str
    abstract_text: str = Field(min_length=200)
    abstract_sections: list[AbstractSection]
    abstract_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    conditions: list[str] = Field(default_factory=list)
    registry_labels: RegistryLabels
    fetched_at_utc: str


class ModelPredictionRecord(BaseModel):
    """Pinned model output and telemetry for one trial abstract."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    model_id: str
    provider: str
    prompt_version: str
    extraction: TrialExtraction | None = None
    schema_valid: bool
    schema_error: str | None = None
    latency_ms: float = Field(ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    raw_response: str
    timestamp_utc: str


class GoldFieldAudit(BaseModel):
    """Human-audited ground truth for one field of a trial abstract."""

    model_config = ConfigDict(extra="forbid")

    gold_value: int | bool | str | None = None
    stated_in_abstract: bool
    registry_drift: bool = False
    evidence_quote: str | None = None
    notes: str | None = None


class GoldAuditRecord(BaseModel):
    """Human-audited gold standard record separating abstract truth from registry drift."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    auditor: str = "Robert Lane"
    audited_at_utc: str
    fields: dict[str, GoldFieldAudit]
    overall_notes: str | None = None


def collapse_masking_clinical(level: MaskingLevel | None) -> str | None:
    """Collapse TRIPLE_OR_QUADRUPLE_BLIND and DOUBLE_BLIND into DOUBLE_PLUS_BLIND.

    Clinical journal abstracts routinely describe multi-party blinding as 'double-blind'
    even when ClinicalTrials.gov records TRIPLE or QUADRUPLE masking.
    """
    if level is None:
        return None
    if level in ("DOUBLE_BLIND", "TRIPLE_OR_QUADRUPLE_BLIND"):
        return "DOUBLE_PLUS_BLIND"
    return level
