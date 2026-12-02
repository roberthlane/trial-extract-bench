"""Strict Pydantic v2 schemas for trial records, linkage adjudication, extractions, and audits."""

from __future__ import annotations

import hashlib
from typing import Generic, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator


def compute_abstract_sha256(abstract_text: str) -> str:
    """Compute SHA-256 hex digest from the actual UTF-8 bytes of ``abstract_text``."""
    return hashlib.sha256(abstract_text.encode("utf-8")).hexdigest()


def compute_title_sha256(article_title: str) -> str:
    """Compute SHA-256 hex digest from the actual UTF-8 bytes of ``article_title``."""
    return hashlib.sha256(article_title.encode("utf-8")).hexdigest()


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
LinkageStatus = Literal[
    "verified_nct_primary",
    "verified_nct_pooled_or_substudy",
    "corroborated_metadata_primary",
    "corroborated_metadata_pooled_or_substudy",
    "quarantined_conflict",
    "quarantined_background",
    "quarantined_protocol",
    "quarantined_unresolved",
]
ArticleClass = Literal[
    "primary_report",
    "pooled_report",
    "substudy_or_extension",
    "protocol_only",
    "background_citation",
    "conflicting_trial",
    "unresolved",
]
CostSource = Literal["provider_reported", "rate_card_estimate", "zero_cost_local"]
GoldFieldStatus = Literal["stated", "unreported", "ambiguous"]
AuditKind = Literal["ai_assisted_reference", "human_verified"]

EXTRACTION_FIELDS: tuple[str, ...] = (
    "enrollment_n",
    "study_phase",
    "is_randomized",
    "masking_level",
    "arm_count",
    "intervention_type",
)

_STUDY_PHASE_VALUES = set(get_args(StudyPhase))
_MASKING_LEVEL_VALUES = set(get_args(MaskingLevel))
_INTERVENTION_TYPE_VALUES = set(get_args(InterventionType))

T = TypeVar("T")


def validate_typed_field_value(field_name: str, value: object) -> None:
    """Ensure a non-null clinical extraction value satisfies its field's strict domain."""
    if field_name == "enrollment_n":
        if type(value) is not int or value <= 0:
            raise ValueError(f"enrollment_n must be a positive int, got {value!r}")
    elif field_name == "arm_count":
        if type(value) is not int or not (1 <= value <= 30):
            raise ValueError(f"arm_count must be an int in 1..30, got {value!r}")
    elif field_name == "is_randomized":
        if type(value) is not bool:
            raise ValueError(f"is_randomized must be a bool, got {value!r}")
    elif field_name == "study_phase":
        if value not in _STUDY_PHASE_VALUES:
            raise ValueError(f"study_phase must be in {_STUDY_PHASE_VALUES}, got {value!r}")
    elif field_name == "masking_level":
        if value not in _MASKING_LEVEL_VALUES:
            raise ValueError(f"masking_level must be in {_MASKING_LEVEL_VALUES}, got {value!r}")
    elif field_name == "intervention_type":
        if value not in _INTERVENTION_TYPE_VALUES:
            raise ValueError(
                f"intervention_type must be in {_INTERVENTION_TYPE_VALUES}, got {value!r}"
            )
    else:
        raise ValueError(f"Unknown extraction field: {field_name!r}")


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


class TrialManifestRecord(BaseModel):
    """Redistributable ID + SHA-256 manifest record (public bibliographic metadata, no abstract prose)."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    pub_year: int | None = None
    journal: str
    article_title: str
    article_title_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    abstract_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    conditions: list[str] = Field(default_factory=list)
    registry_labels: RegistryLabels
    fetched_at_utc: str

    def actual_title_sha256(self) -> str:
        """Recompute SHA-256 from live ``article_title`` bytes."""
        return compute_title_sha256(self.article_title)

    def has_valid_title_digest(self) -> bool:
        """Return True iff stored ``article_title_sha256`` matches live ``article_title`` bytes."""
        return self.article_title_sha256 == self.actual_title_sha256()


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

    def actual_abstract_sha256(self) -> str:
        """Recompute SHA-256 from live ``abstract_text`` bytes."""
        return compute_abstract_sha256(self.abstract_text)

    def actual_title_sha256(self) -> str:
        """Recompute SHA-256 from live ``article_title`` bytes."""
        return compute_title_sha256(self.article_title)

    def has_valid_abstract_digest(self) -> bool:
        """Return True iff stored ``abstract_sha256`` matches live ``abstract_text`` bytes."""
        return self.abstract_sha256 == self.actual_abstract_sha256()

    def to_manifest(self) -> TrialManifestRecord:
        """Convert to a prose-free ID + SHA-256 manifest after verifying live abstract bytes."""
        actual_abs = self.actual_abstract_sha256()
        if self.abstract_sha256 != actual_abs:
            raise ValueError(
                f"TrialRecord {self.nct_id} abstract_sha256 disagrees with live abstract_text bytes."
            )
        return TrialManifestRecord(
            nct_id=self.nct_id,
            pmid=self.pmid,
            pub_year=self.pub_year,
            journal=self.journal,
            article_title=self.article_title,
            article_title_sha256=self.actual_title_sha256(),
            abstract_sha256=actual_abs,
            conditions=list(self.conditions),
            registry_labels=self.registry_labels,
            fetched_at_utc=self.fetched_at_utc,
        )


class TrialLinkageRecord(BaseModel):
    """Explicit adjudication record binding a trial-article join to live title & abstract digests."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    abstract_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    article_title_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    ctgov_start_year: int | None = None
    pub_year: int | None = None
    pubmed_databank_ncts: list[str] = Field(default_factory=list)
    abstract_mentioned_ncts: list[str] = Field(default_factory=list)
    pubmed_publication_types: list[str] = Field(default_factory=list)
    linkage_status: LinkageStatus
    article_class: ArticleClass
    eligible_for_silver: bool
    eligible_for_gold: bool
    replaced_from_pmid: str | None = Field(default=None, pattern=r"^\d+$")
    pending_replacement_pmid: str | None = Field(default=None, pattern=r"^\d+$")
    reason: str = Field(min_length=10)

    @model_validator(mode="after")
    def validate_quarantine_consistency(self) -> TrialLinkageRecord:
        is_quarantined = self.linkage_status.startswith("quarantined_")
        if is_quarantined and (self.eligible_for_silver or self.eligible_for_gold):
            raise ValueError("Quarantined trial-article joins cannot be marked eligible.")
        if not is_quarantined and self.article_class in (
            "background_citation",
            "conflicting_trial",
            "protocol_only",
            "unresolved",
        ):
            raise ValueError(
                "Conflicting, background, protocol-only, or unresolved citations must be quarantined."
            )
        return self


class ModelPredictionRecord(BaseModel):
    """Pinned model output and telemetry for one trial abstract."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    abstract_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    input_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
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
    cost_source: CostSource | None = None
    raw_response: str
    timestamp_utc: str


class AuditRevision(BaseModel):
    """Single traceable entry in an audit record's adjudication history."""

    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=2)
    timestamp_utc: str = Field(min_length=10)
    codebook_version: str = Field(min_length=2)
    summary: str = Field(min_length=5)


class GoldFieldAudit(BaseModel):
    """Codebook-governed reference audit for one field of a trial abstract."""

    model_config = ConfigDict(extra="forbid")

    field_status: GoldFieldStatus = "stated"
    gold_value: int | bool | str | None = None
    acceptable_values: list[int | bool | str] = Field(default_factory=list)
    stated_in_abstract: bool
    registry_drift: bool = False
    evidence_quote: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def validate_status_and_evidence(self) -> GoldFieldAudit:
        if self.evidence_quote is not None:
            stripped = self.evidence_quote.strip()
            self.evidence_quote = stripped if stripped else None

        if self.field_status == "stated":
            if not self.stated_in_abstract:
                raise ValueError("field_status='stated' requires stated_in_abstract=True.")
            if self.gold_value is None:
                raise ValueError("field_status='stated' requires a non-null gold_value.")
            if not self.evidence_quote:
                raise ValueError("field_status='stated' requires a non-empty evidence_quote.")
        elif self.field_status == "unreported":
            if self.stated_in_abstract:
                raise ValueError("field_status='unreported' requires stated_in_abstract=False.")
            if self.gold_value is not None:
                raise ValueError("field_status='unreported' requires gold_value=None.")
            if self.evidence_quote is not None:
                raise ValueError("field_status='unreported' requires evidence_quote=None.")
            if self.registry_drift:
                raise ValueError("registry_drift may only be True when field_status=='stated'.")
        elif self.field_status == "ambiguous":
            if self.stated_in_abstract:
                raise ValueError("field_status='ambiguous' requires stated_in_abstract=False.")
            if self.registry_drift:
                raise ValueError("registry_drift may only be True when field_status=='stated'.")
            if not self.notes or not self.notes.strip():
                raise ValueError("field_status='ambiguous' requires explanatory notes.")
        return self


class GoldAuditRecord(BaseModel):
    """Codebook-governed reference audit record separating abstract truth from registry drift."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    pmid: str = Field(pattern=r"^\d+$")
    abstract_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    article_title_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    auditor: str = Field(min_length=2)
    audit_kind: AuditKind = "ai_assisted_reference"
    codebook_version: str = "codebook-v2"
    linkage_status: LinkageStatus = "verified_nct_primary"
    article_class: ArticleClass = "primary_report"
    audited_at_utc: str
    fields: dict[str, GoldFieldAudit]
    overall_notes: str | None = None
    revision_history: list[AuditRevision] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_field_domains(self) -> GoldAuditRecord:
        if set(self.fields.keys()) != set(EXTRACTION_FIELDS):
            raise ValueError(
                f"GoldAuditRecord.fields must contain exact keys {EXTRACTION_FIELDS}, "
                f"got {tuple(sorted(self.fields.keys()))}"
            )
        for fname, ga in self.fields.items():
            if ga.gold_value is not None:
                validate_typed_field_value(fname, ga.gold_value)
            for alt in ga.acceptable_values:
                validate_typed_field_value(fname, alt)
        return self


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
