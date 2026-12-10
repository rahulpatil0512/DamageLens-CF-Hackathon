"""Output JSON schema v2 (Pydantic v2). One CaseResult per case.

Rules: every value carries a `status` (visible | inferred | not_assessable); unknown is null, never guessed;
confidence/uncertainty are computed by the pipeline, never copied from the model's self-rating.
Export: `python -m damagelens.schema` writes schema/case_result.schema.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["visible", "inferred", "not_assessable"]
YesNoUnc = Literal["yes", "no", "uncertain"]
BoxNorm = tuple[float, float, float, float]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------- images
class FileInfo(_M):
    format: str
    width: int
    height: int
    capture_time: Optional[str] = None


class QualityOut(_M):
    sharpness: float
    exposure: float
    resolution: float
    overall: float
    warnings: list[str] = []


class GateOut(_M):
    status: Literal["PASS", "PASS_WITH_WARNING", "BLOCK"]
    reasons: list[str] = []
    degraded: bool = False          # processed although blocked (batch mode): may prove damage, never absence


class SceneOut(_M):
    relevant: Optional[bool] = None
    indoor: Optional[bool] = None
    room_type: Optional[str] = None
    framing: Literal["close_up", "medium", "wide", "unknown"] = "unknown"
    building_parts_visible: list[str] = []
    occluded_fraction: Optional[float] = None
    scale_reference: Optional[str] = None


class UserMarkOut(_M):
    present: bool
    bbox_norm: Optional[BoxNorm] = None


class ImageOut(_M):
    image_id: str
    file: FileInfo
    quality: QualityOut
    gate: GateOut
    image_score: Optional[float] = None
    scene: SceneOut
    user_mark: UserMarkOut
    faces_blurred: int = 0
    duplicate_of: Optional[str] = None
    damage_visible_pass1: Optional[Literal["yes", "no", "unclear"]] = None
    possible_false_alarms: list[str] = []
    overlay_file: Optional[str] = None      # evidence image: this photo with ALL damages (and rejected findings) drawn


class ExcludedImage(_M):
    image_id: str
    reason: str


# ----------------------------------------------------------------------------- damages
class ValueField(_M):
    value: Optional[str]
    status: Status
    confidence: Optional[float] = None
    verified: Optional[str] = None          # e.g. "3/3" from verification checks
    uncertain: bool = False
    alternatives: list[str] = []


class VisualType(_M):
    value: str
    status: Status
    confidence: Optional[float] = None
    secondary_types: list[str] = []


class ClaimCategory(_M):
    value: str
    status: Literal["inferred"] = "inferred"


class Concept(_M):
    concept: str
    description: str
    agreement: Optional[str] = None         # "3/3"; null in the preliminary (unverified) stage


class BestView(_M):
    image_id: str
    bbox_norm: BoxNorm


class Location(_M):
    description: str
    best_view: BestView
    views: list[BestView] = []              # every photo/box where this same damage is visible (after grouping)
    inside_user_mark: Optional[bool] = None


class MeasurementsOut(_M):
    area_share_image: Optional[float] = None
    area_share_box: Optional[float] = None
    elongation: Optional[float] = None
    region_count: Optional[int] = None
    width_class: Optional[Literal["hairline", "narrow", "wide"]] = None
    absolute_size: Optional[str] = None     # only with a scale reference; currently always null
    mask_method: Optional[str] = None


class Severity(_M):
    visible_extent_class: Optional[Literal["minor", "moderate", "extensive"]]
    basis: str


class Indicator(_M):
    value: Optional[str | bool]
    status: Status


class InsurerIndicators(_M):
    active_moisture: Indicator
    onset: Indicator
    previous_repair: Indicator


class SourceImage(_M):
    image_id: str
    weight: float


class Evidence(_M):
    observation: str
    rarity_support: Optional[bool] = None
    verification_agreement: Optional[str] = None
    lookalike_flags: list[str] = []
    source_images: list[SourceImage]
    overlay_file: Optional[str] = None


class Uncertainty(_M):
    level: Literal["low", "medium", "high"]
    score: float
    reasons: list[str] = []


class Damage(_M):
    damage_id: str
    visual_damage_type: VisualType
    claim_categories: list[ClaimCategory]
    component: ValueField
    material: ValueField
    visible_concepts: list[Concept]
    location: Location
    measurements: Optional[MeasurementsOut] = None
    severity: Severity
    insurer_indicators: InsurerIndicators
    evidence: Evidence
    uncertainty: Uncertainty
    verified: bool


# ----------------------------------------------------------------------------- case
class RejectedFinding(_M):
    image_id: str
    concepts: list[str]
    reason: str


class VerificationSummary(_M):
    pass1_findings: int
    kept: int
    rejected: list[RejectedFinding] = []
    status: Literal["done", "not_run", "unavailable"] = "done"
    any_damage_check: Optional[str] = None   # e.g. "0/3" when used to confirm no_damage_visible
    grouping: Optional[str] = None           # visual_grouping | overlap_only | embedding | none
    rescue: Optional[dict] = None            # hybrid Eye-1 rescue: {"photos", "regions", "findings", "kept"}


class CaseSummary(_M):
    text: str
    damage_count: int
    images_used: int


class RunInfo(_M):
    pipeline_version: str
    taxonomy_version: str
    models: dict[str, str]
    timings_ms: dict[str, int]
    api_calls: int
    tokens_in: int = 0
    tokens_out: int = 0
    cost_eur_est: Optional[float] = None
    mode: Literal["batch", "interactive"] = "batch"


class CaseResult(_M):
    schema_version: Literal["2.0"] = "2.0"
    case_id: str
    stage: Literal["preliminary", "final"]
    case_status: Literal["damage_found", "no_damage_visible", "insufficient_evidence", "preliminary"]
    damage_present: YesNoUnc
    images: list[ImageOut]
    images_excluded: list[ExcludedImage] = []
    damages: list[Damage]
    verification: VerificationSummary
    case_summary: CaseSummary
    limitations: list[str]
    retake_advice: list[str] = []
    run: RunInfo


def export_json_schema(path: str | Path | None = None) -> Path:
    from .cfg import REPO_ROOT
    p = Path(path) if path else REPO_ROOT / "schema" / "case_result.schema.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(CaseResult.model_json_schema(), indent=2), encoding="utf-8")
    return p


if __name__ == "__main__":
    print("written", export_json_schema())
