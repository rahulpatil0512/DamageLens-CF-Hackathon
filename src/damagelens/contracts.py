"""Shared data contracts between Phase A/B helpers (member) and the pipeline (lead).
Boxes are ALWAYS normalised [x1, y1, x2, y2] in 0..1, relative to the full-resolution, EXIF-corrected image."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np

BoxNorm = tuple[float, float, float, float]
GateStatus = Literal["PASS", "PASS_WITH_WARNING", "BLOCK"]


@dataclass
class ImageRecord:
    case_id: str
    image_id: str                 # file stem, e.g. "image_02_1"
    path: str
    rgb: np.ndarray               # H x W x 3 uint8, EXIF-corrected, full resolution
    width: int
    height: int
    file_format: str              # "jpeg", "png", "heic", ...
    capture_time: Optional[str]   # ISO string from EXIF or None; never GPS
    sha1: str
    phash: str                    # 64-bit perceptual hash as hex


@dataclass
class Quality:
    sharpness: float              # 0..1  (90th-percentile tile Laplacian, normalised)
    exposure: float               # 0..1  (1 = well exposed)
    resolution: float             # 0..1  (1 = short side >= 1080 px)
    overall: float                # geometric mean of the three
    hard_fail: bool
    warnings: list[str] = field(default_factory=list)   # codes, e.g. "low_light", "blurry", "low_resolution"
    fail_reasons: list[str] = field(default_factory=list)


@dataclass
class UserMark:
    present: bool
    bbox_norm: Optional[BoxNorm] = None
    kind: Optional[str] = None    # "circle" | "arrow" | "stroke"


@dataclass
class Prepared:
    record: ImageRecord
    quality: Quality
    user_mark: UserMark
    faces_blurred: int
    rgb_safe: np.ndarray          # full-res copy with faces blurred: the ONLY array used for API calls and crops
    api_jpeg: bytes               # rgb_safe downscaled to long side <= cfg max (default 1536), JPEG q=90
    duplicate_of: Optional[str] = None
    timings_ms: dict[str, int] = field(default_factory=dict)


@dataclass
class SceneInfo:                  # produced by the lead's Gemini pass 1, consumed by gate.post_check
    relevant: bool                # building part or damage-related object visible
    indoor: Optional[bool]
    room_type: Optional[str]
    framing: Literal["close_up", "medium", "wide", "unknown"]
    building_parts_visible: list[str]
    occluded_fraction: float      # 0..1, estimated


@dataclass
class GateDecision:
    status: GateStatus
    reasons: list[str]            # machine codes
    retake_advice: list[str]      # short user-facing sentences (English)


@dataclass
class RarityResult:
    grid: np.ndarray              # h x w float32 rarity scores (patch grid)
    hotspots: list[BoxNorm]       # up to 5 boxes, strongest first
    seconds: float

    def support(self, box: BoxNorm) -> float:
        """Share of the image's top-5% rarity patches that fall inside box (0..1)."""
        g = self.grid
        h, w = g.shape
        thr = np.quantile(g, 0.95)
        ys, xs = np.nonzero(g >= thr)
        if len(xs) == 0:
            return 0.0
        cx, cy = (xs + 0.5) / w, (ys + 0.5) / h
        x1, y1, x2, y2 = box
        inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        return float(inside.mean())


@dataclass
class MaskResult:
    mask: np.ndarray              # bool, at the working resolution given by `scale`
    scale: float                  # working_width / full_width
    method: str                   # "grabcut" | "sam2" | "box"
    seconds: float


@dataclass
class Measurements:
    area_share_image: float       # mask pixels / image pixels
    area_share_box: float
    elongation: float             # major/minor axis of the largest region (1 = round)
    region_count: int
    width_class: Optional[str]    # "hairline" | "narrow" | "wide" for elongated regions, else None
