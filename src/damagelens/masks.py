"""Box -> mask (GrabCut by default) and mask measurements. Sizes are measured, never taken from model text.

``box_to_mask`` works on a copy with long side 1024 (``MaskResult.scale = work_width / full_width``). GrabCut runs
only on a region of interest around the box (box + 30% context, downscaled to <= 320 px), with the box padded
by 5% as the GrabCut rectangle; this keeps one call around 50-300 ms on a 2-core CPU (a 512 px ROI cost up to
1.3 s on textured boxes, with the same masks). If GrabCut fails, or its result covers < 2% or > 95% of the box, the whole box is used (``method="box"``). Exception to the 2% rule: a
thin, elongated result (largest region elongation >= 4, >= 20 px) is kept, because a crack legitimately covers
< 1% of a generous box.

Elongation uses the region's *equivalent ellipse* (same second moments, as in skimage ``regionprops``):
on a synthetic 40 px x 1850 px line ``cv2.fitEllipse`` on the contour gave 82 instead of the true 46.
"""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from damagelens.contracts import BoxNorm, MaskResult, Measurements
from damagelens.prep.encode import box_to_pixels, resize_long_side
from damagelens.settings import cfg
from damagelens.timing import log_time

log = logging.getLogger("damagelens.masks")

ROI_CONTEXT = 0.30
ROI_MAX_SIDE = 320
RECT_PAD = 0.05


def _box_mask(shape: tuple[int, int], px: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    x1, y1, x2, y2 = px
    m[y1:y2, x1:x2] = True
    return m


def _grabcut(work: np.ndarray, box: BoxNorm, iters: int) -> np.ndarray | None:
    """GrabCut foreground mask at work resolution, or None if GrabCut is not applicable / fails."""
    H, W = work.shape[:2]
    rx1, ry1, rx2, ry2 = box_to_pixels(box, W, H, pad=RECT_PAD, min_px=8)
    ox1, oy1, ox2, oy2 = box_to_pixels(box, W, H, pad=ROI_CONTEXT, min_px=16)
    roi = work[oy1:oy2, ox1:ox2]
    rh, rw = roi.shape[:2]
    bg_px = rh * rw - (rx2 - rx1) * (ry2 - ry1)
    if bg_px < 0.02 * rh * rw or (rx2 - rx1) < 4 or (ry2 - ry1) < 4:
        return None                                           # no background to learn from
    f = min(1.0, ROI_MAX_SIDE / max(rh, rw))
    small = cv2.resize(roi, (max(1, round(rw * f)), max(1, round(rh * f))), interpolation=cv2.INTER_AREA) if f < 1 else roi
    rect = (int((rx1 - ox1) * f), int((ry1 - oy1) * f), max(2, int((rx2 - rx1) * f)), max(2, int((ry2 - ry1) * f)))
    gc = np.zeros(small.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(np.ascontiguousarray(small), cv2.COLOR_RGB2BGR), gc, rect, bgd, fgd, iters,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        log.debug("grabcut failed: %s", exc)
        return None
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    if f < 1:
        fg = cv2.resize(fg, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((H, W), bool)
    out[oy1:oy2, ox1:ox2] = fg > 127
    clip = np.zeros((H, W), bool)
    clip[ry1:ry2, rx1:rx2] = True
    return out & clip


# ------------------------------------------------------------------ optional SAM 2 (GPU only)
_sam2 = None
_sam2_lock = threading.Lock()
SAM2_MODEL = "facebook/sam2.1-hiera-tiny"


def _sam2_mask(work: np.ndarray, box: BoxNorm) -> np.ndarray | None:
    """Box-prompted SAM 2 via transformers. Returns None if unavailable (no GPU, no model, any error)."""
    global _sam2
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        with _sam2_lock:
            if _sam2 is None:
                from transformers import Sam2Model, Sam2Processor

                _sam2 = (Sam2Processor.from_pretrained(SAM2_MODEL),
                         Sam2Model.from_pretrained(SAM2_MODEL).to("cuda", torch.float16).eval())
            proc, model = _sam2
            H, W = work.shape[:2]
            x1, y1, x2, y2 = box_to_pixels(box, W, H)
            inputs = proc(images=work, input_boxes=[[[x1, y1, x2, y2]]], return_tensors="pt").to("cuda")
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.inference_mode():
                out = model(**inputs, multimask_output=False)
            masks = proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0]
            return np.asarray(masks).reshape(-1, H, W)[0] > 0
    except Exception as exc:
        log.warning("SAM 2 unavailable (%s); using GrabCut", exc)
        return None


@log_time
def box_to_mask(rgb: np.ndarray, box: BoxNorm, method: str = "grabcut", *, work_rgb: np.ndarray | None = None) -> MaskResult:
    """Segment the object inside ``box`` (normalised, full-res coordinates).

    ``method``: ``"grabcut"`` (default), ``"sam2"`` (GPU only, falls back to GrabCut) or ``"box"``.
    ``work_rgb`` (optional) is an existing copy with long side ``work_max_side`` to skip the resize.
    """
    t0 = time.perf_counter()
    full_w = rgb.shape[1]
    work = work_rgb if work_rgb is not None else resize_long_side(rgb, int(cfg("work_max_side", 1024)))
    H, W = work.shape[:2]
    scale = W / full_w
    box_px = box_to_pixels(box, W, H, min_px=1)
    box_area = max(1, (box_px[2] - box_px[0]) * (box_px[3] - box_px[1]))

    mask, used = None, "box"
    if method == "sam2":
        mask = _sam2_mask(work, box)
        used = "sam2" if mask is not None else "grabcut"
    if mask is None and method in ("grabcut", "sam2"):
        mask = _grabcut(work, box, int(cfg("mask.iters", 3)))
        used = "grabcut"
    if mask is not None:
        cover = mask[box_px[1]:box_px[3], box_px[0]:box_px[2]].sum() / box_area
        if cover > 0.95 or (cover < 0.02 and not _is_thin_structure(mask)):
            mask = None
    if mask is None:
        mask, used = _box_mask((H, W), box_px), "box"
    return MaskResult(mask=mask, scale=float(scale), method=used, seconds=round(time.perf_counter() - t0, 4))


def _elongation(region: np.ndarray) -> tuple[float, float]:
    """(major/minor axis ratio, major axis length in px) of the region's equivalent ellipse (second moments).

    A pixel is treated as a unit square (variance 1/12 added per axis) so 1-px-wide lines stay finite.
    Returns (1.0, 0.0) if it cannot be computed.
    """
    mo = cv2.moments(region, binaryImage=True)
    if mo["m00"] < 3:
        return 1.0, 0.0
    a, b, c = mo["mu20"] / mo["m00"] + 1 / 12, mo["mu11"] / mo["m00"], mo["mu02"] / mo["m00"] + 1 / 12
    root = np.sqrt(max(((a - c) / 2) ** 2 + b * b, 0.0))
    l1, l2 = (a + c) / 2 + root, (a + c) / 2 - root
    if not (np.isfinite(l1) and np.isfinite(l2)) or l2 <= 0:
        return 1.0, 0.0
    return float(np.sqrt(l1 / l2)), float(4 * np.sqrt(l1))   # ellipse full axis = 4*sqrt(eigenvalue)


def _is_thin_structure(mask: np.ndarray) -> bool:
    """True if the largest region of ``mask`` is crack-like (elongation >= 4 and >= 20 px)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return False
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 20:
        return False
    return _elongation((labels == i).astype(np.uint8))[0] >= 4


def _length(region: np.ndarray, major: float) -> float:
    """Centre-line length: skeleton length (``cv2.ximgproc.thinning``) if available, else max(major axis,
    perimeter/2), which also handles curved cracks (the sub-plan's plain ``major axis`` fallback underestimates them)."""
    xi = getattr(cv2, "ximgproc", None)
    if xi is not None and hasattr(xi, "thinning"):
        try:   # skeleton pixel count undercounts diagonals, so never below the major axis
            return float(max(1, major, np.count_nonzero(xi.thinning(region * 255))))
        except cv2.error:
            pass
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    half_perim = max((cv2.arcLength(c, True) for c in contours), default=0.0) / 2
    return float(max(major, half_perim, 1.0))


@log_time
def measure(mres: MaskResult, box: BoxNorm, full_w: int, full_h: int) -> Measurements:
    """Area shares, region count (> 0.5% of box area), elongation of the largest region and, for elongated
    regions (>= 4), a width class from mean width = area / centre-line length in full-resolution pixels:
    < 4 px ``hairline``, < 15 px ``narrow``, else ``wide``."""
    m = mres.mask.astype(bool)
    H, W = m.shape
    scale = mres.scale if mres.scale and mres.scale > 0 else W / max(1, full_w)
    x1, y1, x2, y2 = box_to_pixels(box, W, H, min_px=1)
    box_area = max(1, (x2 - x1) * (y2 - y1))
    total = int(m.sum())
    if total == 0:
        return Measurements(0.0, 0.0, 1.0, 0, None)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    region_count = int(np.count_nonzero(areas > 0.005 * box_area))
    largest = 1 + int(np.argmax(areas))
    region = (labels == largest).astype(np.uint8)
    elong, major = _elongation(region)
    width_class = None
    if elong >= 4:
        width_full = (float(areas[largest - 1]) / _length(region, major)) / scale
        width_class = "hairline" if width_full < 4 else ("narrow" if width_full < 15 else "wide")
    return Measurements(
        area_share_image=round(total / m.size, 5),
        area_share_box=round(float(m[y1:y2, x1:x2].sum()) / box_area, 4),
        elongation=round(float(elong), 2),
        region_count=max(region_count, 1),
        width_class=width_class,
    )
