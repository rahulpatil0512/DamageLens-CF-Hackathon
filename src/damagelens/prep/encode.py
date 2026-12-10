"""JPEG encoding and crops (Phase A, also used by the lead's verification step)."""
from __future__ import annotations

import cv2
import numpy as np

from damagelens.contracts import BoxNorm
from damagelens.timing import log_time


def resize_long_side(rgb: np.ndarray, max_side: int, upscale: bool = False) -> np.ndarray:
    """Resize so the long side is ``max_side`` (INTER_AREA when shrinking). Returns the input if no change.

    Large reductions are done in two steps (exact 2x first, which OpenCV does very fast), which is ~2x quicker
    than one INTER_AREA call on a 12 MP image with almost identical output.
    """
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side == max_side or (long_side < max_side and not upscale):
        return rgb
    if long_side > max_side:
        src = rgb
        while max(src.shape[:2]) >= 4 * max_side:
            src = cv2.resize(src, (src.shape[1] // 2, src.shape[0] // 2), interpolation=cv2.INTER_AREA)
        h2, w2 = src.shape[:2]
        s = max_side / max(h2, w2)
        return cv2.resize(src, (max(1, round(w2 * s)), max(1, round(h2 * s))), interpolation=cv2.INTER_AREA)
    s = max_side / long_side
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_CUBIC)


def _encode(rgb: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


@log_time
def to_jpeg(rgb: np.ndarray, max_side: int, quality: int = 90) -> bytes:
    """Downscale (never upscale) to long side ``max_side`` and encode as JPEG bytes."""
    return _encode(resize_long_side(rgb, max_side), quality)


def box_to_pixels(box_norm: BoxNorm, w: int, h: int, pad: float = 0.0, min_px: int = 1) -> tuple[int, int, int, int]:
    """Normalised box -> clamped integer pixel box ``(x1, y1, x2, y2)``, padded by ``pad`` x box size per side.

    Swapped corners are fixed, values are clamped to the image, and the box is grown to at least ``min_px``
    pixels per side around its centre (as far as the image allows).
    """
    x1, y1, x2, y2 = (float(v) for v in box_norm)
    x1, x2 = sorted((min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)))
    y1, y2 = sorted((min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
    bw, bh = (x2 - x1) * w, (y2 - y1) * h
    px1, py1 = x1 * w - pad * bw, y1 * h - pad * bh
    px2, py2 = x2 * w + pad * bw, y2 * h + pad * bh
    cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
    half_w, half_h = max((px2 - px1) / 2, min_px / 2), max((py2 - py1) / 2, min_px / 2)
    ix1, iy1 = int(np.floor(max(0.0, cx - half_w))), int(np.floor(max(0.0, cy - half_h)))
    ix2, iy2 = int(np.ceil(min(float(w), cx + half_w))), int(np.ceil(min(float(h), cy + half_h)))
    if ix2 <= ix1:
        ix1, ix2 = max(0, min(ix1, w - 1)), max(1, min(ix1 + 1, w))
    if iy2 <= iy1:
        iy1, iy2 = max(0, min(iy1, h - 1)), max(1, min(iy1 + 1, h))
    return ix1, iy1, ix2, iy2


@log_time
def crop_to_jpeg(rgb: np.ndarray, box_norm: BoxNorm, pad: float = 0.15, max_side: int = 1024,
                 min_side_px: int = 256, quality: int = 90) -> bytes:
    """Crop ``box_norm`` (+``pad`` per side, clamped) from the FULL-RESOLUTION array and encode as JPEG.

    Crops larger than ``max_side`` are downscaled; tiny crops are upscaled (bicubic) so the short side reaches
    ``min_side_px``, but the long side never exceeds ``max_side``. Pass ``Prepared.rgb_safe`` (faces blurred).
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box_to_pixels(box_norm, w, h, pad=pad, min_px=32)
    crop = rgb[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    s = 1.0
    if min(ch, cw) < min_side_px:
        s = min_side_px / min(ch, cw)
    if max(ch, cw) * s > max_side:
        s = max_side / max(ch, cw)
    if abs(s - 1.0) > 1e-3:
        interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
        crop = cv2.resize(crop, (max(1, round(cw * s)), max(1, round(ch * s))), interpolation=interp)
    return _encode(np.ascontiguousarray(crop), quality)
