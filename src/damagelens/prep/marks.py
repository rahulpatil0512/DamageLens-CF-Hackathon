"""Detection of user-drawn marks (red/orange circles or arrows drawn on the photo with a phone editor).

Precision beats recall: a red towel, brick or pipe must never be reported as a mark, so a candidate is accepted
only if it is

1. **saturated red/orange** (HSV: H in [0,12] or [165,180], S > 150, V > 120; median S of the stroke >= 170),
2. **a thin stroke**: estimated stroke width ``w = 2 * area / perimeter`` (perimeter of all contours, holes
   included) is small in absolute terms and relative to the mark size (filled objects have ``w`` ~ their radius),
3. and either
   * a **loop** (circle/ellipse, possibly not fully closed): an ellipse fitted to the stroke pixels has >= 85% of
     them near its outline, covers >= 60% of the angles around its centre, and its interior is not red; or
   * a **straight arrow**: a thin shaft (narrow perpendicular spread in the middle) with a wide head at one end
     that spans both sides of the shaft axis.

Everything runs on a <=768 px copy (~5-15 ms).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from damagelens.contracts import BoxNorm, UserMark
from damagelens.prep.encode import resize_long_side
from damagelens.timing import log_time

MARK_MAX_SIDE = 768
MAX_STROKE_PX = 20.0          # at 768 px
MAX_CANDIDATES = 30


def red_mask(rgb_small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binary uint8 mask (0/255) of highly saturated red/orange pixels, plus the HSV image."""
    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h <= 12) | (h >= 165)) & (s > 150) & (v > 120)).astype(np.uint8) * 255
    return m, hsv


def _stroke_width(comp: np.ndarray, area: int) -> float:
    contours, _ = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    return 2.0 * area / max(perim, 1.0)


def _loop_test(pts: np.ndarray, comp: np.ndarray, w_est: float, min_size: float) -> bool:
    if len(pts) < 20:
        return False
    try:
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(pts)
    except cv2.error:
        return False
    a, b = d1 / 2.0, d2 / 2.0
    if not (np.isfinite(a) and np.isfinite(b)) or min(a, b) < 6 or max(a, b) / max(min(a, b), 1e-6) > 4.0:
        return False
    if 2 * max(a, b) < min_size or 2 * max(a, b) > 3 * max(comp.shape):
        return False
    t = math.radians(ang)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    tol = max(0.15, 1.5 * w_est / min(a, b))
    if np.mean(np.abs(r - 1.0) < tol) < 0.85:
        return False
    theta = np.arctan2(v / b, u / a)
    bins = np.bincount(((theta + np.pi) / (2 * np.pi) * 36).astype(int).clip(0, 35), minlength=36)
    if np.count_nonzero(bins >= 2) < 22:
        return False
    inner = np.zeros_like(comp)
    cv2.ellipse(inner, ((cx, cy), (0.6 * d1, 0.6 * d2), ang), 255, -1)
    n_inner = np.count_nonzero(inner)
    if n_inner == 0:
        return False
    return np.count_nonzero(comp[inner > 0]) / n_inner < 0.05


def _arrow_test(pts: np.ndarray, w_est: float, min_len: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return (tip_xy, unit_direction, length) for a straight arrow, else None."""
    if len(pts) < 20:
        return None
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    evals, evecs = np.linalg.eigh(cov)
    d = evecs[:, 1]
    n = evecs[:, 0]
    t = (pts - mean) @ d
    s = (pts - mean) @ n
    t0, t1 = float(t.min()), float(t.max())
    L = t1 - t0
    if L < max(min_len, 5 * w_est):
        return None
    q = (t - t0) / max(L, 1e-6)
    mid = (q > 0.35) & (q < 0.65)
    if mid.sum() < 3:
        return None
    s_mid = float(np.median(s[mid]))
    sm = s - s_mid
    mid_spread = float(np.percentile(sm[mid], 95) - np.percentile(sm[mid], 5))
    if mid_spread > 2.5 * w_est + 2:
        return None
    ends = []
    for sel in (q < 0.22, q > 0.78):
        if sel.sum() < 3:
            return None
        ends.append((float(np.percentile(sm[sel], 97) - np.percentile(sm[sel], 3)),
                     float(sm[sel].max()), float(sm[sel].min())))
    head_i = 0 if ends[0][0] >= ends[1][0] else 1
    head, tail = ends[head_i], ends[1 - head_i]
    if head[0] < max(3 * w_est, 0.15 * L) or head[0] < 1.8 * max(mid_spread, 1.0) or tail[0] > 0.6 * head[0]:
        return None
    if head[1] < 1.2 * w_est or head[2] > -1.2 * w_est:   # head must open to both sides of the shaft
        return None
    direction = -d if head_i == 0 else d
    tip_t = t0 if head_i == 0 else t1
    tip = mean + tip_t * d + s_mid * n
    return tip, direction, L


@log_time
def find_user_mark(rgb: np.ndarray, *, small_rgb: np.ndarray | None = None) -> UserMark:
    """Find a user-drawn red/orange circle or arrow. Returns ``UserMark(False)`` when unsure.

    ``bbox_norm`` is the loop's bounding box, or for an arrow its bounding box extended 30% of the arrow length
    beyond the tip (the arrow points at the damage). ``small_rgb`` is an optional downscaled copy of ``rgb``.
    """
    small = resize_long_side(small_rgb if small_rgb is not None else rgb, MARK_MAX_SIDE)
    H, W = small.shape[:2]
    short = min(H, W)
    raw, hsv = red_mask(small)
    if np.count_nonzero(raw) < 40:
        return UserMark(False)
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    min_size = 0.06 * short
    cands = [i for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] >= 40 and max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= min_size]
    cands.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])

    best: tuple[float, UserMark] | None = None
    for i in cands[:MAX_CANDIDATES]:
        x, y, bw, bh, area = (int(v) for v in stats[i])
        size = max(bw, bh)
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(W, x + bw + 2), min(H, y + bh + 2)
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8) * 255
        w_est = _stroke_width(comp, area)
        if w_est > MAX_STROKE_PX or w_est > max(2.5, 0.12 * size):
            continue                                            # filled / thick object (towel, brick, pipe)
        stroke_px = (comp > 0) & (raw[y0:y1, x0:x1] > 0)
        if stroke_px.sum() < 20 or np.median(hsv[y0:y1, x0:x1, 1][stroke_px]) < 170:
            continue                                            # not marker-like saturated colour
        ys, xs = np.nonzero(comp)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if len(pts) > 3000:
            pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]

        mark: UserMark | None = None
        if _loop_test(pts, comp, w_est, 0.08 * short):
            box = ((x) / W, (y) / H, (x + bw) / W, (y + bh) / H)
            mark = UserMark(True, _clamp(box), "circle")
        else:
            arrow = _arrow_test(pts, w_est, 0.12 * short)
            if arrow is not None:
                tip, direction, L = arrow
                tip = tip + np.array([x0, y0], dtype=np.float32)
                far = tip + 0.30 * L * direction
                perp = np.array([-direction[1], direction[0]])
                ext = np.array([far + 0.15 * L * perp, far - 0.15 * L * perp])
                xs_all = np.concatenate([[x, x + bw], ext[:, 0]])
                ys_all = np.concatenate([[y, y + bh], ext[:, 1]])
                box = (xs_all.min() / W, ys_all.min() / H, xs_all.max() / W, ys_all.max() / H)
                mark = UserMark(True, _clamp(box), "arrow")
        if mark is not None:
            score = float(bw * bh)
            if best is None or score > best[0]:
                best = (score, mark)
    return best[1] if best else UserMark(False)


def _clamp(box: tuple[float, ...]) -> BoxNorm:
    x1, y1, x2, y2 = (float(min(max(v, 0.0), 1.0)) for v in box)
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))
