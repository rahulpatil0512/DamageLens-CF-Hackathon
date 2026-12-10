"""Photo quality (Phase A): sharpness, exposure, resolution, hard-fail and warning codes.

Formulas (all scores in 0..1, 1 = good):

* **sharpness** - the work copy (long side 1024, grey) is split into an 8x8 grid of tiles; the Laplacian
  variance is computed per tile and the **90th percentile** is used: ``sharpness = min(1, p90 / 300)``.
  Blur can only be measured where there is structure, so the percentile is taken over the *informative* tiles
  (grey range >= 40 levels after a light denoise); featureless tiles (plain wall) are ignored. Without this,
  a sharp crack on a plain white wall covers only 2-5 of 64 tiles and the photo would be blocked as "blurry".
  If no tile is informative, all tiles are used.
* **exposure** - with ``L`` the mean luminance (0..1) and ``c`` the share of clipped pixels (<0.02 or >0.98):
  ``exposure = 1 - min(1, 2*|L - 0.5|**1.5 + c)``. It is 1 for a mid-grey, unclipped photo and decreases
  monotonically as the photo gets darker/brighter or more pixels clip.
* **resolution** - ``min(1, short_side / 1080)`` on the original size.
* **overall** - geometric mean of the three.

Codes (shared with ``gate.py``): ``low_resolution``, ``blurry``, ``dark``, ``bright``, ``glare``.
"""
from __future__ import annotations

import cv2
import numpy as np

from damagelens.contracts import ImageRecord, Quality
from damagelens.prep.encode import resize_long_side
from damagelens.settings import cfg
from damagelens.timing import log_time

SHARP_NORM = 300.0
TILES = 8
INFORMATIVE_RANGE = 40


def tile_sharpness(gray: np.ndarray, tiles: int = TILES) -> float:
    """90th percentile of per-tile Laplacian variance over informative tiles, normalised: ``min(1, p90/300)``."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    h, w = lap.shape
    th, tw = h // tiles, w // tiles
    if th < 4 or tw < 4:  # tiny image: global variance
        return float(min(1.0, lap.var() / SHARP_NORM))
    var = lap[: th * tiles, : tw * tiles].reshape(tiles, th, tiles, tw).var(axis=(1, 3))
    den = cv2.blur(gray, (3, 3))[: th * tiles, : tw * tiles].reshape(tiles, th, tiles, tw)
    rng = den.max(axis=(1, 3)).astype(np.int16) - den.min(axis=(1, 3)).astype(np.int16)
    informative = var[rng >= INFORMATIVE_RANGE]
    vals = informative if informative.size else var.ravel()
    return float(min(1.0, np.percentile(vals, 90) / SHARP_NORM))


@log_time
def assess_quality(rec: ImageRecord, *, work_rgb: np.ndarray | None = None) -> Quality:
    """Score sharpness/exposure/resolution of one photo and decide hard-fail + warning codes.

    ``work_rgb`` (optional) is an already-downscaled copy (long side ~1024) to skip the resize.
    """
    g = cfg("gate")
    work = work_rgb if work_rgb is not None else resize_long_side(rec.rgb, int(cfg("work_max_side", 1024)))
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)

    sharpness = tile_sharpness(gray)

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    n = hist.sum()
    lum = float((hist * np.arange(256)).sum() / n / 255.0)
    dark_clip = float(hist[: int(0.02 * 255) + 1].sum() / n)      # values <= 5  (< 0.02)
    bright_clip = float(hist[int(np.ceil(0.98 * 255)):].sum() / n)  # values >= 250 (> 0.98)
    clipped = dark_clip + bright_clip
    exposure = 1.0 - min(1.0, 2.0 * abs(lum - 0.5) ** 1.5 + clipped)

    short = min(rec.width, rec.height)
    resolution = min(1.0, short / 1080.0)
    overall = float(np.cbrt(max(sharpness, 0.0) * max(exposure, 0.0) * max(resolution, 0.0)))

    fail: list[str] = []
    if short < g["min_short_side_hard"]:
        fail.append("low_resolution")
    if sharpness < g["sharp_hard"]:
        fail.append("blurry")
    if lum < g["lum_hard"][0]:
        fail.append("dark")
    elif lum > g["lum_hard"][1]:
        fail.append("bright")
    if clipped > g["clip_hard"] and not ({"dark", "bright"} & set(fail)):
        fail.append("bright" if bright_clip >= dark_clip else "dark")

    warn: list[str] = []
    if short < g["min_short_side_soft"]:
        warn.append("low_resolution")
    if sharpness < g["sharp_soft"]:
        warn.append("blurry")
    if lum < g["lum_soft"][0]:
        warn.append("dark")
    elif lum > g["lum_soft"][1]:
        warn.append("bright")
    if bright_clip > 0.10:
        warn.append("glare")
    for code in fail:  # a hard-fail code is always also a warning code
        if code not in warn:
            warn.append(code)

    return Quality(
        sharpness=round(sharpness, 4),
        exposure=round(float(exposure), 4),
        resolution=round(resolution, 4),
        overall=round(overall, 4),
        hard_fail=bool(fail),
        warnings=warn,
        fail_reasons=fail,
    )
