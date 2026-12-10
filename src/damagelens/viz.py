"""Evidence overlays: one image per damage (its best view) plus one overview per photo, and a rarity heatmap.

Overlays are always drawn on ``Prepared.rgb_safe`` (faces blurred), resized to long side 1280. Colour encodes
``uncertainty.level``: low = green, medium = amber, high = red (unknown = grey). Label: ``d1 · crack · wall · 3/3``.
File names: ``<case_id>_<damage_id>.jpg`` (matches ``evidence.overlay_file``) and ``<case_id>_<image_id>_overview.jpg``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from damagelens.contracts import MaskResult, Prepared, RarityResult
from damagelens.prep.encode import box_to_pixels, resize_long_side
from damagelens.settings import cfg
from damagelens.timing import log_time

log = logging.getLogger("damagelens.viz")

LEVEL_COLORS = {"low": (34, 160, 70), "medium": (245, 166, 0), "high": (220, 38, 38)}
DEFAULT_COLOR = (130, 130, 130)
MASK_ALPHA = 0.35


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _get(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d


def damage_label(dmg: dict) -> str:
    """``d1 · crack · wall · 3/3`` from a schema-v2 damage dict (missing parts become ``?``)."""
    agreement = _get(dmg, "evidence", "verification_agreement") or _get(dmg, "component", "verified") or "?"
    return " · ".join([
        str(dmg.get("damage_id", "?")),
        str(_get(dmg, "visual_damage_type", "value", default="?")).replace("_", " "),
        str(_get(dmg, "component", "value", default="?")).replace("_", " "),
        str(agreement),
    ])


def damage_color(dmg: dict) -> tuple[int, int, int]:
    return LEVEL_COLORS.get(str(_get(dmg, "uncertainty", "level", default="")).lower(), DEFAULT_COLOR)


def _draw(base: np.ndarray, items: list[tuple[dict, list[float], MaskResult | None]]) -> Image.Image:
    """Draw masks (semi-transparent fill + outline), boxes and labels on a copy of ``base`` (display size)."""
    out = base.copy()
    H, W = out.shape[:2]
    lw = max(2, round(max(H, W) / 400))
    for dmg, box, mres in items:
        color = damage_color(dmg)
        if mres is not None and mres.mask is not None and mres.mask.any():
            m = cv2.resize(mres.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            out[m] = (out[m] * (1 - MASK_ALPHA) + np.array(color) * MASK_ALPHA).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, color, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = box_to_pixels(tuple(box), W, H)
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color, lw, cv2.LINE_AA)
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    font = _font(max(14, round(max(H, W) / 55)))
    for dmg, box, _ in items:
        color = damage_color(dmg)
        x1, y1, x2, y2 = box_to_pixels(tuple(box), W, H)
        text = damage_label(dmg)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l + 10, b - t + 8
        tx = min(max(0, x1), max(0, W - tw))
        ty = y1 - th if y1 - th >= 0 else min(y1 + lw, H - th)
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=color)
        draw.text((tx + 5 - l, ty + 4 - t), text, font=font, fill=(255, 255, 255))
    return img


@log_time
def render_case_overlays(prepared: list[Prepared], result: dict, masks: dict[str, MaskResult] | None, out_dir: str,
                         *, overview_out: dict[str, str] | None = None) -> dict[str, str]:
    """Write one overlay per damage (on its ``location.best_view`` image) and one overview per photo.

    ``masks`` maps ``damage_id`` -> ``MaskResult`` for the best-view image (optional). Returns
    ``{damage_id: file_path}``; if ``overview_out`` is a dict it is filled with ``{image_id: file_path}``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    case_id = str(result.get("case_id") or (prepared[0].record.case_id if prepared else "case"))
    long_side = int(cfg("viz.long_side", 1280))
    by_id = {p.record.image_id: p for p in prepared}
    bases: dict[str, np.ndarray] = {}

    def base(image_id: str) -> np.ndarray:
        if image_id not in bases:
            bases[image_id] = resize_long_side(by_id[image_id].rgb_safe, long_side)
        return bases[image_id]

    per_image: dict[str, list] = {iid: [] for iid in by_id}
    paths: dict[str, str] = {}
    for dmg in result.get("damages") or []:
        did = str(dmg.get("damage_id", f"d{len(paths) + 1}"))
        iid = _get(dmg, "location", "best_view", "image_id")
        box = _get(dmg, "location", "best_view", "bbox_norm")
        if iid not in by_id or not box or len(box) != 4:
            log.warning("damage %s: best view %r not drawable", did, iid)
            continue
        item = (dmg, list(box), (masks or {}).get(did))
        per_image[iid].append(item)
        p = out / f"{case_id}_{did}.jpg"
        _draw(base(iid), [item]).save(p, "JPEG", quality=88)
        paths[did] = str(p)
    for iid, items in per_image.items():
        p = out / f"{case_id}_{iid}_overview.jpg"
        _draw(base(iid), items).save(p, "JPEG", quality=85)
        if overview_out is not None:
            overview_out[iid] = str(p)
    return paths


@log_time
def render_rarity(rgb: np.ndarray, rarity: RarityResult, long_side: int = 1280, alpha: float = 0.45) -> Image.Image:
    """Rarity heatmap (TURBO colour map, min-max scaled) blended over the image, with hotspot boxes."""
    base = resize_long_side(rgb, long_side)
    H, W = base.shape[:2]
    g = rarity.grid.astype(np.float32)
    g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)
    heat = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    out = (base * (1 - alpha) + cmap * alpha).astype(np.uint8)
    for i, box in enumerate(rarity.hotspots):
        x1, y1, x2, y2 = box_to_pixels(box, W, H)
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 255), 3 if i == 0 else 2, cv2.LINE_AA)
    return Image.fromarray(out)
