"""Case-level grouping: which findings show the SAME physical damage?

Pass 1 looks at each photo alone, so one damage photographed from 3 angles comes back as 3 findings, and one long
damage is sometimes split into neighbouring boxes. Two signals decide the groups:

1. Set-of-Mark grouping (one Gemini call): every finding is drawn as a numbered box on a small copy of its photo
   (faces already blurred); the model sees all photos at once and returns groups of numbers. Visual prompting with
   numbered marks is far more reliable than asking a model to match free-text descriptions.
2. Geometry (no model): two findings in the SAME photo whose boxes overlap strongly are one damage.

Both signals are combined with union-find. If the call fails, geometry alone is used (the pipeline can then fall back
to crop-embedding similarity across photos). Rejected findings are dropped after verification, so groups only ever
contain verified evidence.
"""
from __future__ import annotations

import io
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BoxNorm = tuple[float, float, float, float]
MARK_COLORS = [(230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (0, 160, 160),
               (240, 50, 230), (128, 128, 0), (170, 110, 40), (0, 0, 128)]


# ----------------------------------------------------------------------------- geometry
def iou(a: BoxNorm, b: BoxNorm) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def containment(a: BoxNorm, b: BoxNorm) -> float:
    """Share of the SMALLER box that lies inside the other one."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


class _UF:
    def __init__(self, keys: Iterable[str]):
        self.p = {k: k for k in keys}

    def find(self, k: str) -> str:
        while self.p[k] != k:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def geometry_pairs(items: list[tuple[str, str, BoxNorm]], iou_min: float, contain_min: float) -> list[tuple[str, str]]:
    """items = [(finding_key, image_id, box)]. Same-photo pairs with strong overlap."""
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ka, ia, ba = items[i]
            kb, ib, bb = items[j]
            if ia == ib and (iou(ba, bb) >= iou_min or containment(ba, bb) >= contain_min):
                out.append((ka, kb))
    return out


def resolve_groups(keys: list[str], model_groups: Optional[list[list[int]]], number_to_key: dict[int, str],
                   geo_pairs: list[tuple[str, str]], max_group: int = 12) -> list[list[str]]:
    """Combine the model's groups (numbers) with geometry pairs. Unknown numbers are ignored, missing keys stay
    single. Oversized model groups (> max_group) are treated as a failed answer and ignored."""
    uf = _UF(keys)
    for a, b in geo_pairs:
        if a in uf.p and b in uf.p:
            uf.union(a, b)
    for g in model_groups or []:
        ks = list(dict.fromkeys(number_to_key[n] for n in g if n in number_to_key))
        if len(ks) < 2 or len(ks) > max_group:
            continue
        for k in ks[1:]:
            uf.union(ks[0], k)
    out: dict[str, list[str]] = {}
    for k in keys:
        out.setdefault(uf.find(k), []).append(k)
    return list(out.values())


# ----------------------------------------------------------------------------- Set-of-Mark images
def _font(size: int, bold: bool = True):
    """Scalable font on any machine: system DejaVu/Arial, then matplotlib's bundled DejaVu (always on Colab), then
    Pillow's scalable default. Never Pillow's tiny bitmap font (it made labels unreadable on Colab)."""
    names = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        import os
        import matplotlib
        path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(path, size)
    except Exception:
        pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_marks(rgb: np.ndarray, marks: list[tuple[int, BoxNorm]], max_side: int = 768, quality: int = 80) -> bytes:
    """Small JPEG of the photo with numbered boxes (numbers are global across the case)."""
    im = Image.fromarray(rgb)
    s = min(1.0, max_side / max(im.size))
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
    W, H = im.size
    dr = ImageDraw.Draw(im)
    lw = max(2, W // 200)
    f = _font(max(16, W // 22))
    for n, (x1, y1, x2, y2) in marks:
        c = MARK_COLORS[(n - 1) % len(MARK_COLORS)]
        dr.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=c, width=lw)
        label = str(n)
        tb = dr.textbbox((0, 0), label, font=f)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = min(max(0, x1 * W), W - tw - 8)
        ty = y1 * H - th - 8 if y1 * H - th - 8 >= 0 else min(H - th - 8, y1 * H + 2)
        dr.rectangle([tx, ty, tx + tw + 8, ty + th + 8], fill=c)
        dr.text((tx + 4, ty + 2 - tb[1]), label, fill=(255, 255, 255), font=f)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return b.getvalue()


def build_request(raw: list, rgb_by_image: dict[str, np.ndarray], max_side: int = 768,
                  max_photos: int = 20) -> tuple[list[tuple[str, bytes]], list[str], dict[int, str]]:
    """raw = RawFinding list. Returns (photos, text lines, number -> finding_key)."""
    from .taxonomy import load_taxonomy
    T = load_taxonomy()
    by_img: dict[str, list] = {}
    for rf in raw:
        by_img.setdefault(rf.image_id, []).append(rf)
    photos, lines, num_to_key = [], [], {}
    n = 0
    for iid in list(by_img)[:max_photos]:
        marks = []
        for rf in by_img[iid]:
            n += 1
            key = f"{rf.image_id}#{rf.idx}"
            num_to_key[n] = key
            marks.append((n, rf.box))
            vtype, _ = T.visual_type(rf.concepts)
            obs = (rf.observation or "")[:120]
            lines.append(f"{n}: photo {iid}, {vtype.replace('_', ' ')} on {rf.component.replace('_', ' ')} - {obs}")
        photos.append((iid, draw_marks(rgb_by_image[iid], marks, max_side)))
    return photos, lines, num_to_key
