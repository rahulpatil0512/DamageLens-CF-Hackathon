"""Crop embeddings for matching the same damage across photos of one case (E7).

Reuses the Eye-1 DINOv2 model (member's `eyes.rarity` if present, else the built-in one), so no second model is
loaded. Returns None when unavailable; the merge then keeps findings separate (under-merging is safer).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _model():
    try:
        from .eyes.rarity import get_rarity_model          # member module, if merged
        m = get_rarity_model()
        if hasattr(m, "embed"):
            return m
    except Exception:
        pass
    from .builtin import get_rarity_model
    return get_rarity_model()


def embed_crop(rgb: np.ndarray, box: tuple[float, float, float, float], pad: float = 0.1) -> Optional[np.ndarray]:
    try:
        model = _model()
    except Exception:
        return None
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 0.01), max(y2 - y1, 0.01)
    xa, ya = int(max(0.0, x1 - pad * bw) * w), int(max(0.0, y1 - pad * bh) * h)
    xb, yb = int(min(1.0, x2 + pad * bw) * w), int(min(1.0, y2 + pad * bh) * h)
    crop = rgb[ya:max(ya + 8, yb), xa:max(xa + 8, xb)]
    try:
        return model.embed(crop)
    except Exception:
        return None
