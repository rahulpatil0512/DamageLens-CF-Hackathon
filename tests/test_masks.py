"""Masks and measurements on synthetic shapes."""
from __future__ import annotations

import cv2
import numpy as np

import synth
from damagelens.contracts import MaskResult
from damagelens.masks import box_to_mask, measure


def test_box_to_mask_methods_and_fallback():
    img, box = synth.dark_line()
    gc = box_to_mask(img, box)
    assert gc.method == "grabcut" and gc.mask.dtype == bool and gc.mask.shape == (768, 1024)
    assert gc.scale == 1.0 and gc.seconds >= 0
    bx = box_to_mask(img, box, method="box")
    assert bx.method == "box" and bx.mask.sum() > gc.mask.sum()
    full = box_to_mask(img, (0.0, 0.0, 1.0, 1.0))          # no background to learn: falls back to the box
    assert full.method == "box" and full.mask.all()
    big = cv2.resize(img, (2048, 1536))
    assert abs(box_to_mask(big, box).scale - 0.5) < 1e-6
    assert box_to_mask(img, box, method="sam2").method in ("grabcut", "box")   # CPU: SAM 2 falls back


def test_measure_dark_line_is_elongated_with_width_class():
    img, box = synth.dark_line()
    mres = box_to_mask(img, box)
    m = measure(mres, box, 1024, 768)
    assert m.elongation >= 4 and m.width_class is not None
    assert m.region_count == 1 and 0 < m.area_share_image < 0.05 and 0 < m.area_share_box < 0.2


def test_measure_blob_and_empty():
    img = synth.texture(768, 1024, 200, 4)
    cv2.ellipse(img, (500, 400), (120, 80), 20, 0, 360, (110, 100, 80), -1)
    box = (380 / 1024, 300 / 768, 620 / 1024, 500 / 768)
    m = measure(box_to_mask(img, box), box, 1024, 768)
    assert m.width_class is None and 1.2 < m.elongation < 2.0 and 0.4 < m.area_share_box < 0.8
    empty = MaskResult(np.zeros((10, 10), bool), 1.0, "box", 0.0)
    assert measure(empty, (0, 0, 1, 1), 10, 10).region_count == 0


def test_measure_width_classes_from_full_resolution():
    mask = np.zeros((500, 1000), bool)
    mask[100:102, 100:900] = True          # 2 work px wide at scale 0.25 -> 8 full px -> narrow
    m = measure(MaskResult(mask, 0.25, "grabcut", 0.0), (0.05, 0.1, 0.95, 0.3), 4000, 2000)
    assert m.width_class == "narrow"
    m = measure(MaskResult(mask, 1.0, "grabcut", 0.0), (0.05, 0.1, 0.95, 0.3), 1000, 500)
    assert m.width_class == "hairline"
    mask[100:110] = mask[100]
    m = measure(MaskResult(mask, 0.5, "grabcut", 0.0), (0.05, 0.1, 0.95, 0.3), 2000, 1000)
    assert m.width_class == "wide"
