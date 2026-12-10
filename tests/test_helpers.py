"""Small public helpers not covered elsewhere: resizing, box maths, hashing, face-blur parts, red mask, timing."""
from __future__ import annotations

import logging

import numpy as np

import synth
from damagelens.prep.encode import box_to_pixels, resize_long_side
from damagelens.prep.io import phash_hex
from damagelens.prep.marks import red_mask
from damagelens.prep.privacy import blur_boxes, detect_faces
from damagelens.prep.quality import tile_sharpness
from damagelens.timing import log_time, ms_since, timed
from damagelens.viz import LEVEL_COLORS, damage_color


def test_resize_long_side():
    img = np.zeros((3024, 4032, 3), np.uint8)
    assert resize_long_side(img, 1536).shape == (1152, 1536, 3)
    small = np.zeros((300, 400, 3), np.uint8)
    assert resize_long_side(small, 1536) is small
    assert resize_long_side(small, 800, upscale=True).shape == (600, 800, 3)


def test_box_to_pixels_clamps_swaps_pads():
    assert box_to_pixels((0.1, 0.2, 0.3, 0.4), 1000, 500) == (100, 100, 300, 200)
    assert box_to_pixels((0.3, 0.4, 0.1, 0.2), 1000, 500) == (100, 100, 300, 200)
    assert box_to_pixels((-0.5, -0.5, 1.5, 1.5), 100, 100) == (0, 0, 100, 100)
    assert box_to_pixels((0.4, 0.4, 0.6, 0.6), 100, 100, pad=0.5) == (30, 30, 70, 70)
    x1, y1, x2, y2 = box_to_pixels((0.5, 0.5, 0.5, 0.5), 100, 100, min_px=10)
    assert x2 - x1 == 10 and y2 - y1 == 10


def test_phash_hex_stable_under_resize():
    import imagehash

    a = synth.scene(600, 800, seed=1)
    h1, h2 = phash_hex(a), phash_hex(a[::2, ::2])
    assert len(h1) == 16 and imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2) <= 6


def test_detect_faces_and_blur_boxes():
    assert detect_faces(synth.texture(480, 640)) == []
    img = synth.texture(200, 200, base=128, amp=40)
    out = blur_boxes(img, [(50, 50, 150, 150)])
    assert out is not img and np.array_equal(out[:20], img[:20])
    assert out[80:120, 80:120].std() < img[80:120, 80:120].std()


def test_red_mask():
    img = synth.draw_circle_mark(synth.texture(300, 400))
    m, hsv = red_mask(img)
    assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 255} and m.any() and hsv.shape == img.shape
    assert not red_mask(synth.texture(300, 400))[0].any()


def test_tile_sharpness():
    import cv2

    g = cv2.cvtColor(synth.scene(), cv2.COLOR_RGB2GRAY)
    assert tile_sharpness(g) > 0.9 and tile_sharpness(cv2.GaussianBlur(g, (0, 0), 10)) < 0.15


def test_damage_color():
    assert damage_color({"uncertainty": {"level": "high"}}) == LEVEL_COLORS["high"]
    assert damage_color({}) not in LEVEL_COLORS.values()


def test_timing_helpers(caplog):
    import time

    sink: dict[str, int] = {}
    t0 = time.perf_counter()
    with timed("step", sink):
        time.sleep(0.01)
    assert sink["step"] >= 9 and ms_since(t0) >= 9

    @log_time
    def f(x):
        return x * 2

    with caplog.at_level(logging.DEBUG, logger="damagelens.timing"):
        assert f(3) == 6
    assert any("f " in r.message or "f\t" in r.message or ".f " in r.message for r in caplog.records)
