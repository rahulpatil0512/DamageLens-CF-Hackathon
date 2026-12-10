"""Phase A tests: io, quality, privacy, marks, dedup, encode, prepare_image, prepare_case."""
from __future__ import annotations

import io
import os
import time

import cv2
import numpy as np
import pytest
from PIL import Image

import synth
from conftest import make_record
from damagelens.prep import prepare_case, prepare_image
from damagelens.prep.dedup import find_duplicates
from damagelens.prep.encode import crop_to_jpeg, to_jpeg
from damagelens.prep.io import list_case_images, load_image
from damagelens.prep.marks import find_user_mark
from damagelens.prep import privacy
from damagelens.prep.privacy import blur_faces
from damagelens.prep.quality import assess_quality


def _decode(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)))


# ---------------------------------------------------------------- io
def test_list_case_images_ignores_md_and_non_images(case_dir):
    files = list_case_images(str(case_dir))
    names = [os.path.basename(f) for f in files]
    assert names == ["image_01.jpg", "image_02.jpg", "image_03.jpg", "image_04.jpg"]
    assert not any(n.endswith(".md") for n in names)


def test_load_image_exif_orientation_time_and_hashes(tmp_path):
    img = synth.scene(300, 600)
    p = synth.save_jpeg(img, tmp_path / "rot.jpg", orientation=6, exif_time="2023:05:12 14:33:10")
    rec = load_image(p, "c1")
    assert (rec.width, rec.height) == (300, 600)          # rotated by EXIF orientation 6
    assert rec.rgb.shape == (600, 300, 3) and rec.rgb.dtype == np.uint8
    assert rec.image_id == "rot" and rec.file_format == "jpeg"
    assert rec.capture_time == "2023-05-12T14:33:10"
    assert len(rec.sha1) == 40 and len(rec.phash) == 16
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"garbage")
    with pytest.raises(ValueError, match="unreadable"):
        load_image(str(bad), "c1")


# ---------------------------------------------------------------- quality
def test_assess_quality_codes():
    sharp = assess_quality(make_record(synth.scene()))
    assert not sharp.hard_fail and sharp.warnings == [] and sharp.overall > 0.8
    assert 0 <= sharp.sharpness <= 1 and 0 <= sharp.exposure <= 1 and sharp.resolution == 1.0

    wall = assess_quality(make_record(synth.white_wall_with_crack()))    # plain wall + thin crack: not blurry
    assert not wall.hard_fail and "blurry" not in wall.warnings

    blur = assess_quality(make_record(synth.blurry(synth.scene())))
    assert blur.hard_fail and "blurry" in blur.fail_reasons

    dark = assess_quality(make_record(synth.dark(synth.scene())))
    assert dark.hard_fail and "dark" in dark.fail_reasons

    small = assess_quality(make_record(cv2.resize(synth.scene(), (600, 450))))
    assert small.hard_fail and "low_resolution" in small.fail_reasons

    mid = assess_quality(make_record(cv2.resize(synth.scene(), (800, 600))))
    assert not mid.hard_fail and "low_resolution" in mid.warnings

    glare = synth.scene()
    glare[:, : glare.shape[1] // 4] = 255
    g = assess_quality(make_record(glare))
    assert "glare" in g.warnings


# ---------------------------------------------------------------- privacy
def test_blur_faces_no_face_returns_input():
    img = synth.white_wall_with_crack()
    out, n = blur_faces(img)
    assert n == 0 and out is img


def test_blur_faces_blurs_detected_box(monkeypatch):
    img = synth.texture(600, 800, base=140, amp=40)
    monkeypatch.setattr(privacy, "detect_faces", lambda small: [(100, 100, 200, 220)])
    out, n = blur_faces(img)
    assert n == 1 and out is not img
    y1, y2, x1, x2 = 135, 265, 130, 245          # inside the face box scaled 640 -> 800: detail destroyed

    def detail(a):
        return cv2.Laplacian(cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()

    assert detail(out[y1:y2, x1:x2]) < 0.05 * detail(img[y1:y2, x1:x2])
    assert np.array_equal(out[500:, 600:], img[500:, 600:])  # far away: untouched


def test_blur_faces_real_face_if_available():
    skd = pytest.importorskip("skimage.data")
    img = skd.astronaut()
    out, n = blur_faces(img)
    assert n >= 1 and privacy.detector_name() == "yunet"


# ---------------------------------------------------------------- marks
@pytest.mark.parametrize("maker,kind", [
    (lambda b: synth.draw_circle_mark(b), "circle"),
    (lambda b: synth.draw_circle_mark(b, open_deg=70), "circle"),
    (lambda b: synth.draw_arrow_mark(b), "arrow"),
])
def test_find_user_mark_positive(maker, kind):
    base = synth.texture(900, 1200, 170, 10)
    m = find_user_mark(maker(base))
    assert m.present and m.kind == kind
    x1, y1, x2, y2 = m.bbox_norm
    assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


def test_find_user_mark_arrow_box_extends_beyond_tip():
    base = synth.texture(900, 1200, 170, 10)
    m = find_user_mark(synth.draw_arrow_mark(base, start=(0.15, 0.8), end=(0.5, 0.45)))
    assert m.present and m.bbox_norm[0] < 0.5 and m.bbox_norm[1] < 0.45 - 0.05   # reaches past the tip


@pytest.mark.parametrize("maker", [synth.red_towel, synth.red_pipe, lambda b: synth.brick_wall(), lambda b: b])
def test_find_user_mark_rejects_red_objects(maker):
    base = synth.texture(900, 1200, 170, 10)
    assert not find_user_mark(maker(base)).present


# ---------------------------------------------------------------- dedup
def test_find_duplicates():
    a, b = synth.scene(seed=1), synth.scene(seed=9)
    from damagelens.prep.io import phash_hex
    recs = [make_record(a, "a", "s1", phash_hex(a)),
            make_record(b, "b", "s2", phash_hex(b)),
            make_record(a, "c", "s3", phash_hex(cv2.GaussianBlur(a, (3, 3), 0))),
            make_record(b, "d", "s2", phash_hex(b))]
    assert find_duplicates(recs) == {"a": None, "b": None, "c": "a", "d": "b"}


# ---------------------------------------------------------------- encode
def test_to_jpeg_downscales():
    out = _decode(to_jpeg(synth.scene(1200, 1600), 800))
    assert max(out.shape[:2]) == 800
    small = _decode(to_jpeg(synth.scene(300, 400), 800))
    assert small.shape[:2] == (300, 400)        # never upscales


def test_crop_to_jpeg_sizes():
    img = synth.scene(3000, 4000)
    tiny = _decode(crop_to_jpeg(img, (0.5, 0.5, 0.505, 0.505)))
    assert min(tiny.shape[:2]) >= 256 and max(tiny.shape[:2]) <= 1024
    big = _decode(crop_to_jpeg(img, (0.0, 0.0, 1.0, 1.0)))
    assert max(big.shape[:2]) == 1024
    swapped = _decode(crop_to_jpeg(img, (0.6, 0.6, 0.4, 0.4), pad=0.0, min_side_px=1, max_side=4000))
    assert abs(swapped.shape[1] - 800) <= 2 and abs(swapped.shape[0] - 600) <= 2


# ---------------------------------------------------------------- prepare
def test_prepare_image_fields_and_speed(tmp_path):
    p = synth.save_jpeg(synth.draw_circle_mark(synth.scene(3024, 4032)), tmp_path / "big.jpg")
    prepare_image(p, "c")                        # warm-up (model init)
    t0 = time.perf_counter()
    prep = prepare_image(p, "c")
    dt = time.perf_counter() - t0
    assert prep.record.width == 4032 and prep.rgb_safe.shape == (3024, 4032, 3)
    assert max(_decode(prep.api_jpeg).shape[:2]) == 1536
    assert prep.user_mark.present and prep.faces_blurred == 0
    assert {"load", "quality", "privacy", "marks", "encode", "total"} <= set(prep.timings_ms)
    assert prep.record.phash and dt < 1.0       # target 0.3 s on a laptop CPU; loose bound for CI


def test_prepare_case_excludes_unreadable_and_marks_duplicates(case_dir):
    paths = list_case_images(str(case_dir))
    prepared, excluded = prepare_case(paths, "case_abc")
    assert [p.record.image_id for p in prepared] == ["image_01", "image_02", "image_03"]
    assert excluded == [{"image_id": "image_04", "reason": "unreadable"}]
    dup = {p.record.image_id: p.duplicate_of for p in prepared}
    assert dup == {"image_01": None, "image_02": None, "image_03": "image_01"}
    assert prepared[1].user_mark.present
