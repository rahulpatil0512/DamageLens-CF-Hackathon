import asyncio

import cv2
import numpy as np
from PIL import Image

from damagelens import builtin as b
from damagelens.cfg import load_config
from damagelens.contracts import SceneInfo, UserMark
from damagelens.eyes.gemini import CheckAnswer, P1Finding, VerifyResponse
from damagelens.pipeline import _builtin_deps, analyze_case_stream
from damagelens.schema import CaseResult

from fakes import FakeEyes


def _photo(tmp_path, name, ring=False, blob=False, crack=True, w=1600, h=1200):
    rng = np.random.default_rng(1)
    a = np.clip(np.full((h, w, 3), 190, np.float32) + rng.normal(0, 8, (h, w, 1)), 0, 255).astype(np.uint8)
    if crack:
        a[300:900, 800:803] = 60
    if ring:   # drawn markup: thick, fully saturated orange-red loop with an empty centre
        cv2.circle(a, (810, 600), 220, (255, 69, 0), 28)
    if blob:   # a red OBJECT: filled and duller
        cv2.ellipse(a, (300, 300), (120, 90), 0, 0, 360, (170, 40, 40), -1)
    p = tmp_path / name
    Image.fromarray(a).save(p, "JPEG", quality=92)
    return str(p)


def test_prepare_quality_gate(tmp_path):
    pr = b.prepare_image(_photo(tmp_path, "a.jpg"), "c", "a")
    assert pr.record.width == 1600 and pr.api_jpeg[:2] == b"\xff\xd8"
    assert pr.quality.hard_fail is False
    assert b.pre_check(pr.quality).status in ("PASS", "PASS_WITH_WARNING")
    blurry = cv2.GaussianBlur(pr.record.rgb, (51, 51), 0)
    p2 = tmp_path / "blur.jpg"
    Image.fromarray(blurry).save(p2)
    q2 = b.prepare_image(str(p2), "c", "b").quality
    assert q2.sharpness < pr.quality.sharpness


def test_user_mark_ring_vs_red_object(tmp_path):
    ring = b.prepare_image(_photo(tmp_path, "r.jpg", ring=True), "c", "r").user_mark
    assert ring.present and ring.bbox_norm[0] < 0.5 < ring.bbox_norm[2]
    blob = b.prepare_image(_photo(tmp_path, "o.jpg", blob=True), "c", "o").user_mark
    assert blob.present is False


def test_post_gate_relevance():
    q = b.Quality(0.8, 0.9, 1.0, 0.9, False, [], [])
    irrelevant = SceneInfo(False, None, None, "unknown", [], 0.0)
    assert b.post_check(q, irrelevant, UserMark(False)).status == "BLOCK"
    assert b.post_check(q, irrelevant, UserMark(True, (0.1, 0.1, 0.2, 0.2))).status != "BLOCK"


def test_mask_and_line_width(tmp_path):
    a = np.full((3000, 2250, 3), 210, np.uint8)
    a[450:2550, 1110:1113] = 60
    mr = b.box_to_mask(a, (0.45, 0.13, 0.55, 0.87))
    m = b.measure(mr, (0.45, 0.13, 0.55, 0.87), 2250, 3000)
    assert m.elongation > 10 and m.width_class in ("hairline", "narrow")
    assert mr.seconds < 1.0


def test_duplicates(tmp_path):
    p = _photo(tmp_path, "a.jpg")
    out, excl = b.prepare_case([p, p], "c")
    assert excl == [] and sum(1 for x in out if x.duplicate_of) == 1


def test_end_to_end_with_builtin_modules(tmp_path):
    paths = [_photo(tmp_path, "image_01.jpg", ring=True)]

    class Eyes(FakeEyes):
        async def verify(self, close, ctx, checks, k, log):
            return VerifyResponse(checks=[CheckAnswer(id=c, answer="yes" if c == "thin_dark_line" else "no")
                                          for c in checks], damage_visible="yes", component="wall",
                                  material="painted_plaster")

    deps = _builtin_deps()
    deps.rarity_model = None          # no torch in CI; the pipeline must work without Eye 1

    async def go():
        return [ev async for ev in analyze_case_stream(paths, "case1", "interactive", cfg=load_config(), deps=deps,
                                                       eyes=Eyes(), out_dir=str(tmp_path / "ov"))]

    evs = asyncio.run(go())
    assert [e["event"] for e in evs] == ["prepared", "preliminary", "final"]
    r = evs[-1]["result"]
    CaseResult.model_validate(r)
    assert r["case_status"] == "damage_found"
    d = r["damages"][0]
    assert d["visual_damage_type"]["value"] == "crack"
    assert d["location"]["inside_user_mark"] is True
    assert d["measurements"]["mask_method"] in ("grabcut", "box")
    assert d["evidence"]["overlay_file"] and d["evidence"]["overlay_file"].endswith(".jpg")
    assert r["images"][0]["user_mark"]["present"] is True
    assert any("Rarity map" in l for l in r["limitations"])
