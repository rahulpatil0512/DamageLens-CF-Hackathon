"""Test doubles that follow contracts.py exactly: fake member modules (Phase A/B) and a fake Gemini."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from damagelens.contracts import (GateDecision, ImageRecord, MaskResult, Measurements, Prepared, Quality,
                                  RarityResult, UserMark)
from damagelens.eyes.gemini import (AnyDamageResponse, CheckAnswer, P1Finding, P1Scene, Pass1Response,
                                    VerifyResponse)
from damagelens.pipeline import Deps


def write_image(path, w=640, h=480, crack=True, seed=None):
    """Plain wall with a dark vertical line. seed: a different texture/layout per photo (not a near-duplicate)."""
    if seed is None:
        a = np.full((h, w, 3), 200, np.uint8)
    else:
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:h, 0:w]
        f = 2 + seed % 7
        base = 150 + 50 * np.sin(xx / w * f * np.pi + seed) * np.cos(yy / h * (f + 1) * np.pi)
        a = np.clip(base[..., None] + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    if crack:
        x0 = 300 if seed is None else 120 + (seed * 37) % (w - 240)
        a[100:380, x0:x0 + 4] = 40
    Image.fromarray(a).save(path, "JPEG")
    return str(path)


def _jpeg(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=85)
    return b.getvalue()


def fake_prepare_case(paths, case_id, quality=0.8, hard_fail=False):
    out = []
    for i, p in enumerate(paths):
        a = np.asarray(Image.open(p).convert("RGB"))
        rec = ImageRecord(case_id, f"image_{i:02d}", p, a, a.shape[1], a.shape[0], "jpeg", None, f"sha{i}", f"{i:016x}")
        q = Quality(quality, quality, 1.0, quality, hard_fail, [], ["blurry"] if hard_fail else [])
        out.append(Prepared(rec, q, UserMark(False), 0, a, _jpeg(a), None, {"load": 1}))
    return out, []


def fake_pre_check(q):
    if q.hard_fail:
        return GateDecision("BLOCK", ["blurry"], ["Hold the phone steady."])
    return GateDecision("PASS", [], [])


def fake_post_check(q, scene, mark):
    if not scene.relevant and not mark.present:
        return GateDecision("BLOCK", ["not_relevant"], ["Please photograph the damaged part of the building."])
    return fake_pre_check(q)


def fake_crop(rgb, box, pad=0.15, max_side=1024, min_side_px=256):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    crop = rgb[int(y1 * h):max(int(y1 * h) + 2, int(y2 * h)), int(x1 * w):max(int(x1 * w) + 2, int(x2 * w))]
    return _jpeg(crop)


class FakeRarity:
    def run(self, rgb):
        g = np.random.default_rng(0).uniform(0, 0.1, (10, 14)).astype(np.float32)
        g[2:8, 6] = 1.0          # vertical line in the middle, like the synthetic crack
        return RarityResult(g, [(0.42, 0.2, 0.5, 0.8)], 0.01)


def fake_box_to_mask(rgb, box):
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), bool)
    m[100:380, 300:304] = True
    return MaskResult(m, 1.0, "fake", 0.001)


def fake_measure(mres, box, w, h):
    return Measurements(float(mres.mask.mean()), 0.2, 70.0, 1, "hairline")


def fake_overlays(prepared, result, masks, out_dir):
    return {d["damage_id"]: f"{out_dir}/{d['damage_id']}.jpg" for d in result["damages"]}


def make_deps(**kw) -> Deps:
    d = dict(prepare_case=fake_prepare_case, pre_check=fake_pre_check, post_check=fake_post_check,
             crop_to_jpeg=fake_crop, rarity_model=lambda: FakeRarity(), box_to_mask=fake_box_to_mask,
             measure=fake_measure, render_overlays=fake_overlays, embed_crop=lambda rgb, box: np.ones(8))
    d.update(kw)
    return Deps(**d)


@dataclass
class FakeEyes:
    findings: list = field(default_factory=lambda: [P1Finding(
        box_2d=[200, 460, 800, 490], concepts=["thin_dark_line"], component="wall", material="painted_plaster",
        observation="thin dark vertical line in the paint", confidence="high")])
    verify_yes: bool = True
    any_damage_answer: str = "no"
    relevant: bool = True
    fail_pass1: bool = False
    calls: list = field(default_factory=list)

    async def pass1(self, jpeg, log):
        self.calls.append("pass1")
        if self.fail_pass1:
            raise RuntimeError("api down")
        return Pass1Response(scene=P1Scene(relevant=self.relevant, indoor=True, room_type="living_room",
                                           framing="medium", building_parts_visible=["wall"], occluded_fraction=0.0),
                             damage_visible="yes" if self.findings else "no", findings=list(self.findings))

    async def verify(self, close, ctx, checks, k, log):
        self.calls.append(f"verify{k}")
        ans = [CheckAnswer(id=c, answer=("yes" if (self.verify_yes and c in ("thin_dark_line", "rust")) else "no"))
               for c in checks]
        return VerifyResponse(checks=ans, damage_visible="yes" if self.verify_yes else "no",
                              component="wall", material="painted_plaster")

    async def any_damage(self, jpeg, k, log):
        self.calls.append(f"any{k}")
        return AnyDamageResponse(damage_visible=self.any_damage_answer)
