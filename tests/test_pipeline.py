import asyncio

import numpy as np

from damagelens.cfg import load_config
from damagelens.eyes.gemini import P1Finding
from damagelens.pipeline import analyze_case, analyze_case_stream
from damagelens.schema import CaseResult

from fakes import FakeEyes, make_deps, write_image, fake_prepare_case


def run(coro):
    return asyncio.run(coro)


async def collect(paths, case_id, mode, **kw):
    return [ev async for ev in analyze_case_stream(paths, case_id, mode, **kw)]


def test_damage_found_stream_order_and_schema(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    evs = run(collect([p], "c1", "interactive", cfg=load_config(), deps=make_deps(), eyes=FakeEyes(),
                      out_dir=str(tmp_path)))
    assert [e["event"] for e in evs] == ["prepared", "preliminary", "final"]
    pre, fin = evs[1]["result"], evs[2]["result"]
    CaseResult.model_validate(pre)
    CaseResult.model_validate(fin)
    assert pre["stage"] == "preliminary" and fin["stage"] == "final"
    assert fin["case_status"] == "damage_found" and fin["damage_present"] == "yes"
    d = fin["damages"][0]
    assert d["visual_damage_type"]["value"] == "crack"
    assert {"value": "walls_ceiling", "status": "inferred"} in d["claim_categories"]
    assert d["visible_concepts"][0]["agreement"] in ("2/2", "3/3")     # quorum early stop may skip the 3rd
    assert d["measurements"]["width_class"] == "hairline"
    assert d["evidence"]["rarity_support"] is True
    assert d["evidence"]["overlay_file"].endswith("d1.jpg")
    assert d["uncertainty"]["level"] == "low"
    assert fin["run"]["timings_ms"]["total"] >= 0
    assert fin["verification"]["kept"] == 1


def test_hallucination_rejected_then_no_damage(tmp_path):
    p = write_image(tmp_path / "a.jpg", crack=False)
    eyes = FakeEyes(verify_yes=False, any_damage_answer="no")
    res = run(analyze_case([p], "c2", cfg=load_config(), deps=make_deps(), eyes=eyes))
    CaseResult.model_validate(res)
    assert res["damages"] == []
    assert res["verification"]["rejected"][0]["reason"].startswith("damage not confirmed")
    assert res["case_status"] == "no_damage_visible" and res["damage_present"] == "no"
    assert res["verification"]["any_damage_check"] == "0/3"


def test_no_findings_uses_speculative_any_damage(tmp_path):
    p = write_image(tmp_path / "a.jpg", crack=False)
    eyes = FakeEyes(findings=[], any_damage_answer="unclear")
    res = run(analyze_case([p], "c3", cfg=load_config(), deps=make_deps(), eyes=eyes))
    assert res["case_status"] == "insufficient_evidence"     # "unclear" never proves absence
    assert any(c.startswith("any") for c in eyes.calls)


def test_multi_image_merge(tmp_path):
    ps = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    res = run(analyze_case(ps, "c4", cfg=load_config(), deps=make_deps(), eyes=FakeEyes()))
    assert len(res["damages"]) == 1
    assert len(res["damages"][0]["evidence"]["source_images"]) == 2
    w = [s["weight"] for s in res["damages"][0]["evidence"]["source_images"]]
    assert abs(sum(w) - 1) < 1e-6


def test_no_embedding_keeps_separate(tmp_path):
    ps = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    res = run(analyze_case(ps, "c5", cfg=load_config(), deps=make_deps(embed_crop=None), eyes=FakeEyes()))
    assert len(res["damages"]) == 2


def test_api_failure_still_valid_json(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    res = run(analyze_case([p], "c6", cfg=load_config(), deps=make_deps(), eyes=FakeEyes(fail_pass1=True)))
    CaseResult.model_validate(res)
    assert res["case_status"] == "insufficient_evidence"
    assert any("unavailable" in l for l in res["limitations"])


def test_interactive_blocked_and_batch_degraded(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    deps = make_deps(prepare_case=lambda paths, cid: fake_prepare_case(paths, cid, quality=0.1, hard_fail=True))
    evs = run(collect([p], "c7", "interactive", cfg=load_config(), deps=deps, eyes=FakeEyes()))
    assert evs[-1]["event"] == "blocked" and evs[-1]["retake_advice"]
    res = run(analyze_case([p], "c7", "batch", cfg=load_config(), deps=deps, eyes=FakeEyes()))
    CaseResult.model_validate(res)
    assert res["images"][0]["gate"]["degraded"] is True
    assert res["case_status"] == "damage_found"          # a weak photo may still prove damage


def test_not_relevant_interactive_blocked(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    evs = run(collect([p], "c8", "interactive", cfg=load_config(), deps=make_deps(), eyes=FakeEyes(relevant=False)))
    assert evs[-1]["event"] == "blocked"


def test_unverified_when_verify_fails(tmp_path):
    p = write_image(tmp_path / "a.jpg")

    class BrokenVerify(FakeEyes):
        async def verify(self, *a, **k):
            raise RuntimeError("timeout")

    res = run(analyze_case([p], "c9", cfg=load_config(), deps=make_deps(), eyes=BrokenVerify()))
    CaseResult.model_validate(res)
    assert res["case_status"] == "insufficient_evidence"
    assert res["damages"] and res["damages"][0]["verified"] is False
    assert res["verification"]["status"] == "unavailable"


def test_parallel_verification_calls(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    two = [P1Finding(box_2d=[200, 460, 800, 490], concepts=["thin_dark_line"], component="wall",
                     material="painted_plaster", observation="line", confidence="high"),
           P1Finding(box_2d=[100, 100, 200, 200], concepts=["rust"], component="pipe",
                     material="metal_steel", observation="rust", confidence="medium")]
    eyes = FakeEyes(findings=two)
    cfg = load_config()
    cfg["verification"]["early_stop"] = False
    res = run(analyze_case([p], "c10", cfg=cfg, deps=make_deps(), eyes=eyes))
    assert sum(1 for c in eyes.calls if c.startswith("verify")) == 6
    types = {d["visual_damage_type"]["value"] for d in res["damages"]}
    assert types == {"crack", "corrosion"}


# ----------------------------------------------------------------------------- v0.5: grouping, status, early stop
class GroupingEyes(FakeEyes):
    def __init__(self, groups, **kw):
        super().__init__(**kw)
        self.groups = groups

    async def group(self, photos, lines, log):
        from damagelens.eyes.gemini import GroupResponse
        self.calls.append(f"group:{len(photos)}")
        return GroupResponse(groups=self.groups)


def test_visual_grouping_merges_across_photos(tmp_path):
    ps = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    eyes = GroupingEyes([[1, 2]])
    res = run(analyze_case(ps, "g1", cfg=load_config(), deps=make_deps(embed_crop=None), eyes=eyes))
    assert res["verification"]["grouping"] == "visual_grouping"
    assert len(res["damages"]) == 1
    d = res["damages"][0]
    assert len(d["location"]["views"]) == 2 and len(d["evidence"]["source_images"]) == 2
    assert any("confirmed independently in 2 photos" in r for r in d["uncertainty"]["reasons"])
    assert "group:2" in eyes.calls


def test_visual_grouping_keeps_separate_over_embeddings(tmp_path):
    ps = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    res = run(analyze_case(ps, "g2", cfg=load_config(), deps=make_deps(), eyes=GroupingEyes([[1], [2]])))
    assert len(res["damages"]) == 2           # the embedding fallback would have merged them


def test_grouping_failure_falls_back_to_embeddings(tmp_path):
    ps = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]

    class Broken(FakeEyes):
        async def group(self, *a, **k):
            raise RuntimeError("timeout")

    res = run(analyze_case(ps, "g3", cfg=load_config(), deps=make_deps(), eyes=Broken()))
    assert res["verification"]["grouping"] == "embedding" and len(res["damages"]) == 1


def test_same_photo_overlap_merges_without_model(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    two = [P1Finding(box_2d=[200, 460, 800, 490], concepts=["thin_dark_line"], component="wall",
                     material="painted_plaster", observation="line", confidence="high"),
           P1Finding(box_2d=[210, 455, 790, 495], concepts=["thin_dark_line"], component="wall",
                     material="painted_plaster", observation="same line", confidence="high")]
    res = run(analyze_case([p], "g4", cfg=load_config(), deps=make_deps(), eyes=FakeEyes(findings=two)))
    assert len(res["damages"]) == 1 and len(res["damages"][0]["location"]["views"]) == 2


def test_no_damage_needs_every_photo_usable(tmp_path):
    ps = [write_image(tmp_path / "a.jpg", crack=False), write_image(tmp_path / "b.jpg", crack=False)]

    def prep(paths, cid):
        out, ex = fake_prepare_case(paths, cid)
        out[1].quality.hard_fail = True          # second photo is unusable
        return out, ex

    res = run(analyze_case(ps, "g5", cfg=load_config(), deps=make_deps(prepare_case=prep),
                           eyes=FakeEyes(findings=[], any_damage_answer="no")))
    assert res["case_status"] == "insufficient_evidence"
    assert any("cannot be confirmed" in l for l in res["limitations"])
    assert res["retake_advice"]


def test_insufficient_evidence_gets_advice(tmp_path):
    p = write_image(tmp_path / "a.jpg", crack=False)
    res = run(analyze_case([p], "g6", cfg=load_config(), deps=make_deps(),
                           eyes=FakeEyes(verify_yes=False, any_damage_answer="yes")))
    assert res["case_status"] == "insufficient_evidence" and res["retake_advice"]
    assert any("whole-photo check" in l for l in res["limitations"])


def test_soft_blocked_photo_is_analysed_in_degraded_mode(tmp_path):
    """A blurry photo next to a good one still counts as evidence of damage (never of absence)."""
    ps = [write_image(tmp_path / "a.jpg", seed=1), write_image(tmp_path / "b.jpg", seed=2)]

    def prep(paths, cid):
        out, ex = fake_prepare_case(paths, cid)
        out[1].quality.hard_fail = True
        out[1].quality.fail_reasons = ["blurry"]
        out[1].quality.warnings = ["blurry"]
        return out, ex

    res = run(analyze_case(ps, "g7", cfg=load_config(), deps=make_deps(prepare_case=prep), eyes=FakeEyes()))
    assert res["case_status"] == "damage_found"
    assert res["verification"]["pass1_findings"] == 2                   # both photos were analysed
    assert any("degraded mode" in l for l in res["limitations"])
    cfg = load_config()
    cfg["gate"]["analyse_soft_blocked"] = False
    res2 = run(analyze_case(ps, "g8", cfg=cfg, deps=make_deps(prepare_case=prep), eyes=FakeEyes()))
    assert res2["verification"]["pass1_findings"] == 1


class RescueEyes(FakeEyes):
    """Main-pass findings are rejected by the checks; findings from zoomed rescue crops are confirmed."""
    def __init__(self, n_photos, **kw):
        super().__init__(**kw)
        self.n_photos, self.p1 = n_photos, 0

    async def pass1(self, jpeg, log):
        self.p1 += 1
        return await super().pass1(jpeg, log)

    async def verify(self, close, ctx, checks, k, log):
        self.verify_yes = self.p1 > self.n_photos          # only after the rescue pass-1 calls
        return await super().verify(close, ctx, checks, k, log)


def test_rescue_off_by_default(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    res = run(analyze_case([p], "r0", cfg=load_config(), deps=make_deps(),
                           eyes=RescueEyes(1, any_damage_answer="yes")))
    assert res["case_status"] == "insufficient_evidence" and res["verification"]["rescue"] is None


def test_rescue_finds_damage_with_rarity_hotspots(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    cfg = load_config()
    cfg["rescue"]["enabled"] = True
    eyes = RescueEyes(1, any_damage_answer="yes")
    res = run(analyze_case([p], "r1", cfg=cfg, deps=make_deps(), eyes=eyes))
    info = res["verification"]["rescue"]
    assert info["photos"] == 1 and info["regions"] == 1 and info["findings"] == 1 and info["kept"] == 1
    assert res["case_status"] == "damage_found"
    d = res["damages"][0]
    assert any("rarity-map hotspot" in r for r in d["uncertainty"]["reasons"])
    x1, y1, x2, y2 = d["location"]["best_view"]["bbox_norm"]      # mapped back into the zoom region
    assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    assert any("rarity-map hotspots" in l for l in res["limitations"])


def test_rescue_not_run_when_whole_photo_check_says_no(tmp_path):
    p = write_image(tmp_path / "a.jpg")
    cfg = load_config()
    cfg["rescue"]["enabled"] = True
    res = run(analyze_case([p], "r2", cfg=cfg, deps=make_deps(), eyes=RescueEyes(1, any_damage_answer="no")))
    assert res["verification"]["rescue"] is None and res["case_status"] == "no_damage_visible"


def test_zoom_region_bounds():
    from damagelens.pipeline import _zoom_region
    for box in [(0.0, 0.0, 0.05, 0.05), (0.95, 0.9, 1.0, 1.0), (0.4, 0.4, 0.6, 0.6), (0.0, 0.0, 1.0, 1.0)]:
        x1, y1, x2, y2 = _zoom_region(box, 0.3, 0.35)
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and x2 - x1 >= 0.3 - 1e-9 and y2 - y1 >= 0.3 - 1e-9
