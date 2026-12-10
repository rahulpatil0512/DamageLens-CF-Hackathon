"""Gate tests: one per code, plus the two acceptance checks (blurry blocks, white wall passes)."""
from __future__ import annotations

import pytest

import synth
from conftest import make_record
from damagelens.contracts import Quality, SceneInfo, UserMark
from damagelens.gate import ADVICE, GENERAL_TIP, advice_for, post_check, pre_check
from damagelens.prep.quality import assess_quality


def Q(hard=False, warnings=(), fails=()):
    return Quality(0.8, 0.9, 1.0, 0.9, hard, list(warnings), list(fails))


def S(relevant=True, parts=("wall",), occ=0.05):
    return SceneInfo(relevant, True, "bathroom", "close_up", list(parts), occ)


def test_pre_check_pass_warn_block():
    assert pre_check(Q()).status == "PASS" and pre_check(Q()).retake_advice == []
    w = pre_check(Q(warnings=["dark"]))
    assert w.status == "PASS_WITH_WARNING" and w.reasons == ["dark"]
    assert w.retake_advice == [ADVICE["dark"], GENERAL_TIP]
    b = pre_check(Q(True, ["blurry", "dark"], ["blurry"]))
    assert b.status == "BLOCK" and b.reasons[0] == "blurry" and "dark" in b.reasons


@pytest.mark.parametrize("code", ["blurry", "dark", "bright", "glare", "low_resolution"])
def test_pre_check_each_quality_code(code):
    d = pre_check(Q(warnings=[code]))
    assert d.status == "PASS_WITH_WARNING" and ADVICE[code] in d.retake_advice
    d = pre_check(Q(True, [code], [code]))
    assert d.status == "BLOCK" and d.reasons == [code]


def test_post_check_scene_codes():
    assert post_check(Q(), S(), UserMark(False)).status == "PASS"
    nr = post_check(Q(), S(relevant=False, parts=()), UserMark(False))
    assert nr.status == "BLOCK" and "not_relevant" in nr.reasons and ADVICE["not_relevant"] in nr.retake_advice
    marked = post_check(Q(), S(relevant=False), UserMark(True, (0.1, 0.1, 0.5, 0.5), "circle"))
    assert marked.status == "PASS"                     # a user mark rescues relevance
    occ_hard = post_check(Q(), S(occ=0.8), UserMark(False))
    assert occ_hard.status == "BLOCK" and occ_hard.reasons == ["occluded"]
    occ_soft = post_check(Q(), S(occ=0.5), UserMark(False))
    assert occ_soft.status == "PASS_WITH_WARNING" and occ_soft.reasons == ["occluded"]
    nb = post_check(Q(), S(parts=()), UserMark(False))
    assert nb.status == "PASS_WITH_WARNING" and nb.reasons == ["no_building_part"]
    keeps_block = post_check(Q(True, ["blurry"], ["blurry"]), S(), UserMark(False))
    assert keeps_block.status == "BLOCK" and keeps_block.reasons == ["blurry"]


def test_advice_for_unreadable_and_dedup():
    assert advice_for(["unreadable"]) == [ADVICE["unreadable"], GENERAL_TIP]
    assert advice_for(["bright", "glare"]) == [ADVICE["bright"], GENERAL_TIP]
    assert advice_for([]) == []


def test_acceptance_blurry_blocks_white_wall_passes():
    assert pre_check(assess_quality(make_record(synth.blurry(synth.scene())))).status == "BLOCK"
    assert pre_check(assess_quality(make_record(synth.white_wall_with_crack()))).status == "PASS"
