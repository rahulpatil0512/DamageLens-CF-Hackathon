"""Stub pipeline: event order, real Phase A timings, blocked/degraded behaviour, rarity hook."""
from __future__ import annotations

import asyncio

import pytest

import synth
from damagelens import pipeline_stub
from damagelens.pipeline_stub import analyze_case, analyze_case_stream
from damagelens.prep.io import list_case_images


async def _collect(paths, case_id, mode="interactive"):
    return [ev async for ev in analyze_case_stream(paths, case_id, mode=mode)]


@pytest.fixture(autouse=True)
def _overlay_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DAMAGELENS_OVERLAY_DIR", str(tmp_path / "overlays"))


def test_analyze_case_stream_three_events(case_dir):
    events = asyncio.run(_collect(list_case_images(str(case_dir)), "case_abc"))
    assert [e["event"] for e in events] == ["prepared", "preliminary", "final"]
    prep, pre, fin = events
    assert prep["elapsed_ms"] <= pre["elapsed_ms"] <= fin["elapsed_ms"]
    assert {i["image_id"] for i in prep["images"]} == {"image_01", "image_02", "image_03", "image_04"}
    assert pre["result"]["stage"] == "preliminary" and fin["result"]["stage"] == "final"
    res = fin["result"]
    assert res["case_id"] == "case_abc" and res["run"]["timings_ms"]["prepare"] > 0
    assert [i["image_id"] for i in res["images"]] == ["image_01", "image_02", "image_03"]
    assert res["images"][2]["duplicate_of"] == "image_01" and res["images"][1]["user_mark"]["present"]
    assert res["damages"][0]["location"]["best_view"]["image_id"] == "image_01"
    assert res["damages"][0]["measurements"]["mask_method"] in ("grabcut", "box")
    assert set(fin["overlays"]) == {"d1"} and set(fin["overviews"]) == {"image_01", "image_02", "image_03"}
    assert any("could not be opened" in s for s in res["retake_advice"])


def test_analyze_case_blocked_interactive_and_degraded_batch(tmp_path):
    d = tmp_path / "blurry_case"
    d.mkdir()
    synth.save_jpeg(synth.blurry(synth.scene()), d / "a.jpg")
    paths = list_case_images(str(d))
    events = asyncio.run(_collect(paths, "blurry_case", "interactive"))
    assert [e["event"] for e in events] == ["prepared", "blocked"]
    assert any("steady" in s for s in events[1]["retake_advice"])
    res = asyncio.run(analyze_case(paths, "blurry_case", mode="batch"))
    assert res["stage"] == "final" and res["images"][0]["gate"]["status"] == "BLOCK"
    assert res["retake_advice"]


def test_analyze_case_empty_and_unreadable(tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"nope")
    res = asyncio.run(analyze_case([str(tmp_path / "x.jpg")], "bad", mode="batch"))
    assert res["case_status"] == "insufficient_evidence" and res["damages"] == []
    res = asyncio.run(analyze_case([], "empty", mode="batch"))
    assert res["case_status"] == "insufficient_evidence"


def test_stub_uses_rarity_when_available(case_dir, monkeypatch):
    torch = pytest.importorskip("torch")
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    from damagelens.eyes import rarity

    torch.manual_seed(0)
    tiny = rarity.RarityModel(model=Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, num_register_tokens=4)),
        device="cpu")
    monkeypatch.setenv("DAMAGELENS_STUB_RARITY", "1")
    monkeypatch.setattr(pipeline_stub, "_rarity_failed", False)
    monkeypatch.setattr(rarity, "_singleton", tiny)
    res = asyncio.run(analyze_case(list_case_images(str(case_dir)), "case_abc"))
    assert res["run"]["timings_ms"]["rarity"] is not None
    assert isinstance(res["damages"][0]["evidence"]["rarity_support"], bool)
