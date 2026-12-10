"""Gradio app: builds, and the handler streams status updates ending in a downloadable JSON."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

import synth

APP = Path(__file__).resolve().parents[1] / "app" / "gradio_app.py"


@pytest.fixture(scope="module")
def app_mod():
    spec = importlib.util.spec_from_file_location("gradio_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_app(app_mod):
    import gradio as gr

    assert isinstance(app_mod.build_app(), gr.Blocks)
    assert "Verified result" in app_mod.status_html("final")
    assert "Final 6.1 s" in app_mod.timeline_html({"final": 6100}, {"prepare": 300, "pass1": 2900, "rarity": 400})


def test_run_case_streams_statuses_and_json(app_mod, tmp_path, monkeypatch):
    monkeypatch.setenv("DAMAGELENS_OVERLAY_DIR", str(tmp_path / "ov"))
    monkeypatch.setattr(app_mod, "OUT_DIR", tmp_path / "ui")
    paths = [synth.save_jpeg(synth.scene(seed=s), tmp_path / f"p{s}.jpg") for s in (1, 2)]

    async def collect():
        return [u async for u in app_mod.run_case(paths, "ui_case")]

    updates = asyncio.run(collect())
    statuses = [u[0] for u in updates]
    assert "Checking photos" in statuses[0] and "Preliminary" in statuses[-2] and "Verified result" in statuses[-1]
    final = updates[-1]
    assert "d1" in final[3] and len(final[4]) >= 1                      # cards + gallery
    assert json.loads(Path(final[7]).read_text())["case_id"] == "ui_case"


def test_example_cases(app_mod):
    ex = app_mod.example_cases()
    assert ex and all(paths and not any(p.endswith(".md") for p in paths) for _, paths in ex.values())


def test_run_case_without_files(app_mod):
    async def collect():
        return [u async for u in app_mod.run_case([], "")]

    (update,) = asyncio.run(collect())
    assert "Ready" in update[0]


def test_run_case_with_real_pipeline_and_fake_gemini(app_mod, tmp_path, monkeypatch):
    """The production path: real pipeline (member Phase A + lead pipeline), Gemini replaced by the offline fake."""
    import damagelens.pipeline as pl
    from fakes import FakeEyes, write_image

    monkeypatch.setattr(pl, "_EYES", FakeEyes())
    monkeypatch.setattr(app_mod, "analyze_case_stream", pl.analyze_case_stream)
    monkeypatch.setattr(app_mod, "PIPELINE", "pipeline")
    monkeypatch.setattr(app_mod, "OUT_DIR", tmp_path / "ui")
    paths = [str(write_image(tmp_path / "a.jpg")), str(write_image(tmp_path / "b.jpg", crack=False))]

    async def collect():
        return [u async for u in app_mod.run_case(paths, "real case/1")]

    updates = asyncio.run(collect())
    status, timing, table, cards, gallery, advice, raw, download = updates[-1]
    assert "Verified result" in status and "Damage found" in status
    assert raw["case_status"] == "damage_found" and raw["case_id"] == "real_case_1"
    assert "crack" in cards.lower() and gallery and all(Path(p).is_file() for p, _ in gallery)
    assert json.loads(Path(download).read_text())["stage"] == "final"
    assert "Final" in timing and any("Preliminary" in u[0] for u in updates)
