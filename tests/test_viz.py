"""Overlay rendering for samples/sample_stub.json (the stub/dev sample)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

import synth
from damagelens.contracts import RarityResult
from damagelens.masks import box_to_mask
from damagelens.prep import prepare_image
from damagelens.viz import damage_label, render_case_overlays, render_rarity

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "sample_stub.json"


def test_render_case_overlays_for_sample(tmp_path):
    src = synth.save_jpeg(synth.white_wall_with_crack(900, 1200), tmp_path / "image_01.jpg")
    prep = prepare_image(src, "1xd79xr")
    result = json.loads(SAMPLE.read_text())
    ghost = copy.deepcopy(result["damages"][0])
    ghost["damage_id"] = "d9"
    ghost["location"]["best_view"]["image_id"] = "missing_image"
    result["damages"].append(ghost)
    box = tuple(result["damages"][0]["location"]["best_view"]["bbox_norm"])
    overviews: dict[str, str] = {}
    paths = render_case_overlays([prep], result, {"d1": box_to_mask(prep.rgb_safe, box)}, str(tmp_path / "ov"),
                                 overview_out=overviews)
    assert set(paths) == {"d1"} and Path(paths["d1"]).name == "1xd79xr_d1.jpg"
    assert Path(paths["d1"]).name == result["damages"][0]["evidence"]["overlay_file"]
    img = Image.open(paths["d1"])
    assert max(img.size) == 1200          # never upscaled beyond the source (long side 1280 cap)
    assert set(overviews) == {"image_01"} and Path(overviews["image_01"]).is_file()
    assert damage_label(result["damages"][0]) == "d1 · biological growth · wall · 3/3"


def test_render_rarity():
    rgb = synth.scene(600, 800)
    grid = np.zeros((24, 32), np.float32)
    grid[4:8, 20:26] = 1
    im = render_rarity(rgb, RarityResult(grid, [(20 / 32, 4 / 24, 26 / 32, 8 / 24)], 0.1))
    assert isinstance(im, Image.Image) and im.size == (800, 600)
    arr = np.asarray(im)
    assert not np.array_equal(arr[150, 600], arr[500, 100])   # hot vs cold region coloured differently
