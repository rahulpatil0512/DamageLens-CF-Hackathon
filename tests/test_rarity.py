"""Eye 1 tests with a randomly initialised DINOv2-with-registers (no download)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import synth
from damagelens.eyes import rarity
from damagelens.eyes.rarity import RarityModel, get_rarity_model, grid_size, hotspots_from_grid, rarity_grid


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    torch.manual_seed(0)
    cfg = Dinov2WithRegistersConfig(hidden_size=96, num_hidden_layers=3, num_attention_heads=4, intermediate_size=192,
                                    num_register_tokens=4, patch_size=14, image_size=518)
    return RarityModel(model=Dinov2WithRegistersModel(cfg), device="cpu")


def test_pick_device():
    assert rarity.pick_device("cpu") == "cpu"
    assert rarity.pick_device() in ("cuda", "mps", "cpu")


def test_grid_size_multiples_of_14():
    assert grid_size(3024, 4032) == (24, 32)
    assert grid_size(4032, 3024) == (32, 24)
    assert grid_size(500, 500) == (32, 32)


def test_rarity_grid_and_hotspots_on_synthetic_features():
    gh, gw, d = 12, 16, 32
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.05, (gh, gw, d)) + 1.0          # all patches alike
    base[3:5, 10:13] += rng.normal(0, 1, (2, 3, d)) * 5      # one odd region
    g = rarity_grid(base.reshape(-1, d), gh, gw)
    assert g.shape == (gh, gw) and g.dtype == np.float32
    assert np.unravel_index(g.argmax(), g.shape)[0] in (3, 4)
    hs = hotspots_from_grid(g)
    x1, y1, x2, y2 = hs[0]
    assert x1 <= 10 / gw and x2 >= 13 / gw and y1 <= 3 / gh and y2 >= 5 / gh
    assert hotspots_from_grid(np.zeros((4, 4), np.float32)) == []


def test_rarity_model_run_hotspot_on_odd_square(tiny_model):
    img, box = synth.odd_square(600, 800)
    res = tiny_model.run(img)
    assert res.grid.shape == (24, 32) and len(res.hotspots) >= 1 and res.seconds > 0
    hx1, hy1, hx2, hy2 = res.hotspots[0]
    cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
    assert box[0] - 0.05 <= cx <= box[2] + 0.05 and box[1] - 0.05 <= cy <= box[3] + 0.05
    assert res.support(box) > 0.3


def test_get_rarity_model_is_singleton(monkeypatch, tiny_model):
    calls = []

    def fake_init(self, *a, **k):
        calls.append(1)

    monkeypatch.setattr(rarity, "_singleton", None)
    monkeypatch.setattr(rarity, "_singleton_error", None)   # an earlier offline load failure must not leak in
    monkeypatch.setattr(RarityModel, "__init__", fake_init)
    a, b = get_rarity_model(), get_rarity_model()
    assert a is b and len(calls) == 1
