"""Shared fixtures. No network: model downloads are disabled, the stub pipeline runs without delays."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DAMAGELENS_NO_DOWNLOAD", "1")
os.environ.setdefault("DAMAGELENS_STUB_DELAY", "0.05")
os.environ.setdefault("DAMAGELENS_STUB_RARITY", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DAMAGELENS_PIPELINE", "stub")        # app + run_batch tests: stub (no API key in tests)

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import synth  # noqa: E402
from damagelens.contracts import ImageRecord  # noqa: E402


def make_record(img: np.ndarray, image_id: str = "img", sha1: str = "x", phash: str = "0" * 16) -> ImageRecord:
    h, w = img.shape[:2]
    return ImageRecord("case", image_id, f"{image_id}.jpg", img, w, h, "jpeg", None, sha1, phash)


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    """A case folder with 2 good photos, 1 near-duplicate, 1 unreadable .jpg, an .md and a .txt file."""
    d = tmp_path / "case_abc"
    d.mkdir()
    scene = synth.scene(900, 1200, seed=7)
    synth.save_jpeg(scene, d / "image_01.jpg", exif_time="2024:01:02 03:04:05")
    synth.save_jpeg(synth.draw_circle_mark(synth.white_wall_with_crack(900, 1200)), d / "image_02.jpg")
    synth.save_jpeg(scene, d / "image_03.jpg", quality=70)                     # near-duplicate of image_01
    (d / "image_04.jpg").write_bytes(b"not a jpeg at all")
    (d / "damage_evaluation.md").write_text("# evaluation only - must never be read")
    (d / "notes.txt").write_text("x")
    (d / "._image_01.jpg").write_bytes(b"\x00\x05\x16\x07")                    # macOS resource fork
    return d
