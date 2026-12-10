"""Benchmark every public member function on a synthetic 12 MP photo; prints a Markdown table (median of N runs).

    python scripts/bench_member.py [--runs 5] [--photo path/to/real_photo.jpg]

If the DINOv2 weights cannot be downloaded, Eye 1 is timed with a randomly initialised network of the same
architecture (identical compute, so identical timing).
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--photo", help="optional real photo instead of the synthetic 12 MP one")
    args = ap.parse_args()

    import json

    import numpy as np
    import torch

    import synth
    from damagelens.contracts import SceneInfo
    from damagelens.gate import post_check, pre_check
    from damagelens.masks import box_to_mask, measure
    from damagelens.prep import prepare_case, prepare_image
    from damagelens.prep.dedup import find_duplicates
    from damagelens.prep.encode import crop_to_jpeg, to_jpeg
    from damagelens.prep.io import load_image
    from damagelens.prep.marks import find_user_mark
    from damagelens.prep.privacy import blur_faces, detector_name
    from damagelens.prep.quality import assess_quality
    from damagelens.viz import render_case_overlays, render_rarity

    tmp = Path(tempfile.mkdtemp())
    if args.photo:
        photo = args.photo
    else:
        img = synth.draw_circle_mark(synth.white_wall_with_crack(3024, 4032))
        photo = synth.save_jpeg(img, tmp / "image_01.jpg", quality=92)
    rows: list[tuple[str, float, str]] = []

    def bench(name: str, fn, note: str = "") -> object:
        out = fn()  # warm-up
        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            out = fn()
            ts.append((time.perf_counter() - t0) * 1000)
        rows.append((name, statistics.median(ts), note))
        return out

    rec = bench("prep.io.load_image", lambda: load_image(photo, "bench"), f"{Path(photo).name}")
    note = f"{rec.width}x{rec.height}"
    q = bench("prep.quality.assess_quality", lambda: assess_quality(rec), note)
    bench("prep.privacy.blur_faces", lambda: blur_faces(rec.rgb), f"detector={detector_name()}")
    bench("prep.marks.find_user_mark", lambda: find_user_mark(rec.rgb))
    bench("prep.dedup.find_duplicates", lambda: find_duplicates([rec, rec, rec]), "3 images")
    bench("prep.encode.to_jpeg", lambda: to_jpeg(rec.rgb, 1536), "-> 1536 px")
    bench("prep.encode.crop_to_jpeg", lambda: crop_to_jpeg(rec.rgb, (0.3, 0.2, 0.6, 0.7)))
    p = bench("prep.prepare_image", lambda: prepare_image(photo, "bench"), "whole Phase A, 1 photo")
    bench("prep.prepare_case", lambda: prepare_case([photo] * 3, "bench"), "3 photos in parallel")
    bench("gate.pre_check", lambda: pre_check(q))
    bench("gate.post_check", lambda: post_check(q, SceneInfo(True, True, None, "close_up", ["wall"], 0.1), p.user_mark))

    from damagelens.eyes.rarity import RarityModel

    try:
        rm = RarityModel()
        rnote = f"{rm.model_name} on {rm.device}"
    except Exception:
        from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

        cfg = Dinov2WithRegistersConfig(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                        intermediate_size=1536, num_register_tokens=4, patch_size=14, image_size=518)
        rm = RarityModel(model=Dinov2WithRegistersModel(cfg))
        rnote = f"same arch, random weights (offline), {rm.device}"
    rr = bench("eyes.rarity.RarityModel.run", lambda: rm.run(p.rgb_safe), rnote)

    box = (0.33, 0.22, 0.55, 0.62)
    mres = bench("masks.box_to_mask", lambda: box_to_mask(p.rgb_safe, box), "grabcut, 1 box")
    bench("masks.measure", lambda: measure(mres, box, rec.width, rec.height))
    sample = json.loads((REPO / "samples" / "sample_stub.json").read_text())
    sample["damages"][0]["location"]["best_view"]["image_id"] = p.record.image_id
    bench("viz.render_case_overlays", lambda: render_case_overlays([p], sample, {"d1": mres}, str(tmp / "ov")),
          "1 damage + 1 overview")
    bench("viz.render_rarity", lambda: render_rarity(p.rgb_safe, rr))

    cpu = f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, torch threads {torch.get_num_threads()}"
    print(f"\nMedian of {args.runs} runs · {cpu} · GPU: {torch.cuda.is_available()}\n")
    print("| function | ms | note |\n|---|---:|---|")
    for name, ms, n in rows:
        print(f"| `{name}` | {ms:.0f} | {n} |")


if __name__ == "__main__":
    main()
