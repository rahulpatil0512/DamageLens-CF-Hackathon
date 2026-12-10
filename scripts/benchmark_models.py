"""Pick the Gemini models: latency and agreement of candidate models on N real images.

Standalone (does not need the member's modules). Example (Colab):
  export GEMINI_API_KEY=...
  python scripts/benchmark_models.py --data "/content/drive/MyDrive/BrycLabs Hackathon Data" --n 20 \
      --pass1 gemini-3.5-flash gemini-3.5-flash-lite --verify gemini-3.5-flash-lite --out outputs/bench

Output: per-call CSV + a summary table (p50/p95 latency, parse success, damage_visible agreement with the first
pass-1 model, findings per image, tokens). Image files only; dataset .md files are never read.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import os
import random
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagelens.cfg import load_config                      # noqa: E402
from damagelens.eyes.gemini import CallLog, GeminiEyes       # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def pick_images(data: str, n: int, seed: int) -> list[Path]:
    root = Path(data)
    cases = sorted(d for d in root.iterdir() if d.is_dir())
    random.Random(seed).shuffle(cases)
    out = []
    for c in cases:
        imgs = sorted(p for p in c.iterdir() if p.suffix.lower() in IMG_EXT)
        if imgs:
            out.append(imgs[0])
        if len(out) >= n:
            break
    return out


def to_jpeg(path: Path, max_side: int) -> bytes:
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


def crop_center(jpeg: bytes, box) -> bytes:
    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    x1, y1, x2, y2 = box
    c = im.crop((int(x1 * w), int(y1 * h), max(int(x1 * w) + 8, int(x2 * w)), max(int(y1 * h) + 8, int(y2 * h))))
    b = io.BytesIO()
    c.save(b, "JPEG", quality=90)
    return b.getvalue()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


async def main(a):
    from damagelens.eyes.gemini import box2d_to_norm
    imgs = pick_images(a.data, a.n, a.seed)
    print(f"{len(imgs)} images")
    jpegs = {p: to_jpeg(p, a.max_side) for p in imgs}
    rows, ref = [], {}
    for mi, model in enumerate(a.pass1):
        eyes = GeminiEyes(load_config({"models": {"pass1": model}}))
        log = CallLog()

        async def one(p):
            t = time.perf_counter()
            try:
                r = await eyes.pass1(jpegs[p], log)
                return p, r, int((time.perf_counter() - t) * 1000), None
            except Exception as e:
                return p, None, int((time.perf_counter() - t) * 1000), str(e)[:120]

        res = await asyncio.gather(*[one(p) for p in imgs])
        for p, r, ms, err in res:
            rows.append({"stage": "pass1", "model": model, "image": str(p), "ms": ms, "ok": r is not None,
                         "damage_visible": r.damage_visible if r else None, "n_findings": len(r.findings) if r else None,
                         "error": err})
            if mi == 0 and r is not None:
                ref[p] = r
        tot = log.totals()
        print(f"pass1 {model}: tokens in/out {tot['tokens_in']}/{tot['tokens_out']}")

    for vmodel in a.verify:
        eyes = GeminiEyes(load_config({"models": {"verify": vmodel}}))
        log = CallLog()
        jobs = []
        for p, r in ref.items():
            for f in r.findings[:2]:
                crop = crop_center(jpegs[p], box2d_to_norm(f.box_2d))
                jobs.append((p, crop, list(f.concepts)[:4] + ["shadow_or_reflection", "surface_dirt_or_dust"]))

        async def vone(p, crop, checks):
            t = time.perf_counter()
            try:
                v = await eyes.verify(crop, jpegs[p], checks, 0, log)
                return p, v, int((time.perf_counter() - t) * 1000), None
            except Exception as e:
                return p, None, int((time.perf_counter() - t) * 1000), str(e)[:120]

        for p, v, ms, err in await asyncio.gather(*[vone(*j) for j in jobs]):
            rows.append({"stage": "verify", "model": vmodel, "image": str(p), "ms": ms, "ok": v is not None,
                         "damage_visible": v.damage_visible if v else None, "n_findings": None, "error": err})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with open(out / "benchmark_calls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'stage':7} {'model':32} {'n':>3} {'ok%':>5} {'p50 ms':>7} {'p95 ms':>7} {'agree%':>7} {'find/img':>8}")
    for (stage, model) in dict.fromkeys((r["stage"], r["model"]) for r in rows):
        rs = [r for r in rows if r["stage"] == stage and r["model"] == model]
        ok = [r for r in rs if r["ok"]]
        ms = [r["ms"] for r in ok]
        agree = ""
        if stage == "pass1" and ref:
            same = [r for r in ok if Path(r["image"]) in ref and r["damage_visible"] == ref[Path(r["image"])].damage_visible]
            agree = f"{100 * len(same) / max(1, len(ok)):.0f}"
        fpi = f"{statistics.mean([r['n_findings'] for r in ok]):.2f}" if stage == "pass1" and ok else ""
        print(f"{stage:7} {model:32} {len(rs):>3} {100 * len(ok) / max(1, len(rs)):>5.0f} {pct(ms, .5) or 0:>7} "
              f"{pct(ms, .95) or 0:>7} {agree:>7} {fpi:>8}")
    print(f"\nCSV: {out / 'benchmark_calls.csv'}  (agreement is with the first pass-1 model, not with ground truth)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1536)
    ap.add_argument("--pass1", nargs="+", required=True)
    ap.add_argument("--verify", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/bench")
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY first")
    asyncio.run(main(ap.parse_args()))
