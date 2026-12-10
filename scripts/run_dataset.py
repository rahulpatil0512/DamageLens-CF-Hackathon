"""Run DamageLens on many cases: one JSON per case. Parallel, resumable, never stops on one bad case.

  python scripts/run_dataset.py --data "/content/drive/MyDrive/BrycLabs Hackathon Dataset - Evaluation" --out outputs/run1
  python scripts/run_dataset.py --data ... --out ... --sample 30 --seed 42      # stratified random sample of 30 cases
  python scripts/run_dataset.py --data ... --out ... --cases case_list.txt      # explicit list (one case_id per line)
  python scripts/run_dataset.py --data ... --out ... --limit 100 --concurrency 8
  python scripts/run_dataset.py --data ... --out ... --sample 15 --seed 7 --concurrency 1 --stage-local
        -> the LATENCY run: one case at a time (= one user uploading), photos copied to local disk first
           (an upload arrives in memory, not from Google Drive), so the timings are the real per-case latency.

A case is any folder that directly contains image files (see damagelens/dataset.py), so nested layouts work too.
Writes:  OUT/json/<case_id>.json  OUT/overlays/  OUT/timings.csv  OUT/errors.csv  OUT/cases.csv  OUT/run_info.json
Only image files are passed to the pipeline; the dataset's damage_evaluation.md files are never read here.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TIMING_FIELDS = ["case_id", "n_images", "status", "damages", "pass1_findings", "grouping_method", "api_calls",
                 "tokens_in", "tokens_out", "prepare", "gate", "pass1_and_rarity", "rarity_max", "preliminary_at",
                 "verify_and_masks", "grouping", "any_damage_check", "features_and_merge", "overlays", "total"]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def select_cases(a) -> list[tuple[str, Path]]:
    from damagelens.dataset import discover_cases, stratified_sample
    cases = discover_cases(a.data, flat=a.flat)
    if a.cases:
        wanted = [l.strip() for l in open(a.cases, encoding="utf-8") if l.strip() and not l.startswith("#")]
        by_id = dict(cases)
        cases = [(c, by_id[c]) for c in wanted if c in by_id]
    if a.sample:
        cases = stratified_sample(cases, a.sample, a.seed)
    if a.limit:
        cases = cases[: a.limit]
    return cases


async def main(a) -> dict:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("GEMINI_API_KEY") and not a.allow_no_key:
        sys.exit("Set GEMINI_API_KEY first")
    from damagelens.dataset import case_images
    from damagelens.pipeline import analyze_case, warmup

    out = Path(a.out)
    (out / "json").mkdir(parents=True, exist_ok=True)
    ov_dir = Path(a.overlays_dir) if a.overlays_dir else out / "overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    cases = select_cases(a)
    with open(out / "cases.csv", "w", newline="", encoding="utf-8") as f:     # case_id -> folder (for evaluation)
        w = csv.writer(f)
        w.writerow(["case_id", "folder", "n_images"])
        for cid, folder in cases:
            w.writerow([cid, str(folder), len(case_images(folder)) if folder.is_dir() else 1])
    todo = [(c, f) for c, f in cases if not (out / "json" / f"{c}.json").exists()]
    print(f"cases: {len(cases)} selected, {len(cases) - len(todo)} already done, {len(todo)} to run")

    def images_of(folder: Path) -> list[str]:
        return case_images(folder) if folder.is_dir() else [str(folder)]

    if a.stage_local and todo:                    # copy only the images (never the notes) to local disk
        t0 = time.perf_counter()
        stage, staged = Path(a.stage_dir), []
        for cid, folder in todo:
            dst = stage / cid
            dst.mkdir(parents=True, exist_ok=True)
            for img in images_of(folder):
                tgt = dst / Path(img).name
                if not tgt.exists():
                    shutil.copy2(img, tgt)
            staged.append((cid, dst))
        todo = staged
        print(f"staged {len(todo)} cases to {stage} in {time.perf_counter() - t0:.1f}s (not counted in latency)")
    info = warmup()
    print("warmup:", info)

    timings_path, errors_path = out / "timings.csv", out / "errors.csv"
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, a.concurrency))
    done, t_start = 0, time.perf_counter()
    totals, statuses = [], Counter()

    async def append_csv(path: Path, row: dict, fields: list[str]):
        async with lock:
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)

    async def run_one(cid: str, folder: Path):
        nonlocal done
        async with sem:
            imgs = images_of(folder)
            try:
                if not imgs:
                    raise ValueError("no image files in folder")
                res = await asyncio.wait_for(analyze_case(imgs, cid, "batch", out_dir=str(ov_dir)), timeout=a.timeout)
                if res is None:
                    raise RuntimeError("pipeline returned no result")
                await asyncio.to_thread(write_json_atomic, out / "json" / f"{cid}.json", res)
                tm = res["run"]["timings_ms"]
                row = {"case_id": cid, "n_images": len(imgs), "status": res["case_status"],
                       "damages": len(res["damages"]), "api_calls": res["run"]["api_calls"],
                       "tokens_in": res["run"]["tokens_in"], "tokens_out": res["run"]["tokens_out"], **tm,
                       "pass1_findings": res["verification"]["pass1_findings"],
                       "grouping_method": res["verification"].get("grouping")}
                await append_csv(timings_path, row, TIMING_FIELDS)
                totals.append(tm.get("total", 0))
                statuses[res["case_status"]] += 1
            except Exception as e:
                await append_csv(errors_path, {"case_id": cid, "error": f"{type(e).__name__}: {e}"[:400],
                                               "trace": traceback.format_exc(limit=3)[-600:]},
                                 ["case_id", "error", "trace"])
                statuses["error"] += 1
            done += 1
            if done % 10 == 0 or done == len(todo):
                el = time.perf_counter() - t_start
                print(f"  {done}/{len(todo)} cases  ({el:.0f}s elapsed, {el / done:.1f}s/case wall)", flush=True)

    await asyncio.gather(*[run_one(c, f) for c, f in todo])
    el = time.perf_counter() - t_start
    summary = {"cases_run": len(todo), "seconds_wall": round(el, 1), "status_counts": dict(statuses),
               "latency_ms_p50": pct(totals, 0.5), "latency_ms_p95": pct(totals, 0.95),
               "latency_note": ("per-case latency as one user sees it" if a.concurrency == 1 else
                                f"{a.concurrency} cases share CPU and API limits: use --concurrency 1 for latency"),
               "concurrency": a.concurrency, "staged_local": bool(a.stage_local), "warmup": info}
    (out / "run_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="stratified random sample of N cases (by photo count)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cases", default=None, help="text file, one case_id per line")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--flat", action="store_true", help="every image directly in --data is its own case")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="cases in parallel; use 1 to measure the latency one user sees")
    ap.add_argument("--timeout", type=float, default=150.0, help="seconds per case before it is logged as an error")
    ap.add_argument("--stage-local", action="store_true", help="copy the selected cases' images to local disk first")
    ap.add_argument("--stage-dir", default="/tmp/damagelens_stage")
    ap.add_argument("--overlays-dir", default=None, help="where evidence images go (default OUT/overlays)")
    ap.add_argument("--allow-no-key", action="store_true", help=argparse.SUPPRESS)   # tests with a fake model
    return ap.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
