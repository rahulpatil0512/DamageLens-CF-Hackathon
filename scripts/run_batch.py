"""Batch runner for the dataset hand-in: one JSON per case, parallel, resumable, never crashes on a bad case.

    python scripts/run_batch.py --data "/content/drive/MyDrive/BrycLabs Hackathon Data" --out outputs/run1 \\
           --limit 0 --concurrency 8 [--cases case_list.txt] [--sample 300 --seed 42]

* A case is a direct sub-folder of ``--data``; images come from ``list_case_images`` (``.md`` files are ignored,
  and folder names are never passed to any model: the case ID is only used as an identifier).
* Resumable: cases whose ``<out>/json/<case_id>.json`` exists are skipped; JSON files are written atomically,
  so an interrupted run never leaves a half-written file.
* Outputs: ``json/<case_id>.json``, ``overlays/``, ``timings.csv`` (rebuilt from all JSONs at the end, so it also
  covers earlier runs), ``errors.csv`` (appended as errors happen).
* ``--sample N --seed S``: random sample of N cases, stratified by number of photos per case (1, 2, 3, 4+) so
  single- and multi-photo cases keep their share; uses only image counts, never labels or ``.md`` files.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from damagelens.prep.io import list_case_images  # noqa: E402

log = logging.getLogger("damagelens.batch")
STAGE_ORDER = ["prepare", "pass1", "rarity", "verify", "masks", "overlays", "features"]


def _pipeline():
    try:
        if os.environ.get("DAMAGELENS_PIPELINE") == "stub":
            raise ImportError("stub requested")
        from damagelens.pipeline import analyze_case  # type: ignore
        return analyze_case, "pipeline"
    except ImportError:
        from damagelens.pipeline_stub import analyze_case
        return analyze_case, "stub"


def discover_cases(data: Path) -> list[str]:
    """Direct, non-hidden sub-folders of ``data``, sorted."""
    return sorted(p.name for p in data.iterdir() if p.is_dir() and not p.name.startswith("."))


def read_case_list(path: Path) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _bucket(n: int) -> str:
    return str(n) if n < 4 else "4+"


def stratified_sample(cases: list[str], counts: dict[str, int], n: int, seed: int) -> list[str]:
    """``n`` cases, proportional per image-count bucket (largest remainder), random within each bucket."""
    if n >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for c in cases:
        groups.setdefault(_bucket(counts.get(c, 0)), []).append(c)
    quotas = {b: n * len(g) / len(cases) for b, g in groups.items()}
    alloc = {b: int(q) for b, q in quotas.items()}
    for b in sorted(quotas, key=lambda b: quotas[b] - alloc[b], reverse=True)[: n - sum(alloc.values())]:
        alloc[b] += 1
    picked: list[str] = []
    for b in sorted(groups):
        picked += rng.sample(sorted(groups[b]), min(alloc[b], len(groups[b])))
    rng.shuffle(picked)
    return picked


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _append_error(path: Path, case_id: str, exc: BaseException) -> None:
    new = not path.exists()
    tail = " | ".join(ln.strip() for ln in traceback.format_exception(exc)[-3:] if ln.strip())
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["case_id", "error", "traceback_tail"])
        w.writerow([case_id, f"{type(exc).__name__}: {exc}"[:500], tail[-1500:]])


def rebuild_timings(out: Path, data: Path) -> list[dict]:
    """Rewrite ``timings.csv`` from every JSON in ``out/json``; returns the rows."""
    rows, keys = [], set()
    for jp in sorted((out / "json").glob("*.json")):
        try:
            res = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        t = dict((res.get("run") or {}).get("timings_ms") or {})
        case_id = res.get("case_id") or jp.stem
        case_dir = data / case_id
        n_images = len(list_case_images(str(case_dir))) if case_dir.is_dir() else len(res.get("images") or [])
        gates = Counter((img.get("gate") or {}).get("status", "?") for img in res.get("images") or [])
        rows.append({"case_id": case_id, "n_images": n_images, "timings": t, "status": res.get("case_status"),
                     "gates": gates})
        keys |= {k for k in t if k != "total"}
    cols = [k for k in STAGE_ORDER if k in keys] + sorted(keys - set(STAGE_ORDER))
    with open(out / "timings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "n_images", *cols, "total", "status"])
        for r in rows:
            w.writerow([r["case_id"], r["n_images"], *[r["timings"].get(k, "") for k in cols],
                        r["timings"].get("total", ""), r["status"]])
    return rows


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = (len(s) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


async def run(args: argparse.Namespace) -> dict:
    data, out = Path(args.data), Path(args.out)
    (out / "json").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    os.environ["DAMAGELENS_OVERLAY_DIR"] = str(out / "overlays")
    analyze_case, which = _pipeline()

    cases = discover_cases(data)
    if args.cases:
        wanted = read_case_list(Path(args.cases))
        missing = [c for c in wanted if c not in set(cases)]
        if missing:
            log.warning("%d listed cases not found in --data (e.g. %s)", len(missing), missing[:3])
        cases = [c for c in wanted if c not in set(missing)]
    if args.sample:
        counts = {c: len(list_case_images(str(data / c))) for c in cases}
        cases = stratified_sample(cases, counts, args.sample, args.seed)
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]
    todo = [c for c in cases if not (out / "json" / f"{c}.json").exists()]
    print(f"[batch] pipeline={which} selected={len(cases)} already_done={len(cases) - len(todo)} to_run={len(todo)} "
          f"concurrency={args.concurrency}", flush=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    done, failed = [], []

    async def one(case_id: str) -> None:
        async with sem:
            try:
                paths = await asyncio.to_thread(list_case_images, str(data / case_id))
                res = await asyncio.wait_for(analyze_case(paths, case_id, mode="batch"), timeout=args.timeout)
                await asyncio.to_thread(_write_json_atomic, out / "json" / f"{case_id}.json", res)
                done.append(case_id)
            except Exception as exc:  # never crash the run on one case
                failed.append(case_id)
                _append_error(out / "errors.csv", case_id, exc)

    t0 = time.perf_counter()
    tasks = [asyncio.create_task(one(c)) for c in todo]
    try:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(tasks), unit="case", disable=args.quiet)
        except ImportError:  # pragma: no cover
            bar = None
        for fut in asyncio.as_completed(tasks):
            await fut
            if bar is not None:
                bar.update(1)
        if bar is not None:
            bar.close()
    finally:
        for t in tasks:
            t.cancel()
        rows = rebuild_timings(out, data)

    totals = [float(r["timings"]["total"]) for r in rows if isinstance(r["timings"].get("total"), (int, float))]
    status = Counter(r["status"] for r in rows)
    gates = sum((r["gates"] for r in rows), Counter())
    summary = {"ran": len(done), "errors": len(failed), "json_total": len(rows), "wall_s": round(time.perf_counter() - t0, 1),
               "p50_ms": round(_pct(totals, 0.50)), "p95_ms": round(_pct(totals, 0.95)),
               "status": dict(status), "image_gates": dict(gates)}
    print(f"[batch] cases done this run: {summary['ran']} (errors: {summary['errors']}) · JSONs in {out}/json: "
          f"{summary['json_total']} · wall {summary['wall_s']} s")
    print(f"[batch] total ms per case: p50 {summary['p50_ms']} · p95 {summary['p95_ms']}")
    print(f"[batch] case status: {dict(status)} · image gate: {dict(gates)}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="dataset folder; each direct sub-folder is one case")
    ap.add_argument("--out", required=True, help="output folder, e.g. outputs/run1")
    ap.add_argument("--limit", type=int, default=0, help="max cases (0 = all)")
    ap.add_argument("--concurrency", type=int, default=8, help="cases in flight at once")
    ap.add_argument("--cases", help="text file with one case_id per line")
    ap.add_argument("--sample", type=int, default=0, help="stratified random sample of N cases")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per case before it is logged as an error")
    ap.add_argument("--quiet", action="store_true", help="no progress bar")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    main()
