"""Run the full pipeline on one case and print the stream of events + final JSON + timings.

  python scripts/run_case.py "/path/to/case_folder"                # all images in the folder (no .md files)
  python scripts/run_case.py img1.jpg img2.jpg --case-id test1 --mode interactive --out outputs/single
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="a case folder or image files")
    ap.add_argument("--case-id", default=None)
    ap.add_argument("--mode", default="batch", choices=["batch", "interactive"])
    ap.add_argument("--out", default="outputs/single")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY first")
    paths = []
    for x in a.inputs:
        p = Path(x)
        if p.is_dir():
            paths += [str(q) for q in sorted(p.iterdir()) if q.suffix.lower() in IMG_EXT]
        else:
            paths.append(str(p))
    case_id = a.case_id or (Path(a.inputs[0]).name if Path(a.inputs[0]).is_dir() else Path(a.inputs[0]).stem)
    from damagelens.pipeline import analyze_case_stream

    async def go():
        final = None
        async for ev in analyze_case_stream(paths, case_id, a.mode, out_dir=a.out):
            print(f"[{ev['elapsed_ms']:>6} ms] {ev['event']}")
            if "result" in ev:
                final = ev["result"]
            if ev.get("error"):
                print(ev["error"])
        return final

    res = asyncio.run(go())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out = Path(a.out) / f"{case_id}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("case_status", "damage_present", "case_summary")}, indent=2))
    print("timings_ms:", res["run"]["timings_ms"], "| api calls:", res["run"]["api_calls"])
    print("written", out)


if __name__ == "__main__":
    main()
