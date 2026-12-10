"""End to end, offline: dataset discovery (nested layout) -> run_dataset.py (real pipeline, fake Gemini) ->
every evaluation command. Guards the exact commands the notebook runs."""
from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fakes import FakeEyes, write_image

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "BrycLabs Hackathon Dataset - Evaluation"
    for i, (group, n) in enumerate([("water", 1), ("water", 2), ("cracks", 3), ("cracks", 1)]):
        d = root / group / f"case_{i}"
        d.mkdir(parents=True)
        for j in range(n):
            write_image(d / f"image_{j + 1:02d}.jpg", crack=(i != 3), seed=10 * i + j)
        (d / "damage_evaluation.md").write_text("Schadensart: Riss in der Wand (crack), Wasserschaden")
    (root / ".hidden").mkdir()
    return root


def test_discovery_nested_and_sampling(dataset):
    from damagelens.dataset import discover_cases, stratified_sample
    cases = discover_cases(dataset)
    assert [c for c, _ in cases] == ["cracks__case_2", "cracks__case_3", "water__case_0", "water__case_1"]
    assert len(stratified_sample(cases, 2, 1)) == 2


def test_run_dataset_and_all_eval_commands(dataset, tmp_path, monkeypatch):
    import damagelens.pipeline as pl
    monkeypatch.setattr(pl, "_EYES", FakeEyes())
    rd = _load(REPO / "scripts" / "run_dataset.py", "run_dataset")
    out = tmp_path / "out"
    args = ["--data", str(dataset), "--out", str(out), "--concurrency", "2", "--allow-no-key"]
    s1 = asyncio.run(rd.main(rd.parse_args(args + ["--limit", "2", "--stage-local",
                                                   "--stage-dir", str(tmp_path / "stage")])))
    assert s1["cases_run"] == 2 and "error" not in s1["status_counts"]
    s2 = asyncio.run(rd.main(rd.parse_args(args)))                     # resume: only the 2 remaining cases
    assert s2["cases_run"] == 2
    files = sorted(p.name for p in (out / "json").glob("*.json"))
    assert files == ["cracks__case_2.json", "cracks__case_3.json", "water__case_0.json", "water__case_1.json"]
    from damagelens.schema import CaseResult
    for f in (out / "json").glob("*.json"):
        r = json.loads(f.read_text())
        CaseResult.model_validate(r)
        for im in r["images"]:
            if im.get("overlay_file"):
                assert (out / "overlays" / im["overlay_file"]).is_file()
    with open(out / "timings.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(int(r["total"]) > 0 for r in rows)

    ev = [sys.executable, str(REPO / "eval" / "evaluate.py")]
    env = {"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"}

    def run(*a):
        p = subprocess.run(ev + [str(x) for x in a], capture_output=True, text=True, env=env, cwd=REPO)
        assert p.returncode == 0, p.stderr[-2000:]
        return p.stdout

    assert "damages per case" in run("summary", out)
    assert "total" in run("latency", out)
    notes_out = run("notes", out, dataset)
    assert "4/4" in notes_out or "notes found: 4" in notes_out or "4 cases" in notes_out, notes_out
    run("review-sheet", out, dataset, "--n", "4")
    sheet = out / "eval" / "review_sheet.csv"
    with open(sheet, newline="") as f:
        assert len(list(csv.DictReader(f))) == 4
    (tmp_path / "ids.txt").write_text("water__case_1\ncracks__case_2\n")
    run("perturb", dataset, tmp_path / "pert", "--cases", tmp_path / "ids.txt", "--kinds", "blur", "--run-dir", out)
    assert len(list((tmp_path / "pert" / "blur" / "water__case_1").glob("*.jpg"))) == 2
    assert not list((tmp_path / "pert").rglob("*.md"))                  # the notes are never copied
    out_b = tmp_path / "out_blur"
    asyncio.run(rd.main(rd.parse_args(["--data", str(tmp_path / "pert" / "blur"), "--out", str(out_b),
                                       "--concurrency", "2", "--allow-no-key"])))
    assert "status" in run("stability", out, out_b)
