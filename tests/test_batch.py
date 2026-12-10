"""Batch runner: 10 synthetic cases with the stub, resume after interruption, errors logged, sampling."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

import synth

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_batch.py"


@pytest.fixture(scope="module")
def batch():
    spec = importlib.util.spec_from_file_location("run_batch", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    for i in range(10):
        d = data / f"case{i:02d}"
        d.mkdir(parents=True)
        for j in range(1 + i % 3):
            synth.save_jpeg(synth.scene(480, 640, seed=i * 10 + j), d / f"image_{j:02d}.jpg", quality=80)
        (d / "damage_evaluation.md").write_text("evaluation only")
    (data / ".hidden").mkdir()
    return data


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_batch_runs_and_resumes(batch, dataset, tmp_path):
    out = tmp_path / "out"
    args = ["--data", str(dataset), "--out", str(out), "--concurrency", "4", "--quiet"]
    first = batch.main(args + ["--limit", "4"])                    # "interrupted" after 4 cases
    assert first["ran"] == 4 and first["errors"] == 0
    second = batch.main(args)                                       # resume: only the 6 remaining cases run
    assert second["ran"] == 6 and second["json_total"] == 10
    rows = _rows(out / "timings.csv")
    assert len(rows) == 10 and {"case_id", "n_images", "prepare", "total", "status"} <= set(rows[0])
    assert {r["n_images"] for r in rows} == {"1", "2", "3"}
    assert list((out / "overlays").glob("*.jpg"))
    assert batch.main(args)["ran"] == 0                             # nothing left to do


def test_batch_logs_errors_without_crashing(batch, dataset, tmp_path, monkeypatch):
    from damagelens import pipeline_stub

    real = pipeline_stub.analyze_case

    async def flaky(paths, case_id, mode="batch"):
        if case_id == "case03":
            raise RuntimeError("boom")
        return await real(paths, case_id, mode)

    monkeypatch.setattr(batch, "_pipeline", lambda: (flaky, "stub"))
    out = tmp_path / "out2"
    s = batch.main(["--data", str(dataset), "--out", str(out), "--quiet"])
    assert s["ran"] == 9 and s["errors"] == 1
    err = _rows(out / "errors.csv")
    assert err[0]["case_id"] == "case03" and "boom" in err[0]["error"]
    assert not (out / "json" / "case03.json").exists()             # retried on the next run


def test_batch_case_list_and_discovery(batch, dataset, tmp_path):
    assert batch.discover_cases(dataset) == [f"case{i:02d}" for i in range(10)]   # hidden folder skipped
    lst = tmp_path / "cases.txt"
    lst.write_text("# comment\ncase07\n\ncase02\nnot_a_case\n")
    assert batch.read_case_list(lst) == ["case07", "case02", "not_a_case"]
    out = tmp_path / "out3"
    s = batch.main(["--data", str(dataset), "--out", str(out), "--cases", str(lst), "--quiet"])
    assert s["ran"] == 2 and sorted(p.stem for p in (out / "json").glob("*.json")) == ["case02", "case07"]
    s = batch.main(["--data", str(dataset), "--out", str(tmp_path / "out4"), "--sample", "4", "--seed", "1", "--quiet"])
    assert s["ran"] == 4


def test_stratified_sample(batch):
    cases = [f"c{i}" for i in range(100)]
    counts = {c: (1 if i < 60 else 2 if i < 90 else 5) for i, c in enumerate(cases)}
    s = batch.stratified_sample(cases, counts, 20, seed=42)
    assert len(s) == 20 and len(set(s)) == 20
    by = {b: sum(1 for c in s if batch._bucket(counts[c]) == b) for b in ("1", "2", "4+")}
    assert by == {"1": 12, "2": 6, "4+": 2}
    assert s == batch.stratified_sample(cases, counts, 20, seed=42)  # reproducible
