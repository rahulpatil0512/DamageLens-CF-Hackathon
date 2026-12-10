"""Stub pipeline with the same interface and event format as the lead's ``damagelens.pipeline``.

It runs the **real** member code (Phase A ``prepare_case``, ``gate.pre_check``, Eye 1 rarity, GrabCut masks,
measurements and overlays) so all those timings are real, and fakes only the Gemini part: after
``DAMAGELENS_STUB_DELAY`` seconds (default 2) it yields a *preliminary* event built from
``samples/sample_stub.json``, and after the same delay again the *final* event.

Import pattern used by the UI and the batch runner::

    try:
        from damagelens.pipeline import analyze_case, analyze_case_stream
    except ImportError:
        from damagelens.pipeline_stub import analyze_case, analyze_case_stream

Environment: ``DAMAGELENS_STUB_DELAY`` (seconds), ``DAMAGELENS_STUB_RARITY=0`` (skip Eye 1, e.g. offline),
``DAMAGELENS_OVERLAY_DIR`` (where overlays are written; the batch runner sets it).
Extra, optional event key: ``final["overviews"] = {image_id: path}`` (one overview per photo).
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, AsyncIterator

from damagelens.contracts import GateDecision, Prepared
from damagelens.gate import advice_for, pre_check
from damagelens.masks import box_to_mask, measure
from damagelens.prep import prepare_case
from damagelens.settings import REPO_ROOT, overlay_dir
from damagelens.timing import ms_since
from damagelens.viz import render_case_overlays

log = logging.getLogger("damagelens.pipeline_stub")

PIPELINE_VERSION = "0.4.0-stub"
_rarity_failed = False


def _delay() -> float:
    return float(os.environ.get("DAMAGELENS_STUB_DELAY", "2.0"))


def _load_sample() -> dict:
    path = Path(os.environ.get("DAMAGELENS_SAMPLE_JSON", REPO_ROOT / "samples" / "sample_stub.json"))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        log.warning("sample JSON not found at %s; using an empty result", path)
        return {"schema_version": "2.0", "images": [], "damages": [], "case_summary": {}, "limitations": [],
                "retake_advice": [], "run": {}}


def _quality_dict(p: Prepared) -> dict:
    q = p.quality
    return {"sharpness": round(q.sharpness, 2), "exposure": round(q.exposure, 2),
            "resolution": round(q.resolution, 2), "overall": round(q.overall, 2)}


def _image_entry(p: Prepared, gate: GateDecision, scene: dict | None) -> dict:
    r = p.record
    return {
        "image_id": r.image_id,
        "file": {"format": r.file_format, "width": r.width, "height": r.height, "capture_time": r.capture_time},
        "quality": _quality_dict(p),
        "gate": {"status": gate.status, "reasons": gate.reasons},
        "image_score": round(p.quality.overall, 2),
        "scene": copy.deepcopy(scene) if scene else None,
        "user_mark": {"present": p.user_mark.present,
                      "bbox_norm": list(p.user_mark.bbox_norm) if p.user_mark.bbox_norm else None},
        "faces_blurred": p.faces_blurred,
        "duplicate_of": p.duplicate_of,
    }


def _rarity_for(images: list[Prepared]) -> tuple[dict[str, Any], int | None]:
    """Run Eye 1 on each image (real model). Returns ({image_id: RarityResult}, ms) or ({}, None) if unavailable."""
    global _rarity_failed
    if os.environ.get("DAMAGELENS_STUB_RARITY", "1") == "0" or _rarity_failed or not images:
        return {}, None
    t0 = time.perf_counter()
    try:
        from damagelens.eyes.rarity import get_rarity_model

        model = get_rarity_model()
        return {p.record.image_id: model.run(p.rgb_safe) for p in images}, ms_since(t0)
    except Exception as exc:
        _rarity_failed = True
        log.warning("rarity model unavailable in stub (%s); continuing without Eye 1", exc)
        return {}, None


def _build_result(case_id: str, stage: str, prepared: list[Prepared], gates: dict[str, GateDecision],
                  excluded: list[dict], usable: list[Prepared], timings: dict[str, Any]) -> dict:
    res = _load_sample()
    sample_scene = (res.get("images") or [{}])[0].get("scene")
    res["case_id"] = case_id
    res["stage"] = stage
    res["images"] = [_image_entry(p, gates[p.record.image_id], sample_scene) for p in prepared]
    target = next((p for p in usable if p.duplicate_of is None), usable[0] if usable else None)
    if target is None:
        res["damages"] = []
        res["case_status"] = "insufficient_evidence"
        res["damage_present"] = "unknown"
        res["case_summary"] = {"text": "No usable photo in this case.", "damage_count": 0, "images_used": 0}
    else:
        tid = target.record.image_id
        for d in res.get("damages", []):
            d.setdefault("location", {}).setdefault("best_view", {})["image_id"] = tid
            ev = d.setdefault("evidence", {})
            ev["source_images"] = [{"image_id": tid, "weight": 1.0}]
            ev["overlay_file"] = f"{case_id}_{d.get('damage_id', 'd')}.jpg"
        res.setdefault("case_summary", {})["images_used"] = len(usable)
    codes = [r for p in prepared for r in gates[p.record.image_id].reasons
             if gates[p.record.image_id].status == "BLOCK"] + ["unreadable"] * len(excluded)
    res["retake_advice"] = advice_for(codes)
    if excluded:
        res.setdefault("limitations", []).append(f"{len(excluded)} file(s) could not be opened")
    if stage == "preliminary":
        res.setdefault("limitations", []).insert(0, "Preliminary result: not yet verified")
    run = res.setdefault("run", {})
    run["pipeline_version"] = PIPELINE_VERSION
    run["models"] = {"pass1": "stub", "verify": "stub"}
    run["timings_ms"] = dict(timings)
    run["api_calls"] = 0
    run["cost_eur_est"] = 0.0
    return res


async def analyze_case_stream(image_paths: list[str], case_id: str, mode: str = "interactive") -> AsyncIterator[dict]:
    """Async generator yielding ``prepared`` -> (``blocked`` | ``preliminary`` -> ``final``) events."""
    t0 = time.perf_counter()
    prepared, excluded = await asyncio.to_thread(prepare_case, list(image_paths), case_id)
    timings: dict[str, Any] = {"prepare": ms_since(t0)}
    gates = {p.record.image_id: pre_check(p.quality) for p in prepared}
    yield {"event": "prepared", "case_id": case_id,
           "images": [{"image_id": p.record.image_id, "quality": _quality_dict(p),
                       "gate": {"status": gates[p.record.image_id].status, "reasons": gates[p.record.image_id].reasons},
                       "timings_ms": dict(p.timings_ms)}
                      for p in prepared]
                     + [{"image_id": e["image_id"], "quality": None, "gate": {"status": "BLOCK", "reasons": ["unreadable"]}}
                        for e in excluded],
           "elapsed_ms": ms_since(t0)}

    usable = [p for p in prepared if gates[p.record.image_id].status != "BLOCK"]
    if not usable:
        codes = [r for g in gates.values() for r in g.reasons] + ["unreadable"] * len(excluded)
        if mode == "interactive":
            yield {"event": "blocked", "case_id": case_id, "retake_advice": advice_for(codes or ["unreadable"]),
                   "elapsed_ms": ms_since(t0)}
            return
        if prepared:  # batch: degraded mode, analyse the blocked photos anyway
            log.info("case %s: all photos blocked (%s); continuing in degraded mode", case_id, sorted(set(codes)))
            usable = list(prepared)

    # --- "pass 1" (fake Gemini) in parallel with Eye 1 (real) ---
    t1 = time.perf_counter()
    rarity_task = asyncio.create_task(asyncio.to_thread(_rarity_for, usable))
    await asyncio.sleep(_delay())
    timings["pass1"] = ms_since(t1)
    timings["total"] = ms_since(t0)
    prelim = _build_result(case_id, "preliminary", prepared, gates, excluded, usable, timings)
    yield {"event": "preliminary", "result": prelim, "elapsed_ms": ms_since(t0)}

    # --- "verification" (fake) in parallel with masks + measurements (real) ---
    t2 = time.perf_counter()
    final = _build_result(case_id, "final", prepared, gates, excluded, usable, timings)
    by_id = {p.record.image_id: p for p in prepared}

    def masks_and_measure() -> dict:
        tm = time.perf_counter()
        out = {}
        for d in final["damages"]:
            bv = d["location"]["best_view"]
            p = by_id.get(bv.get("image_id"))
            if p is None or not bv.get("bbox_norm"):
                continue
            box = tuple(bv["bbox_norm"])
            mres = box_to_mask(p.rgb_safe, box)
            m = measure(mres, box, p.record.width, p.record.height)
            d["measurements"] = {**d.get("measurements", {}), "area_share_image": m.area_share_image,
                                 "elongation": m.elongation, "region_count": m.region_count,
                                 "width_class": m.width_class, "mask_method": mres.method}
            out[d["damage_id"]] = mres
        timings["masks"] = ms_since(tm)
        return out

    masks_task = asyncio.create_task(asyncio.to_thread(masks_and_measure))
    await asyncio.sleep(_delay())
    masks = await masks_task
    rarity_res, rarity_ms = await rarity_task
    timings["rarity"] = rarity_ms
    for d in final["damages"]:
        rr = rarity_res.get(d["location"]["best_view"]["image_id"])
        if rr is not None:
            d.setdefault("evidence", {})["rarity_support"] = rr.support(tuple(d["location"]["best_view"]["bbox_norm"])) >= 0.2
    timings["verify"] = ms_since(t2)

    t3 = time.perf_counter()
    overviews: dict[str, str] = {}
    overlays = await asyncio.to_thread(render_case_overlays, prepared, final, masks, str(overlay_dir()),
                                       overview_out=overviews)
    timings["overlays"] = ms_since(t3)
    timings["features"] = 0
    timings["total"] = ms_since(t0)
    final["run"]["timings_ms"] = dict(timings)
    yield {"event": "final", "result": final, "overlays": overlays, "overviews": overviews, "elapsed_ms": ms_since(t0)}


async def analyze_case(image_paths: list[str], case_id: str, mode: str = "batch") -> dict:
    """Run the whole (stub) pipeline and return the final schema-v2 dict."""
    final: dict | None = None
    blocked: dict | None = None
    async for ev in analyze_case_stream(image_paths, case_id, mode=mode):
        if ev["event"] == "final":
            final = ev["result"]
        elif ev["event"] == "blocked":
            blocked = ev
    if final is not None:
        return final
    res = _build_result(case_id, "final", [], {}, [], [], {"total": (blocked or {}).get("elapsed_ms", 0)})
    res["retake_advice"] = (blocked or {}).get("retake_advice", advice_for(["unreadable"]))
    return res
