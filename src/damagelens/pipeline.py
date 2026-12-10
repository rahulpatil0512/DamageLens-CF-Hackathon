"""Orchestration: one case (1..n photos) -> streamed events -> validated CaseResult JSON.

Critical path (latency):  prepare (local) -> [pass 1 || rarity] -> preliminary -> [verify || masks || any-damage] -> final
Everything that can run in parallel does. The pipeline never raises to the caller: on any failure it returns
a valid JSON with `insufficient_evidence` and a limitation explaining what failed.

Public API (same as pipeline_stub):
    async analyze_case(image_paths, case_id, mode="batch", **kw) -> dict
    async analyze_case_stream(image_paths, case_id, mode="interactive", **kw) -> async generator of events
"""
from __future__ import annotations

import asyncio
import tempfile
import threading
import time
import traceback
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .cfg import load_config
from .contracts import Prepared, SceneInfo
from .eyes.gemini import CallLog, GeminiEyes, Pass1Response
from .features import FindingFeatures, build_features
from .grouping import build_request, geometry_pairs, resolve_groups
from .merge import embed_findings, image_score, merge_case, summary_text
from .schema import CaseResult
from .taxonomy import load_taxonomy
from .verify import RawFinding, VerifiedFinding, any_damage_check, verify_finding

T = load_taxonomy()

BASE_LIMITATIONS = ["Cause, cost and insurance coverage are not assessed from images"]
GENERIC_ADVICE = "One close-up of the damage and one wider photo showing where it is helps most."
INSUFFICIENT_ADVICE = ("Damage could not be confirmed from these photos. Please add one sharp close-up of the damaged "
                       "spot and one wider photo that shows where it is.")


# ----------------------------------------------------------------------------- dependencies
@dataclass
class Deps:
    prepare_case: Callable            # (paths, case_id) -> list[Prepared] | (list[Prepared], excluded)
    pre_check: Callable               # (Quality) -> GateDecision
    post_check: Callable              # (Quality, SceneInfo, UserMark) -> GateDecision
    crop_to_jpeg: Callable            # (rgb, box, pad, max_side, min_side_px) -> bytes
    rarity_model: Optional[Callable] = None      # () -> object with .run(rgb) -> RarityResult
    box_to_mask: Optional[Callable] = None       # (rgb, box) -> MaskResult
    measure: Optional[Callable] = None           # (MaskResult, box, w, h) -> Measurements
    render_overlays: Optional[Callable] = None   # (prepared, result, masks, out_dir) -> {damage_id: path}
    embed_crop: Optional[Callable] = None        # (rgb, box) -> np.ndarray | None


DEPS_SOURCE = "unset"


def _member_deps() -> Deps:
    from . import prep, gate, masks, viz          # member modules (Phase A/B)
    from .eyes import rarity
    from .prep.encode import crop_to_jpeg
    from .embed import embed_crop
    from .builtin import render_case_overlays          # v0.5 evidence images: one per photo, all damages
    render = render_case_overlays if not getattr(viz, "PER_PHOTO_OVERLAYS", False) else viz.render_case_overlays
    return Deps(prepare_case=prep.prepare_case, pre_check=gate.pre_check, post_check=gate.post_check,
                crop_to_jpeg=crop_to_jpeg, rarity_model=rarity.get_rarity_model, box_to_mask=masks.box_to_mask,
                measure=masks.measure, render_overlays=render, embed_crop=embed_crop)


def _builtin_deps() -> Deps:
    from . import builtin as b
    from .embed import embed_crop
    return Deps(prepare_case=b.prepare_case, pre_check=b.pre_check, post_check=b.post_check,
                crop_to_jpeg=b.crop_to_jpeg, rarity_model=b.get_rarity_model, box_to_mask=b.box_to_mask,
                measure=b.measure, render_overlays=b.render_case_overlays, embed_crop=embed_crop)


def default_deps() -> Deps:
    """Member's Phase A/B modules if present, else the built-in ones (env DAMAGELENS_USE_BUILTIN=1 forces built-in)."""
    global DEPS_SOURCE
    import os
    if os.environ.get("DAMAGELENS_USE_BUILTIN") != "1":
        try:
            d = _member_deps()
            DEPS_SOURCE = "member"
            return d
        except ImportError:
            pass
    DEPS_SOURCE = "builtin"
    return _builtin_deps()


_EYES: Optional[GeminiEyes] = None            # explicit override (tests, harness): used in every event loop
_EYES_BY_LOOP: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def get_eyes(cfg: dict) -> GeminiEyes:
    """One Gemini client per asyncio event loop. The async HTTP client and the semaphore belong to the loop that
    first used them, and a notebook cell, the Gradio server and a batch run each have their own loop."""
    if _EYES is not None:
        return _EYES
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return GeminiEyes(cfg)                       # outside a loop (warm-up check): not cached
    eyes = _EYES_BY_LOOP.get(loop)
    if eyes is None:
        eyes = GeminiEyes(cfg)
        _EYES_BY_LOOP[loop] = eyes
    return eyes


# ----------------------------------------------------------------------------- helpers
class _Clock:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.timings: dict[str, int] = {}

    def elapsed(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)

    def mark(self, key: str, start: float) -> None:
        self.timings[key] = int((time.perf_counter() - start) * 1000)


def _scene_info(p1: Optional[Pass1Response]) -> SceneInfo:
    if p1 is None:
        return SceneInfo(relevant=True, indoor=None, room_type=None, framing="unknown",
                         building_parts_visible=[], occluded_fraction=0.0)
    s = p1.scene
    return SceneInfo(relevant=bool(s.relevant), indoor=s.indoor, room_type=s.room_type, framing=s.framing,
                     building_parts_visible=list(dict.fromkeys(s.building_parts_visible)),
                     occluded_fraction=float(min(1.0, max(0.0, s.occluded_fraction or 0.0))))


def _gate_dict(g, degraded: bool = False) -> dict:
    return {"status": g.status, "reasons": list(g.reasons), "degraded": degraded}


def _image_out(p: Prepared, gate: dict, scene: Optional[SceneInfo], p1: Optional[Pass1Response],
               score: Optional[float]) -> dict:
    r, q = p.record, p.quality
    return {
        "image_id": r.image_id,
        "file": {"format": r.file_format, "width": r.width, "height": r.height, "capture_time": r.capture_time},
        "quality": {"sharpness": round(q.sharpness, 3), "exposure": round(q.exposure, 3),
                    "resolution": round(q.resolution, 3), "overall": round(q.overall, 3), "warnings": list(q.warnings)},
        "gate": gate,
        "image_score": score,
        "scene": {"relevant": scene.relevant if scene and p1 else None, "indoor": scene.indoor if scene else None,
                  "room_type": scene.room_type if scene else None, "framing": scene.framing if scene else "unknown",
                  "building_parts_visible": scene.building_parts_visible if scene else [],
                  "occluded_fraction": round(scene.occluded_fraction, 3) if scene and p1 else None,
                  "scale_reference": p1.scale_reference if p1 else None},
        "user_mark": {"present": bool(p.user_mark.present),
                      "bbox_norm": list(p.user_mark.bbox_norm) if p.user_mark.present and p.user_mark.bbox_norm else None},
        "faces_blurred": int(p.faces_blurred),
        "duplicate_of": p.duplicate_of,
        "damage_visible_pass1": p1.damage_visible if p1 else None,
        "possible_false_alarms": list(p1.possible_false_alarms)[:5] if p1 else [],
    }


def _advice(gates: list) -> list[str]:
    out: list[str] = []
    for g in gates:
        for a in getattr(g, "retake_advice", []) or []:
            if a not in out:
                out.append(a)
    if out and GENERIC_ADVICE not in out:
        out.append(GENERIC_ADVICE)
    return out


def _result(case_id: str, stage: str, status: str, images: list[dict], excluded: list[dict], damages: list[dict],
            verification: dict, limitations: list[str], advice: list[str], clock: _Clock, log: CallLog,
            cfg: dict, mode: str) -> dict:
    present = {"damage_found": "yes", "no_damage_visible": "no"}.get(status, "uncertain")
    if stage == "preliminary":
        present = "yes" if damages else "uncertain"
    used = len([i for i in images if i["duplicate_of"] is None and i["gate"]["status"] != "BLOCK"
                or i["gate"].get("degraded")])
    timings = dict(clock.timings)
    timings["total"] = clock.elapsed()
    tot = log.totals(cfg["models"].get("price_eur_per_1m") or None)
    res = {
        "schema_version": "2.0", "case_id": case_id, "stage": stage, "case_status": status,
        "damage_present": present, "images": images, "images_excluded": excluded, "damages": damages,
        "verification": verification,
        "case_summary": {"text": summary_text(status, damages, used), "damage_count": len(damages), "images_used": used},
        "limitations": list(dict.fromkeys(limitations)), "retake_advice": advice,
        "run": {"pipeline_version": str(cfg.get("pipeline_version", "0")), "taxonomy_version": T.version,
                "models": {"pass1": cfg["models"]["pass1"], "verify": cfg["models"]["verify"]},
                "timings_ms": timings, "api_calls": tot["api_calls"], "tokens_in": tot["tokens_in"],
                "tokens_out": tot["tokens_out"], "cost_eur_est": tot["cost_eur_est"], "mode": mode},
    }
    return CaseResult.model_validate(res).model_dump(mode="json")


def _error_result(case_id: str, msg: str, clock: _Clock, log: CallLog, cfg: dict, mode: str,
                  images: list[dict] | None = None, excluded: list[dict] | None = None) -> dict:
    return _result(case_id, "final", "insufficient_evidence", images or [], excluded or [], [],
                   {"pass1_findings": 0, "kept": 0, "rejected": [], "status": "not_run", "any_damage_check": None},
                   BASE_LIMITATIONS + [msg], [], clock, log, cfg, mode)


# ----------------------------------------------------------------------------- main stream
async def analyze_case_stream(image_paths: list[str], case_id: str, mode: str = "interactive", *,
                              cfg: dict | None = None, deps: Deps | None = None, eyes: Any = None,
                              out_dir: str | None = None):
    cfg = cfg or load_config()
    clock, log = _Clock(), CallLog()
    try:
        deps = deps or default_deps()
        eyes = eyes or get_eyes(cfg)
    except Exception as e:  # missing key / missing module: still answer with valid JSON
        yield {"event": "final", "result": _error_result(case_id, f"pipeline unavailable: {e}", clock, log, cfg, mode),
               "overlays": {}, "elapsed_ms": clock.elapsed()}
        return
    try:
        async for ev in _run(image_paths, case_id, mode, cfg, deps, eyes, out_dir, clock, log):
            yield ev
    except Exception as e:
        tb = traceback.format_exc(limit=3)
        yield {"event": "final", "overlays": {}, "elapsed_ms": clock.elapsed(), "error": tb,
               "result": _error_result(case_id, f"internal error: {type(e).__name__}", clock, log, cfg, mode)}


async def _run(paths, case_id, mode, cfg, deps: Deps, eyes, out_dir, clock: _Clock, log: CallLog):
    vcfg = cfg["verification"]
    # ---------------------------------------------------------------- A: prepare + pre-gate
    t = time.perf_counter()
    prep_out = await asyncio.to_thread(deps.prepare_case, list(paths), case_id)
    prepared, excluded = (prep_out if isinstance(prep_out, tuple) else (prep_out, []))
    excluded = [dict(e) for e in excluded]
    clock.mark("prepare", t)
    t = time.perf_counter()
    pre = {p.record.image_id: deps.pre_check(p.quality) for p in prepared}
    clock.mark("gate", t)
    yield {"event": "prepared", "case_id": case_id, "elapsed_ms": clock.elapsed(),
           "images": [{"image_id": p.record.image_id, "quality": round(p.quality.overall, 3),
                       "gate": pre[p.record.image_id].status, "duplicate_of": p.duplicate_of,
                       "timings_ms": dict(getattr(p, "timings_ms", None) or {})} for p in prepared]}

    if not prepared:
        res = _error_result(case_id, "no readable image in the case", clock, log, cfg, mode, excluded=excluded)
        res["retake_advice"] = ["The file could not be opened; please send a JPG or PNG photo.", GENERIC_ADVICE]
        yield {"event": "blocked" if mode == "interactive" else "final", "case_id": case_id, "result": res,
               "retake_advice": res["retake_advice"], "overlays": {}, "elapsed_ms": clock.elapsed()}
        return

    candidates = [p for p in prepared if p.duplicate_of is None]
    usable = [p for p in candidates if pre[p.record.image_id].status != "BLOCK"]
    degraded: set[str] = set()
    if usable and cfg["gate"].get("analyse_soft_blocked", True):
        # A photo blocked only for quality (blurry / dark / bright / small) may still PROVE damage. It is analysed
        # in degraded mode next to the good photos (higher uncertainty), but it can never support "no damage".
        soft = set(cfg["gate"].get("soft_block_reasons", ["blurry", "dark", "bright", "glare", "low_resolution"]))
        for p in candidates:
            g = pre[p.record.image_id]
            if g.status == "BLOCK" and g.reasons and set(g.reasons) <= soft:
                usable.append(p)
                degraded.add(p.record.image_id)
    if not usable:
        advice = _advice(pre.values())
        if mode == "interactive":
            images = [_image_out(p, _gate_dict(pre[p.record.image_id]), None, None, None) for p in prepared]
            res = _result(case_id, "final", "insufficient_evidence", images, excluded, [],
                          {"pass1_findings": 0, "kept": 0, "rejected": [], "status": "not_run", "any_damage_check": None},
                          BASE_LIMITATIONS + ["All photos failed the quality check"], advice, clock, log, cfg, mode)
            yield {"event": "blocked", "case_id": case_id, "retake_advice": advice, "result": res,
                   "elapsed_ms": clock.elapsed()}
            return
        best = max(candidates, key=lambda p: p.quality.overall)
        usable, degraded = [best], {best.record.image_id}

    # ---------------------------------------------------------------- B+C: pass 1 || rarity  (+ early verify)
    t = time.perf_counter()
    max_f = int(vcfg["max_findings_per_image"])
    vtasks: dict[str, asyncio.Task] = {}          # verification + mask tasks start as soon as THEIR photo's
    mtasks: dict[str, asyncio.Task] = {}          # pass 1 returns (no waiting for the slowest photo)
    early_gate: dict[str, Any] = {}
    by_id = {p.record.image_id: p for p in prepared}

    async def vtask(rf: RawFinding):
        try:
            return await verify_finding(eyes, by_id[rf.image_id].rgb_safe, rf, cfg, deps.crop_to_jpeg, log, case_id)
        except Exception:
            return VerifiedFinding(rf, "unverified", list(rf.concepts), component=rf.component,
                                   material=T.plausible_material(rf.component, rf.material),
                                   reason="verification error")

    async def mtask(rf: RawFinding):
        if deps.box_to_mask is None or deps.measure is None:
            return None, None
        try:
            pp = by_id[rf.image_id]
            mres = await asyncio.to_thread(deps.box_to_mask, pp.rgb_safe, rf.box)
            m = await asyncio.to_thread(deps.measure, mres, rf.box, pp.record.width, pp.record.height)
            return m, mres
        except Exception:
            return None, None

    def start_checks(rf: RawFinding) -> None:
        key = f"{rf.image_id}#{rf.idx}"
        if key not in vtasks:
            vtasks[key] = asyncio.create_task(vtask(rf))
            mtasks[key] = asyncio.create_task(mtask(rf))

    async def p1_task(p: Prepared):
        try:
            r = await eyes.pass1(p.api_jpeg, log)
        except Exception:
            return None
        iid = p.record.image_id
        try:
            g = deps.post_check(p.quality, _scene_info(r), p.user_mark)
            early_gate[iid] = g
            if r.findings and (g.status != "BLOCK" or iid in degraded):
                for i, f in enumerate(r.findings[:max_f]):
                    start_checks(RawFinding.from_pass1(iid, i, f))
        except Exception:
            pass
        return r

    async def rarity_task(p: Prepared):
        if deps.rarity_model is None:
            return None
        try:
            model = await asyncio.to_thread(deps.rarity_model)
            return await asyncio.to_thread(model.run, p.rgb_safe)
        except Exception:
            return None

    try:
        p1_list, rar_list = await asyncio.gather(asyncio.gather(*[p1_task(p) for p in usable]),
                                                 asyncio.gather(*[rarity_task(p) for p in usable]))
        clock.mark("pass1_and_rarity", t)
        clock.timings["rarity_max"] = max([int(r.seconds * 1000) for r in rar_list if r is not None] or [0])
        p1 = {p.record.image_id: r for p, r in zip(usable, p1_list)}
        rar = {p.record.image_id: r for p, r in zip(usable, rar_list)}
        if all(v is None for v in p1.values()):
            images = [_image_out(p, _gate_dict(pre[p.record.image_id]), None, None, None) for p in prepared]
            res = _error_result(case_id, "vision-language model unavailable (API error or timeout)", clock, log, cfg,
                                mode, images, excluded)
            yield {"event": "final", "result": res, "overlays": {}, "elapsed_ms": clock.elapsed()}
            return

        # ------------------------------------------------------------ post-gate
        scenes = {iid: _scene_info(r) for iid, r in p1.items()}
        gates: dict[str, dict] = {}
        post_objs = []
        for p in prepared:
            iid = p.record.image_id
            if iid in p1:
                if p1[iid] is not None:
                    g = early_gate.get(iid) or deps.post_check(p.quality, scenes[iid], p.user_mark)
                else:
                    g = pre[iid]
                post_objs.append(g)
                gates[iid] = _gate_dict(g, degraded=iid in degraded)
            else:
                gates[iid] = _gate_dict(pre[iid])
                post_objs.append(pre[iid])
        active = [p for p in usable if p1[p.record.image_id] is not None
                  and (gates[p.record.image_id]["status"] != "BLOCK" or p.record.image_id in degraded)]
        if not active:
            advice = _advice(post_objs)
            if mode == "interactive":
                images = [_image_out(p, gates[p.record.image_id], scenes.get(p.record.image_id),
                                     p1.get(p.record.image_id), None) for p in prepared]
                res = _result(case_id, "final", "insufficient_evidence", images, excluded, [],
                              {"pass1_findings": 0, "kept": 0, "rejected": [], "status": "not_run",
                               "any_damage_check": None},
                              BASE_LIMITATIONS + ["Photos do not show an assessable building area"], advice, clock,
                              log, cfg, mode)
                yield {"event": "blocked", "case_id": case_id, "retake_advice": advice, "result": res,
                       "elapsed_ms": clock.elapsed()}
                return
            for p in usable:   # batch: degraded mode on everything that has a pass-1 answer
                if p1[p.record.image_id] is not None:
                    degraded.add(p.record.image_id)
                    gates[p.record.image_id]["degraded"] = True
                    active.append(p)

        raw: list[RawFinding] = []
        for p in active:
            r = p1[p.record.image_id]
            for i, f in enumerate(r.findings[:max_f]):
                rf = RawFinding.from_pass1(p.record.image_id, i, f)
                raw.append(rf)
                start_checks(rf)                     # no-op when already started
        keep_keys = {f"{rf.image_id}#{rf.idx}" for rf in raw}
        for k in list(vtasks):                       # defensive: never wait for checks of excluded photos
            if k not in keep_keys:
                vtasks.pop(k).cancel()
                mtasks.pop(k).cancel()

        def feats_for(vfs: dict[str, Optional[VerifiedFinding]], meas: dict, mmeth: dict) -> list[FindingFeatures]:
            out = []
            for rf in raw:
                key = f"{rf.image_id}#{rf.idx}"
                if key in vfs and vfs[key] is not None and not vfs[key].kept:
                    continue
                iid = rf.image_id
                out.append(build_features(vfs.get(key), rf, rarity=rar.get(iid), meas=meas.get(key),
                                          mask_method=mmeth.get(key), prepared=by_id[iid],
                                          scene_parts=scenes[iid].building_parts_visible,
                                          occluded=scenes[iid].occluded_fraction, degraded=iid in degraded, cfg=cfg,
                                          indoor=scenes[iid].indoor))
            return out

        def images_out(feats: list[FindingFeatures], overlay_files: Optional[dict] = None) -> list[dict]:
            outl = []
            for p in prepared:
                iid = p.record.image_id
                sc = scenes.get(iid)
                score = None
                if iid in p1 and p1[iid] is not None:
                    score = image_score(p.quality.overall, sc.occluded_fraction, sc.framing,
                                        [f.detail for f in feats if f.image_id == iid])
                o = _image_out(p, gates[iid], sc, p1.get(iid), score)
                if overlay_files and iid in overlay_files:
                    o["overlay_file"] = Path(overlay_files[iid]).name
                outl.append(o)
            return outl

        limitations = list(BASE_LIMITATIONS)
        if all(rar.get(p.record.image_id) is None for p in active):
            limitations.append("Rarity map (Eye 1) unavailable: location support not checked")
        if not any(p1[p.record.image_id].scale_reference for p in active):
            limitations.append("No scale reference visible: sizes are relative to the image")
        for p in active:
            sc = scenes[p.record.image_id]
            if sc.occluded_fraction > 0.4:
                limitations.append(f"{p.record.image_id}: large part of the image is covered by objects")
            if p.record.image_id in degraded:
                limitations.append(f"{p.record.image_id}: below quality thresholds, used in degraded mode")
        for p in candidates:
            if p not in active and p.record.image_id not in degraded:
                limitations.append(f"{p.record.image_id}: not analysed (failed the quality check)")
        for e in excluded:
            limitations.append(f"{e.get('image_id')}: excluded ({e.get('reason')})")
        advice = _advice(post_objs) if any(g["status"] != "PASS" for g in gates.values()) else []

        # ------------------------------------------------------------ preliminary
        t = time.perf_counter()
        prelim_feats = feats_for({}, {}, {})
        prelim_damages = merge_case(prelim_feats, cfg)
        prelim = _result(case_id, "preliminary", "preliminary", images_out(prelim_feats), excluded, prelim_damages,
                         {"pass1_findings": len(raw), "kept": len(raw), "rejected": [], "status": "not_run",
                          "any_damage_check": None},
                         limitations + ["Preliminary result: findings not yet verified"], advice, clock, log, cfg, mode)
        clock.mark("preliminary_build", t)
        clock.timings["preliminary_at"] = clock.elapsed()
        prelim["run"]["timings_ms"] = dict(clock.timings, total=clock.elapsed())
        yield {"event": "preliminary", "result": prelim, "elapsed_ms": clock.elapsed()}

        # ------------------------------------------------------------ D: verify || masks || grouping || any-damage
        t = time.perf_counter()
        nd_candidates = [p for p in active
                         if gates[p.record.image_id]["status"] == "PASS" and p.record.image_id not in degraded
                         and scenes[p.record.image_id].occluded_fraction <= float(cfg["gate"]["no_damage_max_occlusion"])]
        nd_max = int(vcfg.get("any_damage_max_photos", 4))
        gcfg = cfg.get("grouping", {})

        async def nd_run():
            try:
                return await any_damage_check(eyes, [p.api_jpeg for p in nd_candidates[:nd_max]],
                                              int(vcfg["n_paraphrases"]), log)
            except Exception:
                return None

        async def nd_task():                       # speculative: only when pass 1 found nothing at all
            if not vcfg.get("any_damage_check", True) or raw or not nd_candidates:
                return None
            return await nd_run()

        async def group_task():
            keys = [f"{rf.image_id}#{rf.idx}" for rf in raw]
            geo = geometry_pairs([(f"{rf.image_id}#{rf.idx}", rf.image_id, rf.box) for rf in raw],
                                 float(gcfg.get("same_photo_iou", 0.5)), float(gcfg.get("same_photo_containment", 0.8)))
            if len(raw) < 2:
                return [[k] for k in keys], "none", 0
            t0 = time.perf_counter()
            n_photos = len({rf.image_id for rf in raw})
            if gcfg.get("enabled", True) and hasattr(eyes, "group") and n_photos >= int(gcfg.get("min_photos", 2)):
                try:
                    photos, lines, num_to_key = await asyncio.to_thread(
                        build_request, raw, {p.record.image_id: p.rgb_safe for p in active},
                        int(gcfg.get("image_max_side", 768)), int(gcfg.get("max_photos", 20)))
                    resp = await eyes.group(photos, lines, log)
                    return (resolve_groups(keys, resp.as_lists(), num_to_key, geo, int(gcfg.get("max_group", 12))),
                            "visual_grouping", int((time.perf_counter() - t0) * 1000))
                except Exception:
                    pass
            if n_photos < int(gcfg.get("min_photos", 2)):
                method = "overlap_only"
            else:
                method = "failed" if gcfg.get("enabled", True) and hasattr(eyes, "group") else "disabled"
            return resolve_groups(keys, None, {}, geo), method, int((time.perf_counter() - t0) * 1000)

        async def wait_checks():
            keys = [f"{rf.image_id}#{rf.idx}" for rf in raw]
            vs = await asyncio.gather(*[vtasks[k] for k in keys])
            ms = await asyncio.gather(*[mtasks[k] for k in keys])
            return vs, ms

        (vres, mres_list), (key_groups, group_method, group_ms), nd = await asyncio.gather(
            wait_checks(), group_task(), nd_task())
        clock.mark("verify_and_masks", t)
        clock.timings["grouping"] = group_ms
        vfs = {f"{rf.image_id}#{rf.idx}": v for rf, v in zip(raw, vres)}
        meas = {f"{rf.image_id}#{rf.idx}": m for rf, (m, _) in zip(raw, mres_list)}
        masks_by_key = {f"{rf.image_id}#{rf.idx}": mr for rf, (_, mr) in zip(raw, mres_list)}
        mmeth = {k: (getattr(mr, "method", None) if mr is not None else None) for k, mr in masks_by_key.items()}

        kept = [v for v in vres if v.kept]
        verified_any = any(v.status == "verified" for v in kept)
        if not kept and nd is None and nd_candidates and vcfg.get("any_damage_check", True):
            t2 = time.perf_counter()     # all findings rejected: check absence on the whole photos
            nd = await nd_run()
            clock.mark("any_damage_check", t2)

        # ------------------------------------------------------------ HYBRID rescue: Eye 1 proposes, Gemini verifies
        rcfg = cfg.get("rescue", {}) or {}
        rescue_info = None
        if rcfg.get("enabled") and not kept and nd is not None and nd[0] >= int(rcfg.get("min_any_yes", 1)):
            t3 = time.perf_counter()
            new_raw, rescue_info = await _rescue_findings(active, rar, eyes, deps, cfg, log)
            if new_raw:
                for rf in new_raw:
                    raw.append(rf)
                    start_checks(rf)
                new_keys = [f"{rf.image_id}#{rf.idx}" for rf in new_raw]
                new_v = await asyncio.gather(*[vtasks[k] for k in new_keys])
                new_m = await asyncio.gather(*[mtasks[k] for k in new_keys])
                for v in new_v:
                    if rcfg.get("unanimous", True) and v.kept and v.damage_votes[0] < v.damage_votes[1]:
                        v.status, v.reason = "rejected", "rescue finding not confirmed by every check"
                for rf, v, (m, mr) in zip(new_raw, new_v, new_m):
                    k = f"{rf.image_id}#{rf.idx}"
                    vfs[k], meas[k], masks_by_key[k] = v, m, mr
                    mmeth[k] = getattr(mr, "method", None) if mr is not None else None
                    vres.append(v)
                geo_new = geometry_pairs([(f"{rf.image_id}#{rf.idx}", rf.image_id, rf.box) for rf in new_raw],
                                         float(gcfg.get("same_photo_iou", 0.5)),
                                         float(gcfg.get("same_photo_containment", 0.8)))
                key_groups = list(key_groups or []) + resolve_groups(new_keys, None, {}, geo_new)
                rescue_info["kept"] = sum(1 for v in new_v if v.kept)
                kept = [v for v in vres if v.kept]
                verified_any = any(v.status == "verified" for v in kept)
                if rescue_info["kept"]:
                    limitations.append("Damage located by zooming into rarity-map hotspots (Eye 1) after the first "
                                       "pass missed it")
            clock.mark("rescue", t3)

        # ------------------------------------------------------------ E: features + merge
        t = time.perf_counter()
        feats = feats_for(vfs, meas, mmeth)
        multi_image = len({f.image_id for f in feats}) >= 2
        if group_method not in ("failed", "disabled") or not multi_image:
            damages = merge_case(feats, cfg, key_groups=key_groups)
        else:                                        # grouping call failed: crop-embedding similarity fallback
            rgb_by = {p.record.image_id: p.rgb_safe for p in active}
            emb = await asyncio.to_thread(embed_findings, feats, rgb_by, deps.embed_crop)
            damages = merge_case(feats, cfg, emb)
            group_method = "embedding" if any(v is not None for v in (emb or {}).values()) else "none"
        clock.mark("features_and_merge", t)

        all_photos_usable = all(gates[p.record.image_id]["status"] != "BLOCK" for p in candidates) and not degraded
        max_yes = int(vcfg.get("no_damage_max_any_yes", 0))
        if verified_any:
            status = "damage_found"
        elif not kept and nd is not None and nd[1] >= 2 and nd[0] <= max_yes and all_photos_usable:
            status = "no_damage_visible"
        else:
            status = "insufficient_evidence"
        if kept and not verified_any:
            limitations.append("Verification unavailable: findings are unverified")
        if not kept and nd is not None and nd[0] > max_yes:
            limitations.append("A whole-photo check suggests damage may be visible, but no specific damage could be "
                               "located and confirmed")
        if not kept and not all_photos_usable:
            limitations.append("Absence of damage cannot be confirmed: not every photo could be analysed")
        if status == "insufficient_evidence" and not advice:
            advice = [INSUFFICIENT_ADVICE]
        v_status = "done" if any(v.status != "unverified" for v in vres) or not raw else "unavailable"
        verification = {"pass1_findings": len(raw), "kept": len(kept),
                        "rejected": [{"image_id": v.raw.image_id, "concepts": v.raw.concepts, "reason": v.reason or ""}
                                     for v in vres if not v.kept],
                        "status": v_status, "any_damage_check": f"{nd[0]}/{nd[1]}" if nd else None,
                        "grouping": group_method, "rescue": rescue_info}

        # ------------------------------------------------------------ F: evidence images (one per photo) + final
        overlays: dict[str, str] = {}
        if deps.render_overlays is not None and (out_dir or mode == "interactive") and (damages or raw):
            t = time.perf_counter()
            try:
                od = out_dir or tempfile.mkdtemp(prefix=f"damagelens_{case_id}_")
                key_of = {(f.image_id, tuple(f.box)): f.finding_key for f in feats}
                mask_items = {}
                for d in damages:
                    for vi, v in enumerate(d["location"].get("views") or [d["location"]["best_view"]]):
                        k = key_of.get((v["image_id"], tuple(v["bbox_norm"])))
                        if k is not None and masks_by_key.get(k) is not None:
                            mask_items[f"{d['damage_id']}|{v['image_id']}|{vi}"] = masks_by_key[k]
                rejected_views = [{"image_id": v.raw.image_id, "bbox_norm": list(v.raw.box),
                                   "label": "rejected · " + _short_reason(v.reason)} for v in vres if not v.kept]
                draft = {"case_id": case_id, "damages": damages, "rejected_views": rejected_views}
                overlays = await asyncio.to_thread(deps.render_overlays, active, draft, mask_items, od) or {}
                image_ids = {p.record.image_id for p in prepared}
                if overlays and set(overlays) <= image_ids:          # one file per photo (current renderer)
                    for d in damages:
                        f = overlays.get(d["location"]["best_view"]["image_id"])
                        d["evidence"]["overlay_file"] = Path(f).name if f else None
                else:                                                # older renderer: one file per damage
                    for d in damages:
                        if d["damage_id"] in overlays:
                            d["evidence"]["overlay_file"] = Path(overlays[d["damage_id"]]).name
            except Exception:
                overlays = {}
            clock.mark("overlays", t)

        per_photo = overlays if overlays and set(overlays) <= {p.record.image_id for p in prepared} else None
        final = _result(case_id, "final", status, images_out(feats, per_photo), excluded, damages, verification,
                        limitations, advice, clock, log, cfg, mode)
        final["run"]["models"]["group"] = (cfg["models"].get("group") or cfg["models"]["pass1"])
        yield {"event": "final", "result": final, "overlays": overlays, "elapsed_ms": clock.elapsed()}
    finally:
        for tk in list(vtasks.values()) + list(mtasks.values()):
            if not tk.done():
                tk.cancel()
            elif not tk.cancelled():
                tk.exception()


def _zoom_region(box, min_side: float, pad: float):
    """Hotspot box -> zoom region: padded, at least `min_side` of the photo per side, kept inside the photo."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2, y1, y2 = x1 - pad * w, x2 + pad * w, y1 - pad * h, y2 + pad * h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, min_side), max(y2 - y1, min_side)
    w, h = min(w, 1.0), min(h, 1.0)
    x1 = min(max(0.0, cx - w / 2), 1.0 - w)
    y1 = min(max(0.0, cy - h / 2), 1.0 - h)
    return (x1, y1, x1 + w, y1 + h)


async def _rescue_findings(active, rar, eyes, deps, cfg, log):
    """HYBRID step, used only when nothing was confirmed but the whole-photo check says damage is visible:
    the model-free rarity map (Eye 1) proposes where to look, Gemini pass 1 runs on a zoomed crop of each proposal,
    and the normal crop checks verify the result. Returns (new RawFindings in full-photo coordinates, info)."""
    rc = cfg.get("rescue", {}) or {}
    photos = sorted([p for p in active if rar.get(p.record.image_id) is not None
                     and getattr(rar[p.record.image_id], "hotspots", None)],
                    key=lambda p: -p.quality.overall)[: int(rc.get("max_photos", 2))]
    regions = []
    for p in photos:
        for hb in rar[p.record.image_id].hotspots[: int(rc.get("regions_per_photo", 2))]:
            regions.append((p, _zoom_region(hb, float(rc.get("min_side", 0.3)), float(rc.get("pad", 0.35)))))
    info = {"photos": len(photos), "regions": len(regions), "findings": 0, "kept": 0}

    async def one(j, p, reg):
        try:
            jpeg = await asyncio.to_thread(deps.crop_to_jpeg, p.rgb_safe, reg, 0.0, 1536, 512)
            r = await eyes.pass1(jpeg, log)
        except Exception:
            return []
        out = []
        x1, y1, x2, y2 = reg
        for i, f in enumerate((r.findings or [])[: int(rc.get("max_findings_per_region", 2))]):
            rf = RawFinding.from_pass1(p.record.image_id, 100 + 10 * j + i, f)
            bx1, by1, bx2, by2 = rf.box
            rf.box = (x1 + bx1 * (x2 - x1), y1 + by1 * (y2 - y1), x1 + bx2 * (x2 - x1), y1 + by2 * (y2 - y1))
            rf.source = "rarity_rescue"
            out.append(rf)
        return out

    res = await asyncio.gather(*[one(j, p, reg) for j, (p, reg) in enumerate(regions)])
    new = [rf for lst in res for rf in lst]
    info["findings"] = len(new)
    return new, info


def _short_reason(reason: Optional[str]) -> str:
    r = reason or "not confirmed"
    if "looks like:" in r:
        return "looks like " + r.split("looks like:")[1].strip(" )").replace("_", " ").split(",")[0]
    return r.replace("damage ", "").replace("no reported concept confirmed", "details not confirmed")


def _run_in_thread(coro_factory, timeout: float = 60.0):
    """Run a coroutine to completion in a fresh thread + event loop (works inside Jupyter/Colab, where a loop
    is already running in the main thread)."""
    box: dict = {}

    def target():
        try:
            box["value"] = asyncio.run(coro_factory())
        except BaseException as e:                   # noqa: BLE001 - reported to the caller
            box["error"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise TimeoutError("API check timed out")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def warmup(cfg: dict | None = None, deps: Deps | None = None, check_api: bool = False) -> dict:
    """Call once at app/batch start: loads the face detector, the rarity model and the Gemini client so the first
    case is fast. check_api=True also sends one tiny request to each configured model (validates the key and the
    model names; costs a fraction of a cent)."""
    cfg = cfg or load_config()
    out = {}
    t = time.perf_counter()
    try:
        get_eyes(cfg)
        out["gemini_client"] = "ok"
    except Exception as e:
        out["gemini_client"] = f"error: {e}"
    d = deps or default_deps()
    try:
        if DEPS_SOURCE == "builtin":
            from .builtin import face_detector_status
            out["face_blur"] = face_detector_status()
        else:
            from .prep.privacy import detector_name
            name = detector_name()
            out["face_blur"] = f"ok ({name})" if name != "none" else \
                "unavailable: photos are NOT face-blurred before API calls"
    except Exception as e:
        out["face_blur"] = f"error: {e}"
    try:
        if d.rarity_model is not None:
            m = d.rarity_model()
            out["rarity_model"] = f"ok ({getattr(m, 'device', getattr(m, 'dev', '?'))})"
        else:
            out["rarity_model"] = "off"
    except Exception as e:
        out["rarity_model"] = f"error: {e}"
    if check_api and out["gemini_client"] == "ok":
        models = {"pass1": cfg["models"]["pass1"], "verify": cfg["models"]["verify"],
                  "group": cfg["models"].get("group") or cfg["models"]["pass1"]}
        pinged: set[str] = set()
        for role, model in models.items():
            if model in pinged:
                continue
            pinged.add(model)
            try:
                ms = _run_in_thread(lambda m=model: GeminiEyes(cfg).ping(m))
                out[f"api_{role}"] = f"ok {model} ({ms} ms)"
            except Exception as e:
                out[f"api_{role}"] = f"error {model}: {str(e)[:160]}"
    out["deps"] = DEPS_SOURCE
    out["seconds"] = round(time.perf_counter() - t, 2)
    return out


async def analyze_case(image_paths: list[str], case_id: str, mode: str = "batch", **kw) -> dict:
    last = None
    async for ev in analyze_case_stream(image_paths, case_id, mode, **kw):
        if ev["event"] in ("final", "blocked") and "result" in ev:
            last = ev["result"]
    return last
