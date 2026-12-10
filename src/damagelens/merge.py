"""Phase E7: case merge across photos, image scores, damage records, case summary.

Preferred: `groups` from grouping.py (Set-of-Mark call + same-photo box overlap) say which findings are the same
physical damage. Fallback when that call failed: findings from DIFFERENT images merge only if same visual type,
compatible component and crop-embedding cosine >= threshold; otherwise they stay separate
(under-merging is safer than over-merging).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from .features import FindingFeatures, level_of
from .taxonomy import load_taxonomy

T = load_taxonomy()
FRAMING_CONTEXT = {"wide": 1.0, "medium": 0.6, "close_up": 0.3, "unknown": 0.5}


def finding_weight(f: FindingFeatures) -> float:
    return max(1e-6, f.quality * (1 - f.occluded) * max(f.detail, 0.05) * (0.5 if f.degraded else 1.0))


def image_score(quality: float, occluded: float, framing: str, details: list[float]) -> float:
    ctx = FRAMING_CONTEXT.get(framing, 0.5)
    det = max(details) if details else 0.0
    return round(quality * (1 - occluded) * (0.5 * det + 0.5 * ctx), 3)


def _compatible(a: str, b: str) -> bool:
    if a == b or "unknown" in (a, b) or "other" in (a, b):
        return True
    ga, gb = T.group_of.get(a, set()), T.group_of.get(b, set())
    return bool(ga & gb)


def group_findings(feats: list[FindingFeatures], embeddings: dict[str, Optional[np.ndarray]],
                   cos_min: float) -> list[list[FindingFeatures]]:
    order = sorted(feats, key=finding_weight, reverse=True)
    groups: list[list[FindingFeatures]] = []
    for f in order:
        placed = False
        ef = embeddings.get(f.finding_key)
        for g in groups:
            if any(x.image_id == f.image_id for x in g):
                continue
            head = g[0]
            if head.vtype != f.vtype or not _compatible(head.component, f.component):
                continue
            eh = embeddings.get(head.finding_key)
            if ef is None or eh is None:
                continue
            cos = float(np.dot(ef, eh) / (np.linalg.norm(ef) * np.linalg.norm(eh) + 1e-9))
            if cos >= cos_min:
                g.append(f)
                placed = True
                break
        if not placed:
            groups.append([f])
    return groups


def _weighted_vote(values: list[str], weights: list[float], min_share: float) -> tuple[str, bool, list[str]]:
    acc: dict[str, float] = defaultdict(float)
    for v, w in zip(values, weights):
        acc[v] += w
    known = {k: v for k, v in acc.items() if k != "unknown"} or dict(acc)
    total = sum(known.values()) or 1.0
    ranked = sorted(known.items(), key=lambda kv: -kv[1])
    best, share = ranked[0][0], ranked[0][1] / total
    return best, share < min_share, [k for k, _ in ranked[1:]]


def _best_agreement(strings: list[Optional[str]]) -> Optional[str]:
    vals = [s for s in strings if s]
    if not vals:
        return None
    return max(vals, key=lambda s: int(s.split("/")[0]) / max(1, int(s.split("/")[1])))


def damage_record(dmg_id: str, group: list[FindingFeatures], cfg: dict) -> dict:
    ws = [finding_weight(f) for f in group]
    tot = sum(ws)
    norm = [w / tot for w in ws]
    best = group[int(np.argmax([w * (1.0 if f.status == "verified" else 0.5) for f, w in zip(group, ws)]))]
    per_image: dict[str, float] = {}
    for f, w in zip(group, norm):
        per_image[f.image_id] = per_image.get(f.image_id, 0.0) + w
    min_share = float(cfg["merge"]["vote_min_share"])
    comp, comp_unc, comp_alt = _weighted_vote([f.component for f in group], norm, min_share)
    mat, mat_unc, mat_alt = _weighted_vote([f.material for f in group], norm, min_share)
    mat = T.plausible_material(comp, mat)
    comp_unc = comp_unc or best.component_uncertain
    mat_unc = mat_unc or best.material_uncertain

    w_unc = cfg["features"]["uncertainty_weights"]
    concepts: dict[str, list[Optional[str]]] = {}
    for f in group:
        for c in f.concepts:
            concepts.setdefault(c, []).append(f.concept_agreement.get(c))
    concept_list = [{"concept": c, "description": T.concept_text[c], "agreement": _best_agreement(a)}
                    for c, a in concepts.items()]
    scene_parts = sorted({p for f in group for p in f.scene_parts})
    cats = T.claim_categories_for(best.vtype, comp, mat, concepts.keys(), scene_parts)
    unc_score = sum(f.uncertainty["score"] * w for f, w in zip(group, norm))
    lv = cfg["features"]["uncertainty_levels"]
    reasons = list(dict.fromkeys(r for f in group for r in f.uncertainty["reasons"]))
    if comp_unc and "component uncertain" not in reasons:
        reasons.append("component uncertain")
        unc_score += w_unc["component_uncertain"]
    if mat_unc and "material uncertain" not in reasons:
        reasons.append("material uncertain")
        unc_score += w_unc["material_uncertain"]
    n_verified_imgs = len({f.image_id for f in group if f.status == "verified"})
    if n_verified_imgs >= 2:
        unc_score *= float(cfg["merge"].get("corroboration_factor", 0.8))
        reasons.append(f"confirmed independently in {n_verified_imgs} photos")
    unc_score = round(min(1.0, max(0.0, unc_score)), 3)
    verified = any(f.status == "verified" for f in group)
    status_vis = "visible" if verified else "inferred"
    return {
        "damage_id": dmg_id,
        "visual_damage_type": {"value": best.vtype, "status": status_vis,
                               "confidence": round(1 - unc_score, 3),
                               "secondary_types": [t for t in dict.fromkeys(
                                   [f.vtype for f in group] + [t for f in group for t in f.secondary_types])
                                   if t != best.vtype and t != "other"]},
        "claim_categories": [{"value": c, "status": "inferred"} for c in cats],
        "component": {"value": comp, "status": "inferred" if comp_unc else "visible", "confidence": None,
                      "verified": best.component_verified, "uncertain": comp_unc, "alternatives": comp_alt},
        "material": {"value": mat if mat != "unknown" else None,
                     "status": "not_assessable" if mat == "unknown" else "inferred", "confidence": None,
                     "verified": best.material_verified, "uncertain": mat_unc, "alternatives": mat_alt},
        "visible_concepts": concept_list,
        "location": {"description": best.extra.get("location") or "", "inside_user_mark": best.inside_user_mark,
                     "best_view": {"image_id": best.image_id, "bbox_norm": list(best.box)},
                     "views": [{"image_id": f.image_id, "bbox_norm": list(f.box)} for f in group]},
        "measurements": best.measurements,
        "severity": best.severity,
        "insurer_indicators": T.indicators_for(concepts.keys()),
        "evidence": {"observation": best.observation, "rarity_support": best.rarity_support,
                     "verification_agreement": best.damage_agreement,
                     "lookalike_flags": list(dict.fromkeys(x for f in group for x in f.lookalike_flags)),
                     "source_images": [{"image_id": i, "weight": round(w, 3)} for i, w in per_image.items()],
                     "overlay_file": None},
        "uncertainty": {"level": level_of(unc_score, lv), "score": unc_score, "reasons": reasons},
        "verified": verified,
    }


def summary_text(status: str, damages: list[dict], n_images: int) -> str:
    if status == "no_damage_visible":
        return f"No visible damage found in {n_images} usable photo{'s' if n_images != 1 else ''}."
    if status == "insufficient_evidence" and not damages:
        return "The photos do not allow a reliable judgement; see limitations and retake advice."
    parts = []
    for d in damages[:3]:
        t = d["visual_damage_type"]["value"].replace("_", " ")
        c = d["component"]["value"].replace("_", " ")
        m = d["material"]["value"]
        n = len(d["evidence"]["source_images"])
        s = f"{t} on the {c}" + (f" ({m.replace('_', ' ')})" if m else "")
        s += f", seen in {n} photo{'s' if n != 1 else ''}"
        if d["uncertainty"]["level"] != "low":
            s += f", {d['uncertainty']['level']} uncertainty"
        parts.append(s)
    more = f" and {len(damages) - 3} more" if len(damages) > 3 else ""
    prefix = "Preliminary: " if status == "preliminary" else ""
    return f"{prefix}{len(damages)} damage{'s' if len(damages) != 1 else ''}: " + "; ".join(parts) + more + "."


def groups_from_keys(feats: list[FindingFeatures], key_groups: list[list[str]]) -> list[list[FindingFeatures]]:
    """Map finding-key groups onto the (kept) features; findings without a group stay single."""
    by_key = {f.finding_key: f for f in feats}
    out, used = [], set()
    for g in key_groups:
        fs = [by_key[k] for k in g if k in by_key and k not in used]
        used.update(f.finding_key for f in fs)
        if fs:
            out.append(sorted(fs, key=finding_weight, reverse=True))
    out += [[f] for f in feats if f.finding_key not in used]
    return out


def merge_case(feats: list[FindingFeatures], cfg: dict,
               embeddings: Optional[dict[str, Optional[np.ndarray]]] = None,
               key_groups: Optional[list[list[str]]] = None) -> list[dict]:
    if key_groups is not None:
        groups = groups_from_keys(feats, key_groups)
    else:
        groups = group_findings(feats, embeddings or {}, float(cfg["merge"]["embed_cosine_min"]))
    groups.sort(key=lambda g: max(finding_weight(f) for f in g), reverse=True)
    return [damage_record(f"d{i + 1}", g, cfg) for i, g in enumerate(groups)]


def embed_findings(feats: list[FindingFeatures], rgb_by_image: dict[str, np.ndarray],
                   embed_fn: Optional[Callable]) -> dict[str, Optional[np.ndarray]]:
    """Only needed when findings come from >= 2 different images."""
    if embed_fn is None or len({f.image_id for f in feats}) < 2:
        return {}
    out = {}
    for f in feats:
        try:
            out[f.finding_key] = embed_fn(rgb_by_image[f.image_id], f.box)
        except Exception:
            out[f.finding_key] = None
    return out
