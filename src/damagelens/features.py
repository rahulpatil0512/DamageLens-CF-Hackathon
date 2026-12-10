"""Phase E (per finding): visual type, measurements, location phrase, severity, indicators, uncertainty.

Everything here is deterministic rules + measurement on top of verified evidence. No model calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .taxonomy import load_taxonomy
from .verify import RawFinding, VerifiedFinding

T = load_taxonomy()
BoxNorm = tuple[float, float, float, float]


@dataclass
class FindingFeatures:
    image_id: str
    finding_key: str                       # "<image_id>#<idx>"
    box: BoxNorm
    status: str                            # verified | unverified | preliminary
    vtype: str
    secondary_types: list[str]
    concepts: list[str]
    concept_agreement: dict[str, Optional[str]]
    component: str
    component_verified: Optional[str]
    component_uncertain: bool
    material: str
    material_verified: Optional[str]
    material_uncertain: bool
    observation: str
    lookalike_flags: list[str]
    damage_agreement: Optional[str]
    rarity_support: Optional[bool]
    measurements: Optional[dict]
    severity: dict
    indicators: dict
    uncertainty: dict
    inside_user_mark: Optional[bool]
    scene_parts: list[str]
    quality: float
    occluded: float
    detail: float                          # 0..1 from box size in pixels
    degraded: bool = False
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def location_phrase(box: BoxNorm, component: str) -> str:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    v = "upper" if cy < 1 / 3 else ("middle" if cy < 2 / 3 else "lower")
    h = "left" if cx < 1 / 3 else ("centre" if cx < 2 / 3 else "right")
    where = "centre of the image" if (v, h) == ("middle", "centre") else f"{v} {h} of the image"
    if (box[2] - box[0]) * (box[3] - box[1]) > 0.6:
        where = "across most of the image"
    comp = component.replace("_", " ")
    return where if component in ("unknown", "other") else f"{where}, on the {comp}"


def inside(box: BoxNorm, mark: Optional[BoxNorm]) -> Optional[bool]:
    if mark is None:
        return None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bool(mark[0] <= cx <= mark[2] and mark[1] <= cy <= mark[3])


def severity_from(meas: Optional[dict], cfg: dict) -> dict:
    if not meas or meas.get("area_share_image") is None:
        return {"visible_extent_class": None, "basis": "not measured"}
    s = cfg["features"]["severity"]
    a, r = float(meas["area_share_image"]), int(meas.get("region_count") or 1)
    lvl = 0 if a < s["minor_area"] else (1 if a < s["moderate_area"] else 2)
    if r > s["moderate_max_regions"]:          # many separate damaged regions: one level up
        lvl = min(2, lvl + 1)
    cls = ("minor", "moderate", "extensive")[lvl]
    basis = f"damaged area about {a * 100:.1f}% of the image, {r} region{'s' if r != 1 else ''}"
    if meas.get("width_class"):
        basis += f", {meas['width_class']} width"
    if meas.get("mask_method") == "box":
        basis += ", outline not found so the whole box is counted (upper bound)"
    return {"visible_extent_class": cls, "basis": basis + " (visible extent only, no structural assessment)"}


def uncertainty_from(agreement: Optional[float], rarity: Optional[bool], quality: float, occluded: float,
                     flags: list[str], status: str, degraded: bool, comp_unc: bool, mat_unc: bool, cfg: dict,
                     damage_agreement: Optional[float] = None) -> dict:
    """Additive, explainable score in 0..1: every term that raises it also adds a plain-language reason.
    agreement = mean share of verifier "yes" for the kept concepts; damage_agreement = share of "damage visible"."""
    w = cfg["features"]["uncertainty_weights"]
    lv = cfg["features"]["uncertainty_levels"]
    reasons: list[str] = []
    u = 0.0
    if status == "preliminary":
        u += w["preliminary"]
        reasons.append("not yet verified")
    elif status == "unverified" or agreement is None:
        u += w["unverified"]
        reasons.append("verification unavailable")
    else:
        da = damage_agreement if damage_agreement is not None else agreement
        if da < 0.99:
            u += w["damage_disagreement"] * (1 - da)
            reasons.append("verification checks partly disagree that damage is visible")
        if agreement < 0.99:
            u += w["concept_disagreement"] * (1 - agreement)
            reasons.append("partial agreement on the visible details")
    if quality < 0.99:
        u += w["low_quality"] * (1 - quality)
        if quality < 0.5:
            reasons.append("low image quality")
    if occluded > 0:
        u += w["occlusion"] * occluded
        if occluded > 0.4:
            reasons.append("image partly occluded")
    if rarity is False:
        u += w["no_rarity_support"]
        reasons.append("no independent support from the rarity map")
    for f in flags:
        u += w["lookalike"]
        reasons.append(f"could also be: {f.replace('_', ' ')}")
    if degraded:
        u += w["degraded"]
        reasons.append("image failed the quality gate (degraded mode)")
    if comp_unc:
        u += w["component_uncertain"]
        reasons.append("component uncertain")
    if mat_unc:
        u += w["material_uncertain"]
        reasons.append("material uncertain")
    u = round(min(1.0, max(0.0, u)), 3)
    return {"level": level_of(u, lv), "score": u, "reasons": reasons}


def level_of(u: float, lv: dict) -> str:
    return "low" if u < lv["low"] else ("medium" if u < lv["medium"] else "high")


def detail_score(box: BoxNorm, w: int, h: int, cfg: dict) -> float:
    px = max(1.0, (box[2] - box[0]) * w * (box[3] - box[1]) * h)
    return round(min(1.0, math.sqrt(px) / float(cfg["merge"]["detail_px_norm"])), 3)


def measurements_dict(m, method: Optional[str]) -> Optional[dict]:
    if m is None:
        return None
    return {"area_share_image": round(float(m.area_share_image), 4), "area_share_box": round(float(m.area_share_box), 4),
            "elongation": round(float(m.elongation), 2), "region_count": int(m.region_count),
            "width_class": m.width_class, "absolute_size": None, "mask_method": method}


# ----------------------------------------------------------------------------- builders
OUTDOOR_ONLY = {"facade": "wall", "roof": "ceiling", "gutter": "pipe"}


def indoor_fix(component: str, indoor: Optional[bool]) -> tuple[str, bool]:
    """An indoor photo cannot show a facade/roof/gutter: map to the indoor counterpart and flag it."""
    if indoor is True and component in OUTDOOR_ONLY:
        return OUTDOOR_ONLY[component], True
    return component, False


def build_features(vf: Optional[VerifiedFinding], raw: RawFinding, *, rarity, meas, mask_method, prepared,
                   scene_parts: list[str], occluded: float, degraded: bool, cfg: dict,
                   indoor: Optional[bool] = None) -> FindingFeatures:
    """vf=None -> preliminary (unverified pass-1 finding)."""
    rec, q = prepared.record, prepared.quality
    if vf is None:
        status, concepts = "preliminary", list(raw.concepts)
        agreement = {c: None for c in concepts}
        comp, comp_v, comp_unc = raw.component, None, False
        mat, mat_v, mat_unc = T.plausible_material(raw.component, raw.material), None, False
        flags, dmg_agree, mean_a = [], None, None
    else:
        status, concepts = vf.status, list(vf.kept_concepts)
        agreement = {c: vf.agreement_str(c) for c in concepts}
        comp = vf.component
        comp_v = f"{vf.component_votes[0]}/{vf.component_votes[1]}" if vf.component_votes[1] else None
        mat = vf.material
        mat_unc = vf.material_votes[1] > 0 and vf.material_votes[0] * 3 < vf.material_votes[1] * 2
        mat_v = f"{vf.material_votes[0]}/{vf.material_votes[1]}" if vf.material_votes[1] else None
        flags = list(vf.lookalike_flags)
        dmg_agree = f"{vf.damage_votes[0]}/{vf.damage_votes[1]}" if vf.damage_votes[1] else None
        mean_a = vf.mean_agreement()
        comp_unc = vf.component_votes[1] > 0 and vf.component_votes[0] * 3 < vf.component_votes[1] * 2
    comp, fixed = indoor_fix(comp, indoor)
    if fixed:
        comp_unc = True
        mat = T.plausible_material(comp, mat)
    dmg_a = None
    if vf is not None and vf.damage_votes[1]:
        dmg_a = vf.damage_votes[0] / vf.damage_votes[1]
    agreement_f = {c: (int(s.split("/")[0]) / int(s.split("/")[1])) for c, s in agreement.items() if s}
    vtype, secondary = T.visual_type(concepts, agreement_f)
    rsup = None
    if rarity is not None:
        rsup = bool(rarity.support(raw.box) >= float(cfg["features"]["rarity_support_min"]))
    meas_d = measurements_dict(meas, mask_method)
    unc = uncertainty_from(mean_a, rsup, float(q.overall), occluded, flags, status, degraded, comp_unc, mat_unc, cfg,
                           damage_agreement=dmg_a)
    if getattr(raw, "source", "pass1") == "rarity_rescue":
        w = cfg["features"]["uncertainty_weights"].get("rescue", 0.10)
        unc["score"] = round(min(1.0, unc["score"] + w), 3)
        unc["reasons"].append("found by zooming into a rarity-map hotspot after the first pass missed it")
        unc["level"] = level_of(unc["score"], cfg["features"]["uncertainty_levels"])
    return FindingFeatures(
        image_id=rec.image_id, finding_key=f"{rec.image_id}#{raw.idx}", box=raw.box, status=status, vtype=vtype,
        secondary_types=secondary, concepts=concepts, concept_agreement=agreement, component=comp,
        component_verified=comp_v, component_uncertain=comp_unc, material=mat, material_verified=mat_v,
        material_uncertain=mat_unc, observation=raw.observation, lookalike_flags=flags, damage_agreement=dmg_agree,
        rarity_support=rsup, measurements=meas_d, severity=severity_from(meas_d, cfg),
        indicators=T.indicators_for(concepts), uncertainty=unc,
        inside_user_mark=inside(raw.box, prepared.user_mark.bbox_norm if prepared.user_mark.present else None),
        scene_parts=list(scene_parts), quality=float(q.overall), occluded=occluded,
        detail=detail_score(raw.box, rec.width, rec.height, cfg), degraded=degraded,
        extra={"location": location_phrase(raw.box, comp)})
