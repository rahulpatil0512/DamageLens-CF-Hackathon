"""Quality/relevance gate with friendly retake advice.

* ``pre_check`` runs right after Phase A (no API call needed): BLOCK on hard quality failures.
* ``post_check`` runs after the lead's Gemini pass 1, when scene relevance and occlusion are known.

Statuses: ``PASS`` | ``PASS_WITH_WARNING`` | ``BLOCK``. ``reasons`` are machine codes; ``retake_advice`` holds
short English sentences for the user (empty when the photo is fine).
"""
from __future__ import annotations

from damagelens.contracts import GateDecision, Quality, SceneInfo, UserMark
from damagelens.settings import cfg
from damagelens.timing import log_time

ADVICE: dict[str, str] = {
    "blurry": "Hold the phone steady and tap the damage to focus before taking the photo.",
    "dark": "Turn on the lights or use the flash; the photo is too dark.",
    "bright": "Avoid direct light or reflections on the damaged surface.",
    "glare": "Avoid direct light or reflections on the damaged surface.",
    "low_resolution": "Please send the original photo, not a screenshot or a compressed copy.",
    "occluded": "Move objects that cover the damaged area, or photograph it from another angle.",
    "not_relevant": "Please photograph the damaged part of the building (wall, floor, window, pipe…).",
    "unreadable": "The file could not be opened; please send a JPG or PNG photo.",
}
GENERAL_TIP = "One close-up of the damage and one wider photo showing where it is helps most."


def advice_for(codes: list[str]) -> list[str]:
    """Map reason/warning codes to unique advice sentences (in order), plus the general tip if any advice."""
    out: list[str] = []
    for c in codes:
        s = ADVICE.get(c)
        if s and s not in out:
            out.append(s)
    if codes and GENERAL_TIP not in out:
        out.append(GENERAL_TIP)
    return out


def _decide(block: list[str], warn: list[str]) -> GateDecision:
    reasons = list(dict.fromkeys(block + warn))
    status = "BLOCK" if block else ("PASS_WITH_WARNING" if warn else "PASS")
    return GateDecision(status=status, reasons=reasons, retake_advice=advice_for(reasons))


@log_time
def pre_check(q: Quality) -> GateDecision:
    """BLOCK if ``q.hard_fail``; PASS_WITH_WARNING if ``q.warnings``; else PASS."""
    block = list(q.fail_reasons) if q.hard_fail else []
    if q.hard_fail and not block:
        block = ["quality"]
    warn = [w for w in q.warnings if w not in block]
    return _decide(block, warn)


@log_time
def post_check(q: Quality, scene: SceneInfo, mark: UserMark) -> GateDecision:
    """``pre_check`` plus scene rules.

    BLOCK if the scene is not relevant and there is no user mark, or occlusion > ``gate.occl_hard`` (0.70);
    warning ``occluded`` if occlusion > ``gate.occl_soft`` (0.40); warning ``no_building_part`` if no building
    part is visible.
    """
    pre = pre_check(q)
    block = [r for r in pre.reasons if r in q.fail_reasons] if pre.status == "BLOCK" else []
    warn = [r for r in pre.reasons if r not in block]
    occ = float(scene.occluded_fraction or 0.0)
    if not scene.relevant and not mark.present:
        block.append("not_relevant")
    if occ > cfg("gate.occl_hard", 0.70):
        block.append("occluded")
    elif occ > cfg("gate.occl_soft", 0.40):
        warn.append("occluded")
    if not scene.building_parts_visible:
        warn.append("no_building_part")
    return _decide(block, [w for w in warn if w not in block])
