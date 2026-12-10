"""Phase D: proof by crop.

Each pass-1 finding is re-checked on full-resolution crops (close-up + context) by N differently worded
questions sent concurrently (latency of one call, not N). Each paraphrase also gets a small, seeded crop
jitter, so answers are varied but reproducible. The checks include the finding's concepts plus "look-alike"
items (normal joint, dirt, shadow...) that catch false alarms. Agreement = share of "yes" answers.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from .eyes.gemini import CallLog, GeminiEyes, box2d_to_norm
from .taxonomy import load_taxonomy

T = load_taxonomy()
BoxNorm = tuple[float, float, float, float]


@dataclass
class RawFinding:
    image_id: str
    idx: int
    box: BoxNorm
    concepts: list[str]
    component: str
    material: str
    observation: str
    confidence: str
    source: str = "pass1"            # "pass1" | "rarity_rescue" (found by zooming into an Eye-1 hotspot)

    @classmethod
    def from_pass1(cls, image_id: str, idx: int, f) -> "RawFinding":
        concepts = list(dict.fromkeys(f.concepts))[:4]
        return cls(image_id, idx, box2d_to_norm(f.box_2d), concepts, f.component, f.material,
                   (f.observation or "").strip(), f.confidence)


@dataclass
class VerifiedFinding:
    raw: RawFinding
    status: str                      # "verified" | "rejected" | "unverified"
    kept_concepts: list[str]
    concept_agreement: dict[str, tuple[int, int]] = field(default_factory=dict)   # id -> (yes, n)
    lookalike_flags: list[str] = field(default_factory=list)
    damage_votes: tuple[int, int] = (0, 0)
    component: str = "unknown"
    component_votes: tuple[int, int] = (0, 0)
    material: str = "unknown"
    material_votes: tuple[int, int] = (0, 0)
    reason: Optional[str] = None

    @property
    def kept(self) -> bool:
        return self.status in ("verified", "unverified")

    def agreement_str(self, cid: str) -> Optional[str]:
        a = self.concept_agreement.get(cid)
        return f"{a[0]}/{a[1]}" if a and a[1] else None

    def mean_agreement(self) -> Optional[float]:
        vals = [self.concept_agreement[c][0] / self.concept_agreement[c][1]
                for c in self.kept_concepts if self.concept_agreement.get(c, (0, 0))[1]]
        return sum(vals) / len(vals) if vals else None


def _seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def jitter_box(box: BoxNorm, amount: float, seed: int) -> BoxNorm:
    """Seeded +-amount shift and scale of a normalised box (k = 0 paraphrase uses the original box)."""
    if amount <= 0 or seed == 0:
        return box
    rng = random.Random(seed)
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2 + rng.uniform(-amount, amount) * w
    cy = (y1 + y2) / 2 + rng.uniform(-amount, amount) * h
    s = 1 + rng.uniform(-amount, amount)
    w, h = w * s, h * s
    nb = (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2))
    return tuple(round(v, 4) for v in nb)  # type: ignore[return-value]


def _majority(first: str, votes: list[str]) -> tuple[str, int, int, bool]:
    """Majority over pass-1 answer + verifier answers. Returns (value, verifier_agree, n_verifiers, uncertain)."""
    allv = [first] + votes
    counts = Counter(v for v in allv if v != "unknown")
    if not counts:
        return "unknown", 0, len(votes), True
    best, cnt = counts.most_common(1)[0]
    tie = len(counts) > 1 and counts.most_common(2)[1][1] == cnt
    if tie and first in counts and counts[first] == cnt:
        best = first
    agree = sum(1 for v in votes if v == best)
    return best, agree, len(votes), (cnt < 2 or tie)


def _cancel_all(tasks: list) -> None:
    """Cancel unfinished calls; mark finished ones as retrieved (no 'exception never retrieved' warnings)."""
    for t in tasks:
        if not t.done():
            t.cancel()
        elif not t.cancelled():
            t.exception()


def _yes_counts(ok: list, checks: list[str]) -> Counter:
    yes: Counter = Counter()
    for r in ok:
        seen = set()
        for c in r.checks:
            if c.id in checks and c.id not in seen and c.answer == "yes":
                yes[c.id] += 1
            seen.add(c.id)
    return yes


def _settled(ok: list, remaining: int, need: int, checks: list[str]) -> bool:
    """True when the remaining answers cannot change any keep/reject decision."""
    if remaining <= 0:
        return True
    dmg = sum(1 for r in ok if r.damage_visible == "yes")
    if dmg + remaining < need:                 # can no longer reach the quorum -> rejected
        return True
    if dmg < need:
        return False
    yes = _yes_counts(ok, checks)
    return all(yes[c] >= need or yes[c] + remaining < need for c in checks)


async def verify_finding(eyes: GeminiEyes, rgb_safe, raw: RawFinding, cfg: dict, crop_fn: Callable,
                         log: CallLog, case_id: str) -> VerifiedFinding:
    vcfg, icfg = cfg["verification"], cfg["images"]
    early_stop = bool(vcfg.get("early_stop", True))
    n = int(vcfg["n_paraphrases"])
    thr = float(vcfg["keep_threshold"])
    vtype, _ = T.visual_type(raw.concepts)
    lookalikes = [l for l in T.lookalikes_for(vtype, int(vcfg["max_lookalikes"]))]
    checks = list(dict.fromkeys(raw.concepts + lookalikes))

    async def one(k: int):
        jb = jitter_box(raw.box, float(vcfg["jitter"]), 0 if k == 0 else _seed(case_id, raw.image_id, raw.idx, k))
        close, ctx = await asyncio.gather(
            asyncio.to_thread(crop_fn, rgb_safe, jb, icfg["crop_close_pad"], icfg["crop_max_side"], icfg["crop_min_side_px"]),
            asyncio.to_thread(crop_fn, rgb_safe, jb, icfg["crop_context_pad"], icfg["crop_max_side"], icfg["crop_min_side_px"]))
        return await eyes.verify(close, ctx, checks, k, log)

    need = max(1, math.ceil(thr * n - 1e-9))          # 2 of 3
    tasks = [asyncio.create_task(one(k)) for k in range(n)]
    ok: list = []
    failed = 0
    try:
        for fut in asyncio.as_completed(tasks):          # quorum early stop: decide at the 2nd answer when possible
            try:
                ok.append(await fut)
            except Exception:
                failed += 1
            if early_stop and _settled(ok, n - len(ok) - failed, need, checks):
                break
    finally:
        _cancel_all(tasks)
    if not ok:
        return VerifiedFinding(raw, "unverified", list(raw.concepts), component=raw.component,
                               material=T.plausible_material(raw.component, raw.material),
                               reason="verification calls failed")
    m = len(ok)
    need = max(1, math.ceil(thr * (n - failed) - 1e-9))   # failed calls lower the bar (ratio over possible answers)
    yes = _yes_counts(ok, checks)
    agreement = {c: (yes[c], m) for c in checks}
    kept = [c for c in raw.concepts if yes[c] >= need]
    flags = [l for l in lookalikes if yes[l] >= need]
    dmg_yes = sum(1 for r in ok if r.damage_visible == "yes")
    comp, comp_agree, comp_n, _ = _majority(raw.component, [r.component for r in ok])
    mat, mat_agree, mat_n, _ = _majority(raw.material, [r.material for r in ok])
    mat = T.plausible_material(comp, mat)
    vf = VerifiedFinding(raw, "verified", kept, agreement, flags, (dmg_yes, m), comp, (comp_agree, comp_n),
                         mat, (mat_agree, mat_n))
    if dmg_yes < need:
        vf.status = "rejected"
        vf.reason = "damage not confirmed" + (f" (looks like: {', '.join(flags)})" if flags else "")
    elif not kept:
        vf.status = "rejected"
        vf.reason = "no reported concept confirmed"
    return vf


async def any_damage_check(eyes: GeminiEyes, api_jpegs, n: int, log: CallLog,
                           stop_on_yes: bool = True) -> tuple[int, int]:
    """Whole-image re-check used before claiming `no_damage_visible`, on every candidate photo.
    Returns (answers that are not "no", answers). Stops at the first non-"no" answer: one is enough to forbid
    a no-damage claim."""
    if isinstance(api_jpegs, (bytes, bytearray)):
        api_jpegs = [api_jpegs]
    tasks = [asyncio.create_task(eyes.any_damage(j, k, log)) for j in api_jpegs for k in range(n)]
    yes = answered = 0
    try:
        for fut in asyncio.as_completed(tasks):
            try:
                r = await fut
            except Exception:
                continue
            answered += 1
            if r.damage_visible != "no":
                yes += 1
                if stop_on_yes:
                    break
    finally:
        _cancel_all(tasks)
    return yes, answered
