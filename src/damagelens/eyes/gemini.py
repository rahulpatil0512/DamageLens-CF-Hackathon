"""Eye 2: Gemini (pass 1 = scene + findings, verification = yes/no re-checks on crops).

Speed rules: async client, structured JSON output, lowest thinking level, temperature 0, short prompts,
global concurrency limit, 15 s timeout + 1 retry. Every call is logged (model, ms, tokens).
The model may only answer with taxonomy IDs (enforced by the response schema).
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, ValidationError

from ..cfg import load_config
from ..taxonomy import load_taxonomy

T = load_taxonomy()
ConceptId = Literal[tuple(T.concept_text)]                                  # type: ignore[valid-type]
CheckId = Literal[tuple(list(T.concept_text) + list(T.lookalike_text))]     # type: ignore[valid-type]
ComponentId = Literal[tuple(T.components)]                                  # type: ignore[valid-type]
MaterialId = Literal[tuple(T.materials)]                                    # type: ignore[valid-type]
RoomId = Literal[tuple(T.room_types)]                                       # type: ignore[valid-type]
YNU = Literal["yes", "no", "unclear"]


# ----------------------------------------------------------------------------- response schemas
class P1Scene(BaseModel):
    relevant: bool = Field(description="true if a building part, fixture or damage-related object is visible")
    indoor: Optional[bool] = None
    room_type: RoomId = "unknown"
    framing: Literal["close_up", "medium", "wide", "unknown"] = "unknown"
    building_parts_visible: list[ComponentId] = []
    occluded_fraction: float = Field(0.0, description="0..1 share of the image covered by people, hands, animals or clutter")


class P1Finding(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalised 0-1000, tight around the damaged area")
    concepts: list[ConceptId] = Field(description="1-4 visible concept IDs describing this damage")
    component: ComponentId
    material: MaterialId
    observation: str = Field(description="what exactly is visible, max 25 words, no causes")
    confidence: Literal["high", "medium", "low"]


class Pass1Response(BaseModel):
    scene: P1Scene
    damage_visible: YNU
    findings: list[P1Finding] = []
    possible_false_alarms: list[str] = []
    scale_reference: Optional[str] = Field(None, description="object of known size near the damage (coin, card, A4 sheet, socket cover) or null")


class CheckAnswer(BaseModel):
    id: CheckId
    answer: YNU


class VerifyResponse(BaseModel):
    checks: list[CheckAnswer]
    damage_visible: YNU = Field(description="real damage visible in the CLOSE-UP (not normal texture, dirt, shadow or design)")
    component: ComponentId
    material: MaterialId


class AnyDamageResponse(BaseModel):
    damage_visible: YNU
    what: Optional[str] = None


class DamageGroup(BaseModel):
    numbers: list[int] = Field(description="finding numbers that show the same physical damage")


class GroupResponse(BaseModel):
    groups: list[DamageGroup]

    @field_validator("groups", mode="before")
    @classmethod
    def _plain_lists(cls, v):          # also accept [[1, 2], [3]] (tests, salvage)
        return [{"numbers": g} if isinstance(g, (list, tuple)) else g for g in (v or [])]

    def as_lists(self) -> list[list[int]]:
        return [list(g.numbers) for g in self.groups]


# ----------------------------------------------------------------------------- prompts
def _concept_list() -> str:
    lines = []
    for vtype in dict.fromkeys(T.concept_type.values()):
        ids = [c for c, t in T.concept_type.items() if t == vtype]
        lines.append(f"{vtype}: " + "; ".join(f"{c} = {T.concept_text[c]}" for c in ids))
    return "\n".join(lines)


PASS1_SYSTEM = f"""You analyse photos of building or property damage for a claims-processing system.
Report ONLY what is directly visible. Never state causes, costs, repairs, responsibility or insurance coverage.
If something could be normal (joint or grout lines, wood grain, stone pattern, shadows, reflections, dirt, decorative design),
do NOT report it as damage; list it in possible_false_alarms instead.
Use only the allowed IDs for concepts, components, materials and room types. Use "unknown" when unsure.
Findings: one per distinct damaged area, at most 5, most important first. Do not split one continuous damage into
several findings: if several things are visible in the same area (e.g. a stain with flaking paint), report ONE finding
with several concept IDs. box_2d = [ymin, xmin, ymax, xmax] normalised 0-1000, tight around the damage.
Each finding needs 1-4 concept IDs that are clearly visible. component = the building element the damage is ON
(a crack in a toilet bowl -> toilet; a stain on the wall below a pipe -> wall; indoor walls are never facade).
If no damage is visible, return damage_visible "no" and an empty findings list; use "unclear" if the image does not allow a judgement.
Allowed concept IDs (grouped by damage type):
{_concept_list()}"""

PASS1_USER = "Analyse this photo submitted with a property damage report."

VERIFY_SYSTEM = """You double-check one reported damage in a building photo. You get two crops of the same spot:
image 1 = close-up, image 2 = wider context. Answer strictly from what is visible in the close-up
(use the context image only to identify the component and material).
For every listed check answer yes, no or unclear. Do not assume damage; normal textures, joints, dirt, shadows and design
features are NOT damage. Use only the allowed IDs."""

VERIFY_PARAPHRASES = [
    "Is each of the following visible in the close-up?",
    "Check the close-up carefully. For each item, does the image really show it?",
    "A colleague reported the items below for this spot. Confirm or reject each one based only on the close-up.",
]

ANY_DAMAGE_SYSTEM = """You check building photos for visible damage. Normal wear-free surfaces, joints, grout lines, wood grain,
dirt, shadows, reflections and design features are not damage. Answer only from what is visible."""

ANY_DAMAGE_PARAPHRASES = [
    "Is any damage to the building, fixtures or surfaces visible in this photo?",
    "Look carefully at all surfaces in this photo. Is there visible damage (crack, hole, stain, moisture, mould, rust, breakage, peeling, deformation)?",
    "Would an inspector see any visible damage in this photo?",
]


GROUP_SYSTEM = """You merge duplicate reports in one property damage case. The photos of the case were analysed one by one,
and every reported damage area is drawn on the photos as a numbered box. The same physical damage often appears in several
photos (close-up and wide view, other angle) or is split into neighbouring boxes in one photo.
Put numbers in the same group when they show the SAME physical damage: the same spot, or one continuous damaged area,
on the same building element. Keep damages at different spots separate, even if they look alike (for example two separate
cracks). If you are not sure, keep them separate. Every number must appear in exactly one group."""


def group_user_prompt(lines: list[str]) -> str:
    return "Numbered findings (photo, type, component, what was seen):\n" + "\n".join(lines) + \
        "\nReturn the groups: every number exactly once; a number that matches no other is its own group."


def verify_user_prompt(paraphrase_idx: int, check_ids: list[str]) -> str:
    items = []
    for cid in check_ids:
        text = T.concept_text.get(cid) or T.lookalike_text.get(cid, cid)
        items.append(f"- {cid}: {text}")
    return VERIFY_PARAPHRASES[paraphrase_idx % len(VERIFY_PARAPHRASES)] + "\n" + "\n".join(items) + \
        "\nAlso give damage_visible, the component and the material of the damaged spot."


_CHECK_RE = re.compile(r'"id"\s*:\s*"([a-z_]+)"\s*,\s*"answer"\s*:\s*"(yes|no|unclear)"')
_FIELD_RE = {k: re.compile(r'"%s"\s*:\s*"([a-z_]+)"' % k) for k in ("damage_visible", "component", "material")}


def salvage_verify(text: str) -> Optional["VerifyResponse"]:
    """Recover a VerifyResponse from truncated or looping JSON (the model sometimes repeats the checks list)."""
    if not text:
        return None
    checks, seen = [], set()
    for cid, ans in _CHECK_RE.findall(text):
        if cid in seen or cid not in T.concept_text and cid not in T.lookalike_text:
            continue
        seen.add(cid)
        checks.append({"id": cid, "answer": ans})
    vals = {}
    for k, rx in _FIELD_RE.items():
        m = rx.search(text)
        vals[k] = m.group(1) if m else None
    if not checks or vals["damage_visible"] not in ("yes", "no", "unclear"):
        return None
    comp = vals["component"] if vals["component"] in T.components else "unknown"
    mat = vals["material"] if vals["material"] in T.materials else "unknown"
    try:
        return VerifyResponse(checks=checks, damage_visible=vals["damage_visible"], component=comp, material=mat)
    except ValidationError:
        return None


# ----------------------------------------------------------------------------- call log
@dataclass
class CallRecord:
    kind: str
    model: str
    ms: int
    tokens_in: int
    tokens_out: int
    ok: bool
    error: Optional[str] = None


@dataclass
class CallLog:
    records: list[CallRecord] = field(default_factory=list)

    def add(self, r: CallRecord) -> None:
        self.records.append(r)

    def totals(self, price: dict | None = None) -> dict:
        tin = sum(r.tokens_in for r in self.records)
        tout = sum(r.tokens_out for r in self.records)
        cost = None
        if price:
            c, known = 0.0, True
            for r in self.records:
                p = price.get(r.model)
                if not p:
                    known = False
                    break
                c += r.tokens_in / 1e6 * p["in"] + r.tokens_out / 1e6 * p["out"]
            cost = round(c, 6) if known else None
        return {"api_calls": len(self.records), "tokens_in": tin, "tokens_out": tout, "cost_eur_est": cost}


class EyeError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- client
class GeminiEyes:
    """Thin async wrapper. Construct once per process; safe to share between cases."""

    def __init__(self, cfg: dict | None = None, api_key: str | None = None):
        from google import genai
        from google.genai import types
        self.types = types
        self.cfg = cfg or load_config()
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise EyeError("GEMINI_API_KEY is not set")
        api = self.cfg["api"]
        self.client = genai.Client(api_key=key,
                                   http_options=types.HttpOptions(timeout=int(api["timeout_s"] * 1000)))
        self.sem = asyncio.Semaphore(int(api["max_concurrency"]))
        self._no_thinking_cfg: set[str] = set()   # models that rejected the thinking config

    # --- config helpers
    def _thinking(self, model: str):
        if model in self._no_thinking_cfg:
            return None
        level = self.cfg["models"].get("thinking_level")
        if not level:
            return None
        if model.startswith("gemini-2.5"):
            return self.types.ThinkingConfig(thinking_budget=0)
        return self.types.ThinkingConfig(thinking_level=str(level).upper())

    def _gen_config(self, model: str, system: str, schema, max_tokens: int, media_res: str | None):
        m = self.cfg["models"]
        kw = dict(system_instruction=system, temperature=float(m.get("temperature", 0.0)),
                  seed=int(m.get("seed", 42)), response_mime_type="application/json",
                  response_schema=schema, max_output_tokens=int(max_tokens))
        th = self._thinking(model)
        if th is not None:
            kw["thinking_config"] = th
        if media_res:
            kw["media_resolution"] = media_res
        return self.types.GenerateContentConfig(**kw)

    def _img(self, jpeg: bytes):
        return self.types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")

    # --- core call with timeout, retry, thinking fallback, parsing
    async def _call(self, kind: str, model: str, contents: list, system: str, schema, max_tokens: int,
                    media_res: str | None, log: CallLog):
        from google.genai import errors
        api = self.cfg["api"]
        attempts = 1 + int(api.get("retries", 1))
        last_err: Exception | None = None
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                async with self.sem:
                    resp = await asyncio.wait_for(
                        self.client.aio.models.generate_content(
                            model=model, contents=contents,
                            config=self._gen_config(model, system, schema, max_tokens, media_res)),
                        timeout=float(api["timeout_s"]) + 2)
                ms = int((time.perf_counter() - t0) * 1000)
                um = resp.usage_metadata
                tin = (um.prompt_token_count or 0) if um else 0
                tout = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
                parsed = resp.parsed if isinstance(resp.parsed, schema) else None
                if parsed is None:
                    try:
                        parsed = schema.model_validate(json.loads(resp.text or "{}"))
                    except (ValidationError, json.JSONDecodeError):
                        parsed = salvage_verify(resp.text or "") if schema is VerifyResponse else None
                        if parsed is None:
                            raise
                log.add(CallRecord(kind, model, ms, tin, tout, True))
                return parsed
            except errors.ClientError as e:   # 4xx
                ms = int((time.perf_counter() - t0) * 1000)
                msg = str(e)
                if e.code == 400 and "think" in msg.lower() and model not in self._no_thinking_cfg:
                    self._no_thinking_cfg.add(model)          # retry once without thinking config
                    log.add(CallRecord(kind, model, ms, 0, 0, False, "thinking config rejected"))
                    continue
                log.add(CallRecord(kind, model, ms, 0, 0, False, msg[:200]))
                last_err = e
                if e.code != 429:
                    break
            except (errors.ServerError, asyncio.TimeoutError, ValidationError, json.JSONDecodeError) as e:
                ms = int((time.perf_counter() - t0) * 1000)
                log.add(CallRecord(kind, model, ms, 0, 0, False, f"{type(e).__name__}: {str(e)[:160]}"))
                last_err = e
            if attempt < attempts - 1:
                await asyncio.sleep(0.4 + random.random() * 0.6)
        raise EyeError(f"{kind} failed: {last_err}")

    # --- public API
    async def pass1(self, api_jpeg: bytes, log: CallLog) -> Pass1Response:
        m = self.cfg["models"]
        return await self._call("pass1", m["pass1"], [self._img(api_jpeg), PASS1_USER], PASS1_SYSTEM,
                                Pass1Response, m["max_output_tokens_pass1"], m.get("pass1_media_resolution"), log)

    async def verify(self, close_jpeg: bytes, context_jpeg: bytes, check_ids: list[str], paraphrase_idx: int,
                     log: CallLog) -> VerifyResponse:
        m = self.cfg["models"]
        contents = [self._img(close_jpeg), self._img(context_jpeg), verify_user_prompt(paraphrase_idx, check_ids)]
        return await self._call("verify", m["verify"], contents, VERIFY_SYSTEM, VerifyResponse,
                                m["max_output_tokens_verify"], m.get("verify_media_resolution"), log)

    async def ping(self, model: str) -> int:
        """Smallest possible request: checks key + model name and opens the connection. Returns ms."""
        t = time.perf_counter()
        await asyncio.wait_for(self.client.aio.models.generate_content(
            model=model, contents="Reply with the single word OK.",
            config=self.types.GenerateContentConfig(max_output_tokens=32, temperature=0.0)),
            timeout=float(self.cfg["api"]["timeout_s"]) * 2)
        return int((time.perf_counter() - t) * 1000)

    async def group(self, photos: list[tuple[str, bytes]], lines: list[str], log: CallLog) -> GroupResponse:
        """One call that sees all photos with numbered boxes and returns which numbers are the same damage."""
        m = self.cfg["models"]
        contents: list = []
        for label, jpeg in photos:
            contents += [f"Photo {label}:", self._img(jpeg)]
        contents.append(group_user_prompt(lines))
        return await self._call("group", m.get("group") or m["pass1"], contents, GROUP_SYSTEM, GroupResponse,
                                int(m.get("max_output_tokens_group", 512)), m.get("group_media_resolution"), log)

    async def any_damage(self, api_jpeg: bytes, paraphrase_idx: int, log: CallLog) -> AnyDamageResponse:
        m = self.cfg["models"]
        prompt = ANY_DAMAGE_PARAPHRASES[paraphrase_idx % len(ANY_DAMAGE_PARAPHRASES)]
        return await self._call("any_damage", m["verify"], [self._img(api_jpeg), prompt], ANY_DAMAGE_SYSTEM,
                                AnyDamageResponse, 256, m.get("verify_media_resolution"), log)


def box2d_to_norm(box_2d: list[int] | list[float]) -> tuple[float, float, float, float]:
    """Gemini [ymin, xmin, ymax, xmax] in 0-1000 -> [x1, y1, x2, y2] in 0..1 (clamped, ordered, min size 1%)."""
    if len(box_2d) != 4:
        return (0.0, 0.0, 1.0, 1.0)
    y1, x1, y2, x2 = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_2d]
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 < 0.01:
        c = (x1 + x2) / 2
        x1, x2 = max(0.0, c - 0.005), min(1.0, c + 0.005)
    if y2 - y1 < 0.01:
        c = (y1 + y2) / 2
        y1, y2 = max(0.0, c - 0.005), min(1.0, c + 0.005)
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))
