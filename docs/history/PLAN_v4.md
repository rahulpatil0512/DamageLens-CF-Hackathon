# DamageLens: Main Plan (v4, time-first)

BrycLabs Challenge · Campus Founders Hackathon · 21–22 Nov 2026 · Team: Rahul (lead) + teammate
This file replaces the architecture in `BrycLabs_Architecture_and_Build_Plan.pdf` where they differ.
Phase codes A–F still match the PDF.

---

## 1. The plan in one page

**What we build:** a service that takes **one case** (1 to n photos of one damage report) and returns **one validated JSON**
with evidence-grounded damage features, in **seconds**.

**The founders' priority is time.** A user uploads photos and expects an analysis within seconds. So the design rule is:
**as few sequential steps as possible, everything else in parallel.**

**The x-factor, in six lines:**
1. **Two-speed answer.** A preliminary JSON after about 3 s, the verified JSON after about 6–8 s (streamed to the UI).
2. **Model sees, rules decide (concept bottleneck).** Gemini only reports *visible concepts* ("thin dark line", "dark speckled spots").
   Damage type and claim category are computed from verified concepts by fixed rules, so the same evidence always gives the same category and no category is invented.
3. **Proof by crop.** Every finding is re-checked on **full-resolution crops** by **3 differently worded questions at the same time**.
   Their agreement (3/3, 2/3, ≤1/3) is the uncertainty. This costs one call's latency, not three.
4. **A model-free witness.** Eye 1 (DINOv2 rarity map, < 1 s, runs locally in parallel) independently checks *where* something unusual is. No language model involved.
5. **Measured, not guessed.** Area, elongation and region count come from a mask inside each finding's box, never from model text.
6. **Privacy by design.** Faces are blurred locally before any image goes to an API (GDPR).

**Inputs and rules:**
- The **image is the only model input.** Folder names and `damage_evaluation.md` are used **only in evaluation code**, never passed to any model (CTO instruction).
- **One JSON per case.**
- No cause, cost, repair time or coverage verdict in the output. `null` when unknown.

**Deliverable form (recommendation):** a **small Python repository** (package + Gradio app + batch script) **plus one Colab notebook**
that installs the repo, runs the demo cases and the evaluation. The repo makes it a real, reusable end-to-end system for BrycLabs; the notebook satisfies "Python and notebooks preferred" and makes the judges' re-run one click.

---

## 2. Why this design (evidence from our own go/no-go run, 25 images, T4)

| Finding | Number | Design consequence |
|---|---|---|
| VLM full view detects well | 17/25 said damage; about 16 agree with folder titles, 4 misses | VLM is the main eye |
| Blind 2×2 zoom tiles | +2 detections out of 25, 4× cost, added invented labels ("mold", "rust") | No blind tiling. Zoom only **targeted** crops, used to **verify** |
| SAM 3 text prompts | labels in 21/25 images, "burn mark" in 11/25 including clean photos; missed cracked glass | SAM 3 dropped as detector; masks come from boxes |
| Eye 1 rarity map | pinpoints thin cracks and rusty valves; cannot tell damaged from clean images | Used only as a location witness and tie-breaker |
| VLM weak spots | component and material often wrong (toilet = "plastic", zinc roof = "wall/concrete") | Fixed vocabularies + separate verification questions |
| Local Qwen3-VL-8B on T4 | ~10 s per question, sequential | Gemini (parallel, seconds) as main; local stays as offline option and comparison |
| Users photograph damage up close | most images are close-ups | Full view + targeted crops is enough |

These rows are already presentation material: they are data-driven design decisions (evaluation criterion, 30%).

---

## 3. Architecture

```
                ┌────────────────────────── one case: 1..n photos, processed in parallel ─────────────────────────┐
 A  PREPARE     load + EXIF fix · quality (tile sharpness, exposure, resolution) · dedup (pHash) ·              ~0.3 s
  (local)       face blur · red-mark detection · API image (≤1536 px) + full-res kept for crops
       │
       ├─ PRE-GATE: unreadable / too small / black / extremely blurry → BLOCK (retake advice), no API call
       ▼
 B+C  ┌─ Gemini PASS 1 (structured JSON, thinking low/off): scene + findings with boxes + visible       ~2–4 s
 (parallel)  concepts + component/material from fixed lists
      └─ Eye 1 rarity map (local DINOv2-small, background thread)                                      <1 s
       │
       ├─ POST-GATE: not relevant (no building part, no mark) / occlusion > 0.7 → BLOCK or degraded
       ├─► stream PRELIMINARY JSON to UI  (status "preliminary", unverified)                            t≈3 s
       ▼
 D  VERIFY      per finding: context crop + close crop from FULL-RES (blurred) image                     ~1–3 s
  (parallel)    × 3 paraphrased yes/no checks (Gemini Flash-Lite), all at once  ·  box→mask (local)
       ▼
 E  FEATURES    concepts ≥2/3 verified → visual type (rules) → claim categories (rules: type × component)  <0.1 s
  (local rules) measurements from mask · location phrase from geometry · severity class · uncertainty ·
                case merge across photos (weights, dedup)
       ▼
 F  OUTPUT      Pydantic-validated JSON + evidence overlay images + per-stage timings  → FINAL to UI     t≈6–8 s
```

**Latency budget per case (target):** p50 ≤ 8 s, p95 ≤ 15 s, preliminary ≤ 4 s. Images of one case run concurrently,
so 3 photos cost about the same as 1. Timeouts: 15 s per API call, 1 retry. If D fails or times out, the final JSON is the
preliminary one with `verification: "unavailable"`; the system never hangs.

**Models (config, chosen by a 20-image benchmark on Saturday night):**
- Pass 1: a Gemini **Flash** model (quality matters most here).
- Pass 2 verification: a Gemini **Flash-Lite** model (simple yes/no, fastest).
- Thinking set to the lowest level, structured output (JSON schema), temperature 0.
- Check the exact model names in the AI Studio dropdown; they change often.

**Run modes:**
| | Interactive (Gradio demo) | Batch (dataset hand-in) |
|---|---|---|
| Gate BLOCK | show retake advice, stop (max 2 rounds) | continue in degraded mode, reason logged |
| Output | preliminary then final, streamed | final JSON per case written to disk |

**Case status (asymmetry rule):** a weak photo may prove damage but never prove absence.
- `damage_found`: ≥ 1 finding verified (≥ 2/3).
- `no_damage_visible`: ≥ 1 image passed the gate without warnings, occlusion ≤ 0.4, pass 1 found nothing,
  and one extra check "Is there any visible damage?" was negative (≤ 1/3).
- `insufficient_evidence`: everything else.

---

## 4. Output JSON (schema v2, trimmed)

Top-level keys (the UI and the batch script only rely on these):

```json
{
  "schema_version": "2.0",
  "case_id": "1xd79xr",
  "stage": "final",
  "case_status": "damage_found",
  "damage_present": "yes",
  "images": [{
    "image_id": "image_01",
    "file": {"format": "jpeg", "width": 4032, "height": 3024, "capture_time": null},
    "quality": {"sharpness": 0.81, "exposure": 0.92, "resolution": 1.0, "overall": 0.88},
    "gate": {"status": "PASS", "reasons": []},
    "image_score": 0.74,
    "scene": {"indoor": true, "room_type": "bathroom", "framing": "close_up",
              "building_parts_visible": ["wall", "tile"], "occluded_fraction": 0.05},
    "user_mark": {"present": false, "bbox_norm": null},
    "faces_blurred": 0,
    "duplicate_of": null
  }],
  "damages": [{
    "damage_id": "d1",
    "visual_damage_type": {"value": "biological_growth", "status": "visible", "confidence": 0.86},
    "claim_categories": [{"value": "mold_moisture", "status": "inferred"}],
    "component": {"value": "wall", "status": "visible", "verified": "3/3"},
    "material": {"value": "painted_plaster", "status": "inferred", "verified": "2/3"},
    "visible_concepts": [{"concept": "dark_speckled_spots", "agreement": "3/3"}],
    "location": {"description": "upper right of the wall, next to the pipe",
                 "best_view": {"image_id": "image_01", "bbox_norm": [0.58, 0.05, 0.76, 0.52]}},
    "measurements": {"area_share_image": 0.08, "elongation": 3.1, "region_count": 1,
                     "width_class": null, "absolute_size": null, "mask_method": "grabcut"},
    "severity": {"visible_extent_class": "moderate", "basis": "area 8% of image, 1 region"},
    "insurer_indicators": {"active_moisture": {"value": false, "status": "visible"},
                           "onset": {"value": "gradual", "status": "inferred"},
                           "previous_repair": {"value": false, "status": "visible"}},
    "evidence": {"observation": "grey-black dots in a vertical band along the wall corner",
                 "rarity_support": true, "verification_agreement": "3/3",
                 "source_images": [{"image_id": "image_01", "weight": 1.0}],
                 "overlay_file": "1xd79xr_d1.jpg"},
    "uncertainty": {"level": "low", "score": 0.15, "reasons": []}
  }],
  "case_summary": {"text": "One mold-like growth area on a painted plaster wall, visible in 1 photo.",
                   "damage_count": 1, "images_used": 1},
  "limitations": ["Cause not assessable from image", "No scale reference: sizes are relative"],
  "retake_advice": [],
  "run": {"pipeline_version": "0.4.0", "models": {"pass1": "...", "verify": "..."},
          "timings_ms": {"prepare": 280, "pass1": 2900, "rarity": 410, "verify": 1800,
                         "features": 12, "total": 5100},
          "api_calls": 7, "cost_eur_est": 0.004}
}
```

Enums (fixed, in `config/taxonomy.yaml`):
- `visual_damage_type`: crack, hole, break_detachment, surface_wear, coating_failure, staining, moisture_indicators,
  biological_growth, burn_soot, deformation, corrosion, joint_sealant_failure, previous_repair, other.
- `claim_categories` (multi-label, always `inferred`): water_damage, electrical, mold_moisture, heating_ac, plumbing,
  windows_doors, flooring, walls_ceiling, roof, facade, elevator, fire, pest, glass_breakage, burglary_vandalism,
  storm_hail, other. (`odor` kept in the enum but never assigned from images.)
- `status`: visible | inferred | not_assessable. `uncertainty.level`: low | medium | high.

---

## 5. Repository layout and ownership

```
damagelens/                      (GitHub repo)
├── README.md                    LEAD (final)        setup, run, results
├── CLAUDE.md                    LEAD                rules for every Claude session
├── requirements.txt             MEMBER
├── .env.example                 MEMBER              GEMINI_API_KEY=   (never commit .env)
├── config/
│   ├── default.yaml             LEAD                models, thresholds, concurrency, timeouts
│   └── taxonomy.yaml            LEAD                concepts, components, materials, mapping rules
├── src/damagelens/
│   ├── contracts.py             SHARED (given below, copy exactly; change only together)
│   ├── schema.py                LEAD                Pydantic output models
│   ├── prep/  io.py quality.py privacy.py marks.py dedup.py encode.py    MEMBER  (Phase A)
│   ├── gate.py                  MEMBER              pre/post gate + retake advice
│   ├── eyes/rarity.py           MEMBER              Eye 1
│   ├── masks.py                 MEMBER              box → mask + measurements
│   ├── viz.py                   MEMBER              evidence overlays
│   ├── eyes/gemini.py           LEAD                client, pass 1
│   ├── verify.py                LEAD                Phase D
│   ├── features.py              LEAD                Phase E rules
│   ├── merge.py                 LEAD                case merge, weights
│   ├── pipeline.py              LEAD                orchestration, streaming, timings
│   └── pipeline_stub.py         MEMBER              fake pipeline returning sample JSON (until merge)
├── app/gradio_app.py            MEMBER              UI
├── scripts/run_batch.py         MEMBER              dataset run, parallel, resumable
├── scripts/benchmark_models.py  LEAD                pick Gemini models (speed vs quality)
├── eval/                        LEAD                evaluation (only place that reads damage_evaluation.md)
├── notebooks/DamageLens_demo_and_eval.ipynb   LEAD
└── tests/                       both                one test per public function
```

**Merge rule:** the member builds against `contracts.py` and `pipeline_stub.py`. After merge, `pipeline_stub` is replaced by the
real `pipeline`, with the same function names and the same event format. Nobody edits `contracts.py` or the schema without the lead.

---

## 6. The shared contract (`src/damagelens/contracts.py`, copy exactly)

```python
"""Shared data contracts between Phase A/B helpers (member) and the pipeline (lead).
Boxes are ALWAYS normalised [x1, y1, x2, y2] in 0..1, relative to the full-resolution, EXIF-corrected image."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np

BoxNorm = tuple[float, float, float, float]
GateStatus = Literal["PASS", "PASS_WITH_WARNING", "BLOCK"]


@dataclass
class ImageRecord:
    case_id: str
    image_id: str                 # file stem, e.g. "image_02_1"
    path: str
    rgb: np.ndarray               # H x W x 3 uint8, EXIF-corrected, full resolution
    width: int
    height: int
    file_format: str              # "jpeg", "png", "heic", ...
    capture_time: Optional[str]   # ISO string from EXIF or None; never GPS
    sha1: str
    phash: str                    # 64-bit perceptual hash as hex


@dataclass
class Quality:
    sharpness: float              # 0..1  (90th-percentile tile Laplacian, normalised)
    exposure: float               # 0..1  (1 = well exposed)
    resolution: float             # 0..1  (1 = short side >= 1080 px)
    overall: float                # geometric mean of the three
    hard_fail: bool
    warnings: list[str] = field(default_factory=list)   # codes, e.g. "low_light", "blurry", "low_resolution"
    fail_reasons: list[str] = field(default_factory=list)


@dataclass
class UserMark:
    present: bool
    bbox_norm: Optional[BoxNorm] = None
    kind: Optional[str] = None    # "circle" | "arrow" | "stroke"


@dataclass
class Prepared:
    record: ImageRecord
    quality: Quality
    user_mark: UserMark
    faces_blurred: int
    rgb_safe: np.ndarray          # full-res copy with faces blurred: the ONLY array used for API calls and crops
    api_jpeg: bytes               # rgb_safe downscaled to long side <= cfg max (default 1536), JPEG q=90
    duplicate_of: Optional[str] = None
    timings_ms: dict[str, int] = field(default_factory=dict)


@dataclass
class SceneInfo:                  # produced by the lead's Gemini pass 1, consumed by gate.post_check
    relevant: bool                # building part or damage-related object visible
    indoor: Optional[bool]
    room_type: Optional[str]
    framing: Literal["close_up", "medium", "wide", "unknown"]
    building_parts_visible: list[str]
    occluded_fraction: float      # 0..1, estimated


@dataclass
class GateDecision:
    status: GateStatus
    reasons: list[str]            # machine codes
    retake_advice: list[str]      # short user-facing sentences (English)


@dataclass
class RarityResult:
    grid: np.ndarray              # h x w float32 rarity scores (patch grid)
    hotspots: list[BoxNorm]       # up to 5 boxes, strongest first
    seconds: float

    def support(self, box: BoxNorm) -> float:
        """Share of the image's top-5% rarity patches that fall inside box (0..1)."""
        g = self.grid
        h, w = g.shape
        thr = np.quantile(g, 0.95)
        ys, xs = np.nonzero(g >= thr)
        if len(xs) == 0:
            return 0.0
        cx, cy = (xs + 0.5) / w, (ys + 0.5) / h
        x1, y1, x2, y2 = box
        inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        return float(inside.mean())


@dataclass
class MaskResult:
    mask: np.ndarray              # bool, at the working resolution given by `scale`
    scale: float                  # working_width / full_width
    method: str                   # "grabcut" | "sam2" | "box"
    seconds: float


@dataclass
class Measurements:
    area_share_image: float       # mask pixels / image pixels
    area_share_box: float
    elongation: float             # major/minor axis of the largest region (1 = round)
    region_count: int
    width_class: Optional[str]    # "hairline" | "narrow" | "wide" for elongated regions, else None
```

**Pipeline interface the UI and batch script call** (stub now, real after merge):

```python
async def analyze_case(image_paths: list[str], case_id: str, mode: str = "batch") -> dict   # final JSON (schema v2)

async def analyze_case_stream(image_paths: list[str], case_id: str, mode: str = "interactive"):
    """Async generator yielding events:
    {"event": "prepared",    "case_id": ..., "images": [{"image_id", "quality", "gate"}], "elapsed_ms": int}
    {"event": "blocked",     "case_id": ..., "retake_advice": [str], "elapsed_ms": int}     # interactive only, then stops
    {"event": "preliminary", "result": <schema v2 dict, stage="preliminary">, "elapsed_ms": int}
    {"event": "final",       "result": <schema v2 dict, stage="final">, "overlays": {damage_id: path}, "elapsed_ms": int}
    """
```

---

## 7. Evaluation plan (30% + 20% of the score)

All evaluation code lives in `eval/` and is the **only** code allowed to read `damage_evaluation.md` or folder names.

| ID | Test | Metric |
|---|---|---|
| E-0 | Go/no-go run (done) | design decisions in section 2 |
| E-1 | Manual review: 50 stratified cases, both team members label independently (presence, visual type, component, material, box) | inter-rater agreement (Cohen's kappa); field accuracy vs consensus |
| E-2 | Unsupported claims: reviewers mark each JSON claim supported / unsupported | % unsupported, **pass 1 alone vs after verification** (shows Phase D works) |
| E-3 | Notes agreement: our JSON vs `damage_evaluation.md` (unreviewed, so "agreement", not accuracy) | agreement on type/component per case; disagreement analysis |
| E-4 | Clean-crop negatives: crops far from findings must give `no damage` | false-positive rate |
| E-5 | Robustness: blur, darken, rotate, JPEG-compress 30 images | % findings unchanged |
| E-6 | Stability: same 30 cases run 3 times | agreement on status/type/component |
| E-7 | **Latency:** p50/p95 per stage and per case; preliminary vs final time; 1 vs 3 images per case | ms; BrycLabs' priority |
| E-8 | Model comparison: Flash vs Flash-Lite vs local Qwen3-VL-8B (go/no-go numbers) | quality on E-1 subset, latency, € per image vs BrycLabs' €0.10 |
| E-9 | Ablations: no verification / no rarity / no rules (direct model category) | E-1/E-2 metrics |

Honest limits to state: 50 labels cannot prove accuracy at scale; notes are unreviewed; agreement ≠ truth; sizes are relative without a scale reference.

---

## 8. Timeline (two people)

| When | Lead (Rahul + Claude) | Member (+ his Claude Opus 5.5, high) |
|---|---|---|
| **Sat 20:00–24:00** | contracts, schema, taxonomy, Gemini pass 1 + verify, model benchmark on 20 images | repo skeleton, Phase A, gate, rarity, masks, viz, stub pipeline, Gradio app on the stub |
| **Sat night** | features + merge + pipeline | batch runner; push to GitHub |
| **Sun 08:00–11:00** | **merge** (Claude Code on the repo), end-to-end on 10 cases, fix | manual review labelling (E-1), demo cases |
| **Sun 11:00–12:00** | full dataset batch run; **feature freeze 12:00** | UI polish with real outputs |
| **Sun afternoon** | evaluation tables (E-1…E-9), failure gallery, notebook, README | slides, demo recording backup, rehearsal |

**Cut order if late:** E-9 ablations → insurer indicators → SAM2 masks (keep GrabCut) → E-5 → rarity support in uncertainty.
**Never cut:** verification (D), schema validation, timings log, E-1, E-2, E-7.
