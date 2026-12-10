# Sub-plan: Member half (Phase A, gate, Eye 1, masks, overlays, UI, batch runner)

**How to use:** upload this file **and** `PLAN.md` to Claude (Opus 5.5, high effort). Then say:
*"Build everything in SUBPLAN_MEMBER.md, module by module, in the order of section 9. Follow PLAN.md section 6 exactly."*

---

## 0. Instructions for Claude (read first)

You are building half of a Python repository called `damagelens`. The other half (Gemini calls, verification,
feature rules, orchestration) is built separately and merged later, so:

1. **Copy `src/damagelens/contracts.py` exactly from PLAN.md section 6.** Do not rename, add or remove fields.
2. Build **only** the files marked MEMBER in PLAN.md section 5. Do not create `schema.py`, `eyes/gemini.py`,
   `verify.py`, `features.py`, `merge.py` or `pipeline.py`; the lead builds them.
3. Everything must run on **CPU** (laptop) and use a GPU automatically if one is available.
4. **Speed matters most.** Every function logs its time. Targets are given per function.
5. Python 3.11+, type hints, docstrings, no notebooks inside `src/`.
6. **Never read `.md` files from the dataset**, and never pass folder names into any model or image function.
   The dataset folder contains `damage_evaluation.md` files that are for evaluation only.
7. One `pytest` test per public function, on small synthetic images (no downloads in tests).
8. Config values come from `config/default.yaml` (lead owns it). Until it exists, read the defaults listed in this file
   via a small `damagelens/settings.py` helper with these defaults; the lead will align the keys at merge.

---

## 1. Repository skeleton (create first)

```
damagelens/
├── requirements.txt
├── .env.example            # GEMINI_API_KEY=
├── .gitignore              # .env, outputs/, __pycache__/, *.pyc, data/
├── src/damagelens/__init__.py
├── src/damagelens/contracts.py         # copied from PLAN.md
├── src/damagelens/settings.py          # defaults below + optional YAML override
├── src/damagelens/prep/{__init__,io,quality,privacy,marks,dedup,encode}.py
├── src/damagelens/gate.py
├── src/damagelens/eyes/{__init__,rarity}.py
├── src/damagelens/masks.py
├── src/damagelens/viz.py
├── src/damagelens/pipeline_stub.py
├── app/gradio_app.py
├── scripts/run_batch.py
├── samples/sample_final.json           # copy of PLAN.md section 4 JSON
└── tests/
```

`requirements.txt`: numpy, opencv-python-headless, pillow, pillow-heif, imagehash, pyyaml, torch, transformers,
gradio (v5), pydantic>=2, google-genai, python-dotenv, pytest, pandas, tqdm.
Use `pip install -e .` with a minimal `pyproject.toml` (package dir `src`).

Default settings (`settings.py`):
```python
DEFAULTS = {
  "api_max_side": 1536, "api_jpeg_quality": 90,
  "work_max_side": 1024,                 # for quality/marks/grabcut computations
  "gate": {"min_short_side_hard": 480, "min_short_side_soft": 720,
           "sharp_hard": 0.15, "sharp_soft": 0.30,
           "lum_hard": [0.05, 0.95], "lum_soft": [0.15, 0.85], "clip_hard": 0.50,
           "occl_hard": 0.70, "occl_soft": 0.40},
  "rarity": {"model": "facebook/dinov2-with-registers-small", "long_side": 448,
             "k_fraction": 0.03, "exclude_radius": 1},
  "mask": {"method": "grabcut", "iters": 3},
  "batch": {"concurrency_cases": 8},
}
```

---

## 2. Phase A: `prep/` (target: whole phase ≤ 0.3 s per 12 MP image on CPU)

### `prep/io.py`
`load_image(path: str, case_id: str, image_id: str | None = None) -> ImageRecord`
- Open with Pillow (+ `pillow_heif.register_heif_opener()`), `ImageOps.exif_transpose`, convert to RGB, `np.asarray`.
- `image_id` default = file stem. `file_format` from Pillow format, lower-case.
- `capture_time` from EXIF DateTimeOriginal (36867) or DateTime (306) as ISO string; **never read GPS**.
- `sha1` of file bytes; `phash` via `imagehash.phash` on a 256-px copy (hex string).
- Raise `ValueError("unreadable")` for files Pillow cannot open.

`list_case_images(case_dir: str) -> list[str]`: image files only (jpg, jpeg, png, webp, heic, heif, bmp, tif, tiff),
sorted, **ignoring `.md` and every non-image file**.

### `prep/quality.py`
`assess_quality(rec: ImageRecord) -> Quality`
- Work on a copy resized to long side `work_max_side` (1024), grayscale.
- **Sharpness (tile-based, not global):** split into 8×8 tiles, Laplacian variance per tile, take the **90th percentile**
  (a plain white wall must not look blurry). Normalise: `min(1, p90 / 300)`.
- **Exposure:** mean luminance L in 0..1 and share of clipped pixels (<0.02 or >0.98).
  `exposure = 1 - min(1, 2*abs(L-0.5)**1.5 + clipped_share)` (simple, monotone; document it).
- **Resolution:** `min(1, short_side / 1080)` on the original size.
- `overall` = geometric mean.
- Hard fail if: short side < 480, or sharpness < 0.15, or L outside [0.05, 0.95], or clipped share > 0.5.
  Warnings (codes): `low_resolution` (< 720), `blurry` (< 0.30), `dark` / `bright` (L outside [0.15, 0.85]), `glare`
  (clipped bright > 0.10).

### `prep/privacy.py`
`blur_faces(rgb: np.ndarray) -> tuple[np.ndarray, int]`
- OpenCV **YuNet** face detector (`cv2.FaceDetectorYN`, ONNX model `face_detection_yunet_2023mar.onnx`, downloaded once
  to `~/.cache/damagelens/`; fall back to a Haar cascade if the download fails).
- Run on a ≤ 640-px copy, map boxes back to full resolution, pad 20%, strong Gaussian blur (kernel ≈ box size / 3, odd).
- Return the blurred copy and the face count. Target ≤ 30 ms.

### `prep/marks.py`
`find_user_mark(rgb: np.ndarray) -> UserMark` (users draw red/orange circles or arrows on photos)
- On a ≤ 768-px copy: HSV mask of **highly saturated** red/orange (H in [0,12]∪[165,180], S > 150, V > 120),
  morphological close, contours.
- Accept a contour only if it looks **drawn, not like an object**: thin stroke (area / (perimeter × median stroke width) check,
  or solidity < 0.5), and either (a) roughly closed loop (circle/ellipse: `cv2.fitEllipse`, hollow interior) or
  (b) arrow-like elongated stroke. Red towels, bricks and pipes must be rejected (filled, thick, low curvature).
- `bbox_norm` = for a loop, the loop's bounding box; for an arrow, a box extended 30% beyond the arrow tip in its direction.
- Return `UserMark(False)` when unsure. Precision beats recall here.

### `prep/dedup.py`
`find_duplicates(records: list[ImageRecord], max_hamming: int = 6) -> dict[str, str | None]`
- Within one case: if pHash Hamming distance ≤ 6, mark the later image as `duplicate_of` the earlier one.

### `prep/encode.py`
- `to_jpeg(rgb, max_side, quality=90) -> bytes`
- `crop_to_jpeg(rgb, box_norm, pad=0.15, max_side=1024, min_side_px=256) -> bytes`: crop from the **full-resolution**
  array with padding (clamped), upscale tiny crops to at least `min_side_px`, then encode. Used by the lead for verification crops.

### `prep/__init__.py`
`prepare_image(path, case_id, image_id=None) -> Prepared`: load → quality → blur_faces → find_user_mark → api_jpeg;
fill `timings_ms` per step. `prepare_case(paths, case_id) -> list[Prepared]`: runs `prepare_image` for all images in a
thread pool, then `find_duplicates`, and sets `duplicate_of`. Unreadable files are skipped and returned in a second list
`excluded: list[dict(image_id, reason)]`.

---

## 3. Gate: `gate.py`

Two functions, because scene relevance only exists after the lead's Gemini pass 1:

```python
def pre_check(q: Quality) -> GateDecision
    # BLOCK if q.hard_fail; PASS_WITH_WARNING if q.warnings; else PASS.

def post_check(q: Quality, scene: SceneInfo, mark: UserMark) -> GateDecision
    # starts from pre_check; BLOCK if (not scene.relevant and not mark.present) or scene.occluded_fraction > 0.70;
    # warning "occluded" if > 0.40; warning "no_building_part" if scene.building_parts_visible is empty.
```

`retake_advice` sentences (map from codes, short, friendly, English):
- blurry → "Hold the phone steady and tap the damage to focus before taking the photo."
- dark → "Turn on the lights or use the flash; the photo is too dark."
- bright/glare → "Avoid direct light or reflections on the damaged surface."
- low_resolution → "Please send the original photo, not a screenshot or a compressed copy."
- occluded → "Move objects that cover the damaged area, or photograph it from another angle."
- not_relevant → "Please photograph the damaged part of the building (wall, floor, window, pipe…)."
- unreadable → "The file could not be opened; please send a JPG or PNG photo."
Always add: "One close-up of the damage and one wider photo showing where it is helps most."

---

## 4. Eye 1: `eyes/rarity.py` (target ≤ 0.5 s CPU, ≤ 0.1 s GPU)

```python
class RarityModel:
    def __init__(self, model_name=..., device=None)   # load once, keep in memory; fp16 on GPU, fp32 on CPU
    def run(self, rgb: np.ndarray) -> RarityResult
```
Algorithm (already validated in our go/no-go notebook; port it):
1. Resize so the long side is 448 and both sides are multiples of 14; ImageNet normalisation.
2. DINOv2-with-registers **small**: patch tokens = `last_hidden_state[0, 1 + num_register_tokens:]`.
3. L2-normalise; cosine similarity matrix; mask out patches within Chebyshev distance ≤ 1 of each other;
   `k = max(5, 3% of patches)`; score = 1 − mean of the top-k similarities. Reshape to the grid.
4. Hotspots: threshold `mean + 2·std`, connected components on the grid, boxes of the 5 largest, normalised.
Provide a module-level lazy singleton `get_rarity_model()` so the pipeline loads it once.

---

## 5. Masks and measurements: `masks.py` (target ≤ 0.3 s per box on CPU)

```python
def box_to_mask(rgb: np.ndarray, box: BoxNorm, method: str = "grabcut") -> MaskResult
def measure(mres: MaskResult, box: BoxNorm, full_w: int, full_h: int) -> Measurements
```
- Work on a copy with long side 1024 (store `scale`).
- **GrabCut** (`cv2.grabCut`, `GC_INIT_WITH_RECT`, 3 iterations) inside the box padded by 5%. If the result covers
  < 2% or > 95% of the box, fall back to method "box" (whole box = mask).
- Optional `method="sam2"`: only if a GPU is available and `transformers` SAM 2 loads; box-prompted. Keep GrabCut as default.
- `measure`: `area_share_image`, `area_share_box`, `region_count` (connected components > 0.5% of box area),
  `elongation` = major/minor axis from `cv2.fitEllipse` on the largest region (1.0 if it fails),
  `width_class` for elongation ≥ 4: estimate mean width = region area / skeleton length
  (`cv2.ximgproc.thinning` if available, else area / major axis); in pixels at full resolution:
  < 4 px "hairline", < 15 px "narrow", else "wide". Otherwise `None`.

---

## 6. Overlays: `viz.py`

`render_case_overlays(prepared: list[Prepared], result: dict, masks: dict[str, MaskResult] | None, out_dir: str) -> dict[str, str]`
- For each damage in `result["damages"]`: take `location.best_view` (image_id, bbox_norm), draw on the **faces-blurred**
  image (long side 1280): semi-transparent mask (if given), box, label `d1 · crack · wall · 3/3`. Colour by
  `uncertainty.level` (low green, medium amber, high red).
- One extra overview image per photo with all its damages.
- Return `{damage_id: file_path}`. Also `render_rarity(rgb, rarity: RarityResult) -> PIL.Image` (heatmap overlay).

---

## 7. Stub pipeline: `pipeline_stub.py`

Same names and event format as PLAN.md section 6. It runs **your real Phase A** (`prepare_case`, `pre_check`) so timings are
real, then sleeps 2 s and yields a **preliminary** event built from `samples/sample_final.json` (with `case_id`, `images`
filled from Phase A and `stage="preliminary"`), sleeps 2 s more and yields **final**. If `pre_check` blocks and mode is
interactive, yield `blocked` with the retake advice and stop. The UI and batch runner import:
```python
try:
    from damagelens.pipeline import analyze_case, analyze_case_stream
except ImportError:
    from damagelens.pipeline_stub import analyze_case, analyze_case_stream
```

---

## 8. UI: `app/gradio_app.py` (Gradio Blocks)

Layout:
- Left: multi-file image upload ("one case = all photos of one damage"), optional case ID (default: timestamp), Analyze button,
  example cases from `samples/cases/` (copy 3–4 dataset folders' images only, no `.md`).
- Right, updated **live** from `analyze_case_stream` (async generator → Gradio streaming):
  - status badge: `Checking photos…` → `Preliminary result (unverified)` → `Verified result` (or `Please retake`).
  - **timing bar**: elapsed ms at each event + per-stage `timings_ms` table. This is the founders' priority, so make it visible.
  - damage cards: one per damage (visual type, claim categories, component, material, severity, uncertainty, observation).
  - gallery of overlay images (from the final event's `overlays`).
  - collapsible raw JSON viewer + download button.
  - retake advice panel when blocked.
- Run locally with `python app/gradio_app.py`; in Colab with `share=True`.
- No business logic in the UI; it only renders events.

---

## 9. Batch runner: `scripts/run_batch.py`

```
python scripts/run_batch.py --data "/content/drive/MyDrive/BrycLabs Hackathon Data" --out outputs/run1 \
       --limit 0 --concurrency 8 [--cases case_list.txt] [--sample 300 --seed 42]
```
- A case = a direct subfolder of `--data`. Images via `list_case_images` (**ignore `.md` files**).
- `asyncio` with a semaphore (`--concurrency`), calls `analyze_case(paths, case_id, mode="batch")`.
- **Resumable:** skip cases whose `outputs/<run>/json/<case_id>.json` exists.
- Writes: `json/<case_id>.json`, `overlays/`, `timings.csv` (case_id, n_images, every `timings_ms` key, total, status),
  `errors.csv` (case_id, error, traceback tail). Never crash on one bad case.
- At the end print: cases done, p50/p95 total ms, status counts.
- `--sample N --seed S`: stratified-by-random selection of N cases (for evaluation runs).

---

## 10. Build order and acceptance checks

| # | Build | Done when |
|---|---|---|
| 1 | skeleton, contracts, settings, requirements | `pip install -e .` works; `import damagelens.contracts` works |
| 2 | prep (io, quality, privacy, marks, dedup, encode) | tests pass; `prepare_image` on a 12 MP photo ≤ 0.3 s CPU (excluding first model download) |
| 3 | gate | tests for each code; blurry synthetic image blocks; white wall image passes |
| 4 | rarity | a synthetic image with one odd square has its hotspot on the square; ≤ 0.5 s CPU |
| 5 | masks + measure | synthetic dark line on a light background → elongation ≥ 4, width_class not None |
| 6 | viz | overlays written for `samples/sample_final.json` |
| 7 | pipeline_stub | streams 3 events with real Phase A timings |
| 8 | Gradio app | upload 2 photos → statuses update live; JSON downloadable |
| 9 | batch runner | runs 10 dataset cases with the stub, resumes after interruption |

**Push to GitHub** (branch `member`) after steps 2, 7 and 9 so the lead can merge early.
In the README section "Member modules", list every public function with one line on what it does and its measured time.
