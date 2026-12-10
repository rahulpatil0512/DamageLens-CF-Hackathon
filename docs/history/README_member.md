# DamageLens

One case (1..n photos of one damage) in, one validated JSON with evidence-grounded damage features out, in seconds.
See `PLAN.md` for the architecture. *(Lead finalises this README; the member section below documents Phase A,
gate, Eye 1, masks, overlays, UI and the batch runner.)*

## Setup

```bash
pip install -r requirements.txt
pip install -e .
cp .env.example .env        # GEMINI_API_KEY=... (lead's modules)
pytest                      # 60 tests, synthetic images only, no downloads
```

Colab: `!pip install -q -r requirements.txt && pip install -q -e .`, then `!python app/gradio_app.py --share`.

## Run

```bash
python app/gradio_app.py                       # demo UI (stub pipeline until pipeline.py exists)
python scripts/run_batch.py --data "/content/drive/MyDrive/BrycLabs Hackathon Data" --out outputs/run1 \
       --limit 0 --concurrency 8 [--cases case_list.txt] [--sample 300 --seed 42]
python scripts/bench_member.py                 # timing table for every member function
```

## Member modules

Measured with `scripts/bench_member.py` on a synthetic 12 MP JPEG (4032x3024), **2-core cloud CPU, no GPU**,
median of 5 runs. A laptop should be at least as fast.

| function | what it does | ms | target |
|---|---|---:|---:|
| `prep.io.load_image` | decode (+HEIC), EXIF orientation, EXIF capture time (never GPS), SHA-1, pHash | 104 | |
| `prep.io.list_case_images` | image files of a case folder, sorted; ignores `.md`, non-images, hidden files | <1 | |
| `prep.quality.assess_quality` | tile sharpness (p90 of 8x8 tiles), exposure, resolution, hard-fail + warning codes | 24 | |
| `prep.privacy.blur_faces` | YuNet face detection on a 640 px copy, strong blur at full res | 20 | 30 |
| `prep.marks.find_user_mark` | red/orange drawn circle or arrow (precision first) -> `UserMark` | 13 | |
| `prep.dedup.find_duplicates` | pHash Hamming <= 6 (or identical bytes) -> `duplicate_of` | <1 | |
| `prep.encode.to_jpeg` | downscale to long side + JPEG | 37 | |
| `prep.encode.crop_to_jpeg` | padded crop from the full-res array, tiny crops upscaled to >= 256 px | 10 | |
| `prep.prepare_image` | whole Phase A for one photo (shared resize pyramid) | **144** | 300 |
| `prep.prepare_case` | all photos in parallel + duplicates; returns `(prepared, excluded)` | 348 (3 photos) | |
| `gate.pre_check` / `gate.post_check` | PASS / PASS_WITH_WARNING / BLOCK + retake advice | <1 | |
| `gate.advice_for` | codes -> friendly sentences (+ general tip) | <1 | |
| `eyes.rarity.RarityModel.run` | DINOv2-reg-small patch rarity grid + 5 hotspots | **263** | 500 |
| `eyes.rarity.get_rarity_model` | lazy thread-safe singleton (load once) | load only | |
| `masks.box_to_mask` | GrabCut in a ROI around the box, falls back to the box; `sam2` optional on GPU | **171** | 300 |
| `masks.measure` | area shares, region count, elongation, width class (full-res px) | 4 | |
| `viz.render_case_overlays` | one overlay per damage + one overview per photo, on the blurred image | 39 | |
| `viz.render_rarity` | rarity heatmap over the image | 43 | |
| `pipeline_stub.analyze_case[_stream]` | same interface/events as `pipeline.py`; real Phase A, rarity, masks, overlays; fake Gemini | 2 x 2 s sleeps | |

Eye 1 was timed with a randomly initialised network of the exact DINOv2-with-registers-small architecture (this
sandbox could not reach Hugging Face); compute and therefore timing are identical to the real weights.

### Notes for the merge (lead)

* `contracts.py` is the exact copy from PLAN.md section 6.
* `settings.py`: defaults from the sub-plan, deep-merged with `config/default.yaml` if it exists (`DAMAGELENS_CONFIG`
  overrides the path). Two member keys were added: `output.overlay_dir` and `viz.long_side`.
* **Overlays location:** please write overlays to `damagelens.settings.overlay_dir()`. The batch runner sets
  `DAMAGELENS_OVERLAY_DIR=<out>/overlays`, so that is how they land in `outputs/<run>/overlays/`.
* Events: two optional keys were added (the UI uses `.get`, so they can be left out):
  `final["overviews"] = {image_id: path}` and `prepared["images"][i]["timings_ms"]` (per-photo Phase A breakdown).
* Speed kwargs (all optional): `assess_quality(rec, work_rgb=)`, `blur_faces(rgb, small_rgb=)`,
  `find_user_mark(rgb, small_rgb=)`, `box_to_mask(rgb, box, work_rgb=)`, `load_image(..., compute_phash=False)`.
* Use `Prepared.rgb_safe` for every crop and API call. When no face is found it **is** `record.rgb` (no 36 MB copy),
  so treat it as read-only.
* `get_rarity_model()` remembers a failed load and re-raises at once (no per-case download retries); `retry=True` tries again.

### Deviations from the sub-plan (each tested, reasons below)

1. **Sharpness uses informative tiles only.** The p90 is taken over tiles whose grey range is >= 40 levels.
   Without this, a sharp crack on a plain wall covers 2–5 of 64 tiles, and the photo was hard-blocked as
   "blurry" (sharpness 0.06). With the change it scores 1.0, while blurred scenes still score < 0.06.
   A completely featureless photo still blocks.
2. **Masks: thin structures are kept.** The "< 2% of box → use the whole box" rule is skipped when the result is
   elongated (>= 4) and has >= 20 px. A crack covers < 1% of a generous box, so without this exception every
   crack became a box.
3. **Elongation comes from the equivalent ellipse** (second moments, like skimage `regionprops`), not from
   `cv2.fitEllipse` on the contour. On a 40 x 1850 px line, `fitEllipse` gave 82 instead of the true 46.
4. **GrabCut runs on a <= 320 px region of interest**, not the whole image. A 512 px ROI cost up to 1.3 s on
   textured boxes and gave the same masks.
5. **YuNet is bundled in the repo** (`src/damagelens/assets/`, 230 KB, MIT, from opencv_zoo), so there is no
   download at runtime. OpenCV 5 wheels no longer ship the Haar XML files, so the Haar fallback only works on
   OpenCV 4.

### Known limits

* **Width class at 12 MP:** masks are computed at 1024 px, where 1 px is about 4 full-res px, so cracks thinner
  than ~4 px are reported as `narrow`, not `hairline`.
* **Quality thresholds come from synthetic images.** Check `image_gate` counts in the batch summary after the
  first real run, and tune `gate.*` in `config/default.yaml` if too many real photos block.
* **`sam2` masks are untested** (no GPU here). The path is guarded and falls back to GrabCut on any error.
* **Example cases are synthetic.** `samples/cases/` holds 3 generated cases so the demo works out of the box.
  Replace them with 3–4 real dataset folders, copying the images only and never `damage_evaluation.md`.
