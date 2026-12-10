# DamageLens: CF Hackathon

**Evidence-first, low-latency feature extraction from photos of building damage.**
Our solution to the **BrycLabs** challenge at the **Campus Founders Hackathon** (20–22 Nov 2026).

> **Challenge #1: Domain-Specific Feature Extraction from Unannotated Images of Building Damage** (by BrycLabs).
> Build a pipeline that turns unannotated building-damage images into structured JSON: damage types, affected
> components and material characteristics, through image analysis and domain knowledge. Design your own evaluation
> framework for the quality, robustness and uncertainty of the extracted information, without reference annotations.

**Contents:** [What it does](#what-it-does) · [Example results](#example-results) · [Results](#results-full-run-254-cases-724-photos-colab-t4) ·
[How it works](#how-it-works) · [Evaluation](#evaluation-framework-no-reference-annotations) ·
[Run it on your laptop](#run-it-on-your-laptop) · [Run it on Colab](#run-it-on-google-colab-free-t4-gpu) ·
[Repository layout](#repository-layout) · [Limitations](#limitations)

![DamageLens UI](docs/images/ui.png)

## What it does
One **case** goes in: all photos of one damage, from 1 to n photos. You get back:
- **one validated JSON** (schema 2.0) with damage type, claim categories, component, material, location,
  measurements, visible severity, the evidence behind every value, and explicit uncertainty with reasons;
- **one evidence image per photo**, with every damage drawn on it (rejected findings in grey);
- a **preliminary answer in about 3 s** and the **verified answer in about 6 s** (one case, measured on a Colab T4).

Faces are blurred on the machine before any photo is sent to a model. Nothing is invented: no cause, cost, repair
time or coverage verdict. Unknown values stay `null`, and every value carries a status: `visible`, `inferred` or
`not_assessable`.

## Example results
Evidence images produced by DamageLens on the BrycLabs evaluation dataset. Each image is the original photo with the
system's output drawn on it: **coloured** = verified damage (label: type · component · check votes),
**grey dashed** = a first-pass finding that the crop checks **rejected**.

| | |
|:---:|:---:|
| <img src="docs/images/result_pipe_leak.jpg" width="380"> | <img src="docs/images/result_window_rejected.jpg" width="380"> |
| **Leaking pipe:** moisture indicators on the pipe, 2/2 checks, low uncertainty | **False alarm caught:** window condensation proposed by pass 1, rejected by verification |
| <img src="docs/images/result_break_detachment.jpg" width="380"> | <img src="docs/images/result_coating_failure.jpg" width="380"> |
| **Broken part:** one break confirmed (2/2), two look-alike findings rejected | **Coating failure on a wall:** the shaded mask gives the measured area and shape |

**Sample input cases** in [`samples/cases/`](samples/cases/) (synthetic test images, also in the UI's example
dropdown): a blurry photo that the quality gate stops with retake advice and no API call, a wall crack photographed
twice (grouped into one damage), and a crack the user circled in red (the mark is detected).

<img src="docs/images/samples_synthetic.jpg" width="760">

## Results (full run: 254 cases, 724 photos, Colab T4)
| | |
|---|---|
| Latency, one case at a time | preliminary p50 **2.9 s** · verified JSON p50 **5.7 s**, p95 **10.8 s** |
| Throughput | 254 cases in 12.6 min (8 in parallel) |
| Reliability | **254/254** schema-valid JSON, 0 crashes |
| Self-verification | 105 of 740 first-pass findings rejected by the crop checks (14.2 %) |
| De-duplication | 3.9 → **1.84** damages per case after cross-photo grouping |
| Agreement with the dataset's notes (unreviewed) | claim category **83 %**, damage type **61 %**, damage presence **87 %** |
| Robustness (blur / dark / rotate / JPEG) | case status unchanged in **80–90 %** of cases |
| Cost | about **EUR 0.005 per photo** (BrycLabs pays about EUR 0.10 per photo today) |

The full logs are kept in the executed notebooks in [`notebooks/colab_runs/`](notebooks/colab_runs/).

## How it works
```
photos ─► A PREPARE (local): quality, EXIF, near-duplicates, face blur, red-mark detection
        ─► pre-gate: unusable photo → retake advice within ~2 s, no API cost
        ─► B Gemini pass 1 per photo  ∥  C DINOv2 rarity map (model-free "where is something unusual")
        ─► PRELIMINARY JSON (streamed to the UI)
        ─► D proof by crop (3 differently worded checks, early stop) ∥ masks ∥ Set-of-Mark grouping ∥ no-damage check
        ─► E rules: concepts → damage type → claim categories, severity, uncertainty, merge
        ─► F Pydantic-validated FINAL JSON + evidence images + per-stage timings
```
Design ideas that make the output trustworthy:
1. **Model sees, rules decide.** Gemini reports only visible concepts, components and materials from a fixed
   taxonomy ([`config/taxonomy.yaml`](config/taxonomy.yaml)). Damage type and claim category come from rules, so the
   same evidence always gives the same answer.
2. **Proof by crop.** Every finding is re-checked on full-resolution crops by 3 differently worded questions,
   including look-alikes (normal joint, dirt, shadow, reflection). The vote ("3/3") feeds the uncertainty.
3. **Set-of-Mark grouping.** The same damage photographed from three angles becomes one damage with three views.
4. **Measured, not guessed.** Area, elongation and width come from a GrabCut mask, never from model text.
5. **Honest uncertainty.** An additive score in which every term writes a plain-language reason. A weak photo may
   prove damage but never prove its absence.

More detail: [`docs/DamageLens_How_It_Works.pdf`](docs/DamageLens_How_It_Works.pdf) ·
[`docs/DamageLens_Architecture_Figures.pdf`](docs/DamageLens_Architecture_Figures.pdf) ·
[`docs/DamageLens_Architecture_and_Code.pdf`](docs/DamageLens_Architecture_and_Code.pdf) ·
[`docs/PLAN.md`](docs/PLAN.md) (plan, evaluation framework, pitch).

## Output (excerpt)
```json
{
  "case_status": "damage_found",
  "damages": [{
    "visual_damage_type": {"value": "staining", "status": "visible", "confidence": 0.824},
    "claim_categories": [{"value": "water_damage", "status": "inferred"}, {"value": "walls_ceiling", "status": "inferred"}],
    "component": {"value": "wall", "status": "visible", "verified": "2/2"},
    "material":  {"value": "painted_plaster", "status": "inferred", "verified": "2/2"},
    "visible_concepts": [{"concept": "dark_discoloration", "agreement": "2/2"}],
    "measurements": {"area_share_image": 0.0769, "elongation": 3.12, "region_count": 1, "absolute_size": null},
    "severity": {"visible_extent_class": "moderate"},
    "insurer_indicators": {"active_moisture": {"value": null, "status": "not_assessable"}},
    "uncertainty": {"level": "medium", "score": 0.176,
                    "reasons": ["verification checks partly disagree that damage is visible",
                                "no independent support from the rarity map"]}
  }],
  "limitations": ["Cause, cost and insurance coverage are not assessed from images"]
}
```
Full example: [`samples/sample_final.json`](samples/sample_final.json) · JSON Schema:
[`schema/case_result.schema.json`](schema/case_result.schema.json).

## Evaluation framework (no reference annotations)
| Test | What it measures | Command |
|---|---|---|
| Software tests | ~100 offline tests, no API needed | `pytest` |
| Blind manual review (2 reviewers) | Cohen's kappa, field accuracy, box hit rate | `eval/evaluate.py review-sheet` → `review-score` |
| Unsupported claims | share of first-pass findings rejected by the checks | `eval/evaluate.py summary` |
| Notes agreement | type / claim / presence overlap with the dataset's unreviewed notes | `eval/evaluate.py notes` |
| Robustness | blur, darken, rotate 8°, JPEG q35: status, type, component and count unchanged? | `eval/evaluate.py perturb` → `stability` |
| Latency | p50/p95 per stage and per case, one case at a time | `eval/evaluate.py latency` |
| Cost | EUR per photo from tokens and calls | `eval/evaluate.py summary` |

The pipeline only ever sees the images. Only `eval/` reads the dataset's notes (`damage_evaluation.md`).

## Run it on your laptop

### What you need
| | |
|---|---|
| **Python** | 3.10, 3.11 or 3.12 (tested on 3.12). Check with `python --version`. |
| **Git** | to clone the repository (or use *Code → Download ZIP* on GitHub). |
| **Gemini API key** | free from [Google AI Studio](https://aistudio.google.com/apikey). The pipeline calls Gemini to look at the photos. A key is **not** needed for the tests or the UI demo mode. |
| **Disk and internet** | about 2 GB for the Python packages (mostly PyTorch). On the first real run, the DINOv2 model (~90 MB) is downloaded once from Hugging Face. |
| **GPU** | optional. Everything runs on a CPU; a CUDA GPU only makes the rarity map faster. |

Everything else is in this repository: the face-detection model (`src/damagelens/assets/`), the taxonomy and
configuration (`config/`), and example cases (`samples/cases/`).

### Step 1: Get the code
```bash
git clone https://github.com/rahulpatil0512/DamageLens-CF-Hackathon.git
cd DamageLens-CF-Hackathon
```

### Step 2: Create a virtual environment and install
**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```
If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use
Command Prompt with `.venv\Scripts\activate.bat`.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```
The install takes a few minutes because of PyTorch. For an NVIDIA GPU, install the CUDA build of PyTorch first
([pytorch.org](https://pytorch.org/get-started/locally/)), then run the two `pip install` lines.

### Step 3: Check the installation (no API key needed)
```bash
python -m pytest
```
Expected: `98 passed, 1 skipped`. The tests use a fake Gemini and synthetic images, so nothing is sent anywhere.

### Step 4: Add your Gemini API key
Copy the example file and put your key in it. `.env` is ignored by git, so the key never gets committed.
```bash
copy .env.example .env        # Windows
cp .env.example .env          # macOS / Linux
```
Then edit `.env`:
```
GEMINI_API_KEY=your-key-here
```
The default models are `gemini-3.5-flash` (first look) and `gemini-3.5-flash-lite` (checks). If your key has
different models, set them in `.env`, using the exact names shown in Google AI Studio:
```
DAMAGELENS_PASS1_MODEL=gemini-3.5-flash
DAMAGELENS_VERIFY_MODEL=gemini-3.5-flash-lite
```

### Step 5: Start the web UI
```bash
python app/gradio_app.py
```
The first lines are a warm-up check. Every entry should say `ok`, for example
`{'gemini_client': 'ok', 'face_blur': 'ok (yunet)', 'rarity_model': 'ok (cpu)', 'api_pass1': 'ok gemini-3.5-flash (...)', ...}`.

Open **http://127.0.0.1:7860**. Then either:
- **pick an example case** from the dropdown (the synthetic cases in `samples/cases/`), or
- **upload all photos of one damage** (JPG, PNG, WEBP, HEIC; 1 to n photos),

and press **Analyze**. A preliminary result appears after a few seconds, then the verified one. The JSON can be
downloaded from the page. JSON files and evidence images are also saved in `outputs/ui/`.

Options: `--port 8000` uses another port. `--share` creates a temporary public link that you can open on your phone.

### Step 6 (optional): Use the command line
**One case.** A case is a folder with all photos of one damage, or a list of image files:
```bash
python scripts/run_case.py samples/cases/synthetic_crack_wall
python scripts/run_case.py photo1.jpg photo2.jpg --case-id my_case
```
This prints the timeline and a summary, then writes `outputs/single/<case_id>.json`, plus one evidence image per photo
when a damage is found. Add `--mode interactive` to behave like the UI: unusable photos are stopped at the quality
gate with retake advice. The default batch mode still analyses them, in degraded mode.

**A whole dataset.** Put each case in its own folder:
```
my_dataset/
  case_001/   image_01.jpg  image_02.jpg
  case_002/   IMG_4711.heic
  ...
```
Any other files in the case folders, such as notes, are ignored by the pipeline. Then run:
```bash
python scripts/run_dataset.py --data my_dataset --out outputs/run1
python scripts/run_dataset.py --data my_dataset --out outputs/run1 --sample 30 --concurrency 4   # 30 random cases
```
Results go to `outputs/run1/`: `json/<case_id>.json` (one per case), `overlays/` (evidence images), `timings.csv`,
`cases.csv`, `run_info.json`, and `errors.csv` if a case failed. If the run stops, run the same command again; finished cases are
skipped.

**Evaluate the run** (reads the outputs only, no model calls):
```bash
python eval/evaluate.py summary outputs/run1        # status counts, verification, types, uncertainty, cost per photo
python eval/evaluate.py latency outputs/run1        # p50/p95 per stage and per case
python eval/evaluate.py notes   outputs/run1 my_dataset   # agreement with damage_evaluation.md notes, if your cases have them
```
More commands (`stability`, `review-sheet`, `review-score`, `perturb`) are listed in [`RUN.md`](RUN.md).

### Try the UI without an API key
Demo mode uses a fake pipeline. It is good for looking at the interface; the results are invented.
```powershell
$env:DAMAGELENS_PIPELINE="stub"; python app/gradio_app.py     # Windows PowerShell
```
```bash
DAMAGELENS_PIPELINE=stub python app/gradio_app.py               # macOS / Linux
```

### Troubleshooting
| Message | Fix |
|---|---|
| `gemini_client: error ... GEMINI_API_KEY is not set` or `Set GEMINI_API_KEY first` | Create `.env` in the repository folder with `GEMINI_API_KEY=...` (step 4). |
| `API key not valid` | The key in `.env` is wrong or has extra spaces or quotes. Copy it again from Google AI Studio. |
| `api_pass1: error ... not found` | Your key does not have that model. Copy the exact model name from Google AI Studio into `.env` (step 4). |
| `WARNING: real pipeline not importable ...` | A package is missing. Activate the virtual environment and run `pip install -r requirements.txt` again. |
| `rarity_model: error ...` | Usually no internet on the first run (the DINOv2 download). The pipeline still works without the rarity map and says so in `limitations`. |
| `No module named damagelens` | Run `pip install -e . --no-deps` inside the activated virtual environment. |
| `Cannot find empty port` (port 7860 busy) | `python app/gradio_app.py --port 7861` |
| The result says `insufficient_evidence` with retake advice | The photos are too blurry, dark or small, or show no building. Take sharper photos, closer to the damage. |

## Run it on Google Colab (free T4 GPU)
1. Open [`notebooks/DamageLens_full_run.ipynb`](notebooks/DamageLens_full_run.ipynb) in Colab and select a **T4 GPU**
   (*Runtime → Change runtime type*).
2. Add the Colab secret **`GEMINI_API_KEY`** (key icon on the left) and turn on notebook access.
3. In the CONFIG cell, set `REPO_URL = "https://github.com/rahulpatil0512/DamageLens-CF-Hackathon"` and point `DATA`
   to your dataset folder on Google Drive.
4. **Run all.** The notebook runs the tests, an API check, the latency run, the evaluation run and the robustness
   tests, then prints a public `gradio.live` link to the UI.

Other notebooks: [`DamageLens_pitch_UI.ipynb`](notebooks/DamageLens_pitch_UI.ipynb) starts only the live UI
(2–3 min). [`DamageLens_AB_hybrid.ipynb`](notebooks/DamageLens_AB_hybrid.ipynb) is an A/B test of the hybrid rescue
(Eye 1 proposes, Gemini verifies). The Colab walkthrough with timings for each section is in [`RUN.md`](RUN.md).

## Repository layout
```
app/gradio_app.py          Gradio UI (streams preliminary → final)
src/damagelens/
  prep/                    Phase A: load, quality, face blur (YuNet), red marks, dedup, encode
  gate.py                  quality gate + retake advice
  eyes/gemini.py           Gemini client: pass 1, checks, grouping
  eyes/rarity.py           Eye 1: DINOv2 rarity map
  verify.py                proof by crop, quorum early stop, no-damage check
  grouping.py              Set-of-Mark grouping across photos
  masks.py                 GrabCut masks + measurements
  taxonomy.py features.py  rules: concepts → type → claim categories, severity, uncertainty
  merge.py pipeline.py     merge into damages, orchestration, timings
  schema.py                Pydantic output schema (schema 2.0)
config/                    default.yaml (models, thresholds) · taxonomy.yaml (concepts, rules)
scripts/                   run_case.py · run_dataset.py · benchmark_models.py
eval/                      evaluation framework (summary, latency, notes, stability, review sheet, perturb)
tests/                     offline test suite (fake Gemini, synthetic images)
notebooks/                 Colab notebooks (clean) + build_notebooks.py
notebooks/colab_runs/      the same notebooks as executed on Colab, with all outputs
samples/                   synthetic example cases + example JSON outputs
schema/                    exported JSON Schema
docs/                      PDFs (how it works, architecture, code), PLAN.md, history/
```

## Models and switches
- Pass 1 and grouping: `gemini-3.5-flash`. Checks: `gemini-3.5-flash-lite`. Rarity map: DINOv2 (local GPU/CPU).
- Change a model with `DAMAGELENS_PASS1_MODEL`, `DAMAGELENS_VERIFY_MODEL` or `DAMAGELENS_GROUP_MODEL`.
- Ablations and fallbacks: `DAMAGELENS_GROUPING=0`, `DAMAGELENS_RESCUE=1` (hybrid rescue),
  `DAMAGELENS_USE_BUILTIN=1`, `DAMAGELENS_PIPELINE=stub`. See [`RUN.md`](RUN.md).

## Limitations
- The dataset's notes are unreviewed, so we report **agreement**, not accuracy. A labelled gold set is the next step.
- Model boxes are sometimes shifted. Components and materials are the weakest fields and are marked uncertain when
  the checks disagree.
- Sizes are relative to the image unless a scale reference is visible.
- The BrycLabs dataset is not included in this repository. Only evidence images of a few cases are shown (above and in
  the executed notebooks).

---
Built at the Campus Founders Hackathon 2026 for the BrycLabs challenge.
