# DamageLens: CF Hackathon

**Evidence-first, low-latency feature extraction from photos of building damage.**
Our solution to the **BrycLabs** challenge at the **Campus Founders Hackathon** (20–22 Nov 2026).

> **Challenge #1: Domain-Specific Feature Extraction from Unannotated Images of Building Damage** (by BrycLabs).
> Build a pipeline that turns unannotated building-damage images into structured JSON: damage types, affected
> components and material characteristics, through image analysis and domain knowledge. Design your own evaluation
> framework for the quality, robustness and uncertainty of the extracted information, without reference annotations.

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
        ─► pre-gate: unusable photo → retake advice in < 1 s, no API cost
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

## Run it

### Google Colab (recommended: T4 GPU)
1. Open [`notebooks/DamageLens_full_run.ipynb`](notebooks/DamageLens_full_run.ipynb) in Colab and select a **T4 GPU**.
2. Add the Colab secret **`GEMINI_API_KEY`** (Google AI Studio key) and turn on notebook access.
3. In the CONFIG cell, set `REPO_URL = "https://github.com/rahulpatil0512/DamageLens-CF-Hackathon"` (or upload the
   repo as a zip to `MyDrive/bryclabs_runs/` and keep `ZIP_PATH`), and point `DATA` to your dataset folder.
4. **Run all.** The notebook runs the tests, an API check, the latency run, the evaluation run, robustness, and ends
   with a public `gradio.live` link to the UI.

Other notebooks: [`DamageLens_pitch_UI.ipynb`](notebooks/DamageLens_pitch_UI.ipynb) starts only the live UI
(2–3 min). [`DamageLens_AB_hybrid.ipynb`](notebooks/DamageLens_AB_hybrid.ipynb) is an A/B test of the hybrid rescue
(Eye 1 proposes, Gemini verifies). Step-by-step guide: [`RUN.md`](RUN.md).

### Laptop (Python 3.10+)
```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
cp .env.example .env                      # then put GEMINI_API_KEY=... into .env
python app/gradio_app.py                  # UI on http://127.0.0.1:7860
python scripts/run_case.py samples/cases/synthetic_crack_wall --mode interactive
python scripts/run_dataset.py --data "<dataset folder>" --out outputs/run1 --sample 30
PYTHONPATH=src:tests pytest -q tests      # offline tests, no API key needed
```
To try the UI without an API key, run `DAMAGELENS_PIPELINE=stub python app/gradio_app.py` (fake results, for UI work
only).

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
