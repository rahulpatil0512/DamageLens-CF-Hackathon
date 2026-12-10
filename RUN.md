# How to run DamageLens 1.1

## A. Google Colab: the full run (do this once)
1. Upload `damagelens_final.zip` to Google Drive → `MyDrive/bryclabs_runs/`. Replace any older zip.
2. Make sure the dataset shortcut `BrycLabs Hackathon Dataset - Evaluation` exists in My Drive.
3. In Colab: File → Upload notebook → `DamageLens_full_run.ipynb` (also inside the zip under `notebooks/`).
4. Runtime → Change runtime type → **T4 GPU** → Save.
5. Key icon (Secrets) → `GEMINI_API_KEY` = your Google AI Studio key → turn on **Notebook access**.
6. Check the CONFIG cell: model names as shown in AI Studio, `EVAL_MAX_CASES` (default 300; 0 = all cases).
7. Runtime → **Run all**. Allow Drive access when asked.

| Section | What happens | Time (T4) |
|---|---|---|
| 0 setup + self-test | unzip, install missing packages, ~95 offline tests | 2–3 min |
| 1 API check | loads models, 1 tiny request per Gemini model; **stops the notebook** if the key or a model name is wrong | < 1 min |
| 2 dataset check | counts cases, photos and notes; prints the time and cost estimate; copies 5 real example cases (photos only) for the UI | < 1 min |
| 3 latency run | 15 cases, one at a time, photos on local disk = what one user waits | 2–4 min |
| 4 evaluation run | one JSON per case + evidence images (resumable) | ~3–5 s per case wall |
| 5 evaluation | summary, latency, notes agreement, review sheet, failure gallery | 1 min |
| 6 robustness | 10 cases × blur / dark / rotate / JPEG, then stability | 3–5 min |
| 7 results pack | `MyDrive/bryclabs_runs/final_v1_results.zip` | < 1 min |
| 8 live UI | public `gradio.live` link | < 1 min |

Outputs: `MyDrive/bryclabs_runs/final_v1/` (json/, overlays/, timings.csv, eval/, cases.csv, run_info.json) and
`final_v1_latency/`.

## B. Before the pitch (new Colab session)
1. Open `DamageLens_pitch_UI.ipynb` → T4 GPU → **Run all** (2–3 min). It runs setup, the API check, example cases,
   one warm-up case and the UI.
2. Open the `gradio.live` link on the pitch laptop. Use an **example case** from the dropdown, because uploading
   12 MP photos through a tunnel adds seconds. Upload a fresh photo as the second demo.
3. Keep the Colab tab open; the link works while the session runs.

## B2. Hybrid A/B check (optional, ~15 min, ~EUR 1)
`DamageLens_AB_hybrid.ipynb`: takes the cases of the full run that did not end as `damage_found`, runs them with the
hybrid off (A) and on (B), re-runs the notes agreement with the fixed notes reader, and writes `ab_pack.zip`.
If B recovers damage without new false alarms, set `HYBRID_RESCUE = True` in the pitch notebook.

## C. Laptop (Windows / Linux / macOS, Python 3.10–3.12)
Step-by-step guide with troubleshooting: README, section "Run it on your laptop". Short version:
```
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e . --no-deps
copy .env.example .env             # then put your key into .env  (Linux/macOS: cp)
python app/gradio_app.py           # UI
python scripts/run_case.py "D:\path\to\one\case_folder" --mode interactive
python scripts/run_dataset.py --data "D:\path\to\dataset" --out outputs\run1 --sample 30
```

## Commands
| What | Command |
|---|---|
| tests (no API needed) | `python -m pytest` (after `pip install -e . --no-deps`) |
| UI | `python app/gradio_app.py [--share]` |
| one case | `python scripts/run_case.py <case_folder> --mode interactive` |
| many cases | `python scripts/run_dataset.py --data <dataset> --out <dir> [--sample 30] [--concurrency 8]` |
| latency | `python scripts/run_dataset.py --data <dataset> --out <dir> --sample 15 --seed 7 --concurrency 1 --stage-local` |
| pick models | `python scripts/benchmark_models.py --data <dataset> --n 20 --pass1 <m1> <m2> --verify <m3>` |
| evaluation | `python eval/evaluate.py summary\|latency\|notes\|stability\|review-sheet\|review-score\|perturb ...` |

## Switches (environment variables)
`DAMAGELENS_PASS1_MODEL`, `DAMAGELENS_VERIFY_MODEL`, `DAMAGELENS_GROUP_MODEL` change the models.
`DAMAGELENS_GROUPING=0` turns grouping off (ablation). `DAMAGELENS_RESCUE=1` turns the hybrid rescue on (Eye 1
rarity hotspots → zoomed Gemini pass → normal checks; only for cases where nothing was confirmed but the whole-photo
check says damage). `DAMAGELENS_SOFT_BLOCKED=0` stops analysing quality-blocked photos in degraded mode. `DAMAGELENS_USE_BUILTIN=1` uses the built-in Phase A
fallback. `DAMAGELENS_PIPELINE=stub` makes the UI use the fake pipeline (UI development only).

## If something fails
- `gemini_client: error ... GEMINI_API_KEY` → the secret is missing or Notebook access is off.
- `api_pass1: error ... not found` → copy the exact model name from AI Studio into the CONFIG cell and re-run.
- `rarity_model: error` → only Eye 1 is skipped; the result is still valid and noted in `limitations`.
- `face_blur: unavailable` → no face detector; photos are not blurred (say so in the write-up). YuNet is bundled,
  so this should not happen.
- A case fails → it is listed in `errors.csv` and the run continues. Re-running the same cell resumes.
- `verification.grouping = failed` in many JSONs → the grouping call errors; crop-embedding matching is used instead.
- The UI link stopped working → the Colab session ended; run `DamageLens_pitch_UI.ipynb` again.
