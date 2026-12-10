"""Builds the two Colab notebooks. Run: python notebooks/build_notebooks.py

* DamageLens_full_run.ipynb  - run ONCE: setup, self-test, API check, latency run, evaluation dataset run, every
                               evaluation, robustness, results pack, then the live UI.
* DamageLens_pitch_UI.ipynb  - before the pitch: setup + API check + warm-up + live UI in about 2-3 minutes.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n")})

    def save(self, name):
        nb = {"cells": self.cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                                "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 0}
        (HERE / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print("written", HERE / name)


CONFIG = r'''
# ============================== CONFIG ==============================
ZIP_PATH = "/content/drive/MyDrive/bryclabs_runs/damagelens_final.zip"
REPO_URL = ""                                      # or the GitHub URL once the repo is up (then ZIP_PATH is ignored)
DATA     = "/content/drive/MyDrive/BrycLabs Hackathon Dataset - Evaluation"
NOTES_ROOT = None                                  # only if damage_evaluation.md files live in a different folder
RUNS     = "/content/drive/MyDrive/bryclabs_runs"
RUN_NAME = "final_v1"

PASS1_MODEL  = "gemini-3.5-flash"                  # exact names from the Google AI Studio model list
VERIFY_MODEL = "gemini-3.5-flash-lite"
GROUP_MODEL  = ""                                  # "" = same as PASS1_MODEL
HYBRID_RESCUE = False                              # True after the A/B check: Eye 1 proposes, Gemini verifies
'''

SETUP = r'''
import os, sys, glob, json, random, shutil, subprocess, time
from google.colab import drive, userdata
drive.mount("/content/drive")
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
os.environ["DAMAGELENS_PASS1_MODEL"] = PASS1_MODEL
os.environ["DAMAGELENS_VERIFY_MODEL"] = VERIFY_MODEL
if GROUP_MODEL:
    os.environ["DAMAGELENS_GROUP_MODEL"] = GROUP_MODEL
os.environ["DAMAGELENS_RESCUE"] = "1" if HYBRID_RESCUE else "0"

shutil.rmtree("/content/damagelens", ignore_errors=True)
if REPO_URL:
    subprocess.run(["git", "clone", "-q", REPO_URL, "/content/damagelens"], check=True)
else:
    subprocess.run(["unzip", "-q", "-o", ZIP_PATH, "-d", "/content"], check=True)
%cd /content/damagelens
!pip -q install -e . --no-deps
!pip -q install google-genai pillow-heif imagehash python-dotenv tqdm "gradio>=5,<7"
sys.path[:0] = ["/content/damagelens/src", "/content/damagelens", "/content/damagelens/eval"]
import yaml, torch
print("DamageLens", yaml.safe_load(open("config/default.yaml"))["pipeline_version"],
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only: rarity map slower)")
'''

WARMUP = r'''
from damagelens.pipeline import warmup
info = warmup(check_api=True)        # loads face detector + rarity model, sends 1 tiny request per model
for k, v in info.items():
    print(f"{k:14s} {v}")
problems = [k for k, v in info.items() if (k.startswith("api_") or k == "gemini_client") and str(v).startswith("error")]
if problems:
    raise RuntimeError("Fix before continuing: " + ", ".join(problems) +
                       ". Key missing -> Colab Secrets GEMINI_API_KEY + notebook access. "
                       "Model not found -> copy the exact model names from AI Studio into the CONFIG cell.")
'''

EXAMPLES = r'''
# Real example cases for the UI dropdown: images only (never damage_evaluation.md), 1-3 photos each.
from damagelens.dataset import discover_cases, case_images
EX_DIR = "/content/damagelens/samples/cases"
if os.path.isdir(DATA):
    pool = [(c, f) for c, f in discover_cases(DATA) if 1 <= len(case_images(f)) <= 3]
    for i, (cid, folder) in enumerate(random.Random(5).sample(pool, min(5, len(pool)))):
        dst = os.path.join(EX_DIR, f"real_{i + 1}_{cid[:40]}")
        os.makedirs(dst, exist_ok=True)
        for p in case_images(folder):
            shutil.copy2(p, dst)
print("example cases:", sorted(os.listdir(EX_DIR)))
'''

LAUNCH = r'''
from app.gradio_app import launch_app
demo = launch_app(share=True)        # prints the public https://....gradio.live link; keep this tab open
'''

# ------------------------------------------------------------------ full run
f = NB()
f.md(r"""
# DamageLens 1.0: full run (run once)
One case = all photos of one damage → one validated JSON with evidence-grounded features, in seconds.

**What `Runtime → Run all` does** (about 25–35 min for ~300 cases, Gemini cost roughly EUR 0.006–0.007 per photo):
1. setup + offline self-test (≈110 tests, no API) 2. API check of the model names (stops here if something is wrong)
3. **latency run**: 15 cases one at a time from local disk = what one user waits
4. **evaluation run**: the evaluation dataset → one JSON per case + one evidence image per photo
5. evaluation: summary, latency, notes agreement, review sheet, robustness (blur/dark/rotate/JPEG), failure gallery
6. results pack on Drive 7. **the live UI** (public link) for the pitch.

**Before you start (once):** Runtime → Change runtime type → **T4 GPU** · Secrets (key icon) → `GEMINI_API_KEY`
with *Notebook access* on · upload `damagelens_final.zip` to `MyDrive/bryclabs_runs/` · dataset shortcut
`BrycLabs Hackathon Dataset - Evaluation` in My Drive.

The image is the only model input. `damage_evaluation.md` is read only by the evaluation cells (CTO rule).
""")
f.code(CONFIG + r'''
N_LATENCY       = 15                               # latency run: cases one at a time
EVAL_MAX_CASES  = 300                              # evaluation run: 0 = every case in DATA
CONCURRENCY     = 8                                # evaluation run: cases in parallel (throughput)
RUN_ROBUSTNESS  = True                             # 10 cases x blur/dark/rotate/jpeg (+40 case runs)
LAUNCH_UI_AT_END = True
''')
f.md("## 0 · Setup")
f.code(SETUP)
f.code(r'''
!PYTHONPATH=src:tests python -m pytest -q tests 2>&1 | tail -3
''')
f.md("## 1 · API check and warm-up (stops the notebook if a key or model name is wrong)")
f.code(WARMUP)
f.md("## 2 · Dataset check (counts only; the notes are not opened here)")
f.code(r'''
from damagelens.dataset import discover_cases, case_images
from notes import find_notes_file
cases = discover_cases(DATA)
n_img = sum(len(case_images(fo)) for _, fo in cases)
n_notes = sum(find_notes_file(fo) is not None for _, fo in cases)
print(f"{len(cases)} cases, {n_img} photos, {n_notes} cases with a notes file | e.g. {[c for c, _ in cases[:3]]}")
n_run = len(cases) if not EVAL_MAX_CASES else min(EVAL_MAX_CASES, len(cases))
avg = n_img / max(1, len(cases))
print(f"evaluation run: {n_run} cases ≈ {n_run * avg:.0f} photos ≈ EUR {n_run * avg * 0.0066:.2f} "
      f"and ≈ {n_run * 3 / 60:.0f}-{n_run * 5 / 60:.0f} min at concurrency {CONCURRENCY}")
OUT, OUT_LAT = f"{RUNS}/{RUN_NAME}", f"{RUNS}/{RUN_NAME}_latency"
os.makedirs(OUT, exist_ok=True)
''')
f.code(EXAMPLES)
f.md(r"""
## 3 · Latency: one case at a time (the number for the CTO)
Photos are copied to local disk first (an upload arrives in memory, not from Google Drive). `preliminary_at` = first
(unverified) result on screen, `total` = verified final JSON.
""")
f.code(r'''
!python scripts/run_dataset.py --data "$DATA" --out "$OUT_LAT" --sample $N_LATENCY --seed 7 --concurrency 1 --stage-local --overlays-dir /content/lat_overlays
!PYTHONPATH=src python eval/evaluate.py latency "$OUT_LAT"
''')
f.md("## 4 · Evaluation run: one JSON per case (resumable: re-run this cell after a disconnect)")
f.code(r'''
SAMPLE_ARG = f"--sample {EVAL_MAX_CASES} --seed 42" if EVAL_MAX_CASES else ""
!python scripts/run_dataset.py --data "$DATA" --out "$OUT" $SAMPLE_ARG --concurrency $CONCURRENCY
''')
f.md("## 5 · Evaluation (only these cells read `damage_evaluation.md`)")
f.code(r'''
NR = f'--notes-root "{NOTES_ROOT}"' if NOTES_ROOT else ""
!PYTHONPATH=src python eval/evaluate.py summary "$OUT"
!PYTHONPATH=src python eval/evaluate.py latency "$OUT"
!PYTHONPATH=src python eval/evaluate.py notes   "$OUT" "$DATA" $NR
!PYTHONPATH=src python eval/evaluate.py review-sheet "$OUT" "$DATA" --n 40
print("\nManual review (E-1/E-2): open", f"{OUT}/eval/review_sheet.csv", "next to the evidence images in",
      f"{OUT}/overlays/. Each reviewer fills ONLY their own columns, blind. Then run:\n"
      f"!PYTHONPATH=src python eval/evaluate.py review-score \"{OUT}/eval/review_sheet.csv\"")
''')
f.code(r'''
# Failure gallery: cases where the notes disagree, or where the pipeline could not decide
import csv
from IPython.display import Image as IPImage, display
rows = list(csv.DictReader(open(f"{OUT}/eval/notes_agreement.csv"))) if os.path.exists(f"{OUT}/eval/notes_agreement.csv") else []
bad = [r["case_id"] for r in rows if r.get("notes_types") and r.get("our_types") and r.get("type_overlap") == "False"][:4]
missed = [r["case_id"] for r in rows if r.get("notes_types") and r.get("our_status") == "no_damage_visible"][:2]
bad = bad + missed
undecided = [os.path.basename(p)[:-5] for p in glob.glob(f"{OUT}/json/*.json")
             if json.load(open(p))["case_status"] == "insufficient_evidence"][:3]
for cid in bad + undecided:
    r = json.load(open(f"{OUT}/json/{cid}.json"))
    print("=" * 100); print(cid, "|", r["case_status"], "|", r["case_summary"]["text"])
    print("   limitations:", r["limitations"][-3:])
    for im in r["images"][:2]:
        if im.get("overlay_file") and os.path.exists(f"{OUT}/overlays/{im['overlay_file']}"):
            display(IPImage(f"{OUT}/overlays/{im['overlay_file']}", width=420))
''')
f.md("## 6 · Robustness and stability (10 cases × blur / dark / rotate / JPEG)")
f.code(r'''
if RUN_ROBUSTNESS:
    ids = [os.path.basename(p)[:-5] for p in sorted(glob.glob(f"{OUT}/json/*.json"))][:10]
    open("/content/robust_cases.txt", "w").write("\n".join(ids))
    !PYTHONPATH=src python eval/evaluate.py perturb "$DATA" /content/perturbed --cases /content/robust_cases.txt --kinds blur dark rotate jpeg --run-dir "$OUT"
    for kind in ["blur", "dark", "rotate", "jpeg"]:
        !python scripts/run_dataset.py --data /content/perturbed/$kind --out "$OUT"_$kind --concurrency $CONCURRENCY
        !PYTHONPATH=src python eval/evaluate.py stability "$OUT" "$OUT"_$kind
''')
f.md("## 7 · Results pack (one zip on Drive: JSONs, evidence images, timings, evaluation)")
f.code(r'''
import zipfile
pack = f"{RUNS}/{RUN_NAME}_results.zip"
with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
    for run, tag in [(OUT_LAT, "latency"), (OUT, "evaluation")]:
        for fp in (glob.glob(f"{run}/json/*.json") + glob.glob(f"{run}/eval/*") +
                   [f"{run}/{n}" for n in ("timings.csv", "run_info.json", "errors.csv", "cases.csv")]):
            if os.path.isfile(fp):
                z.write(fp, f"{tag}/" + os.path.relpath(fp, run))
    for fp in sorted(glob.glob(f"{OUT}/overlays/*.jpg")):
        z.write(fp, "evaluation/overlays/" + os.path.basename(fp))
    for kind in ["blur", "dark", "rotate", "jpeg"]:
        for fp in glob.glob(f"{OUT}_{kind}/eval/*.csv"):
            z.write(fp, f"robustness/{kind}/" + os.path.basename(fp))
    z.write("schema/case_result.schema.json", "schema/case_result.schema.json")
print("written", pack, round(os.path.getsize(pack) / 1e6, 1), "MB")
''')
f.md("## 8 · Live UI for the pitch (public link; keep this tab open)")
f.code(r'''
if LAUNCH_UI_AT_END:
''' + "\n".join("    " + l for l in LAUNCH.strip().splitlines()))
f.save("DamageLens_full_run.ipynb")

# ------------------------------------------------------------------ morning A/B: hybrid rescue on the problem cases
ab = NB()
ab.md(r"""
# DamageLens 1.1: A/B check of the hybrid on the problem cases (~15 min, ~EUR 1)
Takes the cases of the first full run (`final_v1`) that did **not** end as `damage_found` (insufficient evidence or no
damage visible) and runs them twice with version 1.1:
**A** = Gemini only (rescue off), **B** = hybrid rescue on (Eye 1 rarity hotspots → zoomed Gemini pass → normal checks).
Also re-runs the notes agreement on the full run with the fixed notes reader (only the `## Damage` section; no API cost).
At the end it writes `ab_pack.zip` to Drive: send it to Claude.
""")
ab.code(CONFIG.replace('RUN_NAME = "final_v1"', 'RUN_NAME = "final_v1"                              # the full run to take the problem cases from'))
ab.code(SETUP)
ab.code(WARMUP)
ab.code(r'''
OUT = f"{RUNS}/{RUN_NAME}"
!PYTHONPATH=src python eval/evaluate.py notes "$OUT" "$DATA"
problem = [os.path.basename(p)[:-5] for p in sorted(glob.glob(f"{OUT}/json/*.json"))
           if json.load(open(p))["case_status"] != "damage_found"]
open("/content/problem_cases.txt", "w").write("\n".join(problem))
print(len(problem), "problem cases")
''')
ab.code(r'''
AB_A, AB_B = f"{RUNS}/ab_A_gemini_only", f"{RUNS}/ab_B_hybrid"
os.environ["DAMAGELENS_RESCUE"] = "0"
!python scripts/run_dataset.py --data "$DATA" --out "$AB_A" --cases /content/problem_cases.txt --concurrency 6
os.environ["DAMAGELENS_RESCUE"] = "1"
!python scripts/run_dataset.py --data "$DATA" --out "$AB_B" --cases /content/problem_cases.txt --concurrency 6
os.environ["DAMAGELENS_RESCUE"] = "1" if HYBRID_RESCUE else "0"
for run in (AB_A, AB_B):
    print("\n==========", os.path.basename(run))
    !PYTHONPATH=src python eval/evaluate.py summary "$run"
    !PYTHONPATH=src python eval/evaluate.py notes "$run" "$DATA"
''')
ab.code(r'''
# Side by side + the evidence images of every case the hybrid changed
from collections import Counter
from IPython.display import Image as IPImage, display
def status(run, cid):
    p = f"{run}/json/{cid}.json"
    return json.load(open(p))["case_status"] if os.path.exists(p) else "missing"
pairs = [(cid, status(AB_A, cid), status(AB_B, cid)) for cid in problem]
print("A:", Counter(a for _, a, _ in pairs)); print("B:", Counter(b for _, _, b in pairs))
changed = [c for c, a, b in pairs if a != b]
print(len(changed), "cases changed by the hybrid")
for cid in changed[:12]:
    r = json.load(open(f"{AB_B}/json/{cid}.json"))
    print("=" * 90); print(cid, "|", status(AB_A, cid), "->", r["case_status"], "|", r["case_summary"]["text"], "|", r["verification"].get("rescue"))
    for im in r["images"][:2]:
        if im.get("overlay_file") and os.path.exists(f"{AB_B}/overlays/{im['overlay_file']}"):
            display(IPImage(f"{AB_B}/overlays/{im['overlay_file']}", width=420))
''')
ab.code(r'''
import zipfile
pack = f"{RUNS}/ab_pack.zip"
with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
    for run in (AB_A, AB_B, OUT):
        tag = os.path.basename(run)
        files = glob.glob(f"{run}/eval/*") + [f"{run}/{n}" for n in ("timings.csv", "run_info.json", "errors.csv")]
        if run != OUT:
            files += glob.glob(f"{run}/json/*.json") + glob.glob(f"{run}/overlays/*.jpg")
        for fp in files:
            if os.path.isfile(fp):
                z.write(fp, f"{tag}/" + os.path.relpath(fp, run))
print("written", pack, round(os.path.getsize(pack) / 1e6, 1), "MB  -> download it and send it to Claude")
''')
ab.save("DamageLens_AB_hybrid.ipynb")

# ------------------------------------------------------------------ pitch UI only
p = NB()
p.md(r"""
# DamageLens 1.0: live demo UI (pitch)
Start this 10 minutes before the pitch: **Runtime → Run all** (≈2–3 min), then open the public `gradio.live` link.
Upload all photos of one damage, or pick an example case (fastest: no upload). Keep this tab open while presenting.
""")
p.code(CONFIG)
p.code(SETUP)
p.code(WARMUP)
p.code(EXAMPLES)
p.code(r'''
# Warm run on one example case: first-call costs (GPU kernels, HTTPS connections) are paid now, not in the pitch
from damagelens.pipeline import analyze_case
ex = sorted(d for d in glob.glob("/content/damagelens/samples/cases/real_*") if os.path.isdir(d))
if ex:
    t = time.perf_counter()
    r = await analyze_case(case_images(ex[0]), "warm_up", "interactive", out_dir="/tmp/warm")
    print(f"warm-up case: {r['case_status']} in {time.perf_counter() - t:.1f} s | timings {r['run']['timings_ms']}")
''')
p.code(LAUNCH)
p.save("DamageLens_pitch_UI.ipynb")
