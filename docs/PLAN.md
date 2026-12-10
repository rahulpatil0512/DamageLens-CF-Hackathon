# DamageLens 1.1: final project plan

BrycLabs challenge · Campus Founders Hackathon · 20–22 Nov 2026 · Team: Rahul (lead) + teammate.
This plan replaces `docs/history/PLAN_v4.md` and the sub-plans. The architecture diagram and code walkthrough
are in `docs/DamageLens_Architecture_and_Code.pdf`.

---

## 1. Goal and the rules we must keep

**Goal:** one case (1 to n photos of one damage) goes in. One validated JSON with evidence-grounded damage features
comes out **within seconds**, plus one evidence image per photo.

**Rules from the briefing and the CTO:**
- **Time comes first.** A user uploads photos and expects the answer in seconds.
- **The image is the only model input.** Folder names and `damage_evaluation.md` are read only by evaluation code
  (`eval/`), never by the pipeline or a prompt.
- **One JSON per case.**
- **Never invent anything.** No cause, cost, repair time or insurance verdict. Unknown stays `null` or `unknown`, and
  every value has a status: `visible`, `inferred` or `not_assessable`.
- **Cost:** BrycLabs pays about EUR 0.10 per photo today. Our first full run cost EUR 1.98 for 1,458 Gemini calls,
  about 300 photo analyses. That is **about EUR 0.0066 per photo, roughly 15× cheaper**.
- **Judging:** extraction quality 30%, evaluation approach 30%, uncertainty and robustness 20%, reproducibility 10%,
  efficiency 10%.

---

## 2. Architecture (phases A–F)

```
 one case: 1..n photos (UI upload or dataset folder)
 A  PREPARE (local, all photos in parallel, ~0.3-0.6 s)
    load + EXIF fix · quality (sharpness on informative tiles, exposure, resolution) · near-duplicates (pHash)
    face blur (YuNet, bundled) · red-mark detection · API copy <= 1536 px · full-res copy kept for crops
    PRE-GATE: unreadable / too small / black / very blurry -> BLOCK -> retake advice (no API call, no cost)
 B+C (parallel)
    B  Gemini pass 1 (Flash), one call per photo: scene + findings (box, visible concepts, component, material)
    C  Eye 1: DINOv2 rarity map (local GPU): model-free "where is something unusual"
    POST-GATE: not a building photo / heavily covered -> BLOCK (UI) or degraded mode (batch)
    -> PRELIMINARY JSON streamed to the UI (status "preliminary")
 D  CHECK (parallel; starts per photo as soon as THAT photo's pass 1 returns)
    - Proof by crop: 3 differently worded yes/no checks per finding on full-res close-up + context crops
      (Flash-Lite), including look-alike checks (normal joint, dirt, shadow...). Keep a concept at 2 of 3.
      Quorum early stop: the 3rd answer is skipped when it cannot change the decision.
    - Masks: GrabCut inside the box -> area, region count, elongation, width class (measured, not guessed)
    - Set-of-Mark grouping (only for findings from 2 or more photos): one call sees every photo with numbered
      boxes and says which numbers are the same physical damage. Box overlap in the same photo merges without a model.
    - No-damage check (only when nothing was kept): "any visible damage?" on every usable photo (up to 4)
 E  RULES (local, < 50 ms): concepts -> visual type · type x component -> claim categories · severity from the
    mask · insurer indicators · uncertainty score with reasons · merge groups -> damages · case status
 F  OUTPUT: Pydantic-validated JSON (schema 2.0) + one evidence image per photo + per-stage timings -> FINAL
```

**Case status (asymmetry rule):** a weak photo may prove damage but never prove absence.
- `damage_found`: at least 1 finding verified (2 of 3 checks).
- `no_damage_visible`: every photo usable, nothing found or kept, and 0 "yes" answers in the whole-photo check
  on every usable photo.
- `insufficient_evidence`: everything else. The UI then shows retake advice.

**Models (from our benchmark):**
- Pass 1: `gemini-3.5-flash`. Flash-Lite missed 3 of 20 clearly damaged photos, including a cracked stairwell
  glass.
- Checks: `gemini-3.5-flash-lite` (p50 2.1 s).
- Grouping: same model as pass 1.
- All calls: thinking at the minimal level, temperature 0, fixed seed, JSON schema output, 15 s timeout + 1 retry.
- Change a model with one env variable (`DAMAGELENS_PASS1_MODEL`, `DAMAGELENS_VERIFY_MODEL`,
  `DAMAGELENS_GROUP_MODEL`).

**Latency targets (one case, 1–3 photos):** preliminary ≤ 5 s, final p50 ≤ 8 s, p95 ≤ 15 s.
- Single calls measured: pass 1 p50 3.8 s, check p50 2.1 s.
- The end-to-end numbers come from notebook section 3 (one case at a time, photos on local disk).
- Do not quote a number that was not measured.

---

## 3. What makes it different (the pitch story)

1. **Two-speed answer.** A preliminary result after pass 1, the verified one a few seconds later, streamed to the UI.
2. **Model sees, rules decide (concept bottleneck).**
   - Gemini only reports visible concepts, such as "thin dark line" or "dark speckled spots".
   - Damage type and claim category come from fixed rules (`config/taxonomy.yaml`), so the same evidence always
     gives the same category.
3. **Proof by crop.** Every finding is re-checked on full-resolution crops by 3 differently worded questions at the
   same time. Their agreement is shown as "3/3" and feeds the uncertainty.
4. **Look-alike checks.** The checker is also asked about normal joints, dirt, shadows and reflections. A finding
   that looks like one of these gets higher uncertainty and the reason is written in the JSON.
5. **Set-of-Mark grouping.** The same damage photographed from 3 angles becomes one damage, with all its views
   listed. In the first run, the same damage seen from different angles was counted many times (3.9 damages per
   case on average, up to 24).
6. **Measured, not guessed.** Area, elongation and width come from a mask, never from model text.
7. **Model-free witness.** The DINOv2 rarity map checks *where* something unusual is, without a language model.
8. **Privacy by design.** Faces are blurred locally before any image leaves the machine (GDPR).
9. **Honest uncertainty.**
   - An additive score: every term that raises it also writes a plain-language reason.
   - The score is lowered when the same damage is confirmed in 2 or more photos.
   - "No damage" needs every photo to be usable.

---

## 3b. Measured results (v1.0 full run: 254 cases, 724 photos, T4)
- Latency (one case at a time): first answer p50 2.9 s; verified JSON p50 5.7 s, p95 10.8 s (1 photo 4.9 s,
  6 photos 11.5 s). Batch: 254 cases in 12.6 min.
- Reliability: 254/254 schema-valid JSON, 0 crashes, 0 failed cases.
- Verification rejected 105 of 740 first-pass findings (14.2%).
- Damages per case: 1.84 (before grouping: 3.9).
- Status: 220 damage found, 25 insufficient evidence, 9 no damage visible.
- Notes agreement (unreviewed notes): claim 83%, type 61%, damage presence 87%.
- Robustness: status unchanged 80–90%.
- Cost: about EUR 0.005 per photo.

**v1.1 changes from these results:**
- Hybrid rescue switch: Eye 1 proposes, Gemini verifies. Off until the A/B test.
- Quality-blocked photos are analysed in degraded mode.
- Readable evidence images and a redesigned UI.
- The notes reader uses only the "## Damage" section.
- The real face model is bundled.

## 4. JSON output (schema 2.0, `schema/case_result.schema.json`)

- **Top level:** `schema_version`, `case_id`, `stage` (preliminary | final), `case_status`, `damage_present`,
  `images[]`, `images_excluded[]`, `damages[]`, `verification`, `case_summary`, `limitations[]`, `retake_advice[]`, `run`.
- **`images[]`:** file info, quality scores, gate status and reasons, scene (indoor, room, framing, visible parts,
  occlusion), user mark, faces blurred, duplicate_of, image score, `overlay_file` (the evidence image of this photo).
- **`damages[]`:**
  - `visual_damage_type` (14 types) and `claim_categories` (multi-label, always `inferred`)
  - `component` / `material`, each with its check votes such as "3/3"
  - `visible_concepts` with agreement
  - `location` (description, best view, every view)
  - `measurements` and `severity` (visible extent only)
  - `insurer_indicators` (active moisture, onset, previous repair)
  - `evidence`: the observation, rarity support, check agreement, source photos and evidence image
  - `uncertainty`: level, score and reasons
- **`verification`:** pass-1 findings, kept, rejected (with reasons), whole-photo check result, grouping method.
- **`run`:** pipeline version, models, per-stage `timings_ms`, API calls, tokens.

---

## 5. Code map (merged repository)

| Area | Files | Owner |
|---|---|---|
| Phase A: load, quality, face blur, marks, dedup, encode | `prep/io.py quality.py privacy.py marks.py dedup.py encode.py`, `prep/__init__.py` | member |
| Gate + retake advice | `gate.py` | member |
| Eye 1 rarity map (+ crop embedding) | `eyes/rarity.py` | member |
| Masks + measurements | `masks.py` | member |
| Gemini client: pass 1, checks, grouping, ping | `eyes/gemini.py` | lead |
| Proof by crop, quorum early stop, whole-photo check | `verify.py` | lead |
| Set-of-Mark grouping | `grouping.py` | lead |
| Rules, uncertainty, severity | `taxonomy.py`, `features.py`, `config/taxonomy.yaml` | lead |
| Merge into damages, case summary | `merge.py` | lead |
| Orchestration, streaming, timings, warm-up | `pipeline.py` | lead |
| Output schema | `schema.py` → `schema/case_result.schema.json` | lead |
| One evidence image per photo | `builtin.render_case_overlays` | lead |
| Dataset discovery (any folder layout) | `dataset.py` | lead |
| UI | `app/gradio_app.py` | member (adapted to the real pipeline) |
| Batch run, latency run | `scripts/run_dataset.py` (main), `scripts/run_batch.py` (member's, stub-tested) | both |
| Evaluation | `eval/evaluate.py`, `eval/notes.py` | lead |
| Notebooks | `notebooks/DamageLens_full_run.ipynb`, `DamageLens_pitch_UI.ipynb` | lead |
| Fallbacks | `builtin.py` (complete Phase A/B fallback), `pipeline_stub.py` (UI development) | both |

One configuration file: `config/default.yaml`. It is read by `cfg.py` and deep-merged by `settings.py`.

---

## 6. Evaluation framework: every test we discussed

### 6a. Software tests (offline, no API, run in notebook cell 0)
About 95 tests:
- Phase A: loading, EXIF, HEIC, unreadable files, duplicates, face blur, red marks
- Gate, masks, rarity (random-initialised network)
- Overlays, UI streaming, batch resume
- Rules and claim categories, uncertainty, grouping logic, JSON salvage
- Pipeline paths: hallucination rejected → no damage, verify failure → unverified, all blocked → retake,
  multi-photo grouping, preliminary-then-final
- End to end: nested dataset → `run_dataset.py` → every evaluation command

### 6b. Model and system evaluation

| ID | Test | Metric | Where | Status |
|---|---|---|---|---|
| E-0 | Go/no-go (25 images, Qwen3-VL, SAM 3, tiles) | design decisions | PDF section 2 | done |
| E-1 | Manual review, 40 cases, 2 reviewers BLIND (presence, type, component, material, damage count, boxes on damage) | Cohen's kappa; field accuracy vs consensus; count exact match; box hit rate | `review-sheet` → `review-score` | sheet generated by notebook; fill Sunday |
| E-2 | Unsupported claims: reviewers count claims not visible | % unsupported; pass 1 vs after checks (rejected share) | review sheet + `summary` | v0.4: checks rejected 10.3% of pass-1 findings |
| E-3 | Notes agreement (`damage_evaluation.md`, unreviewed) | type overlap, claim overlap, damage-presence agreement | `notes` | runs on the evaluation dataset |
| E-4 | False alarms on clean or ambiguous photos | `no_damage_visible` only with 0 whole-photo "yes"; look-alike flags | `summary`, failure gallery | built in |
| E-5 | Robustness: blur, darken, rotate 8°, JPEG q35 on 10 cases | status / type / component / count unchanged | `perturb` + `stability` | v0.4: status unchanged 90–100% |
| E-6 | Stability: same cases twice | same as E-5 | `stability` | optional |
| E-7 | **Latency:** one case at a time, local photos; p50/p95 per stage and per case; time to preliminary | ms | notebook section 3, `latency` | runs Sunday |
| E-8 | Model comparison: Flash vs Flash-Lite pass 1 | detection, latency | `scripts/benchmark_models.py` | done: Flash 3.8 s, Lite 2.3 s but missed 3/20 |
| E-9 | Ablations: grouping off (`DAMAGELENS_GROUPING=0`), early stop off | damages per case, latency | env switches | optional |
| E-10 | Cost per photo | EUR per photo vs EUR 0.10 | AI Studio bill, `summary` | EUR 1.98 / 1,458 calls ≈ EUR 0.0066 per photo |

**Honest limits to say out loud:**
- 40 reviewed cases cannot prove accuracy at scale.
- The notes are unreviewed, so we report agreement, not accuracy.
- Boxes from the model are sometimes shifted; E-1 measures how often.
- Sizes are relative without a scale reference.

---

## 7. Cost: match EUR 0.10 per photo, or do better?

- **Our cost is about EUR 0.0066 per photo** (about 4.9 calls and 9.2k input tokens per photo). That is ~15× below BrycLabs.
- **Spending more is not automatically better.** A larger model (Pro tier) is slower and would break the time
  priority.
- **Our recommendation:** keep the fast default for uploads. If BrycLabs wants to spend up to EUR 0.10, spend it
  where accuracy grows without adding wait time:
  - more check paraphrases only for findings that split 2/1
  - a stronger pass-1 model only in offline batch re-processing (one env variable)
  - a second reviewer model only for high-value claims

  These are future options; they are not part of the tested default.

---

## 8. How to run

1. Upload `damagelens_final.zip` to `MyDrive/bryclabs_runs/`.
2. In Colab, open `DamageLens_full_run.ipynb`: T4 GPU, secret `GEMINI_API_KEY`, **Run all** (~25–35 min for ~300 cases).
   It ends with the live UI link.
3. Before the pitch, if the Colab session ended: open `DamageLens_pitch_UI.ipynb` and choose **Run all** (~2–3 min).
   Then open the `gradio.live` link.
4. Laptop: `pip install -r requirements.txt && pip install -e . --no-deps`, put the key in `.env`,
   then run `python app/gradio_app.py`.

---

## 9. Sunday timeline (2 people)

| Time | Rahul | Teammate |
|---|---|---|
| morning | upload zip, run full notebook once, check API warm-up output | prepare slides skeleton, pick demo cases |
| after the run | read latency + evaluation outputs, pick 3 success and 3 failure examples | fill review sheet columns r1 (blind) |
| midday | fill review sheet r2 (blind) → `review-score` (kappa) | demo rehearsal with the live UI |
| afternoon | final numbers into slides (latency, cost, E-1..E-5), backup screen recording of the UI | Q&A prep |
| 15 min before pitch | `DamageLens_pitch_UI.ipynb` → Run all → warm-up case → keep tab open | open the link on the pitch laptop, test one example |

**Demo script (3 min):**
1. Pick an example case (no upload wait). The preliminary result appears, then the verified result. Point at the
   timer.
2. Open an evidence image: coloured boxes are confirmed damages, grey dashed boxes were rejected by the checks
   ("looks like shadow").
3. Open the JSON: concepts with "3/3", `claim_categories` marked `inferred`, uncertainty with reasons, `limitations`.
4. Upload a blurry photo. Retake advice appears in under a second, with no API cost.
5. Close with the numbers: latency p50, EUR per photo vs EUR 0.10, checks rejected X% of first-pass findings,
   robustness.

---

## 10. Limitations and next steps

- Model boxes can be shifted (a known weakness of vision-language models). Next step: refine boxes with the rarity
  map or a promptable segmenter.
- Components and materials are the weakest fields (go/no-go finding). They are marked uncertain when the checks
  disagree.
- The notes are unreviewed. A real gold set of 200 labelled cases is the next step for true accuracy numbers.
- No absolute sizes without a scale reference in the photo.
- Grouping relies on one model call. If it fails, crop-embedding matching is used, and if that is unavailable too,
  findings stay separate.
- Production: deploy as a service (FastAPI + worker), keep the Gemini client warm, cache the rarity model on GPU,
  and log every call.
