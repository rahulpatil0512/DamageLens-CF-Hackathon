# Sub-plan: Lead half (Gemini eyes, verification, feature rules, orchestration, evaluation)

Built by Rahul with Claude (this chat now, Claude Code on the merged GitHub repo later).
Depends on `PLAN.md` sections 3–6. Member modules are used only through `contracts.py` and the functions in `SUBPLAN_MEMBER.md`.

---

## 1. Files and order

| # | File | Purpose | Done when |
|---|---|---|---|
| 1 | `CLAUDE.md` | rules for every Claude session on the repo (scope, contracts, never use `.md` notes as input, timing first) | committed first |
| 2 | `config/default.yaml` | models, thresholds, timeouts, concurrency (keys align with member's `settings.py`) | loads via `settings.py` |
| 3 | `config/taxonomy.yaml` | concepts, components, materials, rules (section 3) | validated at import |
| 4 | `schema.py` | Pydantic v2 output models for PLAN.md section 4; `CaseResult.model_json_schema()` exported to `schema/case_result.schema.json` | sample JSON validates |
| 5 | `eyes/gemini.py` | async client, pass 1, verification call, retries, timeouts, token/cost logging | 20 images parse 100% |
| 6 | `scripts/benchmark_models.py` | pick pass-1 and verify models: latency p50/p95 + agreement on 20 images | model names fixed in config |
| 7 | `verify.py` | Phase D | drops invented findings on known cases |
| 8 | `features.py` | Phase E rules | unit tests on rule table |
| 9 | `merge.py` | multi-photo case merge, weights, dedup | 2-photo case → 1 damage |
| 10 | `pipeline.py` | orchestration, streaming events, timings, error fallback | p50 ≤ 8 s on 10 cases |
| 11 | `eval/` | E-1…E-9 (PLAN.md section 7) | results tables |
| 12 | `notebooks/DamageLens_demo_and_eval.ipynb` | Colab: install repo, set key, demo 3 cases, run eval | Run all works |

---

## 2. Gemini usage (speed rules)

- SDK `google-genai`, **async** client (`client.aio.models.generate_content`), key from env `GEMINI_API_KEY`.
- Structured output: `response_mime_type="application/json"` + a Pydantic `response_schema`; temperature 0.
- **Thinking at the lowest level the model allows** (Gemini 3.x: thinking level "low"/"minimal"; 2.5: budget 0).
  Verify the exact config field for the chosen model in the SDK docs; make it a config key.
- Images as inline JPEG bytes (`types.Part.from_bytes`); pass 1 gets `api_jpeg` (≤ 1536 px), verification gets crops.
- Put the fixed instructions in `system_instruction`; keep prompts short (input tokens = latency).
- Per call: timeout 15 s, 1 retry with jitter on 429/5xx, log model, latency ms, input/output tokens.
- Global `asyncio.Semaphore` for API concurrency (config, default 16) so batch runs stay under rate limits.
- Pass 1 model = Flash; verify model = Flash-Lite (final choice from the benchmark).

---

## 3. Taxonomy (`config/taxonomy.yaml`, v0, extend after looking at 100 images)

**Components (enum):** wall, ceiling, floor, window_frame, window_glass, window_sill, door, door_frame, door_hardware,
roof, gutter, facade, stairs, railing, tile, grout, silicone_joint, countertop, cabinet, sink, toilet, bathtub_shower,
pipe, valve_fitting, radiator, boiler_heater, ac_unit, socket_switch, cable, light_fixture, appliance, parquet_wood_floor,
laminate_vinyl_floor, carpet, skirting_board, insulation, beam_rafter, elevator, other, unknown.

**Materials (enum):** painted_plaster, plaster, concrete, brick, stone, ceramic, porcelain_enamel, glass, wood,
laminate, vinyl_plastic, metal_steel, metal_copper, metal_zinc, aluminium, silicone, grout, wallpaper, fabric,
insulation_material, unknown.

**Visible concepts → visual damage type** (the model may only report these concept IDs; ≥ 2/3 verified to count):

| Visual type | Concepts |
|---|---|
| crack | thin_dark_line, branching_lines, crack_along_joint, cracked_glass_pattern, cracked_tile |
| hole | hole_opening, missing_chunk |
| break_detachment | broken_part, detached_piece, missing_tile, loose_fitting, shattered_glass |
| surface_wear | scratch, chipped_edge, gouge, dent, abrasion |
| coating_failure | peeling_paint, flaking_plaster, bubbling_blistering, peeling_film_foil, exposed_substrate |
| staining | yellow_brown_stain, tide_marks_rings, dark_discoloration, drip_marks |
| moisture_indicators | wet_sheen, water_droplets, standing_water, efflorescence_white_salt, swelling_warping |
| biological_growth | dark_speckled_spots, fuzzy_growth |
| burn_soot | soot_deposit, scorch_mark, melted_material |
| deformation | bulge, sagging, gap_between_elements, misalignment |
| corrosion | rust, green_verdigris |
| joint_sealant_failure | gap_in_silicone, cracked_grout, missing_grout, moldy_sealant |
| previous_repair | tape_or_putty_patch, filler_patch, mismatched_paint |

Rule for the visual type of a finding: the type with the most verified concepts; ties → the type with the highest
mean agreement. Several types → primary + `secondary_types`.

**Claim categories (rules, multi-label, status `inferred`)** = PROJECT_PLAN_AND_ANSWERS.md section 3.2 mapping table,
encoded as `{visual_type, component_in, context?} → categories`. Examples:
staining/moisture × {wall, ceiling, floor} → water_damage + walls_ceiling/flooring;
corrosion/staining/drip × {pipe, valve_fitting, sink, toilet} → plumbing (+ water_damage if wet concepts);
biological_growth × any → mold_moisture; burn_soot × {socket_switch, cable} → electrical + fire;
crack/break × window_glass → windows_doors + glass_breakage; deformation/break × door_hardware/door_frame with
`pry_marks` → burglary_vandalism. Unmatched → `other`.

**Insurer indicators from concepts:** `active_moisture` = any of wet_sheen, water_droplets, standing_water;
`onset` = gradual if tide_marks_rings / rust / efflorescence / biological growth, sudden if shattered_glass / broken_part /
fresh fracture, else not_assessable; `previous_repair` = any previous_repair concept.

---

## 4. Pass 1 prompt (system instruction, sketch; refine on 20 images)

> You analyse photos of building or property damage for a claims system. Report only what is directly visible.
> Never state causes, costs, repairs or insurance coverage. If something may be normal (wood grain, grout lines, joints,
> shadows, reflections, dirt, decorative patterns), do not report it as damage; list it in `possible_false_alarms`.
> Use only the allowed IDs for concepts, components and materials; use "unknown" when unsure.
> Boxes: `box_2d` = [ymin, xmin, ymax, xmax] normalised 0–1000, tight around each damaged area.
> One finding per distinct damaged area. Maximum 5 findings, most important first.

Response schema (Pydantic): `scene{relevant, indoor, room_type, framing, building_parts_visible[], occluded_fraction}`,
`damage_visible: yes|no|unclear`, `findings[{box_2d, concepts[], component, material, observation (≤ 25 words),
confidence}]`, `possible_false_alarms[]`, `scale_reference{present, object}`.
Convert `box_2d` to `BoxNorm` [x1, y1, x2, y2] in 0..1 immediately after parsing.

---

## 5. Phase D: verification (`verify.py`)

For each finding (in parallel), with crops from `rgb_safe` via the member's `crop_to_jpeg`:
- **close crop** (pad 0.15) and **context crop** (pad 0.6), both in one request.
- **3 paraphrased prompts, sent concurrently** (fixed wording, seeded ±5% crop jitter per paraphrase, temperature 0
  → varied but reproducible). Each returns:
  `{concepts: {<concept_id>: yes|no|unclear} for the finding's concepts + 2 confusable distractors,
    component: <enum>, material: <enum>, damage_visible: yes|no|unclear}`.
- Agreement per concept = yes count / 3. Keep a concept at ≥ 2/3. Keep the finding if ≥ 1 concept is kept **and**
  `damage_visible` yes ≥ 2/3; else drop and log it as `rejected_by_verification` (used in E-2).
- Component/material: majority across pass 1 + 3 checks; < 2 agreeing → value kept, status `inferred`, `uncertain: true`;
  impossible combinations (e.g. pipe + painted_plaster) → `unknown`.
- `no_damage_visible` confirmation (PLAN.md section 3): one extra whole-image check × 3 paraphrases.
- Distractors (e.g. thin_dark_line vs grout line, dark_speckled_spots vs dirt) are what makes this a real test, not an echo.

---

## 6. Phase E: features (`features.py`) and case merge (`merge.py`)

Per verified finding: visual type (section 3), claim categories (rules), measurements (member's `box_to_mask` + `measure`),
location phrase from geometry (3×3 grid: "upper/middle/lower" × "left/centre/right", plus "on the <component>",
plus "next to <nearest building part>" when available), severity:
`visible_extent_class` = minor (area < 2% and 1 region) / moderate (< 10% or ≤ 3 regions) / extensive (otherwise),
with a `basis` string. Never a structural judgement.

**Uncertainty score (0 = certain):**
`u = 1 − (0.45·A + 0.20·R + 0.20·Q + 0.15·(1 − O))`, with A = mean verified agreement, R = rarity support (0/1 if ≥ 0.2),
Q = quality.overall, O = occluded_fraction. Levels: low < 0.3 ≤ medium < 0.55 ≤ high. Reasons list the weak terms.
(Hand-set weights: say so in the write-up; check with E-6 and the confidence-vs-correctness table.)

**Case merge (multi-photo):** skip duplicates; match findings across images when the visual type is the same, the
components are compatible, and the DINOv2 crop-embedding cosine is ≥ 0.75 → one damage. Weights per source image =
`quality.overall × (1 − occluded) × detail`, with detail = `min(1, sqrt(box area in px)/300)`; normalise.
Categorical fields: weighted vote (≥ 0.6 → value, else uncertain + alternatives). Numeric: weighted median.
`image_score` per image = `Q · (1 − O) · (0.5·max detail + 0.5·context)`, context from framing (wide 1, medium 0.6, close 0.3).
`case_summary.text` from a template over structured fields only.

---

## 7. Orchestration (`pipeline.py`)

```
analyze_case_stream(paths, case_id, mode):
  t0; prepared, excluded = await to_thread(prepare_case)               → event "prepared"
  pre = pre_check per image; interactive & all BLOCK → event "blocked", stop
  concurrently for each usable image: pass1(image) and rarity(image)   (rarity in a thread)
  post_check per image; build preliminary result (unverified, rules applied to pass-1 concepts) → event "preliminary"
  concurrently: verify all findings of all images; masks for kept findings (thread pool)
  features → merge → schema validation → overlays (thread)            → event "final"
analyze_case = consume the stream, return the final result.
```
Every stage writes `timings_ms`. Any exception in D or E → final = preliminary with
`limitations += ["verification unavailable"]`. The pipeline never raises to the UI.
Load the rarity model once per process (member's singleton).

---

## 8. Evaluation (`eval/`), the only code that reads `damage_evaluation.md`

- `eval/notes.py`: parse each case's `damage_evaluation.md` into {damage terms, components, locations}; keyword maps to our
  enums (German + English). Unreviewed data → report as agreement.
- `eval/review_app.py` (or a CSV template): blind labelling for E-1 by both team members.
- `eval/run_eval.py`: E-1…E-9 tables to `eval/results/*.csv` + plots; latency percentiles from `timings.csv`.
- Failure gallery: 8–12 cases with overlays and one-line explanations.

---

## 9. What Claude Code does at merge (Sunday morning)

1. Pull the member's branch, check `contracts.py` is identical, run the member tests.
2. Replace `pipeline_stub` imports with `pipeline`; run the Gradio app on 3 sample cases.
3. Run `run_batch.py --sample 30`; fix errors until 30/30 produce valid JSON.
4. Profile timings; tune concurrency and image sizes to reach p50 ≤ 8 s.
5. Full dataset run (resumable), then `eval/run_eval.py`, notebook, README.
