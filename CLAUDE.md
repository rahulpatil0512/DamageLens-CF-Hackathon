# CLAUDE.md: rules for every Claude session on this repository

Project: **DamageLens 1.0**, BrycLabs challenge (Campus Founders Hackathon, 20–22 Nov 2026).
Read `docs/PLAN.md` first (architecture, JSON, evaluation, pitch). The lead and member halves are merged; the
old sub-plans are in `docs/history/`.

## Non-negotiable rules
1. **The image is the only model input.** Never pass folder names or `damage_evaluation.md` content to any model,
   prompt or pipeline function. Only `eval/` may read `damage_evaluation.md` (CTO instruction).
2. **Latency is the founders' top priority.** Keep the critical path: prepare → [pass 1 ∥ rarity] (a photo's checks
   start as soon as that photo's pass 1 returns) → preliminary → [checks ∥ masks ∥ grouping ∥ no-damage check] →
   final.
   - Never add a sequential model call without measuring it. Every stage writes `run.timings_ms`.
   - Measure latency with `run_dataset.py --concurrency 1 --stage-local`, never with a concurrent batch run.
3. **Model sees, rules decide.**
   - Gemini reports only concept IDs, components and materials from `config/taxonomy.yaml`.
   - Damage type and claim categories come from the rules in `taxonomy.py`.
4. **No cause, cost, repair time or coverage** in the output. `null` when unknown. Every value has a `status`.
5. **The pipeline never raises to the UI or the batch runner.** On failure it returns a schema-valid JSON with
   `insufficient_evidence` and a limitation.
6. **Do not change `contracts.py` or `schema.py`** without updating the tests, `samples/sample_final.json` and the UI.
7. Faces are blurred before any API call (`Prepared.rgb_safe` / `api_jpeg` are the only arrays sent).
8. Secrets: `GEMINI_API_KEY` from env / Colab secret. Never commit `.env`.

## Layout
- Phase A, gate, Eye 1, masks: `prep/`, `gate.py`, `eyes/rarity.py`, `masks.py`. `settings.py` reads
  `config/default.yaml`.
- Gemini client: `eyes/gemini.py`. Checks: `verify.py`. Grouping: `grouping.py`. Rules: `taxonomy.py`, `features.py`.
  Merge: `merge.py`. Orchestration: `pipeline.py`. Schema: `schema.py`.
- Evidence images: `builtin.render_case_overlays` (one per photo, all damages, rejected findings grey). The member's
  `viz.py` keeps `render_rarity` and its per-damage renderer for the stub.
- `builtin.py`: complete Phase A/B fallback (`DAMAGELENS_USE_BUILTIN=1`). `pipeline_stub.py`: fake pipeline for UI work.
- Dataset discovery: `dataset.py`. Runner: `scripts/run_dataset.py`. UI: `app/gradio_app.py`. Evaluation: `eval/`.

## Commands
- tests: `PYTHONPATH=src:tests pytest -q tests`
- UI: `python app/gradio_app.py [--share]`
- one case: `python scripts/run_case.py <case_folder> [--mode interactive]`
- dataset: `python scripts/run_dataset.py --data <dataset> --out outputs/run1 [--sample 30] [--concurrency 8]`
- latency: `python scripts/run_dataset.py --data <dataset> --out outputs/lat --sample 15 --concurrency 1 --stage-local`
- evaluation: `python eval/evaluate.py summary|latency|notes|stability|review-sheet|review-score|perturb ...`
- JSON schema export: `python -m damagelens.schema` → `schema/case_result.schema.json`
- notebooks: `python notebooks/build_notebooks.py` regenerates both notebooks
