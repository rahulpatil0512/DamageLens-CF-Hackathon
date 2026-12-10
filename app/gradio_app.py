"""DamageLens demo UI (Gradio Blocks). It only renders pipeline events; no business logic lives here.

Run locally:   python app/gradio_app.py            (http://127.0.0.1:7860)
Run in Colab:  python app/gradio_app.py --share    (share=True is automatic inside Colab)
In a notebook: from app.gradio_app import launch_app; launch_app(share=True)   (re-uses the warm models)

Upload all photos of ONE damage case. The pipeline streams a preliminary (unverified) result after pass 1 and the
verified result after the crop checks; both are shown as they arrive, with per-stage timings.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:          # works without `pip install -e .` too
    sys.path.insert(0, str(REPO / "src"))

OUT_DIR = REPO / "outputs" / "ui"
os.environ.setdefault("DAMAGELENS_OVERLAY_DIR", str(OUT_DIR / "overlays"))

try:  # GEMINI_API_KEY and model overrides from <repo>/.env, like the scripts
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
except ImportError:
    pass

import gradio as gr  # noqa: E402

try:  # real pipeline; the stub only for UI development / tests (DAMAGELENS_PIPELINE=stub)
    if os.environ.get("DAMAGELENS_PIPELINE") == "stub":
        raise ImportError("stub requested")
    from damagelens.pipeline import analyze_case_stream  # type: ignore  # noqa: E402
    PIPELINE = "pipeline"
except ImportError as _e:
    if os.environ.get("DAMAGELENS_PIPELINE") != "stub":
        print(f"WARNING: real pipeline not importable ({_e}); the UI uses the STUB (fake results). "
              "Run `pip install -r requirements.txt` to fix.", file=sys.stderr, flush=True)
    from damagelens.pipeline_stub import analyze_case_stream  # noqa: E402
    PIPELINE = "stub"
from damagelens.prep.io import list_case_images  # noqa: E402

GR_MAJOR = int(str(gr.__version__).split(".")[0])
SAMPLES = REPO / "samples" / "cases"
TARGET_FINAL_MS = 10000
EUR_PER_CALL = 0.00136                     # measured on the first AI Studio bill (EUR 1.98 / 1,458 calls)
# same colours as the evidence images (builtin.DAMAGE_COLORS), so card d1 = red box d1
DAMAGE_HEX = ["#e11d48", "#2563eb", "#059669", "#ea580c", "#7c3aed", "#0891b2", "#db2777", "#65a30d", "#b45309",
              "#1e40af"]
LEVEL = {"low": ("#059669", "#ecfdf5", "Low uncertainty"), "medium": ("#d97706", "#fffbeb", "Medium uncertainty"),
         "high": ("#dc2626", "#fef2f2", "High uncertainty")}
CASE_STATUS = {"damage_found": ("Damage found", "#be123c", "#fff1f2"),
               "no_damage_visible": ("No damage visible", "#047857", "#ecfdf5"),
               "insufficient_evidence": ("Insufficient evidence", "#b45309", "#fffbeb"),
               "preliminary": ("Preliminary", "#b45309", "#fffbeb")}
STAGES = [("prepare", "prepare", "#94a3b8"), ("pass1_and_rarity", "first pass", "#6366f1"),
          ("pass1", "first pass", "#6366f1"), ("verify_and_masks", "verification", "#8b5cf6"),
          ("verify", "verification", "#8b5cf6"), ("any_damage_check", "no-damage check", "#a855f7"),
          ("features_and_merge", "rules", "#06b6d4"), ("features", "rules", "#06b6d4"),
          ("overlays", "evidence", "#14b8a6")]

CSS = """
.gradio-container{max-width:1320px !important;margin:auto}
#dl-hero{border-radius:18px;padding:22px 26px;margin-bottom:6px;color:#fff;
  background:radial-gradient(1200px 300px at 10% -40%,#818cf8 0%,transparent 60%),linear-gradient(120deg,#0f172a 0%,#1e293b 55%,#312e81 100%)}
#dl-hero h1{margin:0;font-size:2rem;letter-spacing:-.02em;color:#fff}
#dl-hero p{margin:6px 0 12px;color:#cbd5e1;font-size:1rem}
.dl-hchips span{display:inline-block;margin:3px 8px 0 0;padding:5px 12px;border-radius:999px;font-size:.82rem;
  background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.18);color:#e2e8f0}
.dl-panel{border-radius:16px !important}
.dl-howto{font-size:.86rem;color:#475569;line-height:1.5}
.dl-banner{border-radius:16px;padding:16px 18px;border:1px solid #e2e8f0;background:#fff;display:flex;gap:14px;align-items:center}
.dl-banner .dot{width:14px;height:14px;border-radius:50%;flex:0 0 14px}
.dl-banner .ttl{font-size:1.25rem;font-weight:750;color:#0f172a;letter-spacing:-.01em}
.dl-banner .sub{font-size:.92rem;color:#475569;margin-top:2px}
.dl-pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.78rem;font-weight:700;margin-left:8px;vertical-align:2px}
.dl-pulse{animation:dlp 1.2s ease-in-out infinite}
@keyframes dlp{0%,100%{opacity:1}50%{opacity:.35}}
.dl-steps{display:flex;gap:10px;margin:10px 0 4px}
.dl-step{flex:1;border-radius:12px;padding:10px 12px;border:1px solid #e2e8f0;background:#f8fafc}
.dl-step.done{background:#eef2ff;border-color:#c7d2fe}
.dl-step .k{font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;color:#64748b}
.dl-step .v{font-size:1.35rem;font-weight:800;color:#0f172a;font-variant-numeric:tabular-nums}
.dl-track{position:relative;height:10px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin:8px 0 2px}
.dl-seg{position:absolute;top:0;height:100%}
.dl-legend{font-size:.74rem;color:#64748b}
.dl-legend i{display:inline-block;width:9px;height:9px;border-radius:3px;margin:0 4px 0 10px;vertical-align:0}
.dl-kpis{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 4px}
.dl-kpi{padding:8px 12px;border-radius:12px;background:#f1f5f9;font-size:.82rem;color:#334155}
.dl-kpi b{font-size:1rem;color:#0f172a;margin-right:4px}
.dl-summary{font-size:1rem;color:#0f172a;margin:8px 2px 12px;line-height:1.5}
.dl-cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.dl-card{position:relative;border:1px solid #e2e8f0;border-radius:16px;padding:14px 16px 14px 20px;background:#fff;
  box-shadow:0 1px 2px rgba(15,23,42,.04),0 6px 20px rgba(15,23,42,.05);color:#0f172a}
.dl-card:before{content:"";position:absolute;left:0;top:12px;bottom:12px;width:5px;border-radius:0 6px 6px 0;background:var(--c)}
.dl-card h4{margin:0 0 4px;font-size:1.06rem;letter-spacing:-.01em}
.dl-card .id{display:inline-block;min-width:26px;padding:1px 7px;border-radius:7px;color:#fff;background:var(--c);
  font-size:.8rem;margin-right:6px;text-align:center}
.dl-meter{height:7px;border-radius:999px;background:#e2e8f0;overflow:hidden;margin:8px 0 10px}
.dl-meter>div{height:100%;border-radius:999px}
.dl-row{font-size:.86rem;margin:4px 0;color:#334155}.dl-row b{color:#64748b;font-weight:600;margin-right:4px}
.dl-chip{display:inline-block;padding:2px 9px;margin:2px 3px 2px 0;border-radius:999px;background:#eef2ff;color:#3730a3;font-size:.78rem}
.dl-chip.cat{background:#f0fdfa;color:#115e59}
.dl-obs{font-style:italic;color:#334155;font-size:.88rem;margin-top:8px;padding:8px 10px;background:#f8fafc;border-radius:10px}
.dl-why{color:#92400e;font-size:.8rem;margin-top:6px}
.dl-empty{padding:18px;border:1px dashed #cbd5e1;border-radius:14px;color:#64748b;text-align:center}
#dl-run{background:linear-gradient(90deg,#4f46e5,#7c3aed) !important;color:#fff !important;border:none !important;
  box-shadow:0 8px 24px rgba(79,70,229,.28) !important;font-weight:700 !important}
#dl-run:hover{filter:brightness(1.07)}
footer{display:none !important}
"""


# ------------------------------------------------------------------ rendering helpers (pure functions)
def _esc(s) -> str:
    return html.escape(str(s))


def status_html(kind: str, case_status: str | None = None, result: dict | None = None) -> str:
    """Verdict banner. `kind` = pipeline stage, `case_status` = the case verdict (final / blocked only)."""
    title, color, sub = {
        "idle": ("Ready", "#94a3b8", "Add all photos of one damage, or pick an example case, then press Analyze."),
        "checking": ("Checking photos…", "#6366f1", "Quality, duplicates and face blur run on this machine first."),
        "preliminary": ("Preliminary result (unverified)", "#f59e0b",
                        "First pass done. Every finding is now re-checked on full-resolution crops…"),
        "final": ("Verified result", "#10b981", "Each damage below was confirmed by independent crop checks."),
        "blocked": ("Please retake", "#ef4444", "The photos cannot be assessed. No model was called."),
        "error": ("Error", "#7f1d1d", "Something went wrong; see the message below."),
    }[kind]
    pill = ""
    if case_status and case_status in CASE_STATUS and kind in ("final", "blocked"):
        t2, c2, bg2 = CASE_STATUS[case_status]
        pill = f'<span class="dl-pill" style="color:{c2};background:{bg2};border:1px solid {c2}33">{_esc(t2)}</span>'
        txt = ((result or {}).get("case_summary") or {}).get("text")
        if txt and kind == "final":
            sub = txt
    pulse = " dl-pulse" if kind in ("checking", "preliminary") else ""
    return (f'<div class="dl-banner"><div class="dot{pulse}" style="background:{color}"></div>'
            f'<div><div class="ttl">{_esc(title)}{pill}</div><div class="sub">{_esc(sub)}</div></div></div>')


def timeline_html(marks: dict[str, int], timings: dict | None) -> str:
    """Three step tiles (photos checked / preliminary / final) + one stage bar."""
    t = {k: v for k, v in (timings or {}).items() if isinstance(v, (int, float))}
    labels = [("prepared", "Photos checked"), ("preliminary", "Preliminary"), ("final", "Final")]
    if "blocked" in marks:
        labels = [("prepared", "Photos checked"), ("blocked", "Blocked")]
    tiles = []
    for key, name in labels:
        v = marks.get(key)
        val = "–" if v is None else f"{v / 1000:.1f} s"
        aria = f'<span style="display:none">{name} {val}</span>' if v is not None else ""
        tiles.append(f'<div class="dl-step{" done" if v is not None else ""}"><div class="k">{name}</div>'
                     f'<div class="v">{val}</div>{aria}</div>')
    total = 1.02 * max([TARGET_FINAL_MS] + list(marks.values()) + [t.get("total", 0)])
    segs, x, seen, legend = [], 0, set(), []
    for key, label, color in STAGES:
        ms = t.get(key)
        if not ms or label in seen:
            continue
        seen.add(label)
        segs.append(f'<div class="dl-seg" title="{label} {ms} ms" style="left:{100 * x / total:.2f}%;'
                    f'width:{100 * ms / total:.2f}%;background:{color}"></div>')
        legend.append(f'<i style="background:{color}"></i>{label} {ms / 1000:.1f}s')
        x += ms
    extra = ""
    if t.get("grouping"):
        extra = f' · <span title="parallel">grouping {t["grouping"] / 1000:.1f}s (parallel)</span>'
    bar = (f'<div class="dl-track">{"".join(segs)}</div><div class="dl-legend">{"".join(legend)}{extra}</div>'
           if segs else "")
    return f'<div class="dl-steps">{"".join(tiles)}</div>{bar}'


def timings_rows(timings: dict | None, images: list[dict] | None) -> list[list]:
    rows = [[k, v if v is not None else "–", "case"] for k, v in (timings or {}).items()]
    for img in images or []:
        for k, v in (img.get("timings_ms") or {}).items():
            rows.append([f"prepare.{k}", v, img.get("image_id", "?")])
    return rows


def _v(d, *keys, default="–"):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d


def kpis_html(result: dict | None) -> str:
    if not result:
        return ""
    run = result.get("run") or {}
    used = [i for i in result.get("images") or [] if not i.get("duplicate_of")]
    calls = run.get("api_calls") or 0
    ver = result.get("verification") or {}
    items = [(len(used), "photos analysed"), (len(result.get("damages") or []), "damages"),
             (f'{ver.get("kept", 0)}/{ver.get("pass1_findings", 0)}', "first-pass findings confirmed"),
             (calls, "Gemini calls"), (f"≈ €{calls * EUR_PER_CALL:.3f}", "est. API cost")]
    if (run.get("timings_ms") or {}).get("total"):
        items.insert(0, (f'{run["timings_ms"]["total"] / 1000:.1f} s', "total time"))
    return '<div class="dl-kpis">' + "".join(f'<div class="dl-kpi"><b>{_esc(a)}</b>{_esc(b)}</div>'
                                              for a, b in items) + "</div>"


def summary_html(result: dict | None) -> str:
    if not result:
        return ""
    ver = result.get("verification") or {}
    extra = ""
    if ver.get("rejected"):
        extra = (f" {len(ver['rejected'])} first-pass finding(s) were rejected by verification "
                 f"(grey dashed boxes in the evidence images).")
    lim = [l for l in result.get("limitations") or [] if "Cause, cost" not in l][:2]
    lim_txt = f'<div class="dl-why">Limitations: {_esc("; ".join(lim))}</div>' if lim else ""
    head = "" if result.get("stage") == "final" else _esc(_v(result, "case_summary", "text", default=""))
    if not (head or extra or lim_txt):
        return ""
    return f'<div class="dl-summary">{head}{_esc(extra)}{lim_txt}</div>'


def cards_html(result: dict | None) -> str:
    damages = (result or {}).get("damages") or []
    if not damages:
        if result and result.get("stage") == "final":
            return '<div class="dl-empty">No confirmed damage in these photos. See the verdict and the limitations above.</div>'
        return ""
    cards = []
    for i, d in enumerate(damages):
        c = DAMAGE_HEX[i % len(DAMAGE_HEX)]
        level = str(_v(d, "uncertainty", "level", default="?"))
        lc, lbg, ltxt = LEVEL.get(level, ("#64748b", "#f1f5f9", "Uncertainty unknown"))
        score = _v(d, "uncertainty", "score", default=None)
        conf = max(0.0, min(1.0, 1 - float(score))) if isinstance(score, (int, float)) else None
        cats = "".join(f'<span class="dl-chip cat">{_esc(x.get("value", "")).replace("_", " ")}</span>'
                       for x in d.get("claim_categories") or [])
        concepts = "".join(f'<span class="dl-chip">{_esc(x.get("concept", "")).replace("_", " ")} '
                           f'{_esc(x.get("agreement") or "")}</span>' for x in d.get("visible_concepts") or [])
        m = d.get("measurements") or {}
        area = m.get("area_share_image")
        meas = ", ".join(x for x in [f"{area * 100:.1f}% of the photo" if isinstance(area, (int, float)) else "",
                                     f"{m['width_class']} width" if m.get("width_class") else "",
                                     f"{m['region_count']} region(s)" if m.get("region_count") else ""] if x)
        views = (d.get("location") or {}).get("views") or []
        n_photos = len({v.get("image_id") for v in views if v.get("image_id")}) or 1
        why = "; ".join((d.get("uncertainty") or {}).get("reasons") or [])
        meter = (f'<div class="dl-meter" title="confidence {conf:.2f}"><div style="width:{100 * conf:.0f}%;'
                 f'background:{lc}"></div></div>') if conf is not None else ""
        cards.append(
            f'<div class="dl-card" style="--c:{c}"><h4><span class="id">{_esc(d.get("damage_id"))}</span>'
            f'{_esc(str(_v(d, "visual_damage_type", "value")).replace("_", " ")).capitalize()}'
            f'<span class="dl-pill" style="color:{lc};background:{lbg};border:1px solid {lc}33">{ltxt}</span></h4>'
            f'{meter}'
            f'<div class="dl-row"><b>Component</b>{_esc(str(_v(d, "component", "value")).replace("_", " "))} '
            f'<span style="color:#94a3b8">({_esc(_v(d, "component", "verified"))})</span> · '
            f'<b>Material</b>{_esc(str(_v(d, "material", "value")).replace("_", " "))}</div>'
            f'<div class="dl-row"><b>Claim</b>{cats or "–"}</div>'
            f'<div class="dl-row"><b>Seen</b>{concepts or "–"}</div>'
            f'<div class="dl-row"><b>Where</b>{_esc(_v(d, "location", "description"))} · in {n_photos} photo(s)</div>'
            f'<div class="dl-row"><b>Extent</b>{_esc(_v(d, "severity", "visible_extent_class"))}'
            f'{" · " + _esc(meas) if meas else ""}</div>'
            f'<div class="dl-obs">“{_esc(_v(d, "evidence", "observation"))}”</div>'
            f'{f"<div class=dl-why>Why this uncertainty: {_esc(why)}</div>" if why else ""}</div>')
    return f'<div class="dl-cards">{"".join(cards)}</div>'


def gallery_items(ev: dict) -> list[tuple[str, str]]:
    """Evidence images. Real pipeline: {image_id: path}, one per photo with all damages. Stub: per damage."""
    res = ev.get("result") or {}
    by_img: dict[str, list[str]] = {}
    for d in res.get("damages") or []:
        for v in ((d.get("location") or {}).get("views") or [(d.get("location") or {}).get("best_view") or {}]):
            if v.get("image_id"):
                by_img.setdefault(v["image_id"], []).append(d.get("damage_id", "?"))
    items = []
    for key, p in (ev.get("overlays") or {}).items():
        if p and Path(p).is_file():
            ids = by_img.get(key)
            cap = f"{key}: {', '.join(dict.fromkeys(ids))}" if ids else f"{key}: rejected findings only"
            items.append((p, cap))
    items += [(p, f"{iid} (all findings)") for iid, p in (ev.get("overviews") or {}).items() if p and Path(p).is_file()]
    return items


def _pretty_example(name: str, n: int) -> str:
    if name.startswith("real_"):
        parts = name.split("_")
        return f"Real case {parts[1]} · {n} photo{'s' if n != 1 else ''}"
    return {"synthetic_blurry": "Blurry photo (quality-gate demo)",
            "synthetic_crack_wall": "Synthetic crack (test image)",
            "synthetic_marked_damage": "Synthetic marked damage (test image)"}.get(name, name)


def example_cases() -> dict[str, tuple[str, list[str]]]:
    """label -> (folder name used as case id, image paths)."""
    if not SAMPLES.is_dir():
        return {}
    out = {}
    for d in sorted(SAMPLES.iterdir(), key=lambda p: (not p.name.startswith("real_"), p.name)):
        imgs = list_case_images(str(d)) if d.is_dir() else []
        if imgs:
            out[_pretty_example(d.name, len(imgs))] = (d.name, imgs)
    return out


def _advice_md(title: str, items: list[str]) -> str:
    return f"### {title}\n" + "\n".join(f"- {html.escape(s)}" for s in items)


# ------------------------------------------------------------------ event handler (async generator -> streaming)
async def run_case(files, case_id: str | None):
    """Stream UI updates for one case: status, timing, table, summary+cards, gallery, advice, JSON, download."""
    paths = [f if isinstance(f, str) else getattr(f, "name", str(f)) for f in (files or [])]
    case_id = (case_id or "").strip() or time.strftime("case_%Y%m%d_%H%M%S")
    case_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in case_id)[:80]
    marks: dict[str, int] = {}
    state = {"status": status_html("checking"), "timing": timeline_html(marks, None), "table": [], "cards": "",
             "gallery": [], "advice": gr.update(value="", visible=False), "json": None, "file": None}

    def out():
        return (state["status"], state["timing"], state["table"], state["cards"], state["gallery"],
                state["advice"], state["json"], state["file"])

    if not paths:
        state["status"] = status_html("idle")
        state["advice"] = gr.update(value="**Add at least one photo** (all photos of one damage = one case).", visible=True)
        yield out()
        return
    yield out()
    images: list[dict] = []
    kwargs = {"out_dir": str(OUT_DIR / "overlays" / case_id)} if PIPELINE == "pipeline" else {}
    try:
        async for ev in analyze_case_stream(paths, case_id, "interactive", **kwargs):
            kind = ev["event"]
            marks[kind] = int(ev.get("elapsed_ms", 0))
            if kind == "prepared":
                images = ev.get("images") or []
                state["table"] = timings_rows({"prepare": marks[kind]}, images)
                state["timing"] = timeline_html(marks, {"prepare": marks[kind]})
            elif kind == "blocked":
                res = ev.get("result") or {}
                state["status"] = status_html("blocked", res.get("case_status"), res)
                state["advice"] = gr.update(value=_advice_md("Please retake", ev.get("retake_advice") or []), visible=True)
                state["json"] = res or None
                state["timing"] = timeline_html(marks, (res.get("run") or {}).get("timings_ms"))
            elif kind in ("preliminary", "final"):
                res = ev["result"]
                timings = (res.get("run") or {}).get("timings_ms") or {}
                state["status"] = status_html(kind, res.get("case_status"), res)
                state["table"] = timings_rows(timings, images)
                state["cards"] = (kpis_html(res) if kind == "final" else "") + summary_html(res) + cards_html(res)
                state["json"] = res
                advice = res.get("retake_advice") or []
                state["advice"] = gr.update(value=_advice_md("Tips for better photos", advice), visible=bool(advice))
                if kind == "final":
                    state["gallery"] = gallery_items(ev)
                    OUT_DIR.mkdir(parents=True, exist_ok=True)
                    fp = OUT_DIR / f"{case_id}.json"
                    fp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                    state["file"] = str(fp)
                state["timing"] = timeline_html(marks, timings)
            yield out()
    except Exception as exc:  # show the error instead of a frozen UI
        state["status"] = status_html("error")
        state["advice"] = gr.update(value=f"**Error:** `{html.escape(type(exc).__name__)}: {html.escape(str(exc))}`",
                                    visible=True)
        yield out()


HERO = """<div id="dl-hero"><h1>DamageLens</h1>
<p>Upload the photos of one damage. Get a verified, evidence-grounded JSON in seconds.</p>
<div class="dl-hchips"><span>⚡ preliminary in ~3 s, verified in ~6 s</span><span>🔍 every finding re-checked on
full-resolution crops</span><span>🧾 one validated JSON per case</span><span>🔒 faces blurred before any upload</span>
<span>💶 ≈ €0.005 per photo</span></div></div>"""

HOWTO = """<div class="dl-howto"><b>How it works</b><br>
1 · Photos are checked and faces blurred on this machine (bad photos get retake advice, no model call).<br>
2 · Gemini reports what it sees: boxes + visible concepts → <i>preliminary</i> answer.<br>
3 · Each finding is re-checked by 3 differently worded questions on full-resolution crops, incl. look-alikes
(joint, shadow, dirt). Duplicates across photos are merged.<br>
4 · Fixed rules turn verified concepts into damage type, claim category, extent and uncertainty → <i>verified</i>
JSON.</div>"""


def _theme():
    try:
        return gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                              radius_size="lg",
                              font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
    except Exception:
        return gr.themes.Soft()


def build_app() -> gr.Blocks:
    examples = example_cases()
    blocks_kw = {"title": "DamageLens"}
    if GR_MAJOR < 6:                                   # Gradio 6 moved css/theme to launch()
        blocks_kw.update(css=CSS, theme=_theme())
    with gr.Blocks(**blocks_kw) as demo:
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                with gr.Group(elem_classes="dl-panel"):
                    files = gr.File(label="Photos of one damage", file_count="multiple",
                                    file_types=["image", ".heic", ".heif"], type="filepath", height=170)
                    example = gr.Dropdown(choices=list(examples), value=None, label="…or pick an example case",
                                          visible=bool(examples))
                    case_id = gr.Textbox(label="Case ID (optional)", placeholder="default: timestamp")
                run_btn = gr.Button("Analyze  →", variant="primary", size="lg", elem_id="dl-run")
                gr.HTML(HOWTO)
                gr.Markdown(f"<small style='color:#94a3b8'>pipeline: {PIPELINE}</small>")
            with gr.Column(scale=8):
                status = gr.HTML(status_html("idle"))
                timing = gr.HTML(timeline_html({}, None))
                advice = gr.Markdown(visible=False)
                cards = gr.HTML()
                gallery = gr.Gallery(label="Evidence · one image per photo, all damages · grey dashed = rejected by "
                                           "verification", columns=2, height=480, object_fit="contain", preview=True)
                with gr.Accordion("JSON output", open=False):
                    raw = gr.JSON()
                    download = gr.File(label="Download JSON", interactive=False)
                with gr.Accordion("Per-stage timings (ms)", open=False):
                    table = gr.Dataframe(headers=["stage", "ms", "scope"], datatype=["str", "number", "str"],
                                         interactive=False, wrap=True)

        def pick(label):
            name, paths = examples.get(label, (label or "", None))
            return paths or None, name or ""

        example.change(pick, inputs=example, outputs=[files, case_id])
        run_btn.click(run_case, inputs=[files, case_id],
                      outputs=[status, timing, table, cards, gallery, advice, raw, download], show_progress="hidden")
    return demo


def launch_app(share: bool = True, host: str | None = None, port: int | None = None, **kw):
    """Build and launch (non-blocking inside notebooks). Returns the Gradio app; prints the public link."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "overlays").mkdir(parents=True, exist_ok=True)
    launch_kw = dict(share=share, server_name=host, server_port=port,
                     allowed_paths=[str(REPO / "outputs"), str(SAMPLES), os.environ["DAMAGELENS_OVERLAY_DIR"]])
    if GR_MAJOR >= 6:
        launch_kw.update(css=CSS, theme=_theme())
    launch_kw.update(kw)
    demo = build_app().queue(default_concurrency_limit=4)
    demo.launch(**{k: v for k, v in launch_kw.items() if v is not None})
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="DamageLens Gradio demo")
    ap.add_argument("--share", action="store_true", help="public Gradio link (automatic in Colab)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    if PIPELINE == "pipeline" and not args.no_warmup:
        from damagelens.pipeline import warmup
        print("warm-up:", warmup(check_api=True), flush=True)
    in_colab = "google.colab" in sys.modules
    launch_app(share=args.share or in_colab, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
