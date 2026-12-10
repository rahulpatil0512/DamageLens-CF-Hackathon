"""DamageLens evaluation CLI (E-1 ... E-9 in PLAN.md section 7). Reads pipeline outputs; never calls models.

  python eval/evaluate.py summary   RUN_DIR
  python eval/evaluate.py latency   RUN_DIR
  python eval/evaluate.py notes     RUN_DIR DATA_ROOT
  python eval/evaluate.py stability RUN_A RUN_B
  python eval/evaluate.py review-sheet RUN_DIR DATA_ROOT [--n 50 --seed 42]
  python eval/evaluate.py review-score SHEET_CSV
  python eval/evaluate.py perturb   DATA_ROOT OUT_ROOT --cases case_list.txt [--kinds blur dark rotate jpeg]

RUN_DIR = output folder of scripts/run_batch.py (contains json/<case_id>.json). Results go to RUN_DIR/eval/.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notes import read_notes  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def case_folder(cid: str, data_root: str | None, run_dir: str | None = None) -> Path:
    """Folder of one case: OUT/cases.csv (written by run_dataset.py) first, then <data_root>/<case_id>, then the
    nested form <data_root>/<a>/<b> for case_id "a__b"."""
    if run_dir:
        m = Path(run_dir) / "cases.csv"
        if m.is_file():
            with open(m, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("case_id") == cid and r.get("folder"):
                        fp = Path(r["folder"])
                        if not str(fp).startswith("/tmp/damagelens_stage"):
                            return fp
    root = Path(data_root or ".")
    if (root / cid).is_dir():
        return root / cid
    return root.joinpath(*cid.split("__"))


def load_run(run_dir: str) -> dict[str, dict]:
    out = {}
    for p in sorted((Path(run_dir) / "json").glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


# ----------------------------------------------------------------------------- summary (E-2 inputs)
def cmd_summary(a):
    run = load_run(a.run_dir)
    from damagelens.schema import CaseResult
    valid = 0
    status, vtypes, cats, levels = Counter(), Counter(), Counter(), Counter()
    p1, kept, rejected = 0, 0, Counter()
    grouping, n_damages, n_images, tin, tout, calls = Counter(), [], 0, 0, 0, 0
    for r in run.values():
        grouping[(r.get("verification") or {}).get("grouping") or "n/a"] += 1
        n_damages.append(len(r["damages"]))
        n_images += len(r["images"])
        tin += r["run"].get("tokens_in", 0)
        tout += r["run"].get("tokens_out", 0)
        calls += r["run"].get("api_calls", 0)
        try:
            CaseResult.model_validate(r)
            valid += 1
        except Exception:
            pass
        status[r["case_status"]] += 1
        for d in r["damages"]:
            vtypes[d["visual_damage_type"]["value"]] += 1
            levels[d["uncertainty"]["level"]] += 1
            for c in d["claim_categories"]:
                cats[c["value"]] += 1
        v = r.get("verification", {})
        p1 += v.get("pass1_findings", 0)
        kept += v.get("kept", 0)
        for rj in v.get("rejected", []):
            rejected[rj["reason"].split(" (")[0]] += 1
    n = len(run)
    print(f"cases: {n} | schema-valid: {valid}/{n}")
    print("case_status:", dict(status))
    print(f"verification: pass-1 findings {p1}, kept {kept}, rejected {p1 - kept} "
          f"({100 * (p1 - kept) / max(1, p1):.1f}%) -> reasons {dict(rejected)}")
    print("visual types:", dict(vtypes.most_common()))
    print("claim categories:", dict(cats.most_common()))
    print("uncertainty levels:", dict(levels))
    if n_damages:
        print(f"damages per case: mean {statistics.mean(n_damages):.2f}, max {max(n_damages)} | "
              f"kept findings -> damages: {kept} -> {sum(n_damages)} (grouping: {dict(grouping)})")
    if n_images:
        eur = calls / n_images * a.eur_per_call
        print(f"per photo: {calls / n_images:.1f} API calls, {tin / n_images:.0f} input tokens, "
              f"{tout / n_images:.0f} output tokens -> about EUR {eur:.4f} per photo "
              f"(EUR {a.eur_per_call}/call measured on the first AI Studio bill; BrycLabs today: EUR 0.10/photo)")
    out = Path(a.run_dir) / "eval"
    write_csv(out / "summary_counts.csv",
              [{"group": g, "key": k, "count": v} for g, c in
               [("status", status), ("visual_type", vtypes), ("claim", cats), ("uncertainty", levels)]
               for k, v in c.items()])


# ----------------------------------------------------------------------------- latency (E-7)
def cmd_latency(a):
    run = load_run(a.run_dir)
    keys = sorted({k for r in run.values() for k in r["run"]["timings_ms"]})
    rows = []
    for k in keys:
        xs = [r["run"]["timings_ms"][k] for r in run.values() if k in r["run"]["timings_ms"]]
        rows.append({"stage": k, "n": len(xs), "p50_ms": pct(xs, .5), "p95_ms": pct(xs, .95),
                     "mean_ms": round(statistics.mean(xs)) if xs else None})
    by_n = {}
    for r in run.values():
        n = len([i for i in r["images"] if i["duplicate_of"] is None])
        by_n.setdefault(n, []).append(r["run"]["timings_ms"]["total"])
    for n, xs in sorted(by_n.items()):
        rows.append({"stage": f"total_for_{n}_images", "n": len(xs), "p50_ms": pct(xs, .5), "p95_ms": pct(xs, .95),
                     "mean_ms": round(statistics.mean(xs))})
    calls = [r["run"]["api_calls"] for r in run.values()]
    rows.append({"stage": "api_calls_per_case", "n": len(calls), "p50_ms": pct(calls, .5), "p95_ms": pct(calls, .95),
                 "mean_ms": round(statistics.mean(calls), 2) if calls else None})
    for r in rows:
        print(f"{r['stage']:28} n={r['n']:<5} p50={r['p50_ms']}  p95={r['p95_ms']}  mean={r['mean_ms']}")
    write_csv(Path(a.run_dir) / "eval" / "latency.csv", rows)


# ----------------------------------------------------------------------------- notes agreement (E-3)
def cmd_notes(a):
    run = load_run(a.run_dir)
    rows, both, overlap_t, overlap_c, have = [], 0, 0, 0, 0
    presence: Counter = Counter()
    for cid, r in run.items():
        notes = read_notes(case_folder(cid, a.notes_root or a.data_root, None if a.notes_root else a.run_dir))
        if notes is None:
            continue
        have += 1
        ours_t = {d["visual_damage_type"]["value"] for d in r["damages"]}
        ours_c = {c["value"] for d in r["damages"] for c in d["claim_categories"]}
        nt, nc = notes["visual_types"], notes["claim_categories"]
        ot, oc = bool(ours_t & nt), bool(ours_c & nc)
        if nt and ours_t:
            both += 1
            overlap_t += ot
        if nc and ours_c:
            overlap_c += oc
        notes_damage = (not notes["no_damage_hint"]) and bool(nt or nc)
        ours_damage = {"damage_found": True, "no_damage_visible": False}.get(r["case_status"])   # None = undecided
        presence[(notes_damage, ours_damage)] += 1
        rows.append({"case_id": cid, "our_status": r["case_status"], "our_types": "|".join(sorted(ours_t)),
                     "notes_types": "|".join(sorted(nt)), "type_overlap": ot, "our_claims": "|".join(sorted(ours_c)),
                     "notes_claims": "|".join(sorted(nc)), "claim_overlap": oc, "notes_no_damage_hint": notes["no_damage_hint"]})
    print(f"cases with notes: {have}/{len(run)}")
    print(f"visual-type agreement (both non-empty): {overlap_t}/{both} = {100 * overlap_t / max(1, both):.1f}%")
    nc_both = sum(1 for r in rows if r["our_claims"] and r["notes_claims"])
    print(f"claim-category agreement (both non-empty): {overlap_c}/{nc_both} = {100 * overlap_c / max(1, nc_both):.1f}%")
    nd = sum(v for (n, _), v in presence.items() if n)
    print(f"damage presence: notes describe damage in {nd} cases -> we said damage_found in {presence[(True, True)]}, "
          f"no_damage_visible in {presence[(True, False)]}, insufficient_evidence in {presence[(True, None)]}; "
          f"notes say no damage in {have - nd} -> we said damage_found in {presence[(False, True)]}")
    print("NOTE: notes are unreviewed, conversation-derived text -> agreement, not accuracy.")
    write_csv(Path(a.run_dir) / "eval" / "notes_agreement.csv", rows)


# ----------------------------------------------------------------------------- stability / robustness (E-5, E-6)
def _signature(r: dict) -> dict:
    d0 = r["damages"][0] if r["damages"] else None
    return {"status": r["case_status"], "types": tuple(sorted({d["visual_damage_type"]["value"] for d in r["damages"]})),
            "component": d0["component"]["value"] if d0 else None, "n": len(r["damages"])}


def cmd_stability(a):
    A, B = load_run(a.run_a), load_run(a.run_b)
    common = sorted(set(A) & set(B))
    agree = Counter()
    rows = []
    for cid in common:
        sa, sb = _signature(A[cid]), _signature(B[cid])
        row = {"case_id": cid}
        for k in sa:
            same = sa[k] == sb[k]
            agree[k] += same
            row[f"{k}_same"] = same
        rows.append(row)
    print(f"cases compared: {len(common)}")
    for k, v in agree.items():
        print(f"  {k:10} identical: {v}/{len(common)} = {100 * v / max(1, len(common)):.1f}%")
    write_csv(Path(a.run_b) / "eval" / f"stability_vs_{Path(a.run_a).name}.csv", rows)


def cmd_perturb(a):
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    cases = [l.strip() for l in open(a.cases, encoding="utf-8") if l.strip()]
    for kind in a.kinds:
        for cid in cases:
            src, dst = case_folder(cid, a.data_root, a.run_dir), Path(a.out_root) / kind / cid
            dst.mkdir(parents=True, exist_ok=True)
            for p in sorted(src.iterdir()):
                if p.suffix.lower() not in IMG_EXT:
                    continue                                  # never copy the notes
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                if kind == "blur":
                    im = im.filter(ImageFilter.GaussianBlur(radius=max(1, im.width // 800)))
                elif kind == "dark":
                    im = ImageEnhance.Brightness(im).enhance(0.55)
                elif kind == "rotate":
                    im = im.rotate(8, expand=True, fillcolor=(128, 128, 128))
                elif kind == "jpeg":
                    pass
                im.save(dst / (p.stem + ".jpg"), "JPEG", quality=35 if kind == "jpeg" else 92)
    print(f"perturbed copies in {a.out_root}/<kind>/<case_id>; run run_dataset.py on each, then `stability`.")


# ----------------------------------------------------------------------------- manual review (E-1, E-2)
def cmd_review_sheet(a):
    run = load_run(a.run_dir)
    ids = sorted(run)
    random.Random(a.seed).shuffle(ids)
    by_status: dict[str, list[str]] = {}
    for cid in ids:
        by_status.setdefault(run[cid]["case_status"], []).append(cid)
    chosen, i = [], 0
    while len(chosen) < min(a.n, len(ids)):                # round-robin over statuses = stratified
        for s in sorted(by_status):
            if i < len(by_status[s]) and len(chosen) < a.n:
                chosen.append(by_status[s][i])
        i += 1
    rows = []
    for cid in chosen:
        r = run[cid]
        cdir = case_folder(cid, a.data_root, a.run_dir)
        imgs = [str(p) for p in sorted(cdir.iterdir()) if p.suffix.lower() in IMG_EXT] if cdir.is_dir() else []
        d0 = r["damages"][0] if r["damages"] else {}
        overlays = [i["overlay_file"] for i in r["images"] if i.get("overlay_file")]
        dlist = "; ".join(f"{d['damage_id']} {d['visual_damage_type']['value']}/{d['component']['value']}"
                          f" ({len(d['location'].get('views') or [1])} views, {d['uncertainty']['level']} unc.)"
                          for d in r["damages"])
        rows.append({
            "case_id": cid, "images": " | ".join(imgs), "evidence_images(overlays/)": " | ".join(overlays),
            "pred_damages": dlist,
            "pred_status": r["case_status"], "pred_type": d0.get("visual_damage_type", {}).get("value"),
            "pred_component": d0.get("component", {}).get("value"), "pred_material": d0.get("material", {}).get("value"),
            "pred_claims": "|".join(c["value"] for c in d0.get("claim_categories", [])),
            "pred_n_claims_total": sum(len(d["visible_concepts"]) + 3 for d in r["damages"]),
            "r1_damage_present(yes/no/uncertain)": "", "r1_type": "", "r1_component": "", "r1_material": "",
            "r1_unsupported_claims(count)": "", "r1_true_damage_count": "", "r1_boxes_on_damage(yes/partly/no)": "",
            "r2_damage_present(yes/no/uncertain)": "", "r2_type": "",
            "r2_component": "", "r2_material": "", "r2_unsupported_claims(count)": "", "r2_true_damage_count": "",
            "r2_boxes_on_damage(yes/partly/no)": "", "notes": ""})
    out = Path(a.run_dir) / "eval" / "review_sheet.csv"
    write_csv(out, rows)
    print(f"review sheet ({len(rows)} cases, stratified by status): {out}")
    print("Label BLIND: each reviewer fills only their own columns without looking at the other's.")


def _kappa(x: list[str], y: list[str]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y) if a and b]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def cmd_review_score(a):
    rows = list(csv.DictReader(open(a.sheet, encoding="utf-8")))
    norm = lambda s: (s or "").strip().lower()
    status_map = {"damage_found": "yes", "no_damage_visible": "no", "insufficient_evidence": "uncertain"}
    out = {}
    for field, pred in [("damage_present(yes/no/uncertain)", "pred_status"), ("type", "pred_type"),
                        ("component", "pred_component"), ("material", "pred_material")]:
        r1 = [norm(r[f"r1_{field}"]) for r in rows]
        r2 = [norm(r[f"r2_{field}"]) for r in rows]
        k = _kappa(r1, r2)
        cons = [a if a == b else "" for a, b in zip(r1, r2)]
        preds = [norm(status_map.get(r[pred], r[pred]) if pred == "pred_status" else r[pred]) for r in rows]
        scored = [(c, p) for c, p in zip(cons, preds) if c]
        acc = round(sum(c == p for c, p in scored) / len(scored), 3) if scored else None
        out[field] = {"kappa_r1_r2": k, "consensus_n": len(scored), "pipeline_acc_vs_consensus": acc}
        print(f"{field:36} kappa={k}  consensus n={len(scored)}  pipeline accuracy={acc}")
    cnt = [(r.get("pred_damages", ""), r.get(f"{x}_true_damage_count", "")) for r in rows for x in ("r1", "r2")]
    cnt = [(0 if not pd else pd.count(";") + 1, int(tc)) for pd, tc in cnt if str(tc).strip().isdigit()]
    if cnt:
        exact = sum(p_ == t_ for p_, t_ in cnt) / len(cnt)
        mae = sum(abs(p_ - t_) for p_, t_ in cnt) / len(cnt)
        out["damage_count"] = {"n": len(cnt), "exact": round(exact, 3), "mean_abs_error": round(mae, 2)}
        print(f"damage count (pipeline vs reviewer): exact {100 * exact:.0f}%, mean abs error {mae:.2f} (n={len(cnt)})")
    bx = [norm(r.get(f"{x}_boxes_on_damage(yes/partly/no)", "")) for r in rows for x in ("r1", "r2")]
    bx = [b for b in bx if b in ("yes", "partly", "no")]
    if bx:
        c = Counter(bx)
        out["boxes_on_damage"] = {k: round(v / len(bx), 3) for k, v in c.items()}
        print(f"boxes on the damage: {dict(c)} (n={len(bx)})")
    uns = [int(r[c] or 0) for r in rows for c in ("r1_unsupported_claims(count)", "r2_unsupported_claims(count)") if r[c]]
    tot = sum(int(r["pred_n_claims_total"] or 0) for r in rows) * (2 if uns else 0)
    if uns:
        print(f"unsupported claims: {sum(uns)} of ~{tot} checked claims = {100 * sum(uns) / max(1, tot):.1f}%")
    Path(a.sheet).with_name("review_scores.json").write_text(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("summary"); s.add_argument("run_dir")
    s.add_argument("--eur-per-call", type=float, default=0.00136, help="EUR 1.98 / 1458 calls (first run bill)")
    s = sp.add_parser("latency"); s.add_argument("run_dir")
    s = sp.add_parser("notes"); s.add_argument("run_dir"); s.add_argument("data_root")
    s.add_argument("--notes-root", default=None, help="folder whose <case_id>/ subfolders hold the notes, if different")
    s = sp.add_parser("stability"); s.add_argument("run_a"); s.add_argument("run_b")
    s = sp.add_parser("review-sheet"); s.add_argument("run_dir"); s.add_argument("data_root")
    s.add_argument("--n", type=int, default=50); s.add_argument("--seed", type=int, default=42)
    s = sp.add_parser("review-score"); s.add_argument("sheet")
    s = sp.add_parser("perturb"); s.add_argument("data_root"); s.add_argument("out_root")
    s.add_argument("--run-dir", default=None, help="run whose cases.csv maps case IDs to folders")
    s.add_argument("--cases", required=True); s.add_argument("--kinds", nargs="+", default=["blur", "dark", "rotate", "jpeg"])
    a = ap.parse_args()
    {"summary": cmd_summary, "latency": cmd_latency, "notes": cmd_notes, "stability": cmd_stability,
     "review-sheet": cmd_review_sheet, "review-score": cmd_review_score, "perturb": cmd_perturb}[a.cmd](a)


if __name__ == "__main__":
    main()
