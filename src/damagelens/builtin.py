"""Built-in Phase A/B helpers so the lead half runs on its own.

These follow `contracts.py` exactly. When the member's modules (prep/, gate.py, eyes/rarity.py, masks.py, viz.py)
are present, `pipeline.default_deps()` uses those instead; set env DAMAGELENS_USE_BUILTIN=1 to force these.

Speed targets (12 MP photo, CPU): prepare <= ~0.4 s, mask + measure <= ~0.3 s per box.
"""
from __future__ import annotations

import hashlib
import io
import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .cfg import load_config
from .contracts import (BoxNorm, GateDecision, ImageRecord, MaskResult, Measurements, Prepared, Quality,
                        RarityResult, SceneInfo, UserMark)

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:   # HEIC support is optional
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
CFG = load_config()
GATE = {"min_short_side_hard": 480, "min_short_side_soft": 720, "sharp_hard": 0.15, "sharp_soft": 0.30,
        "lum_hard": (0.05, 0.95), "lum_soft": (0.15, 0.85), "clip_hard": 0.50, "glare_soft": 0.10,
        "occl_hard": 0.70, "occl_soft": 0.40}
ADVICE = {
    "blurry": "Hold the phone steady and tap the damage to focus before taking the photo.",
    "dark": "Turn on the lights or use the flash; the photo is too dark.",
    "bright": "Avoid direct light or reflections on the damaged surface.",
    "glare": "Avoid direct light or reflections on the damaged surface.",
    "low_resolution": "Please send the original photo, not a screenshot or a compressed copy.",
    "occluded": "Move objects that cover the damaged area, or photograph it from another angle.",
    "not_relevant": "Please photograph the damaged part of the building (wall, floor, window, pipe...).",
    "unreadable": "The file could not be opened; please send a JPG or PNG photo.",
    "no_building_part": "Show a bit more of the surroundings so the damaged building part is recognisable.",
}


# ============================================================================ Phase A: load
def list_case_images(case_dir: str) -> list[str]:
    """Image files only (never .md or other files), sorted."""
    return [str(p) for p in sorted(Path(case_dir).iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXT]


def _exif_time(im: Image.Image) -> Optional[str]:
    try:
        ex = im.getexif()
        v = ex.get(36867) or ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if v:
            d, t = str(v).strip().split(" ")
            return d.replace(":", "-") + "T" + t
    except Exception:
        pass
    return None


def _dhash(im: Image.Image) -> str:
    try:
        import imagehash
        return str(imagehash.phash(im.convert("L").resize((256, 256))))
    except Exception:
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bits = (g[:, 1:] > g[:, :-1]).flatten()
        return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def load_image(path: str, case_id: str, image_id: str | None = None) -> ImageRecord:
    raw = Path(path).read_bytes()
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = (im.format or Path(path).suffix.lstrip(".")).lower()
        cap = _exif_time(im)
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        raise ValueError("unreadable") from e
    a = np.asarray(im)
    return ImageRecord(case_id=case_id, image_id=image_id or Path(path).stem, path=str(path), rgb=a,
                       width=a.shape[1], height=a.shape[0], file_format=fmt, capture_time=cap,
                       sha1=hashlib.sha1(raw).hexdigest(), phash=_dhash(im))


def _small(a: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = a.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        a = cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return a, s


# ============================================================================ Phase A: quality
def assess_quality(rec: ImageRecord) -> Quality:
    small, _ = _small(rec.rgb, 1024)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    lap = cv2.Laplacian(g, cv2.CV_64F)
    tiles = [lap[i * h // 8:(i + 1) * h // 8, j * w // 8:(j + 1) * w // 8].var() for i in range(8) for j in range(8)]
    sharp = float(min(1.0, np.percentile(tiles, 90) / 300.0))       # sharpest regions (white walls stay "sharp")
    gf = g.astype(np.float32) / 255.0
    lum = float(gf.mean())
    clip_lo, clip_hi = float((gf < 0.02).mean()), float((gf > 0.98).mean())
    exposure = float(max(0.0, 1 - min(1.0, 2 * abs(lum - 0.5) ** 1.5 + clip_lo + clip_hi)))
    short = min(rec.width, rec.height)
    res = float(min(1.0, short / 1080))
    overall = float((max(sharp, 1e-3) * max(exposure, 1e-3) * max(res, 1e-3)) ** (1 / 3))
    fails, warns = [], []
    if short < GATE["min_short_side_hard"]:
        fails.append("low_resolution")
    elif short < GATE["min_short_side_soft"]:
        warns.append("low_resolution")
    if sharp < GATE["sharp_hard"]:
        fails.append("blurry")
    elif sharp < GATE["sharp_soft"]:
        warns.append("blurry")
    if lum < GATE["lum_hard"][0] or (clip_lo > GATE["clip_hard"]):
        fails.append("dark")
    elif lum > GATE["lum_hard"][1] or clip_hi > GATE["clip_hard"]:
        fails.append("bright")
    elif lum < GATE["lum_soft"][0]:
        warns.append("dark")
    elif lum > GATE["lum_soft"][1]:
        warns.append("bright")
    if clip_hi > GATE["glare_soft"] and "bright" not in fails:
        warns.append("glare")
    return Quality(round(sharp, 3), round(exposure, 3), round(res, 3), round(overall, 3), bool(fails), warns, fails)


# ============================================================================ Phase A: privacy
_FACE = None
_FACE_LOCK = threading.Lock()


FACE_DETECTOR_OK: Optional[bool] = None


def _load_face_detector():
    """Haar cascade shipped with opencv-python (Colab, pip opencv-python). Returns None if unavailable."""
    candidates = []
    try:
        candidates.append(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:
        pass
    candidates.append(str(Path.home() / ".cache" / "damagelens" / "haarcascade_frontalface_default.xml"))
    for path in candidates:
        if Path(path).exists():
            c = cv2.CascadeClassifier(path)
            if not c.empty():
                return c
    return None


def blur_faces(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Blur faces before anything is sent to an API. If no detector is available, returns the image unchanged
    (FACE_DETECTOR_OK=False is reported by warmup)."""
    global _FACE, FACE_DETECTOR_OK
    with _FACE_LOCK:
        if FACE_DETECTOR_OK is None:
            _FACE = _load_face_detector()
            FACE_DETECTOR_OK = _FACE is not None
    if not FACE_DETECTOR_OK:
        return rgb, 0
    small, s = _small(rgb, 640)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    faces = _FACE.detectMultiScale(g, scaleFactor=1.15, minNeighbors=6, minSize=(32, 32))
    if len(faces) == 0:
        return rgb, 0
    out = rgb.copy()
    H, W = rgb.shape[:2]
    for (x, y, w, h) in faces:
        x, y, w, h = [int(v / s) for v in (x, y, w, h)]
        px, py = int(0.2 * w), int(0.2 * h)
        x1, y1, x2, y2 = max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)
        k = max(15, (max(x2 - x1, y2 - y1) // 3) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out, int(len(faces))


# ============================================================================ Phase A: user marks
def find_user_mark(rgb: np.ndarray) -> UserMark:
    """Drawn red/orange loops (users circle the damage). Precision over recall.
    A digital drawing stroke is near-maximum saturation and brightness (S, V >= 200) and encloses an EMPTY centre
    (hole ratio >= 0.15). Red objects in the scene (towels, radishes, bricks) are solid and duller, so they fail."""
    small, _ = _small(rgb, 768)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hch, sch, vch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((hch <= 12) | (hch >= 165)) & (sch > 150) & (vch > 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = m.shape
    best = None
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 0.05 * min(H, W) or max(w, h) / max(1, min(w, h)) >= 4:
            continue
        filled = np.zeros_like(m)
        cv2.drawContours(filled, [c], -1, 1, -1)
        sel = (m & filled).astype(bool)
        hole = 1.0 - sel.sum() / max(1, int(filled.sum()))
        if hole >= 0.15 and sch[sel].mean() >= 200 and vch[sel].mean() >= 200:
            if best is None or w * h > best[2] * best[3]:
                best = (x, y, w, h)
    if best is None:
        return UserMark(False)
    x, y, w, h = best
    return UserMark(True, (round(x / W, 4), round(y / H, 4), round((x + w) / W, 4), round((y + h) / H, 4)), "circle")


# ============================================================================ Phase A: encode + prepare
def to_jpeg(rgb: np.ndarray, max_side: int, quality: int = 90) -> bytes:
    small, _ = _small(rgb, max_side)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def crop_to_jpeg(rgb: np.ndarray, box_norm: BoxNorm, pad: float = 0.15, max_side: int = 1024,
                 min_side_px: int = 256) -> bytes:
    """Crop from the FULL-RESOLUTION array with padding; upscale tiny crops; JPEG."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = box_norm
    bw, bh = max(x2 - x1, 0.01), max(y2 - y1, 0.01)
    xa, ya = int(max(0.0, x1 - pad * bw) * W), int(max(0.0, y1 - pad * bh) * H)
    xb, yb = int(min(1.0, x2 + pad * bw) * W), int(min(1.0, y2 + pad * bh) * H)
    crop = rgb[ya:max(ya + 8, yb), xa:max(xa + 8, xb)]
    h, w = crop.shape[:2]
    if max(h, w) < min_side_px:
        s = min_side_px / max(h, w)
        crop = cv2.resize(crop, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    return to_jpeg(crop, max_side)


def find_duplicates(records: list[ImageRecord], max_hamming: int = 6) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    seen: list[ImageRecord] = []
    for r in records:
        out[r.image_id] = None
        for s in seen:
            try:
                d = bin(int(r.phash, 16) ^ int(s.phash, 16)).count("1")
            except ValueError:
                d = 99
            if r.sha1 == s.sha1 or d <= max_hamming:
                out[r.image_id] = s.image_id
                break
        seen.append(r)
    return out


def prepare_image(path: str, case_id: str, image_id: str | None = None) -> Prepared:
    t = {}
    t0 = time.perf_counter()
    rec = load_image(path, case_id, image_id)
    t["load"] = int((time.perf_counter() - t0) * 1000)
    t1 = time.perf_counter()
    q = assess_quality(rec)
    t["quality"] = int((time.perf_counter() - t1) * 1000)
    t2 = time.perf_counter()
    safe, nf = blur_faces(rec.rgb)
    t["privacy"] = int((time.perf_counter() - t2) * 1000)
    t3 = time.perf_counter()
    mark = find_user_mark(rec.rgb)
    t["marks"] = int((time.perf_counter() - t3) * 1000)
    t4 = time.perf_counter()
    api = to_jpeg(safe, int(CFG["images"]["api_max_side"]))
    t["encode"] = int((time.perf_counter() - t4) * 1000)
    return Prepared(rec, q, mark, nf, safe, api, None, t)


def prepare_case(paths: list[str], case_id: str) -> tuple[list[Prepared], list[dict]]:
    prepared, excluded = [], []

    ids, seen = [], Counter()
    for p in paths:                       # unique image IDs within the case (file stem, suffixed if repeated)
        stem = Path(p).stem
        seen[stem] += 1
        ids.append(stem if seen[stem] == 1 else f"{stem}_{seen[stem]}")

    def one(args):
        p, iid = args
        try:
            return prepare_image(p, case_id, iid), None
        except Exception as e:
            return None, {"image_id": iid, "reason": "unreadable" if "unreadable" in str(e) else str(e)[:80]}

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(paths)))) as ex:
        for pr, err in ex.map(one, list(zip(paths, ids))):
            if pr is not None:
                prepared.append(pr)
            else:
                excluded.append(err)
    dups = find_duplicates([p.record for p in prepared])
    for p in prepared:
        p.duplicate_of = dups.get(p.record.image_id)
    return prepared, excluded


# ============================================================================ gate
def _decision(fails: list[str], warns: list[str]) -> GateDecision:
    status = "BLOCK" if fails else ("PASS_WITH_WARNING" if warns else "PASS")
    advice = [ADVICE[c] for c in list(dict.fromkeys(fails + warns)) if c in ADVICE]
    return GateDecision(status, fails + warns, advice)


def pre_check(q: Quality) -> GateDecision:
    return _decision(list(q.fail_reasons), list(q.warnings))


def post_check(q: Quality, scene: SceneInfo, mark: UserMark) -> GateDecision:
    fails, warns = list(q.fail_reasons), list(q.warnings)
    if not scene.relevant and not mark.present:
        fails.append("not_relevant")
    if scene.occluded_fraction > GATE["occl_hard"]:
        fails.append("occluded")
    elif scene.occluded_fraction > GATE["occl_soft"]:
        warns.append("occluded")
    if scene.relevant and not scene.building_parts_visible and not mark.present:
        warns.append("no_building_part")
    return _decision(fails, warns)


# ============================================================================ Eye 1: rarity (DINOv2)
class RarityModel:
    def __init__(self, model_name: str = "facebook/dinov2-with-registers-small", long_side: int = 448,
                 k_fraction: float = 0.03, exclude_radius: int = 1):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype).to(self.dev).eval()
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.long_side, self.kf, self.rad = long_side, k_fraction, exclude_radius
        self.lock = threading.Lock()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def run(self, rgb: np.ndarray) -> RarityResult:
        torch = self.torch
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        s = self.long_side / max(h, w)
        W, H = max(14, int(round(w * s / 14)) * 14), max(14, int(round(h * s / 14)) * 14)
        x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        xt = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.dev, self.dtype)
        with self.lock, torch.inference_mode():
            tok = self.model(pixel_values=xt).last_hidden_state[0, 1 + self.n_reg:].float()
        gh, gw = H // 14, W // 14
        f = torch.nn.functional.normalize(tok, dim=1)
        sim = f @ f.T
        yy, xx = torch.meshgrid(torch.arange(gh, device=sim.device), torch.arange(gw, device=sim.device), indexing="ij")
        yy, xx = yy.flatten(), xx.flatten()
        near = ((yy[:, None] - yy[None, :]).abs() <= self.rad) & ((xx[:, None] - xx[None, :]).abs() <= self.rad)
        sim = sim.masked_fill(near, -1.0)
        k = max(5, int(self.kf * sim.shape[0]))
        grid = (1.0 - sim.topk(k, dim=1).values.mean(dim=1)).reshape(gh, gw).cpu().numpy().astype(np.float32)
        thr = grid.mean() + 2 * grid.std()
        n, lab, stats, _ = cv2.connectedComponentsWithStats((grid >= thr).astype(np.uint8), connectivity=8)
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:5] + 1 if n > 1 else []
        hot = [(round(stats[i, 0] / gw, 3), round(stats[i, 1] / gh, 3), round((stats[i, 0] + stats[i, 2]) / gw, 3),
                round((stats[i, 1] + stats[i, 3]) / gh, 3)) for i in order]
        return RarityResult(grid, hot, time.perf_counter() - t0)

    def embed(self, crop_rgb: np.ndarray) -> np.ndarray:
        """L2-normalised CLS embedding of a crop (224 px). Used to match the same damage across photos."""
        torch = self.torch
        x = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        xt = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.dev, self.dtype)
        with self.lock, torch.inference_mode():
            cls = self.model(pixel_values=xt).last_hidden_state[0, 0].float().cpu().numpy()
        return cls / (np.linalg.norm(cls) + 1e-9)


_RARITY = None
_RARITY_LOCK = threading.Lock()


def face_detector_status() -> str:
    blur_faces(np.zeros((64, 64, 3), np.uint8))
    return "ok (OpenCV Haar cascade)" if FACE_DETECTOR_OK else "unavailable: photos are NOT face-blurred before API calls"


def get_rarity_model():
    """Thread-safe singleton; raises if torch/transformers or the weights are unavailable (pipeline then skips Eye 1)."""
    global _RARITY
    with _RARITY_LOCK:
        if _RARITY is None:
            _RARITY = RarityModel()
    return _RARITY


# ============================================================================ masks + measurements
def box_to_mask(rgb: np.ndarray, box: BoxNorm, method: str = "grabcut", work_side: int = 512,
                grabcut_side: int = 200) -> MaskResult:
    """Mask of the damage inside `box`. GrabCut runs on a small crop (long side <= 200 px) for speed, then the
    mask is pasted into a working-resolution canvas (long side 512). Falls back to the whole box if GrabCut
    returns <2% or >95% of the box."""
    t0 = time.perf_counter()
    small, s = _small(rgb, work_side)
    H, W = small.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = 0.08 * (x2 - x1), 0.08 * (y2 - y1)
    rx1, ry1 = int(max(0.0, x1 - pw) * W), int(max(0.0, y1 - ph) * H)
    rx2, ry2 = max(rx1 + 2, int(min(1.0, x2 + pw) * W)), max(ry1 + 2, int(min(1.0, y2 + ph) * H))
    bx1, by1 = int(x1 * W), int(y1 * H)
    bx2, by2 = max(bx1 + 1, int(x2 * W)), max(by1 + 1, int(y2 * H))
    full = np.zeros((H, W), bool)
    used = "box"
    region = small[ry1:ry2, rx1:rx2]
    rh, rw = region.shape[:2]
    if method == "grabcut" and min(rh, rw) >= 12:
        g = min(1.0, grabcut_side / max(rh, rw))
        reg = cv2.resize(region, (max(8, int(rw * g)), max(8, int(rh * g))), interpolation=cv2.INTER_AREA) if g < 1 else region
        gh, gw = reg.shape[:2]
        rx, ry = max(1, int((bx1 - rx1) * g)), max(1, int((by1 - ry1) * g))
        rect = (rx, ry, max(2, min(gw - rx - 1, int((bx2 - bx1) * g))), max(2, min(gh - ry - 1, int((by2 - by1) * g))))
        if rect[2] >= 4 and rect[3] >= 4:
            try:
                mk = np.zeros((gh, gw), np.uint8)
                bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
                cv2.grabCut(cv2.cvtColor(reg, cv2.COLOR_RGB2BGR), mk, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
                fg = ((mk == cv2.GC_FGD) | (mk == cv2.GC_PR_FGD)).astype(np.uint8)
                fg = cv2.resize(fg, (rw, rh), interpolation=cv2.INTER_NEAREST).astype(bool)
                inbox = fg[by1 - ry1:by2 - ry1, bx1 - rx1:bx2 - rx1]
                share = float(inbox.mean()) if inbox.size else 0.0
                if 0.02 <= share <= 0.95:
                    full[ry1:ry2, rx1:rx2] = fg
                    used = "grabcut"
            except cv2.error:
                pass
    if used == "box":
        full[by1:by2, bx1:bx2] = True
    res = MaskResult(full, s, used, time.perf_counter() - t0)
    res.line_width_px = _line_width_px(rgb, box)      # extra attribute (contract-compatible), used by measure()
    res.seconds = time.perf_counter() - t0
    return res


def _line_width_px(rgb: np.ndarray, box: BoxNorm, max_side: int = 1600) -> Optional[float]:
    """Width of the dominant thin DARK line inside the box, in full-resolution pixels (None if no clear line).
    Uses the full-resolution crop because the working mask is too coarse for thin cracks."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = box
    crop = rgb[int(y1 * H):max(int(y1 * H) + 4, int(y2 * H)), int(x1 * W):max(int(x1 * W) + 4, int(x2 * W))]
    ch, cw = crop.shape[:2]
    f = min(1.0, max_side / max(ch, cw))
    if f < 1:
        crop = cv2.resize(crop, (max(4, int(cw * f)), max(4, int(ch * f))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, dark = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if dark.mean() > 0.35:                      # no thin dark structure (dark area too large)
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.column_stack(np.nonzero(lab == big)[::-1]).astype(np.float32)
    if len(pts) < 10:
        return None
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    L, S = max(rw, rh), max(1.0, min(rw, rh))
    if L / S < 4 or L < 0.3 * max(crop.shape[:2]):
        return None
    return float(stats[big, cv2.CC_STAT_AREA] / L / f)


def measure(mres: MaskResult, box: BoxNorm, full_w: int, full_h: int) -> Measurements:
    m = mres.mask.astype(np.uint8)
    H, W = m.shape
    x1, y1, x2, y2 = box
    bx = m[int(y1 * H):max(int(y1 * H) + 1, int(y2 * H)), int(x1 * W):max(int(x1 * W) + 1, int(x2 * W))]
    area_img = float(m.mean())
    area_box = float(bx.mean()) if bx.size else 0.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = max(4, 0.005 * max(1, bx.size))
    regions = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    elong, width_class = 1.0, None
    if regions:
        big = max(regions, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        pts = np.column_stack(np.nonzero(lab == big)[::-1]).astype(np.float32)
        if len(pts) >= 5:
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            L, S = max(rw, rh), max(1.0, min(rw, rh))
            elong = float(L / S)
            if elong >= 4:
                width_px_full = getattr(mres, "line_width_px", None)
                if width_px_full is None:
                    width_px_full = (stats[big, cv2.CC_STAT_AREA] / max(L, 1.0)) / max(mres.scale, 1e-6)
                width_class = "hairline" if width_px_full < 4 else ("narrow" if width_px_full < 15 else "wide")
    return Measurements(round(area_img, 4), round(area_box, 4), round(elong, 2), max(1, len(regions)), width_class)


# ============================================================================ overlays
COLORS = {"low": (46, 160, 67), "medium": (219, 145, 0), "high": (220, 50, 47)}


def _font(size: int, bold: bool = True):
    """Scalable font on any machine: system DejaVu/Arial, then matplotlib's bundled DejaVu (always on Colab), then
    Pillow's scalable default. Never Pillow's tiny bitmap font (it made labels unreadable on Colab)."""
    names = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        import os
        import matplotlib
        path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(path, size)
    except Exception:
        pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


DAMAGE_COLORS = [(225, 29, 72), (37, 99, 235), (5, 150, 105), (234, 88, 12), (124, 58, 237), (8, 145, 178),
                 (219, 39, 119), (101, 163, 13), (180, 83, 9), (30, 64, 175)]
REJECTED_COLOR = (148, 163, 184)
LEVEL_TEXT = {"low": "low uncertainty", "medium": "medium uncertainty", "high": "high uncertainty"}


def _label(dr, f, x, y, text, color, W, H, dark_text=False):
    """Rounded label above the box (below it when there is no room), clamped to the image."""
    tb = dr.textbbox((0, 0), text, font=f)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = max(6, th // 2), max(4, th // 3)
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    x = min(max(2, x), max(2, W - bw - 2))
    y = y - bh - 4 if y - bh - 4 >= 2 else min(H - bh - 2, y + 4)
    try:
        dr.rounded_rectangle([x, y, x + bw, y + bh], radius=bh // 2, fill=color)
    except AttributeError:                                  # very old Pillow
        dr.rectangle([x, y, x + bw, y + bh], fill=color)
    dr.text((x + pad_x, y + pad_y - tb[1]), text, fill=(15, 23, 42) if dark_text else (255, 255, 255), font=f)


def _dashed_rect(dr, box, color, width, dash=14):
    x1, y1, x2, y2 = box
    for xa in range(int(x1), int(x2), dash * 2):
        dr.line([xa, y1, min(xa + dash, x2), y1], fill=color, width=width)
        dr.line([xa, y2, min(xa + dash, x2), y2], fill=color, width=width)
    for ya in range(int(y1), int(y2), dash * 2):
        dr.line([x1, ya, x1, min(ya + dash, y2)], fill=color, width=width)
        dr.line([x2, ya, x2, min(ya + dash, y2)], fill=color, width=width)


def render_case_overlays(prepared: list[Prepared], result: dict, masks: dict | None, out_dir: str,
                         max_side: int = 1280) -> dict[str, str]:
    """ONE evidence image per photo with every damage seen in it, plus findings rejected by verification as grey
    dashed boxes, and a legend bar at the bottom.
    - colour = damage (same colour as its card in the UI); label = id · type · component · agreement
    - the damage outline (mask) is drawn as a soft tint + contour, never as a solid block; when no outline was
      found (mask = whole box) only the box is drawn, so the damage itself stays visible
    masks: {"<damage_id>|<image_id>|<view index>": MaskResult}. Returns {image_id: path}."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    by_id = {p.record.image_id: p for p in prepared}
    items: dict[str, list] = {}
    for di, d in enumerate(result.get("damages", [])):
        views = d["location"].get("views") or [d["location"]["best_view"]]
        for vi, v in enumerate(views):
            items.setdefault(v["image_id"], []).append(("damage", di, vi, d, v["bbox_norm"]))
    for r in result.get("rejected_views", []):
        items.setdefault(r["image_id"], []).append(("rejected", None, None, r, r["bbox_norm"]))
    out = {}
    for iid, its in items.items():
        p = by_id.get(iid)
        if p is None:
            continue
        small, _ = _small(p.rgb_safe, max_side)
        img = small.copy()
        H, W = img.shape[:2]
        lw = max(4, round(max(H, W) / 190))
        for kind, di, vi, d, box in its:                      # mask tint + contour first, boxes/labels on top
            if kind != "damage":
                continue
            mr = (masks or {}).get(f"{d['damage_id']}|{iid}|{vi}")
            if mr is None or getattr(mr, "mask", None) is None or getattr(mr, "method", "") == "box":
                continue
            color = np.array(DAMAGE_COLORS[di % len(DAMAGE_COLORS)])
            mm = cv2.resize(mr.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            sel = mm.astype(bool)
            img[sel] = (0.72 * img[sel] + 0.28 * color).astype(np.uint8)
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, tuple(int(c) for c in color), max(1, lw // 2), cv2.LINE_AA)
        legend_h = max(40, round(max(H, W) / 22))
        canvas = np.full((H + legend_h, W, 3), 255, np.uint8)
        canvas[:H] = img
        pil = Image.fromarray(canvas)
        dr = ImageDraw.Draw(pil)
        f = _font(max(18, round(max(H, W) / 30)))           # readable even when shown as a small thumbnail
        fl = _font(max(14, round(max(H, W) / 44)))
        drawn = []
        for kind, di, vi, d, box in sorted(its, key=lambda t: t[0] != "rejected"):   # rejected drawn first
            x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
            if kind == "rejected":
                _dashed_rect(dr, (x1, y1, x2, y2), REJECTED_COLOR, max(2, lw - 1))
                _label(dr, fl, x1, y1, d.get("label") or "rejected", REJECTED_COLOR, W, H, dark_text=True)
                continue
            color = DAMAGE_COLORS[di % len(DAMAGE_COLORS)]
            dr.rounded_rectangle([x1, y1, x2, y2], radius=max(4, lw * 2), outline=color, width=lw) \
                if hasattr(dr, "rounded_rectangle") else dr.rectangle([x1, y1, x2, y2], outline=color, width=lw)
            text = (f"{d['damage_id']}  {d['visual_damage_type']['value'].replace('_', ' ')} · "
                    f"{d['component']['value'].replace('_', ' ')} · "
                    f"{d['evidence'].get('verification_agreement') or 'unverified'}")
            _label(dr, f, x1, y1, text, color, W, H)
            drawn.append((d["damage_id"], color, d["uncertainty"]["level"]))
        # legend bar
        y0 = H + (legend_h - fl.size if hasattr(fl, "size") else legend_h // 3) // 2
        x = 10
        dr.text((x, y0), "DamageLens", fill=(15, 23, 42), font=fl)
        x += dr.textlength("DamageLens", font=fl) + 16
        for did, color, lvl in drawn[:6]:
            sq = int(getattr(fl, "size", 14) * 0.8)
            dr.rounded_rectangle([x, y0 + 3, x + sq, y0 + 3 + sq], radius=3, fill=color)
            t = f"{did}: {LEVEL_TEXT.get(lvl, lvl)}"
            dr.text((x + sq + 6, y0), t, fill=(51, 65, 85), font=fl)
            x += sq + 6 + dr.textlength(t, font=fl) + 18
        rej_txt = "rejected by verification"
        if any(k == "rejected" for k, *_ in its) and x + 40 + dr.textlength(rej_txt, font=fl) < W:
            sq = int(getattr(fl, "size", 14) * 0.8)
            _dashed_rect(dr, (x, y0 + 3, x + int(sq * 1.6), y0 + 3 + sq), REJECTED_COLOR, 2, dash=4)
            dr.text((x + int(sq * 1.6) + 6, y0), rej_txt, fill=(100, 116, 139), font=fl)
        path = Path(out_dir) / f"{result.get('case_id', 'case')}__{iid}.jpg"
        pil.save(path, "JPEG", quality=88)
        out[iid] = str(path)
    return out
