"""Face blurring before any image leaves the machine (GDPR).

Detector: OpenCV **YuNet** (``face_detection_yunet_2023mar.onnx``, ~230 KB, MIT licence, from opencv_zoo).
The model is vendored in ``damagelens/assets/`` so no download is needed; if it is missing it is downloaded once to
``~/.cache/damagelens/`` (unless ``DAMAGELENS_NO_DOWNLOAD=1``). If neither works, a strict Haar cascade from
``cv2.data`` is used (note: OpenCV 5 wheels no longer ship the Haar XML files). Detection runs on a <=640 px copy; boxes are mapped back to
full resolution, padded by 20% and blurred strongly (Gaussian, kernel ~ box size / 3, applied at reduced
resolution so a 600 px face costs a few ms instead of ~100 ms).
"""
from __future__ import annotations

import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from damagelens.prep.encode import resize_long_side
from damagelens.timing import log_time

log = logging.getLogger("damagelens.prep.privacy")

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET_FILE,
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE,
)
VENDORED = Path(__file__).resolve().parents[1] / "assets" / YUNET_FILE
CACHE_DIR = Path(os.environ.get("DAMAGELENS_CACHE", Path.home() / ".cache" / "damagelens"))
DETECT_MAX_SIDE = 640
YUNET_SCORE = 0.75
PAD = 0.20

_lock = threading.Lock()
_backend: tuple[str, object] | None = None   # ("yunet", path) | ("haar", CascadeClassifier) | ("none", None)
_tls = threading.local()                     # one YuNet instance per thread (it is not thread-safe)

BoxPx = tuple[int, int, int, int]


def _download_yunet() -> Path | None:
    """Return a local YuNet model path: vendored asset, then cache, then a one-time download."""
    for cand in (VENDORED, CACHE_DIR / YUNET_FILE):
        if cand.is_file() and cand.stat().st_size > 100_000:
            return cand
    if os.environ.get("DAMAGELENS_NO_DOWNLOAD") == "1":
        return None
    path = CACHE_DIR / YUNET_FILE
    for url in YUNET_URLS:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=15) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if tmp.stat().st_size < 100_000:  # e.g. a git-lfs pointer or an HTML error page
                tmp.unlink(missing_ok=True)
                raise RuntimeError("downloaded file too small")
            tmp.replace(path)
            return path
        except Exception as exc:
            log.warning("YuNet download from %s failed (%s)", url, exc)
    return None


def _get_backend() -> tuple[str, object]:
    global _backend
    with _lock:
        if _backend is None:
            path = _download_yunet()
            if path is not None and hasattr(cv2, "FaceDetectorYN"):
                _backend = ("yunet", str(path))
            else:
                data_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
                xml = Path(data_dir) / "haarcascade_frontalface_default.xml"
                cc = cv2.CascadeClassifier(str(xml)) if xml.is_file() else None
                if cc is not None and not cc.empty():
                    _backend = ("haar", cc)
                else:
                    log.error("no face detector available: faces will NOT be blurred")
                    _backend = ("none", None)
            log.info("face detector: %s", _backend[0])
        return _backend


def detector_name() -> str:
    """Name of the active face detector backend: ``yunet``, ``haar`` or ``none``."""
    return _get_backend()[0]


def detect_faces(small_rgb: np.ndarray) -> list[BoxPx]:
    """Detect faces on a small RGB copy; returns pixel boxes ``(x1, y1, x2, y2)`` in that copy's coordinates."""
    kind, obj = _get_backend()
    h, w = small_rgb.shape[:2]
    bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
    boxes: list[BoxPx] = []
    if kind == "yunet":
        det = getattr(_tls, "yunet", None)
        if det is None:
            det = cv2.FaceDetectorYN.create(str(obj), "", (w, h), YUNET_SCORE, 0.3, 5000)
            _tls.yunet = det
        det.setInputSize((w, h))
        _, faces = det.detect(bgr)
        if faces is not None:
            for f in faces:
                x, y, fw, fh = (float(v) for v in f[:4])
                boxes.append((int(x), int(y), int(x + fw), int(y + fh)))
    elif kind == "haar":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        min_side = max(24, min(h, w) // 12)
        found = obj.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10, minSize=(min_side, min_side))  # type: ignore[attr-defined]
        for (x, y, fw, fh) in (found if len(found) else []):
            boxes.append((int(x), int(y), int(x + fw), int(y + fh)))
    return boxes


def blur_boxes(rgb: np.ndarray, boxes: list[BoxPx], pad: float = PAD) -> np.ndarray:
    """Return a copy of ``rgb`` with each pixel box padded by ``pad`` and strongly blurred."""
    out = rgb.copy()
    h, w = out.shape[:2]
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        x1, y1 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
        x2, y2 = min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        k = max(3, (max(x2 - x1, y2 - y1) // 3) | 1)          # kernel ~ box size / 3, odd
        f = max(1, k // 15)                                    # blur at 1/f resolution (same visual result)
        small = cv2.resize(roi, (max(1, roi.shape[1] // f), max(1, roi.shape[0] // f)), interpolation=cv2.INTER_AREA)
        ks = max(3, (k // f) | 1)
        small = cv2.GaussianBlur(small, (ks, ks), 0)
        small = cv2.GaussianBlur(small, (ks, ks), 0)
        out[y1:y2, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    return out


@log_time
def blur_faces(rgb: np.ndarray, *, small_rgb: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Blur all detected faces. Returns ``(blurred_copy, face_count)``.

    If no face is found, the **input array itself** is returned (no 36 MB copy for a 12 MP photo); treat it
    as read-only. ``small_rgb`` (optional) is any downscaled copy of ``rgb`` to detect on (resized to <=640).
    """
    h, w = rgb.shape[:2]
    small = resize_long_side(small_rgb if small_rgb is not None else rgb, DETECT_MAX_SIDE)
    sx, sy = w / small.shape[1], h / small.shape[0]
    boxes = [(int(x1 * sx), int(y1 * sy), int(np.ceil(x2 * sx)), int(np.ceil(y2 * sy))) for x1, y1, x2, y2 in detect_faces(small)]
    if not boxes:
        return rgb, 0
    return blur_boxes(rgb, boxes), len(boxes)
