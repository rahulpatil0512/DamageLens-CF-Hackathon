"""Image loading (Phase A).

Rules: EXIF orientation is applied, capture time is read from EXIF, GPS is never read, and only image files are
listed (``damage_evaluation.md`` and every other non-image file in a case folder are ignored).
"""
from __future__ import annotations

import hashlib
import io as _io
import logging
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from damagelens.contracts import ImageRecord
from damagelens.timing import log_time

log = logging.getLogger("damagelens.prep.io")

try:  # HEIC/HEIF support (iPhone photos)
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional at import time
    log.warning("pillow-heif not available: HEIC/HEIF files will be reported as unreadable")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_DATETIME = 306


def list_case_images(case_dir: str) -> list[str]:
    """Return the sorted image files of one case folder (non-recursive).

    Only extensions in ``IMAGE_EXTS`` are returned; ``.md`` files, other non-image files and hidden files
    (e.g. macOS ``._IMG_1.jpg`` resource forks) are ignored.
    """
    d = Path(case_dir)
    if not d.is_dir():
        return []
    return sorted(
        str(p) for p in d.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    )


def _exif_time(img: Image.Image) -> str | None:
    """DateTimeOriginal (36867) or DateTime (306) as ISO string. GPS tags are never touched."""
    try:
        exif = img.getexif()
        raw = exif.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
    except Exception:
        return None
    if not raw:
        return None
    s = raw.decode(errors="ignore") if isinstance(raw, bytes) else str(raw)
    s = s.strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            return datetime.strptime(s, fmt).isoformat()
        except ValueError:
            continue
    return None


def phash_hex(rgb: np.ndarray) -> str:
    """64-bit perceptual hash (hex) of an RGB array, computed on a copy with long side 256."""
    h, w = rgb.shape[:2]
    s = 256 / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    return str(imagehash.phash(Image.fromarray(small)))


@log_time
def load_image(path: str, case_id: str, image_id: str | None = None, *, compute_phash: bool = True) -> ImageRecord:
    """Load one photo as an EXIF-corrected, full-resolution RGB ``ImageRecord``.

    ``compute_phash=False`` leaves ``phash=""`` so a caller that already has a small copy (``prepare_image``)
    can fill it without a second resize of the full-resolution array.
    Raises ``ValueError("unreadable")`` if Pillow cannot decode the file.
    """
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ValueError("unreadable") from exc
    sha1 = hashlib.sha1(data).hexdigest()
    try:
        img = Image.open(_io.BytesIO(data))
        fmt = (img.format or p.suffix.lstrip(".")).lower()
        capture_time = _exif_time(img)
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        rgb = np.asarray(img)
    except Exception as exc:
        raise ValueError("unreadable") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("unreadable")
    if fmt == "mpo":  # iPhone/Android multi-picture JPEG
        fmt = "jpeg"
    h, w = rgb.shape[:2]
    return ImageRecord(
        case_id=case_id,
        image_id=image_id or p.stem,
        path=str(p),
        rgb=rgb,
        width=w,
        height=h,
        file_format=fmt,
        capture_time=capture_time,
        sha1=sha1,
        phash=phash_hex(rgb) if compute_phash else "",
    )
