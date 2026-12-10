"""Phase A: load, quality, face blur, user marks, API JPEG, duplicates.

``prepare_image`` builds one small pyramid per photo (full -> 1536 API copy -> 1024 work copy -> 768/640) so the
12 MP array is resized only once; every step stores its time in ``Prepared.timings_ms``.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from damagelens.contracts import Prepared
from damagelens.prep.dedup import find_duplicates
from damagelens.prep.encode import _encode, resize_long_side
from damagelens.prep.io import list_case_images, load_image, phash_hex
from damagelens.prep.marks import find_user_mark
from damagelens.prep.privacy import blur_boxes, blur_faces, detect_faces, DETECT_MAX_SIDE
from damagelens.prep.quality import assess_quality
from damagelens.settings import cfg
from damagelens.timing import ms_since

__all__ = ["prepare_image", "prepare_case", "list_case_images", "load_image", "assess_quality",
           "blur_faces", "find_user_mark", "find_duplicates"]

log = logging.getLogger("damagelens.prep")

# One shared pool for all cases, so N concurrent cases cannot start N x 8 CPU-bound threads.
_POOL = ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 2)), thread_name_prefix="prep")


def prepare_image(path: str, case_id: str, image_id: str | None = None) -> Prepared:
    """Run Phase A on one photo: load -> quality -> blur_faces -> find_user_mark -> api_jpeg.

    Raises ``ValueError("unreadable")`` for files that cannot be decoded.
    """
    t_all = time.perf_counter()
    tm: dict[str, int] = {}

    t0 = time.perf_counter()
    rec = load_image(path, case_id, image_id, compute_phash=False)
    tm["load"] = ms_since(t0)

    t0 = time.perf_counter()
    api_src = resize_long_side(rec.rgb, int(cfg("api_max_side", 1536)))
    work = resize_long_side(api_src, int(cfg("work_max_side", 1024)))
    rec.phash = phash_hex(work)
    tm["resize"] = ms_since(t0)

    t0 = time.perf_counter()
    quality = assess_quality(rec, work_rgb=work)
    tm["quality"] = ms_since(t0)

    t0 = time.perf_counter()
    small = resize_long_side(work, DETECT_MAX_SIDE)
    boxes_small = detect_faces(small)
    rgb_safe = rec.rgb
    if boxes_small:
        H, W = rec.rgb.shape[:2]
        norm = [(x1 / small.shape[1], y1 / small.shape[0], x2 / small.shape[1], y2 / small.shape[0])
                for x1, y1, x2, y2 in boxes_small]

        def to_px(w: int, h: int):
            return [(int(a * w), int(b * h), int(c * w + 0.999), int(d * h + 0.999)) for a, b, c, d in norm]

        rgb_safe = blur_boxes(rec.rgb, to_px(W, H))
        api_src = blur_boxes(api_src, to_px(api_src.shape[1], api_src.shape[0]))
    tm["privacy"] = ms_since(t0)

    t0 = time.perf_counter()
    mark = find_user_mark(rec.rgb, small_rgb=work)
    tm["marks"] = ms_since(t0)

    t0 = time.perf_counter()
    api_jpeg = _encode(api_src, int(cfg("api_jpeg_quality", 90)))
    tm["encode"] = ms_since(t0)

    tm["total"] = ms_since(t_all)
    return Prepared(record=rec, quality=quality, user_mark=mark, faces_blurred=len(boxes_small),
                    rgb_safe=rgb_safe, api_jpeg=api_jpeg, timings_ms=tm)


def _unique_ids(paths: list[str]) -> list[str]:
    """File stems, made unique if two files share a stem (``a.jpg`` + ``a.png`` -> ``a``, ``a_png``)."""
    seen: dict[str, int] = {}
    ids = []
    for p in paths:
        stem = Path(p).stem
        if stem in seen:
            seen[stem] += 1
            stem = f"{stem}_{Path(p).suffix.lstrip('.').lower() or seen[stem]}"
        else:
            seen[stem] = 0
        ids.append(stem)
    return ids


def prepare_case(paths: list[str], case_id: str) -> tuple[list[Prepared], list[dict]]:
    """Run ``prepare_image`` for all photos of a case in parallel, then mark near-duplicates.

    Returns ``(prepared, excluded)`` where ``excluded`` lists ``{"image_id", "reason"}`` for unreadable files.
    Input order is preserved.
    """
    ids = _unique_ids(paths)
    futures = [_POOL.submit(prepare_image, p, case_id, i) for p, i in zip(paths, ids)]
    prepared: list[Prepared] = []
    excluded: list[dict] = []
    for fut, image_id in zip(futures, ids):
        try:
            prepared.append(fut.result())
        except ValueError as exc:
            excluded.append({"image_id": image_id, "reason": str(exc) or "unreadable"})
        except Exception as exc:  # never let one photo kill the case
            log.exception("prepare_image failed for %s", image_id)
            excluded.append({"image_id": image_id, "reason": f"error: {type(exc).__name__}"})
    dups = find_duplicates([p.record for p in prepared])
    for p in prepared:
        p.duplicate_of = dups.get(p.record.image_id)
    return prepared, excluded
