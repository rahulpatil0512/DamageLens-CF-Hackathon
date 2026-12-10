"""Near-duplicate detection inside one case (pHash Hamming distance)."""
from __future__ import annotations

import imagehash

from damagelens.contracts import ImageRecord
from damagelens.timing import log_time


@log_time
def find_duplicates(records: list[ImageRecord], max_hamming: int = 6) -> dict[str, str | None]:
    """Map each ``image_id`` to the ``image_id`` it duplicates (or ``None``).

    Order matters: a later image is marked as duplicate of the earliest non-duplicate image within
    ``max_hamming`` bits (identical file bytes always count as duplicates).
    """
    out: dict[str, str | None] = {}
    originals: list[tuple[ImageRecord, imagehash.ImageHash | None]] = []
    for rec in records:
        try:
            h = imagehash.hex_to_hash(rec.phash) if rec.phash else None
        except Exception:
            h = None
        dup_of = None
        for orig, oh in originals:
            if rec.sha1 == orig.sha1 or (h is not None and oh is not None and (h - oh) <= max_hamming):
                dup_of = orig.image_id
                break
        out[rec.image_id] = dup_of
        if dup_of is None:
            originals.append((rec, h))
    return out
