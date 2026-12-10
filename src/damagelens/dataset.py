"""Find the cases of a dataset folder, whatever its layout.

A case = a folder that directly contains at least one image file (its images, non-recursive). Works for
`<root>/<case>/image_01.jpg` (the hackathon layout) and for one extra level such as `<root>/<group>/<case>/...`.
The case ID is the folder path relative to the root with "/" replaced by "__". Only image files are ever listed:
`damage_evaluation.md` and every other file are ignored here (the evaluation code reads notes separately).
"""
from __future__ import annotations

import random
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
SKIP_DIRS = {"outputs", "__pycache__", "overlays", "json", "eval"}


def case_images(d: Path) -> list[str]:
    """Sorted image files directly inside one case folder (hidden files such as ._IMG.jpg are ignored)."""
    d = Path(d)
    if not d.is_dir():
        return []
    return [str(p) for p in sorted(d.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXT]


def case_id_for(root: Path, folder: Path) -> str:
    rel = Path(folder).relative_to(root)
    return "__".join(rel.parts) if rel.parts else Path(root).name


def discover_cases(root: str | Path, max_depth: int = 3, flat: bool = False) -> list[tuple[str, Path]]:
    """[(case_id, folder)] sorted by case_id. flat=True: every image directly in `root` is its own case
    (returned as (stem, image path))."""
    root = Path(root)
    if flat:
        return [(Path(p).stem, Path(p)) for p in case_images(root)]
    out: list[tuple[str, Path]] = []

    def walk(d: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            subs = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")
                          and p.name not in SKIP_DIRS)
        except OSError:
            return
        if depth > 0 and case_images(d):
            out.append((case_id_for(root, d), d))
            return                                   # a case folder's sub-folders are not separate cases
        for s in subs:
            walk(s, depth + 1)

    walk(root, 0)
    if not out and case_images(root):                # the root itself is one case
        out.append((root.name, root))
    return sorted(out, key=lambda t: t[0])


def stratified_sample(cases: list[tuple[str, Path]], n: int, seed: int) -> list[tuple[str, Path]]:
    """n cases, proportional per photo-count bucket (1, 2, 3, 4+), random inside each bucket. Uses only image
    counts, never labels or notes."""
    if n <= 0 or n >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    groups: dict[str, list] = {}
    for c in cases:
        k = len(case_images(c[1])) if c[1].is_dir() else 1
        groups.setdefault(str(k) if k < 4 else "4+", []).append(c)
    quotas = {b: n * len(g) / len(cases) for b, g in groups.items()}
    alloc = {b: int(q) for b, q in quotas.items()}
    for b in sorted(quotas, key=lambda b: quotas[b] - alloc[b], reverse=True)[: n - sum(alloc.values())]:
        alloc[b] += 1
    picked = []
    for b in sorted(groups):
        picked += rng.sample(sorted(groups[b], key=lambda t: t[0]), min(alloc[b], len(groups[b])))
    return sorted(picked, key=lambda t: t[0])
