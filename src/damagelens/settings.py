"""Settings for the member modules.

Defaults come from SUBPLAN_MEMBER.md. If ``config/default.yaml`` exists (owned by the lead), its values are
deep-merged on top, so the lead can align keys at merge time without touching code. The path can be overridden
with the ``DAMAGELENS_CONFIG`` environment variable.

Usage::

    from damagelens.settings import cfg
    cfg("gate.sharp_hard")          # -> 0.15
    cfg("rarity.model")             # -> "facebook/dinov2-with-registers-small"
"""
from __future__ import annotations

import copy
import logging
import os
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("damagelens.settings")

DEFAULTS: dict[str, Any] = {
    "api_max_side": 1536, "api_jpeg_quality": 90,
    "work_max_side": 1024,                 # for quality/marks/grabcut computations
    "gate": {"min_short_side_hard": 480, "min_short_side_soft": 720,
             "sharp_hard": 0.15, "sharp_soft": 0.30,
             "lum_hard": [0.05, 0.95], "lum_soft": [0.15, 0.85], "clip_hard": 0.50,
             "occl_hard": 0.70, "occl_soft": 0.40},
    "rarity": {"model": "facebook/dinov2-with-registers-small", "long_side": 448,
               "k_fraction": 0.03, "exclude_radius": 1},
    "mask": {"method": "grabcut", "iters": 3},
    "batch": {"concurrency_cases": 8},
    # --- member additions (not in the sub-plan table; safe defaults, lead may move/rename) ---
    "output": {"overlay_dir": "outputs/overlays"},   # env DAMAGELENS_OVERLAY_DIR overrides
    "viz": {"long_side": 1280},
}

REPO_ROOT = Path(__file__).resolve().parents[2]

_lock = threading.Lock()
_cache: dict[str, Any] | None = None


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def config_path() -> Path:
    """Path of the optional YAML override (``DAMAGELENS_CONFIG`` or ``<repo>/config/default.yaml``)."""
    return Path(os.environ.get("DAMAGELENS_CONFIG", REPO_ROOT / "config" / "default.yaml"))


def get_settings(reload: bool = False) -> dict[str, Any]:
    """Return the merged settings dict (defaults + optional YAML), cached after the first call."""
    global _cache
    with _lock:
        if _cache is None or reload:
            data: dict[str, Any] = {}
            p = config_path()
            if p.is_file():
                try:
                    import yaml
                    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                except Exception as exc:  # a broken YAML must not take the app down
                    log.warning("could not read %s (%s); using defaults", p, exc)
            _cache = _deep_merge(DEFAULTS, data)
        return _cache


def cfg(key: str, default: Any = None) -> Any:
    """Dotted-key lookup, e.g. ``cfg("gate.lum_hard")``. Returns ``default`` if the key is missing."""
    node: Any = get_settings()
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def overlay_dir() -> Path:
    """Directory where overlay images are written (env ``DAMAGELENS_OVERLAY_DIR`` wins over the config)."""
    return Path(os.environ.get("DAMAGELENS_OVERLAY_DIR") or cfg("output.overlay_dir", "outputs/overlays"))
