"""Lead configuration loader: config/default.yaml merged with optional overrides.

Resolution order (later wins): repo `config/default.yaml` -> file in env `DAMAGELENS_CONFIG`
-> env overrides (`DAMAGELENS_PASS1_MODEL`, `DAMAGELENS_VERIFY_MODEL`, `DAMAGELENS_GROUP_MODEL`,
`DAMAGELENS_GROUPING=0`) -> `overrides` argument.
"""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@lru_cache(maxsize=1)
def _load_base() -> dict:
    with open(CONFIG_DIR / "default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    extra_path = os.environ.get("DAMAGELENS_CONFIG")
    if extra_path:
        with open(extra_path, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    if os.environ.get("DAMAGELENS_PASS1_MODEL"):
        cfg["models"]["pass1"] = os.environ["DAMAGELENS_PASS1_MODEL"]
    if os.environ.get("DAMAGELENS_VERIFY_MODEL"):
        cfg["models"]["verify"] = os.environ["DAMAGELENS_VERIFY_MODEL"]
    if os.environ.get("DAMAGELENS_GROUP_MODEL"):
        cfg["models"]["group"] = os.environ["DAMAGELENS_GROUP_MODEL"]
    if os.environ.get("DAMAGELENS_GROUPING") in ("0", "false", "off"):
        cfg.setdefault("grouping", {})["enabled"] = False
    if os.environ.get("DAMAGELENS_RESCUE") in ("1", "true", "on"):
        cfg.setdefault("rescue", {})["enabled"] = True
    if os.environ.get("DAMAGELENS_SOFT_BLOCKED") in ("0", "false", "off"):
        cfg.setdefault("gate", {})["analyse_soft_blocked"] = False
    return cfg


def load_config(overrides: dict[str, Any] | None = None) -> dict:
    """Return a fresh config dict (safe to mutate)."""
    return _deep_merge(_load_base(), overrides or {})
