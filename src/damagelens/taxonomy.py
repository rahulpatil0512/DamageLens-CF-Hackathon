"""Taxonomy: the fixed vocabulary the model may use, and the rules that turn verified
visual concepts into damage types, claim categories and insurer indicators (concept bottleneck).

The model never chooses the damage type or claim category directly. It only reports visible concepts;
everything else is derived here, deterministically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Optional

import yaml

from .cfg import CONFIG_DIR

VISUAL_TYPES = ["crack", "hole", "break_detachment", "surface_wear", "coating_failure", "staining",
                "moisture_indicators", "biological_growth", "burn_soot", "deformation", "corrosion",
                "joint_sealant_failure", "previous_repair", "other"]


@dataclass(frozen=True)
class Taxonomy:
    version: str
    concept_text: dict[str, str]                 # concept_id -> description
    concept_type: dict[str, str]                 # concept_id -> visual type
    lookalike_text: dict[str, str]
    lookalikes_by_type: dict[str, list[str]]
    components: list[str]
    materials: list[str]
    room_types: list[str]
    component_materials: dict[str, list[str]]
    component_groups: dict[str, list[str]]
    claim_categories: list[str]
    claim_rules: list[dict]
    indicators: dict[str, list[str]]
    group_of: dict[str, set[str]] = field(default_factory=dict)   # component -> set of groups
    claim_defaults: dict[str, list[str]] = field(default_factory=dict)  # group -> categories (fallback)

    # ------------------------------------------------------------------ concepts -> types
    def visual_type(self, concepts: Iterable[str], agreement: Optional[dict[str, float]] = None
                    ) -> tuple[str, list[str]]:
        """Primary visual type = type with most concepts; ties broken by mean agreement, then by list order.
        Returns (primary, secondary_types)."""
        concepts = [c for c in concepts if c in self.concept_type]
        if not concepts:
            return "other", []
        score: dict[str, list[float]] = {}
        for c in concepts:
            score.setdefault(self.concept_type[c], []).append((agreement or {}).get(c, 1.0))
        ranked = sorted(score.items(),
                        key=lambda kv: (-len(kv[1]), -sum(kv[1]) / len(kv[1]), VISUAL_TYPES.index(kv[0])))
        primary = ranked[0][0]
        if primary == "other" and len(ranked) > 1:   # prefer a specific type over "other"
            primary = ranked[1][0]
        secondary = [t for t, _ in ranked if t != primary]
        return primary, secondary

    def lookalikes_for(self, vtype: str, n: int = 2) -> list[str]:
        return list(self.lookalikes_by_type.get(vtype, self.lookalikes_by_type["default"]))[:n]

    # ------------------------------------------------------------------ material plausibility
    def plausible_material(self, component: str, material: str) -> str:
        allowed = self.component_materials.get(component)
        if material == "unknown" or allowed is None or material in allowed:
            return material
        return "unknown"

    # ------------------------------------------------------------------ claim categories
    def claim_categories_for(self, vtype: str, component: str, material: str, concepts: Iterable[str],
                             scene_parts: Iterable[str] = ()) -> list[str]:
        concepts = set(concepts)
        scene = set(scene_parts)
        groups = self.group_of.get(component, set())
        out: list[str] = []
        for rule in self.claim_rules:
            if "types" in rule and vtype not in rule["types"]:
                continue
            if "groups" in rule and not groups.intersection(rule["groups"]):
                continue
            if "components" in rule and component not in rule["components"]:
                continue
            if "materials" in rule and material not in rule["materials"]:
                continue
            if "concepts_any" in rule and not concepts.intersection(rule["concepts_any"]):
                continue
            if "scene_any" in rule and not scene.intersection(rule["scene_any"]):
                continue
            if "scene_none" in rule and scene.intersection(rule["scene_none"]):
                continue
            for c in rule["add"]:
                if c not in out:
                    out.append(c)
        if not out:
            for g in sorted(groups):
                for c in self.claim_defaults.get(g, []):
                    if c not in out:
                        out.append(c)
        return out or ["other"]

    # ------------------------------------------------------------------ insurer indicators
    def indicators_for(self, concepts: Iterable[str]) -> dict:
        c = set(concepts)
        active = bool(c.intersection(self.indicators["active_moisture"]))
        gradual = bool(c.intersection(self.indicators["onset_gradual"]))
        sudden = bool(c.intersection(self.indicators["onset_sudden"]))
        repair = bool(c.intersection(self.indicators["previous_repair"]))
        if gradual and not sudden:
            onset = {"value": "gradual", "status": "inferred"}
        elif sudden and not gradual:
            onset = {"value": "sudden", "status": "inferred"}
        elif gradual and sudden:
            onset = {"value": "mixed", "status": "inferred"}
        else:
            onset = {"value": None, "status": "not_assessable"}
        return {
            "active_moisture": {"value": True if active else None,
                                "status": "visible" if active else "not_assessable"},
            "onset": onset,
            "previous_repair": {"value": True if repair else None,
                                "status": "visible" if repair else "not_assessable"},
        }


def _validate(t: Taxonomy) -> None:
    for vt in set(t.concept_type.values()):
        assert vt in VISUAL_TYPES, f"unknown visual type {vt}"
    for vt, la in t.lookalikes_by_type.items():
        for x in la:
            assert x in t.lookalike_text, f"unknown lookalike {x}"
    for comp, mats in t.component_materials.items():
        assert comp in t.components, f"unknown component {comp}"
        for m in mats:
            assert m in t.materials, f"unknown material {m} for {comp}"
    for g, comps in t.component_groups.items():
        for c in comps:
            assert c in t.components, f"unknown component {c} in group {g}"
    for r in t.claim_rules:
        for c in r["add"]:
            assert c in t.claim_categories, f"unknown claim category {c}"
        for c in r.get("concepts_any", []):
            assert c in t.concept_type, f"unknown concept {c} in rule"
        for g in r.get("groups", []):
            assert g in t.component_groups, f"unknown group {g} in rule"
        for c in r.get("components", []) + r.get("scene_any", []) + r.get("scene_none", []):
            assert c in t.components, f"unknown component {c} in rule"
    for g, cs in t.claim_defaults.items():
        assert g in t.component_groups, f"unknown group {g} in claim_defaults_by_group"
        for c in cs:
            assert c in t.claim_categories, f"unknown claim category {c} in claim_defaults_by_group"
    for k, cs in t.indicators.items():
        for c in cs:
            assert c in t.concept_type, f"unknown concept {c} in indicator {k}"
    assert not set(t.concept_text) & set(t.lookalike_text), "concept and lookalike IDs overlap"


@lru_cache(maxsize=1)
def load_taxonomy() -> Taxonomy:
    with open(CONFIG_DIR / "taxonomy.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    concept_text, concept_type = {}, {}
    for vtype, items in raw["concepts"].items():
        for cid, text in items.items():
            assert cid not in concept_text, f"duplicate concept {cid}"
            concept_text[cid] = text
            concept_type[cid] = vtype
    group_of: dict[str, set[str]] = {}
    for g, comps in raw["component_groups"].items():
        for c in comps:
            group_of.setdefault(c, set()).add(g)
    t = Taxonomy(
        version=str(raw["version"]), concept_text=concept_text, concept_type=concept_type,
        lookalike_text=raw["lookalikes"], lookalikes_by_type=raw["lookalikes_by_type"],
        components=raw["components"], materials=raw["materials"], room_types=raw["room_types"],
        component_materials=raw["component_materials"], component_groups=raw["component_groups"],
        claim_categories=raw["claim_categories"], claim_rules=raw["claim_rules"],
        indicators=raw["indicators"], group_of=group_of,
        claim_defaults=raw.get("claim_defaults_by_group", {}),
    )
    _validate(t)
    return t
