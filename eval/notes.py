"""Parse BrycLabs' `damage_evaluation.md` files (EVALUATION ONLY: never imported by the pipeline).

The notes were generated from conversations and are unreviewed (CTO), so we report AGREEMENT, not accuracy.
Format of the files is not fixed, so we match German/English keywords in the whole text.
Inspect 5-10 files and extend the keyword lists if needed.
"""
from __future__ import annotations

import re
from pathlib import Path

VISUAL_KEYWORDS = {
    "crack": ["riss", "risse", "gerissen", "sprung", "gesprungen", "crack"],
    "hole": ["loch", "löcher", "hole"],
    "biological_growth": ["schimmel", "stockfleck", "mold", "mould", "mildew"],
    "moisture_indicators": ["feucht", "nass", "kondens", "tropf", "pfütze", "damp", "wet", "condensation", "drip", "puddle"],
    "staining": ["fleck", "verfärb", "stain", "discolo", "spot", "mark", "residue", "deposit"],
    "corrosion": ["rost", "korros", "rust", "corros"],
    "coating_failure": ["abblätter", "blätter", "abplatz", "bröckel", "peel", "flak", "blister"],
    "break_detachment": ["kaputt", "gebrochen", "abgebrochen", "zerbrochen", "lose", "locker", "broken", "loose", "detach"],
    "burn_soot": ["brand", "ruß", "russ", "verbrannt", "verschmort", "fire", "burn", "soot", "scorch"],
    "deformation": ["verzogen", "beule", "delle", "wölb", "aufgequollen", "bulge", "warp", "swell", "sag", "dent", "deform", "bent"],
    "joint_sealant_failure": ["fuge", "silikon", "grout", "silicone", "sealant", "joint"],
    "surface_wear": ["kratzer", "macke", "abgenutzt", "scratch", "chip", "scuff", "worn", "wear", "abrasion"],
}
CLAIM_KEYWORDS = {
    "water_damage": ["wasserschaden", "wasser", "undicht", "leck", "water", "leak"],
    "mold_moisture": ["schimmel", "feucht", "kondens", "mold", "mould", "damp", "moisture"],
    "plumbing": ["rohr", "abfluss", "toilette", "wc", "spülkasten", "waschbecken", "siphon", "pipe", "drain", "toilet", "sink"],
    "heating_ac": ["heizung", "heizkörper", "therme", "klima", "radiator", "heating", "boiler"],
    "electrical": ["steckdose", "strom", "kabel", "elektr", "sicherung", "socket", "electric", "wiring"],
    "windows_doors": ["fenster", "tür", "türe", "schloss", "window", "door", "lock"],
    "roof": ["dach", "dachfenster", "regenrinne", "roof", "gutter"],
    "flooring": ["boden", "parkett", "laminat", "dielen", "floor"],
    "walls_ceiling": ["wand", "decke", "putz", "wall", "ceiling", "plaster"],
    "facade": ["fassade", "außenwand", "facade"],
    "elevator": ["aufzug", "fahrstuhl", "elevator"],
    "pest": ["maus", "mäuse", "ratte", "ungeziefer", "schädling", "pest", "mouse", "rat"],
    "burglary_vandalism": ["einbruch", "aufgebrochen", "vandal", "break-in", "burglar", "broken open", "forced"],
    "glass_breakage": ["glasbruch", "glas", "scheibe", "glass", "pane"],
    "fire": ["brand", "feuer", "fire"],
}
NO_DAMAGE_HINTS = ["kein schaden", "keine schäden", "nicht sichtbar", "no damage", "not visible"]


def _match(text: str, table: dict[str, list[str]]) -> set[str]:
    out = set()
    for key, words in table.items():
        for w in words:
            if re.search(r"(?<![a-zäöüß])" + re.escape(w), text):
                out.add(key)
                break
    return out


NOTE_NAMES = ("damage_evaluation.md", "damage-evaluation.md", "damage_evaluation.txt", "evaluation.md")


def find_notes_file(case_dir: str | Path) -> Path | None:
    """The notes file of one case: exact name first, then any case-insensitive match, then any single .md file."""
    d = Path(case_dir)
    if not d.is_dir():
        return None
    for n in NOTE_NAMES:
        if (d / n).is_file():
            return d / n
    files = [p for p in d.iterdir() if p.is_file()]
    for p in files:
        if p.name.lower() in NOTE_NAMES:
            return p
    mds = [p for p in files if p.suffix.lower() == ".md"]
    return mds[0] if len(mds) == 1 else None


def damage_section(text: str) -> str:
    """The part of the notes that describes the damage itself. The files have '## Damage', then '## Cause and
    development' and '## Measures ...'; cause and measures text (e.g. 'ventilation', 'moisture assumed') must not
    count as a described damage type. Falls back to the whole text when there is no such heading."""
    m = re.search(r"^#{2,3}\s*(damage|schaden|der schaden)\s*:?\s*\n(.*?)(?=^#{1,3}\s|\Z)", text,
                  flags=re.I | re.S | re.M)
    return m.group(2) if m and m.group(2).strip() else text


def read_notes(case_dir: str | Path) -> dict | None:
    p = find_notes_file(case_dir)
    if p is None:
        return None
    full = p.read_text(encoding="utf-8", errors="ignore")
    text = damage_section(full).lower()
    return {"visual_types": _match(text, VISUAL_KEYWORDS), "claim_categories": _match(text, CLAIM_KEYWORDS),
            "no_damage_hint": any(h in text for h in NO_DAMAGE_HINTS), "chars": len(text)}
