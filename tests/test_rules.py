from damagelens.cfg import load_config
from damagelens.features import location_phrase, severity_from, uncertainty_from
from damagelens.taxonomy import load_taxonomy
from damagelens.verify import _majority, jitter_box

T = load_taxonomy()
CFG = load_config()


def test_visual_type_and_categories():
    assert T.visual_type(["dark_speckled_spots"])[0] == "biological_growth"
    assert "mold_moisture" in T.claim_categories_for("biological_growth", "wall", "painted_plaster",
                                                     ["dark_speckled_spots"])
    assert T.claim_categories_for("corrosion", "radiator", "metal_steel", ["rust"]) == ["heating_ac"]
    assert T.claim_categories_for("burn_soot", "socket_switch", "vinyl_plastic", ["scorch_mark"]) == ["electrical", "fire"]
    assert "burglary_vandalism" in T.claim_categories_for("deformation", "door_hardware", "metal_steel", ["pry_marks"])
    assert T.claim_categories_for("surface_wear", "appliance", "metal_steel", ["scratch"]) == ["other"]


def test_material_plausibility():
    assert T.plausible_material("pipe", "painted_plaster") == "unknown"
    assert T.plausible_material("wall", "painted_plaster") == "painted_plaster"
    assert T.plausible_material("appliance", "glass") == "glass"     # unconstrained component


def test_jitter_deterministic_and_bounded():
    b = (0.2, 0.2, 0.4, 0.5)
    assert jitter_box(b, 0.05, 0) == b
    j1, j2 = jitter_box(b, 0.05, 123), jitter_box(b, 0.05, 123)
    assert j1 == j2 and j1 != b
    assert all(0 <= v <= 1 for v in j1)


def test_majority_vote():
    assert _majority("wall", ["wall", "wall", "ceiling"])[:2] == ("wall", 2)
    assert _majority("unknown", ["pipe", "pipe", "valve_fitting"])[0] == "pipe"


def test_location_and_severity():
    assert location_phrase((0.0, 0.0, 0.2, 0.2), "wall") == "upper left of the image, on the wall"
    s = severity_from({"area_share_image": 0.01, "region_count": 1}, CFG)
    assert s["visible_extent_class"] == "minor"
    s = severity_from({"area_share_image": 0.30, "region_count": 6}, CFG)
    assert s["visible_extent_class"] == "extensive"
    assert severity_from(None, CFG)["visible_extent_class"] is None


def test_uncertainty_monotone():
    good = uncertainty_from(1.0, True, 0.9, 0.0, [], "verified", False, False, False, CFG, damage_agreement=1.0)
    bad = uncertainty_from(0.67, False, 0.4, 0.6, ["surface_dirt_or_dust"], "verified", True, True, True, CFG,
                           damage_agreement=0.67)
    assert good["level"] == "low" and bad["level"] == "high" and bad["score"] > good["score"]
    comp = uncertainty_from(1.0, False, 0.86, 0.05, [], "verified", False, True, True, CFG, damage_agreement=1.0)
    assert comp["level"] == "medium" and "component uncertain" in comp["reasons"]
    prelim = uncertainty_from(None, None, 0.9, 0.0, [], "preliminary", False, False, False, CFG)
    assert prelim["level"] in ("medium", "high")


def test_claim_fallbacks_and_indoor_fix():
    from damagelens.features import indoor_fix
    assert T.claim_categories_for("break_detachment", "valve_fitting", "metal_steel", ["loose_fitting"]) == ["plumbing"]
    assert T.claim_categories_for("crack", "toilet", "porcelain_enamel", ["thin_dark_line"]) == ["plumbing"]
    assert T.claim_categories_for("staining", "window_sill", "vinyl_plastic", ["rust"]) == ["windows_doors"]
    assert "heating_ac" in T.claim_categories_for("break_detachment", "valve_fitting", "vinyl_plastic", [],
                                                  ["radiator"])
    assert indoor_fix("facade", True) == ("wall", True)
    assert indoor_fix("facade", None) == ("facade", False)


def test_grouping_resolution():
    from damagelens.grouping import containment, geometry_pairs, iou, resolve_groups
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0 and containment((0, 0, .2, .2), (0, 0, 1, 1)) == 1.0
    items = [("a#0", "a", (0.1, 0.1, 0.3, 0.3)), ("a#1", "a", (0.12, 0.1, 0.3, 0.31)), ("b#0", "b", (0.1, 0.1, 0.3, 0.3))]
    geo = geometry_pairs(items, 0.5, 0.8)
    assert geo == [("a#0", "a#1")]                 # different photos never merge by geometry
    keys = [k for k, _, _ in items]
    g = resolve_groups(keys, [[1, 3], [99]], {1: "a#0", 2: "a#1", 3: "b#0"}, geo)
    assert sorted(map(sorted, g)) == [["a#0", "a#1", "b#0"]]
    g = resolve_groups(keys, None, {}, [])
    assert len(g) == 3
    g = resolve_groups(keys, [[1, 2, 3]], {1: "a#0", 2: "a#1", 3: "b#0"}, [], max_group=2)
    assert len(g) == 3                              # oversized model group ignored


def test_salvage_truncated_verify_json():
    from damagelens.eyes.gemini import salvage_verify
    txt = ('{"checks": [{"id": "thin_dark_line", "answer": "yes"}, {"id": "normal_joint_or_grout_line", '
           '"answer": "no"}, {"id": "thin_dark_line", "answer": "no"}], "damage_visible": "yes", '
           '"component": "wall", "material": "painted_plaster", "checks": [{"id": "thin_dark_li')
    r = salvage_verify(txt)
    assert r is not None and r.damage_visible == "yes" and r.component == "wall"
    assert [c.id for c in r.checks][:1] == ["thin_dark_line"] and r.checks[0].answer == "yes"
    assert salvage_verify("garbage") is None
