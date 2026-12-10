"""Settings: defaults and YAML override."""
from __future__ import annotations

from damagelens import settings


def test_get_settings_defaults_and_yaml_override(tmp_path, monkeypatch):
    monkeypatch.delenv("DAMAGELENS_CONFIG", raising=False)
    s = settings.get_settings(reload=True)
    assert s["api_max_side"] == 1536 and settings.cfg("gate.sharp_hard") == 0.15
    assert settings.cfg("nope.missing", 7) == 7
    y = tmp_path / "default.yaml"
    y.write_text("gate:\n  sharp_hard: 0.2\nrarity:\n  long_side: 518\n")
    monkeypatch.setenv("DAMAGELENS_CONFIG", str(y))
    settings.get_settings(reload=True)
    assert settings.cfg("gate.sharp_hard") == 0.2 and settings.cfg("gate.sharp_soft") == 0.30
    assert settings.cfg("rarity.long_side") == 518
    monkeypatch.setenv("DAMAGELENS_OVERLAY_DIR", str(tmp_path / "ov"))
    assert settings.overlay_dir() == tmp_path / "ov"
    monkeypatch.delenv("DAMAGELENS_CONFIG")
    settings.get_settings(reload=True)
