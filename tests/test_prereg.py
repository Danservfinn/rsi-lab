from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["id", "status", "hypotheses", "arms", "primary_analysis", "falsification", "gate", "sizes",
            "decoding", "rules", "deviation_policy", "reporting", "provenance"]


def load():
    return yaml.safe_load((ROOT / "prereg" / "prereg.yaml").read_text())


def test_prereg_has_required_sections():
    data = load()
    missing = [k for k in REQUIRED if k not in data]
    assert not missing, missing
    assert {h["id"] for h in data["hypotheses"]} >= {"H1", "H2"}


def test_sealed_prereg_has_no_tbd_fields():
    text = (ROOT / "prereg" / "prereg.yaml").read_text()
    data = yaml.safe_load(text)
    assert data["status"] in ("draft", "sealed")
    if data["status"] == "sealed":
        assert "TBD" not in text


def test_prereg_pins_crash_rule_and_negative_zero():
    rules = " ".join(load()["rules"]).lower()
    assert "abnormal exit" in rules and "-0.0" in rules
