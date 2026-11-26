"""Tests for the detection engine, CLI export, feedback and dashboard."""

import csv
from pathlib import Path

import pandas as pd
import pytest

from src.detection_engine import DetectionEngine, summarise
from src.feedback import record
from src.generate_synthetic_data import STRESS_TEST_MIX
from src.predict import safe_cell, to_export
from tests.conftest import features_from_synthetic


@pytest.fixture(scope="module")
def scored(trained):
    bundle, _, test_set = trained
    return DetectionEngine(bundle).score(test_set)


def test_every_session_gets_a_verdict_risk_and_reason(scored):
    assert set(scored["verdict"]) <= {"Human", "Suspicious", "Bot"}
    assert set(scored["risk"]) <= {"None", "Low", "Medium", "High"}
    assert scored["reasons"].map(len).min() >= 1


def test_verdict_and_risk_are_consistent(scored):
    assert (scored.loc[scored["verdict"] == "Human", "risk"] == "None").all()
    assert (scored.loc[scored["verdict"] != "Human", "risk"] != "None").all()


def test_attacks_are_high_risk_with_a_matching_reason(scored):
    stuffers = scored[scored["bot_type"] == "credential_stuffer"]
    assert (stuffers["risk"] == "High").all()
    assert stuffers["reasons"].map(lambda r: any("failed logins" in x for x in r)).all()
    scanners = scored[scored["bot_type"] == "vuln_scanner"]
    assert scanners["reasons"].map(lambda r: any("admin panels" in x for x in r)).all()


def test_disguised_bots_are_called_out(scored):
    evasive = scored[(scored["bot_type"] == "evasive_bot") & (scored["verdict"] == "Bot")]
    assert len(evasive)
    assert evasive["reasons"].map(lambda r: any("disguised" in x for x in r)).all()


def test_polite_declared_crawler_is_low_risk(scored):
    crawlers = scored[(scored["bot_type"] == "crawler") & scored["declared_bot"]]
    assert (crawlers["verdict"] == "Bot").all()
    assert (crawlers["risk"] == "Low").all()


def test_few_humans_are_flagged(scored):
    humans = scored[scored["bot_type"] == "human"]
    assert (humans["verdict"] == "Bot").mean() <= 0.02
    assert (humans["verdict"] != "Human").mean() <= 0.05


def test_unseen_bot_type_is_mostly_caught(trained):
    """Stress test: stealth_bot never appeared in training."""
    bundle, _, _ = trained
    stress = features_from_synthetic(600, seed=99, mix=STRESS_TEST_MIX)
    scored = DetectionEngine(bundle).score(stress)
    stealth = scored[scored["bot_type"] == "stealth_bot"]
    assert len(stealth) > 20
    assert (stealth["verdict"] != "Human").mean() >= 0.7


def test_empty_input_is_handled(trained):
    bundle, _, test_set = trained
    out = DetectionEngine(bundle).score(test_set.iloc[0:0])
    assert out.empty and summarise(out)["sessions"] == 0


@pytest.mark.parametrize("value,expected", [
    ("=HYPERLINK(\"http://x\")", "'=HYPERLINK(\"http://x\")"),
    ("+1+1", "'+1+1"), ("-2", "'-2"), ("@SUM(A1)", "'@SUM(A1)"),
    ("Mozilla/5.0", "Mozilla/5.0"), (3, 3),
])
def test_csv_injection_is_defused(value, expected):
    assert safe_cell(value) == expected


def test_export_defuses_attacker_controlled_user_agent(scored):
    poisoned = scored.head(3).copy()
    poisoned["user_agent"] = "=cmd|' /C calc'!A0"
    out = to_export(poisoned)
    assert out["user_agent"].str.startswith("'=").all()
    assert isinstance(out["reasons"].iloc[0], str)


def test_feedback_is_stored_without_personal_data(tmp_path):
    path = tmp_path / "fb.csv"
    record("c_abc#1", "Bot", "human", "=evil()\nsecond line", path=path)
    record("c_def#2", "Human", "bot", path=path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [r["analyst_label"] for r in rows] == ["human", "bot"]
    assert rows[0]["note"].startswith("'=") and "\n" not in rows[0]["note"]
    with pytest.raises(ValueError):
        record("c_x#1", "Bot", "maybe", path=path)


def test_dashboard_runs_on_the_sample(trained, monkeypatch, tmp_path):
    """Smoke test: the Streamlit app renders the bundled sample with no errors."""
    from streamlit.testing.v1 import AppTest

    from src import model_store
    bundle, _, _ = trained
    model_store.save_bundle(bundle, tmp_path / "bot_detector.joblib")
    monkeypatch.setattr(model_store.config, "MODEL_FILE", tmp_path / "bot_detector.joblib")
    monkeypatch.setattr(model_store.config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_store.load_bundle, "__defaults__", (tmp_path / "bot_detector.joblib", tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "150"
