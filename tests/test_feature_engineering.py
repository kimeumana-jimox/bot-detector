"""Tests for sessions and behaviour features."""

import pandas as pd
import pytest

from src.feature_engineering import FEATURE_COLUMNS, build_features, sessionize


def requests(rows):
    """rows: (seconds, client, method, url, status, user_agent)"""
    start = pd.Timestamp("2026-01-05T10:00:00Z")
    return pd.DataFrame([{
        "timestamp": start + pd.Timedelta(seconds=s), "client_id": c, "http_method": m,
        "url": u, "status_code": st, "user_agent": ua} for s, c, m, u, st, ua in rows])


BROWSER = "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0"


def test_idle_gap_over_30_minutes_starts_a_new_session():
    df = requests([(0, "a", "GET", "/", 200, BROWSER), (60, "a", "GET", "/x", 200, BROWSER),
                   (60 + 31 * 60, "a", "GET", "/y", 200, BROWSER), (5, "b", "GET", "/", 200, BROWSER)])
    keys = sessionize(df)["session_key"]
    assert sorted(keys.unique()) == ["a#1", "a#2", "b#1"]


def test_gap_of_exactly_30_minutes_stays_in_the_session():
    df = requests([(0, "a", "GET", "/", 200, BROWSER), (30 * 60, "a", "GET", "/x", 200, BROWSER)])
    assert sessionize(df)["session_key"].nunique() == 1


def test_every_feature_is_present_numeric_and_non_negative(synthetic_features):
    assert list(synthetic_features[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    values = synthetic_features[FEATURE_COLUMNS].astype(float)
    assert values.notna().all().all()
    assert (values >= 0).all().all()       # log1p in the models needs this


def test_single_request_session_does_not_look_fast():
    f = build_features(requests([(0, "a", "GET", "/", 200, BROWSER)])).iloc[0]
    assert f["n_requests"] == 1
    assert f["requests_per_min"] == 1
    assert f["gap_min_s"] >= 60            # neutral, not 0 seconds


def test_failed_logins_and_probes_are_counted():
    rows = [(i * 2, "a", "POST", "/login", 401, BROWSER) for i in range(6)]
    rows += [(20, "a", "GET", "/.env", 404, BROWSER), (21, "a", "GET", "/wp-admin", 404, BROWSER),
             (22, "a", "POST", "/login", 302, BROWSER)]
    f = build_features(requests(rows)).iloc[0]
    assert f["failed_logins"] == 6
    assert f["failed_login_ratio"] == pytest.approx(6 / 7)
    assert f["probe_requests"] == 2
    assert f["pct_post"] == pytest.approx(7 / 9)


def test_sequential_ids_detect_catalogue_walking():
    walk = build_features(requests([(i, "a", "GET", f"/products/{i + 1}", 200, BROWSER) for i in range(10)]))
    jump = build_features(requests([(i, "a", "GET", f"/products/{(i * 37) % 100}", 200, BROWSER) for i in range(10)]))
    assert walk.iloc[0]["sequential_id_ratio"] == 1.0
    assert jump.iloc[0]["sequential_id_ratio"] == 0.0


def test_perfectly_regular_timing_has_zero_variation():
    f = build_features(requests([(i * 5, "a", "GET", "/", 200, BROWSER) for i in range(10)])).iloc[0]
    assert f["gap_cv"] == pytest.approx(0.0)
    assert f["gap_median_s"] == pytest.approx(5.0)


@pytest.mark.parametrize("agent,declared", [
    ("ExampleSearchBot/2.1 (+https://search.example.com/bot)", True),
    ("python-requests/2.32.3", True),
    ("curl/8.10.1", True),
    ("(none)", True),
    (BROWSER, False),
])
def test_declared_bot_user_agents(agent, declared):
    f = build_features(requests([(0, "a", "GET", "/", 200, agent)])).iloc[0]
    assert bool(f["declared_bot"]) == declared


def test_user_agent_is_not_a_model_feature():
    """D4/D24: a bot can change its user-agent; the model must not rely on it."""
    assert not any("agent" in c or "robots" in c or "declared" in c for c in FEATURE_COLUMNS)


def test_session_label_from_requests(synthetic_features):
    assert set(synthetic_features["label"].dropna().unique()) == {0, 1}
    by_type = synthetic_features.groupby("bot_type")["label"].mean()
    assert by_type["human"] == 0 and (by_type.drop("human") == 1).all()


def test_empty_input_gives_empty_features():
    empty = requests([]).reindex(columns=["timestamp", "client_id", "http_method", "url", "status_code", "user_agent"])
    assert build_features(empty).empty
