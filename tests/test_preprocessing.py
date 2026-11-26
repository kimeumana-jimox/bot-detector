"""Tests for src/preprocessing.py: cleaning, typing and anonymisation."""

from pathlib import Path

import pandas as pd

from src.data_loader import load_traffic_csv
from src.preprocessing import anonymise, clean_text, clean_traffic, strip_query_string

DATA = Path(__file__).parent / "data"


def load_and_clean(name):
    df, _ = load_traffic_csv(DATA / name)
    return clean_traffic(df)


def test_valid_file_keeps_every_row_with_proper_types():
    clean, report = load_and_clean("valid_small.csv")
    assert report.rows_in == report.rows_out == 6
    assert str(clean["timestamp"].dt.tz) == "UTC"
    assert clean["status_code"].dtype == "int64"
    assert set(clean["label"]) == {0, 1}


def test_raw_ip_is_removed_and_replaced_by_anonymous_id():
    clean, report = load_and_clean("valid_small.csv")
    assert "client_ip" not in clean.columns
    assert clean["client_id"].str.match(r"^c_[0-9a-f]{16}$").all()
    assert clean["client_id"].nunique() == 2
    assert not clean.astype(str).apply(lambda col: col.str.contains("198.18.0.")).any().any()
    assert any("anonymised" in note for note in report.notes)


def test_anonymisation_depends_on_salt():
    ips = pd.Series(["198.18.0.1", "198.18.0.1", "198.18.0.2"])
    a = anonymise(ips, "salt-one")
    b = anonymise(ips, "salt-two")
    assert a[0] == a[1] != a[2]            # same IP -> same ID within a run
    assert a[0] != b[0]                    # different salt -> different ID


def test_salt_from_environment_gives_stable_ids(monkeypatch):
    monkeypatch.setenv("BOTDETECT_SALT", "test-only-salt")
    first, _ = load_and_clean("valid_small.csv")
    second, _ = load_and_clean("valid_small.csv")
    assert list(first["client_id"]) == list(second["client_id"])


def test_bad_rows_are_dropped_and_counted():
    clean, report = load_and_clean("dirty_values.csv")
    assert report.rows_in == 7
    assert report.dropped == {"invalid timestamp": 1, "invalid status code": 2, "missing client": 1}
    assert report.rows_out == 3


def test_values_are_standardised():
    clean, _ = load_and_clean("dirty_values.csv")
    by_url = clean.set_index("url")
    assert by_url.loc["/search", "http_method"] == "GET"
    assert by_url.loc["/cart", "http_method"] == "OTHER"        # "BREW" is not a real method
    assert by_url.loc["/account", "http_method"] == "GET"       # "get" upper-cased
    assert by_url.loc["/account", "user_agent"] == "(none)"     # blank user-agent
    assert pd.isna(by_url.loc["/account", "label"])             # "maybe" is not a label


def test_query_strings_are_removed_for_privacy():
    clean, _ = load_and_clean("dirty_values.csv")
    assert not clean["url"].str.contains("jane@example.com").any()
    assert not clean["url"].str.contains(r"[?#]").any()


def test_strip_query_string():
    urls = pd.Series(["/a?x=1", "/b#top", "/c", "?only=query"])
    assert list(strip_query_string(urls)) == ["/a", "/b", "/c", ""]


def test_control_characters_are_removed_and_length_capped():
    text = pd.Series(["Mozilla\r\nInjected: header\x1b[31m", "x" * 5000])
    cleaned = clean_text(text, max_length=100)
    assert cleaned[0] == "MozillaInjected: header[31m"
    assert len(cleaned[1]) == 100


def test_rows_are_sorted_by_client_then_time():
    clean, _ = load_and_clean("valid_small.csv")
    for _, group in clean.groupby("client_id"):
        assert group["timestamp"].is_monotonic_increasing


def test_cleaning_does_not_modify_input():
    df, _ = load_traffic_csv(DATA / "valid_small.csv")
    before = df.copy()
    clean_traffic(df)
    pd.testing.assert_frame_equal(df, before)


def test_all_rows_invalid_gives_empty_result_with_note():
    df = pd.DataFrame({
        "timestamp": ["nope"], "client_ip": ["198.18.0.1"], "http_method": ["GET"],
        "url": ["/"], "status_code": ["200"], "user_agent": ["x"],
    })
    clean, report = clean_traffic(df)
    assert len(clean) == 0
    assert "No valid rows remain after cleaning." in report.notes
