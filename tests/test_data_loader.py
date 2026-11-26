"""Tests for src/data_loader.py: the first line of defence against bad uploads."""

import io
from pathlib import Path

import pytest

from src.data_loader import DataValidationError, load_traffic_csv

DATA = Path(__file__).parent / "data"
HEADER = b"timestamp,client_ip,http_method,url,status_code,user_agent\n"
ROW = b"2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,Mozilla/5.0\n"


def upload(content, name="traffic.csv"):
    """Imitate a file coming from the dashboard's upload widget."""
    f = io.BytesIO(content)
    f.name = name
    return f


def test_valid_file_loads_as_text():
    df, report = load_traffic_csv(DATA / "valid_small.csv")
    assert report.rows == 6
    assert len(df) == 6
    # Everything is a string until preprocessing converts it.
    assert df["status_code"].iloc[0] == "200"


def test_uploaded_file_object_is_accepted():
    df, _ = load_traffic_csv(upload(HEADER + ROW))
    assert len(df) == 1


def test_missing_columns_are_named():
    with pytest.raises(DataValidationError) as err:
        load_traffic_csv(DATA / "missing_columns.csv")
    message = str(err.value)
    for column in ["http_method", "status_code", "user_agent"]:
        assert column in message


def test_client_column_is_required():
    content = b"timestamp,http_method,url,status_code,user_agent\n2026-01-05T10:00:00Z,GET,/,200,x\n"
    with pytest.raises(DataValidationError, match="client_ip or client_id"):
        load_traffic_csv(upload(content))


def test_already_anonymous_client_id_is_accepted():
    content = b"timestamp,client_id,http_method,url,status_code,user_agent\n2026-01-05T10:00:00Z,c_1,GET,/,200,x\n"
    df, _ = load_traffic_csv(upload(content))
    assert df["client_id"].iloc[0] == "c_1"


@pytest.mark.parametrize("content", [b"", b"   \n\n"])
def test_empty_file_is_rejected(content):
    with pytest.raises(DataValidationError, match="empty"):
        load_traffic_csv(upload(content))


def test_header_only_file_is_rejected():
    with pytest.raises(DataValidationError, match="no data rows"):
        load_traffic_csv(upload(HEADER))


def test_malformed_rows_are_rejected_with_line_number():
    with pytest.raises(DataValidationError, match="malformed.*line 3"):
        load_traffic_csv(DATA / "malformed.csv")


def test_error_message_does_not_echo_file_content():
    content = HEADER + b'2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,<script>alert(1)</script>,x,y\n'
    with pytest.raises(DataValidationError) as err:
        load_traffic_csv(upload(content))
    assert "<script>" not in str(err.value)


def test_non_csv_extension_is_rejected():
    with pytest.raises(DataValidationError, match=r"\.csv"):
        load_traffic_csv(upload(HEADER + ROW, name="traffic.exe"))


def test_binary_content_is_rejected():
    with pytest.raises(DataValidationError, match="binary"):
        load_traffic_csv(upload(b"MZ\x90\x00\x03\x00\x00\x00"))


def test_non_utf8_is_rejected():
    content = HEADER + "2026-01-05T10:00:00Z,198.18.0.1,GET,/café,200,x\n".encode("latin-1")
    with pytest.raises(DataValidationError, match="UTF-8"):
        load_traffic_csv(upload(content))


def test_excel_bom_is_handled():
    df, _ = load_traffic_csv(upload(b"\xef\xbb\xbf" + HEADER + ROW))
    assert "timestamp" in df.columns


def test_size_limit_is_enforced():
    with pytest.raises(DataValidationError, match="larger than"):
        load_traffic_csv(upload(HEADER + ROW * 100), max_bytes=len(HEADER) + len(ROW) * 10)


def test_row_limit_is_enforced():
    with pytest.raises(DataValidationError, match="Too many rows"):
        load_traffic_csv(upload(HEADER + ROW * 11), max_rows=10)


def test_too_many_columns_is_rejected():
    header = b",".join(f"c{i}".encode() for i in range(100)) + b"\n"
    with pytest.raises(DataValidationError, match="Too many columns"):
        load_traffic_csv(upload(header + b",".join([b"1"] * 100) + b"\n"))


def test_duplicate_columns_are_rejected():
    # "URL" and "url" become the same name after normalising.
    content = b"timestamp,client_ip,http_method,url,URL,status_code,user_agent\n2026-01-05T10:00:00Z,1,GET,/,/,200,x\n"
    with pytest.raises(DataValidationError, match="duplicate"):
        load_traffic_csv(upload(content))


def test_column_names_are_normalised():
    content = b" Timestamp ,Client IP,HTTP-Method,URL,Status Code,User Agent\n2026-01-05T10:00:00Z,1,GET,/,200,x\n"
    df, _ = load_traffic_csv(upload(content))
    assert list(df.columns) == ["timestamp", "client_ip", "http_method", "url", "status_code", "user_agent"]


def test_unknown_columns_are_dropped():
    df, report = load_traffic_csv(DATA / "dirty_values.csv")
    assert "notes" not in df.columns
    assert report.columns_dropped == ["notes"]


def test_formula_like_text_is_kept_as_plain_text():
    # Spreadsheet formulas must never be evaluated; they stay strings.
    content = HEADER + b'2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,"=cmd|\' /C calc\'!A0"\n'
    df, _ = load_traffic_csv(upload(content))
    assert df["user_agent"].iloc[0].startswith("=cmd")


def test_missing_file_is_reported():
    with pytest.raises(DataValidationError, match="not found"):
        load_traffic_csv(DATA / "does_not_exist.csv")


# --- Regression tests for ISSUES.md I5: pandas silently shifted columns ---

def test_extra_fields_on_first_data_row_are_rejected_not_shifted():
    # Before the fix, pandas used the 2 extra fields as an index and moved
    # every value one column to the left without any error.
    content = HEADER + b"2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,Mozilla/5.0,x,y\n"
    with pytest.raises(DataValidationError, match="line 2 has 8 fields"):
        load_traffic_csv(upload(content))


def test_short_rows_are_rejected_not_padded():
    content = HEADER + ROW + b"2026-01-05T10:00:01Z,198.18.0.1,GET\n"
    with pytest.raises(DataValidationError, match="line 3 has 3 fields"):
        load_traffic_csv(upload(content))


def test_exact_duplicate_header_is_rejected():
    # pandas would quietly rename the second one to "url.1".
    content = b"timestamp,client_ip,http_method,url,url,status_code,user_agent\n2026-01-05T10:00:00Z,1,GET,/,/x,200,x\n"
    with pytest.raises(DataValidationError, match="duplicate"):
        load_traffic_csv(upload(content))


def test_giant_single_field_is_rejected():
    content = HEADER + b"2026-01-05T10:00:00Z,198.18.0.1,GET,/,200," + b"A" * 200_000 + b"\n"
    with pytest.raises(DataValidationError, match="malformed"):
        load_traffic_csv(upload(content))


def test_quoted_commas_and_blank_lines_are_fine():
    content = HEADER + b'2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,"Mozilla/5.0 (X11, Linux)"\n\n' + ROW
    df, _ = load_traffic_csv(upload(content))
    assert len(df) == 2
    assert df["user_agent"].iloc[0] == "Mozilla/5.0 (X11, Linux)"


def test_windows_line_endings_are_fine():
    content = (HEADER + ROW + ROW).replace(b"\n", b"\r\n")
    df, _ = load_traffic_csv(upload(content))
    assert len(df) == 2
    assert df["user_agent"].iloc[1] == "Mozilla/5.0"
