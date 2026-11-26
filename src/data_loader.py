"""Load a traffic CSV safely.

An uploaded file is untrusted input. Before anything else looks at it, this
module checks, in order:

  1. it is a .csv file name            (we never execute or unpack uploads)
  2. it is not empty, and not over the size limit
  3. it is text, not binary            (null bytes => refuse)
  4. it is UTF-8                       (no guessing of exotic encodings)
  5. every row has exactly as many fields as the header
                                       (malformed rows => clear error)
  6. it is not too wide or too long    (row / column limits)
  7. column names are unique after normalising
  8. every required column is present
  9. unknown columns are dropped       (keep only what detection needs)

Every value is read as plain text (dtype=str). Nothing in the file is ever
evaluated or run. Type conversion happens later, in preprocessing.py.

Any problem raises DataValidationError with a message that is safe to show
to the user (it never echoes file content back).
"""

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import config


class DataValidationError(ValueError):
    """The uploaded data cannot be used. The message is safe to display."""


@dataclass
class LoadReport:
    rows: int = 0
    columns_kept: list = field(default_factory=list)
    columns_dropped: list = field(default_factory=list)


def normalise_column_name(name):
    """'  Status Code ' -> 'status_code'."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _read_bytes(source, max_bytes):
    """Return the raw bytes of a path or an uploaded file object.

    Reads at most max_bytes + 1 bytes, so an oversized upload is detected
    without loading all of it into memory.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() != ".csv":
            raise DataValidationError("Only .csv files are accepted.")
        if not path.is_file():
            raise DataValidationError("File not found.")
        if path.stat().st_size > max_bytes:
            raise DataValidationError(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    else:
        # Streamlit's UploadedFile and io.BytesIO both behave like this.
        name = getattr(source, "name", "upload.csv")
        if not str(name).lower().endswith(".csv"):
            raise DataValidationError("Only .csv files are accepted.")
        data = source.read(max_bytes + 1)
        if isinstance(data, str):
            data = data.encode("utf-8")
    if len(data) > max_bytes:
        raise DataValidationError(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    return data


def load_traffic_csv(source, max_bytes=config.MAX_UPLOAD_BYTES, max_rows=config.MAX_ROWS):
    """Validate and load a traffic CSV.

    source: a file path, or a file-like object from an upload widget.
    Returns (DataFrame of strings, LoadReport).
    Raises DataValidationError if the file cannot be used.
    """
    data = _read_bytes(source, max_bytes)

    if not data.strip():
        raise DataValidationError("The file is empty.")
    if b"\x00" in data:
        raise DataValidationError("The file looks binary, not a text CSV.")
    try:
        text = data.decode("utf-8-sig")          # utf-8-sig also strips Excel's BOM
    except UnicodeDecodeError:
        raise DataValidationError("The file is not UTF-8 text. Re-save it as 'CSV UTF-8'.") from None

    header = _check_structure(text, max_rows)

    try:
        df = pd.read_csv(
            io.StringIO(text),
            dtype=str,                # never let pandas guess types from untrusted input
            keep_default_na=False,    # an empty cell stays "", not NaN
            index_col=False,          # never turn extra fields into a hidden index (see ISSUES.md I5)
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, csv.Error) as exc:
        # Only the line number is reported: pandas' own message can quote file content.
        raise DataValidationError(f"The CSV is malformed ({_line_hint(exc)}).") from None

    df.columns = header

    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if not any(c in df.columns for c in config.CLIENT_COLUMNS):
        missing.append(" or ".join(config.CLIENT_COLUMNS))
    if missing:
        raise DataValidationError("Missing required column(s): " + ", ".join(missing) + ".")

    kept = [c for c in df.columns if c in config.KNOWN_COLUMNS]
    dropped = [c for c in df.columns if c not in config.KNOWN_COLUMNS]
    report = LoadReport(rows=len(df), columns_kept=kept, columns_dropped=dropped)
    return df[kept].copy(), report


def _check_structure(text, max_rows):
    """Check the CSV's shape with Python's csv module before pandas reads it.

    Why a separate pass: if the FIRST data row has more fields than the
    header, pandas silently uses the extra fields as a row index and shifts
    every column. A row with too few fields is silently padded. Both would
    put wrong values in the wrong columns without any error. Here, every row
    must have exactly as many fields as the header.

    Returns the normalised header.
    """
    reader = csv.reader(io.StringIO(text))
    try:
        raw_header = next(reader, None)
        if raw_header is None or not any(cell.strip() for cell in raw_header):
            raise DataValidationError("The file has no header row.")
        if len(raw_header) > config.MAX_COLUMNS:
            raise DataValidationError(f"Too many columns ({len(raw_header)}); the limit is {config.MAX_COLUMNS}.")

        header = [normalise_column_name(c) for c in raw_header]
        if len(set(header)) != len(header):
            raise DataValidationError("The file has duplicate column names.")

        rows = 0
        for row in reader:
            if not row:                      # blank line: pandas skips these too
                continue
            rows += 1
            if rows > max_rows:
                raise DataValidationError(f"Too many rows; the limit is {max_rows:,}.")
            if len(row) != len(header):
                raise DataValidationError(
                    f"The CSV is malformed (line {reader.line_num} has {len(row)} fields, "
                    f"the header has {len(header)}).")
    except csv.Error:
        # e.g. a single field over the csv module's 128 KB limit
        raise DataValidationError(f"The CSV is malformed (problem near line {reader.line_num}).") from None

    if rows == 0:
        raise DataValidationError("The file has a header but no data rows.")
    return header


def _line_hint(exc):
    """Pull 'line N' out of a parser error without echoing file content."""
    match = re.search(r"line (\d+)", str(exc))
    return f"problem near line {match.group(1)}" if match else "could not parse rows"
