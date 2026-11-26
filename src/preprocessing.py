"""Clean and standardise loaded traffic.

Input: the all-text DataFrame from data_loader.load_traffic_csv().
Output: one clean row per request, with proper types, sorted by client and
time, and with no raw IP addresses left in it.

What happens to each column, and why:

  timestamp    parsed to UTC; rows that are not real dates are dropped
               (we cannot measure timing without a valid time)
  client_ip    replaced by an anonymous client_id (salted SHA-256) and then
               DELETED: detection needs "same client", not "who"
  http_method  upper-cased; anything unusual becomes "OTHER"
  url          query string removed (it can hold emails, tokens, search
               terms); control characters removed; length capped
  status_code  must be a whole number 100-599, else the row is dropped
  user_agent   control characters removed; length capped; blank -> "(none)"
  label        optional; "human"/"bot" (or 0/1) -> 0/1; anything else -> missing

Text is only cleaned here, never trusted: the dashboard escapes it again
before display (Phase 6).
"""

import hashlib
import os
import re
import secrets
from dataclasses import dataclass, field

import pandas as pd

from src import config

# Control characters (newlines, terminal escape codes, null...) have no place
# in a URL or user-agent; they are used for log injection and terminal tricks.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")

LABEL_MAP = {"human": 0, "0": 0, "bot": 1, "1": 1}


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict = field(default_factory=dict)   # reason -> number of rows
    notes: list = field(default_factory=list)


def clean_text(series, max_length=config.MAX_FIELD_LENGTH):
    """Remove control characters, trim spaces, cap the length."""
    return (series.astype(str)
                  .str.replace(_CONTROL_CHARS, "", regex=True)
                  .str.strip()
                  .str.slice(0, max_length))


def strip_query_string(series):
    """'/search?q=jane@example.com' -> '/search'. Also drops '#fragments'."""
    return series.str.split("?", n=1).str[0].str.split("#", n=1).str[0]


def get_salt():
    """Secret used for anonymising IPs.

    Read from the BOTDETECT_SALT environment variable if set (stable IDs
    across runs). Otherwise a fresh random salt per run: IDs are then only
    consistent within one file, which is the most private default.
    """
    value = os.environ.get(config.ANONYMISATION_SALT_ENV_VAR)
    return (value, True) if value else (secrets.token_hex(16), False)


def anonymise(values, salt):
    """Turn each IP into 'c_' + 16 hex characters of salted SHA-256.

    Without the salt, an attacker could hash all ~4 billion IPv4 addresses
    and reverse plain hashes in minutes. With a secret salt they cannot.
    """
    cache = {}
    def one(value):
        if value not in cache:
            digest = hashlib.sha256((salt + value).encode("utf-8")).hexdigest()
            cache[value] = "c_" + digest[:16]
        return cache[value]
    return values.map(one)


def clean_traffic(df):
    """Return (clean DataFrame, CleaningReport). Never modifies df in place."""
    report = CleaningReport(rows_in=len(df))
    out = df.copy()

    def drop(mask, reason):
        nonlocal out
        count = int(mask.sum())
        if count:
            report.dropped[reason] = report.dropped.get(reason, 0) + count
            out = out[~mask]

    # --- timestamp
    out["timestamp"] = pd.to_datetime(out["timestamp"].str.strip(), utc=True,
                                      errors="coerce", format="ISO8601")
    drop(out["timestamp"].isna(), "invalid timestamp")

    # --- status code
    status = pd.to_numeric(out["status_code"].str.strip(), errors="coerce")
    valid_status = status.notna() & (status % 1 == 0) & status.between(100, 599)
    out["status_code"] = status
    drop(~valid_status, "invalid status code")
    out["status_code"] = out["status_code"].astype(int)

    # --- client identity
    if "client_ip" in out.columns:
        salt, stable = get_salt()
        ip = clean_text(out["client_ip"], max_length=64)
        drop(ip == "", "missing client")
        out["client_id"] = anonymise(ip.loc[out.index], salt)
        out = out.drop(columns=["client_ip"])
        report.notes.append("IP addresses were anonymised and removed."
                            + ("" if stable else " Client IDs are only consistent within this file."))
    else:
        out["client_id"] = clean_text(out["client_id"], max_length=64)
        drop(out["client_id"] == "", "missing client")

    # --- method
    method = clean_text(out["http_method"], max_length=10).str.upper()
    out["http_method"] = method.where(method.isin(config.ALLOWED_METHODS), "OTHER")

    # --- url
    url = strip_query_string(clean_text(out["url"]))
    out["url"] = url.where(url != "", "/").astype(str)

    # --- user agent
    ua = clean_text(out["user_agent"])
    out["user_agent"] = ua.where(ua != "", "(none)")

    # --- optional columns
    if "session_id" in out.columns:
        out["session_id"] = clean_text(out["session_id"], max_length=64)
    if "bot_type" in out.columns:
        out["bot_type"] = clean_text(out["bot_type"], max_length=32)
    if "label" in out.columns:
        labels = clean_text(out["label"], max_length=10).str.lower().map(LABEL_MAP)
        unknown = int(labels.isna().sum())
        if unknown:
            report.notes.append(f"{unknown} rows had an unrecognised label; it was set to missing.")
        out["label"] = labels.astype("Int64")      # nullable integer: 0, 1 or <NA>

    out = out.sort_values(["client_id", "timestamp"], kind="stable").reset_index(drop=True)
    report.rows_out = len(out)
    if report.rows_out == 0:
        report.notes.append("No valid rows remain after cleaning.")
    return out, report
