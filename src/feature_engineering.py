"""Turn clean requests into sessions, and sessions into behaviour features.

Input: the clean DataFrame from preprocessing.clean_traffic().
Output: one row per session with numeric features a model can learn from.

Sessions
--------
A session is a run of requests from one client with no gap longer than
config.SESSION_TIMEOUT_MINUTES (30, the same rule the AUTh dataset uses).
We rebuild sessions ourselves rather than trusting a session_id column, so
the same code works on any access log (D23).

Features, and why each one is here
----------------------------------
Every feature describes HOW a client behaves, never WHO it says it is. The
user-agent and robots.txt are deliberately left out of the model (D4, D24):
a bot can change its user-agent in one line, but it cannot easily stop
being fast, regular and systematic.

  n_requests            bots tend to make many requests in one sitting
  duration_s            how long the session lasted
  requests_per_min      speed; people read, scripts do not
  gap_mean_s            average time between requests
  gap_median_s          typical time between requests (robust to one long pause)
  gap_min_s             fastest pair of requests; sub-second clicks are rare for people
  gap_cv                timing regularity: std / mean of the gaps. People are
                        irregular (often > 1); a bot adding "random" delay is
                        still far more even. Catches evasive bots (I8).
  pct_get / pct_post / pct_head
                        method mix; credential stuffing is almost all POST,
                        crawlers use HEAD
  pct_2xx / pct_3xx / pct_4xx / pct_5xx
                        response mix; scanners and scrapers hit lots of errors
  pct_404               guessing URLs that do not exist (scanning)
  pct_401_403           being refused (failed logins, forbidden admin pages)
  pct_429               being rate limited
  failed_logins         POST to a login path answered 401/403
  failed_login_ratio    failed / all login attempts
  unique_url_ratio      distinct paths / requests; scrapers rarely revisit,
                        stuffers hit one URL again and again
  probe_path_ratio      share of requests for admin panels / secret files
                        (/.env, /wp-admin, /.git ...)
  sequential_id_ratio   share of steps where a numeric ID in the URL goes up
                        by exactly one (/products/41 -> /products/42): a
                        scraper walking a catalogue
"""

import re

import numpy as np
import pandas as pd

from src import config

FEATURE_COLUMNS = [
    "n_requests", "duration_s", "requests_per_min",
    "gap_mean_s", "gap_median_s", "gap_min_s", "gap_cv",
    "pct_get", "pct_post", "pct_head",
    "pct_2xx", "pct_3xx", "pct_4xx", "pct_5xx",
    "pct_404", "pct_401_403", "pct_429",
    "failed_logins", "failed_login_ratio",
    "unique_url_ratio", "probe_path_ratio", "sequential_id_ratio",
]

# Paths attackers probe for. Matching is on the path only (query strings were
# already removed in preprocessing).
PROBE_PATTERN = re.compile(
    r"(?:/\.env|/\.git|/wp-admin|/wp-login|/xmlrpc\.php|/phpmyadmin|/admin|"
    r"/config\.php|/server-status|/backup|/cgi-bin|/actuator)",
    re.IGNORECASE,
)
LOGIN_PATTERN = re.compile(r"/(?:login|signin|sign-in|auth)\b", re.IGNORECASE)
_TRAILING_ID = re.compile(r"/(\d{1,12})/?$")

# Declared-automation user-agents. Used ONLY for explanations ("says it is a
# bot") and the user-agent baseline, never as a model feature.
DECLARED_BOT_PATTERN = re.compile(
    r"(?:bot|crawl|spider|slurp|index|\+https?://|python-requests|curl|wget|go-http-client|scrapy|"
    r"httpclient|java/|libwww|okhttp|headless)",
    re.IGNORECASE,
)


def sessionize(clean, timeout_minutes=config.SESSION_TIMEOUT_MINUTES):
    """Add a session_key column: '<client_id>#<n>' where n counts sessions
    per client. A new session starts after an idle gap > timeout."""
    if clean.empty:
        out = clean.copy()
        out["session_key"] = pd.Series(dtype=str)
        return out
    out = clean.sort_values(["client_id", "timestamp"], kind="stable").reset_index(drop=True)
    gap = out.groupby("client_id")["timestamp"].diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=timeout_minutes))
    number = new_session.astype(int).groupby(out["client_id"]).cumsum()
    out["session_key"] = out["client_id"] + "#" + number.astype(str)
    return out


def _session_features(group):
    times = group["timestamp"]
    n = len(group)
    gaps = times.diff().dt.total_seconds().dropna().to_numpy()
    duration = float((times.iloc[-1] - times.iloc[0]).total_seconds())
    status = group["status_code"].to_numpy()
    method = group["http_method"].to_numpy()
    urls = group["url"]

    if len(gaps):
        gap_mean = float(gaps.mean())
        gap_cv = float(gaps.std() / gap_mean) if gap_mean > 0 else 0.0
        gap_median, gap_min = float(np.median(gaps)), float(gaps.min())
    else:   # a single request has no gaps; use neutral values, not zeros that look "fast"
        gap_mean = gap_median = gap_min = float(config.SESSION_TIMEOUT_MINUTES * 60)
        gap_cv = 1.0

    is_login = urls.str.contains(LOGIN_PATTERN).to_numpy() & (method == "POST")
    failed = is_login & np.isin(status, (401, 403))
    login_attempts = int(is_login.sum())

    ids = urls.str.extract(_TRAILING_ID, expand=False).astype(float).to_numpy()
    steps = ids[1:] - ids[:-1] if n > 1 else np.array([])
    sequential = float(np.mean(steps == 1)) if n > 1 else 0.0

    return {
        "n_requests": n,
        "duration_s": duration,
        "requests_per_min": n / max(duration / 60.0, 1.0),   # at least one minute, so 2 quick hits are not "infinite"
        "gap_mean_s": gap_mean,
        "gap_median_s": gap_median,
        "gap_min_s": gap_min,
        "gap_cv": gap_cv,
        "pct_get": float(np.mean(method == "GET")),
        "pct_post": float(np.mean(method == "POST")),
        "pct_head": float(np.mean(method == "HEAD")),
        "pct_2xx": float(np.mean((status >= 200) & (status < 300))),
        "pct_3xx": float(np.mean((status >= 300) & (status < 400))),
        "pct_4xx": float(np.mean((status >= 400) & (status < 500))),
        "pct_5xx": float(np.mean(status >= 500)),
        "pct_404": float(np.mean(status == 404)),
        "pct_401_403": float(np.mean(np.isin(status, (401, 403)))),
        "pct_429": float(np.mean(status == 429)),
        "failed_logins": int(failed.sum()),
        "failed_login_ratio": float(failed.sum() / login_attempts) if login_attempts else 0.0,
        "unique_url_ratio": urls.nunique() / n,
        "probe_path_ratio": float(urls.str.contains(PROBE_PATTERN).mean()),
        "sequential_id_ratio": sequential,
    }


def build_features(clean, timeout_minutes=config.SESSION_TIMEOUT_MINUTES):
    """Return one row per session: identifiers, context, FEATURE_COLUMNS and,
    if the input had labels, the session label (bot if most requests are bot).

    Context columns (not model features): client_id, session_key, start,
    end, user_agent (most common), declared_bot, robots_txt, probe_requests,
    and bot_type when present.
    """
    sessions = sessionize(clean, timeout_minutes)
    columns = ["session_key", "client_id", "start", "end", "user_agent",
               "declared_bot", "robots_txt", "probe_requests", *FEATURE_COLUMNS]
    if sessions.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for key, group in sessions.groupby("session_key", sort=False):
        user_agent = group["user_agent"].mode().iloc[0]
        row = {
            "session_key": key,
            "client_id": group["client_id"].iloc[0],
            "start": group["timestamp"].iloc[0],
            "end": group["timestamp"].iloc[-1],
            "user_agent": user_agent,
            "declared_bot": bool(DECLARED_BOT_PATTERN.search(user_agent)) or user_agent == "(none)",
            "robots_txt": bool((group["url"] == "/robots.txt").any()),
            "probe_requests": int(group["url"].str.contains(PROBE_PATTERN).sum()),
        }
        row.update(_session_features(group))
        if "label" in group.columns and group["label"].notna().any():
            row["label"] = int(group["label"].dropna().mean() >= 0.5)
        if "bot_type" in group.columns:
            row["bot_type"] = group["bot_type"].mode().iloc[0]
        rows.append(row)

    features = pd.DataFrame(rows)
    if "label" in features.columns:
        features["label"] = features["label"].astype("Int64")
    return features
