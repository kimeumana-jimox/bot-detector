"""Generate SYNTHETIC web traffic for testing the pipeline (Track B).

THIS DATA IS MADE UP. It exists so the full pipeline (upload, validation,
sessions, features, models, dashboard) can be exercised end to end, and so
the tests have data to run on. Scores measured on it are NOT real-world
performance. Real-world results come from the AUTh dataset (Track A).

Why simulate at all? No public dataset has per-request logs, failed logins
AND human/bot labels together (see docs/DATASET.md).

What it simulates (one row = one HTTP request):

  human               browser user-agent, irregular "reading time" between
                      clicks, mostly GET, the odd typo (404) or forgotten
                      password (401)
  crawler             declared bot (honest user-agent), fetches robots.txt,
                      very regular timing, walks the whole catalogue
  scraper             script user-agent (python-requests, curl...), fast,
                      walks product IDs in order, gets rate limited (429)
  credential_stuffer  FAKE browser user-agent, hammers POST /login, almost
                      every attempt fails (401)
  vuln_scanner        probes for admin panels and secret files, mostly 404/403
  evasive_bot         FAKE browser user-agent, adds random delay to look
                      human, but its timing is still far more regular than
                      a real person's

The last three hide behind browser user-agents on purpose: that is the
behaviour a user-agent rule cannot catch and a behaviour model should.

Privacy: client IPs come from 198.18.0.0/15, a block reserved for network
benchmark testing (RFC 2544). They never belong to a real person.

Usage (from the project folder):
    python -m src.generate_synthetic_data --sessions 2000 --out data/raw/synthetic_traffic.csv
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

# --------------------------------------------------------------- vocabulary
BROWSER_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
    "Mozilla/5.0 (Linux; Android 14; SM-A546E) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
]
# Fictional crawler names: we do not imitate real companies' bots.
CRAWLER_USER_AGENTS = [
    "ExampleSearchBot/2.1 (+https://search.example.com/bot)",
    "DemoIndexer/1.4 (+https://indexer.example.org/about)",
]
SCRIPT_USER_AGENTS = [
    "python-requests/2.32.3",
    "curl/8.10.1",
    "Go-http-client/1.1",
    "Scrapy/2.12.0 (+https://scrapy.org)",
]
SCANNER_USER_AGENTS = ["Mozilla/5.0", "", "Mozilla/5.0 (compatible)"]
SCANNER_PATHS = [
    "/wp-admin", "/wp-login.php", "/.env", "/.git/config", "/phpmyadmin",
    "/admin", "/admin/login", "/backup.zip", "/config.php", "/server-status",
    "/api/v1/users", "/actuator/health", "/cgi-bin/test.cgi", "/xmlrpc.php",
]
STATIC_PAGES = ["/", "/products", "/search?q=shoes", "/search?q=phone", "/cart",
                "/about", "/contact", "/blog/how-to-choose", "/blog/new-arrivals"]
N_PRODUCTS = 500

# How common each traffic type is (must add up to 1).
TRAFFIC_MIX = {
    "human": 0.75,
    "crawler": 0.05,
    "scraper": 0.06,
    "credential_stuffer": 0.04,
    "vuln_scanner": 0.03,
    "evasive_bot": 0.07,
}

START_DATE = datetime(2026, 1, 5, tzinfo=timezone.utc)   # a Monday
DAYS = 14


# ------------------------------------------------------------------ helpers
def _product_url(rng):
    return f"/products/{rng.integers(1, N_PRODUCTS + 1)}"


def _human_page(rng):
    """Pick the next page a person might click."""
    if rng.random() < 0.55:
        return _product_url(rng)
    return STATIC_PAGES[rng.integers(len(STATIC_PAGES))]


def _human_gaps(rng, n, median_seconds):
    """Seconds between clicks. Log-normal: mostly short, sometimes very long
    (the person stopped to read). sigma=1.0 makes it very irregular."""
    return np.clip(rng.lognormal(np.log(median_seconds), 1.0, n), 0.5, 900)


def _session_start(rng, day_offset, human):
    """People browse mostly in the day/evening; bots run around the clock."""
    if human:
        hour = rng.choice(np.arange(24), p=_HUMAN_HOUR_WEIGHTS)
    else:
        hour = rng.integers(0, 24)
    return START_DATE + timedelta(days=int(day_offset), hours=int(hour),
                                  minutes=int(rng.integers(60)), seconds=int(rng.integers(60)))


_weights = np.array([1, 1, 1, 1, 1, 1, 2, 4, 6, 7, 7, 7, 8, 8, 7, 7, 7, 8, 9, 10, 10, 9, 6, 3], float)
_HUMAN_HOUR_WEIGHTS = _weights / _weights.sum()


# ------------------------------------------------ one generator per traffic type
# Each returns a list of (seconds_since_session_start, method, url, status, user_agent).

def _human(rng):
    n = int(np.clip(rng.lognormal(2.3, 0.6), 2, 80))
    median_gap = 3.0 if rng.random() < 0.08 else 12.0          # 8% are fast "power users"
    gaps = _human_gaps(rng, n, median_gap)
    ua = BROWSER_USER_AGENTS[rng.integers(len(BROWSER_USER_AGENTS))]
    rows, t = [], 0.0
    logs_in = rng.random() < 0.15
    for i in range(n):
        if logs_in and i == n // 2:
            # Most people type the password right; some need a second go.
            if rng.random() < 0.2:
                rows.append((t, "POST", "/login", 401, ua)); t += float(rng.uniform(4, 15))
            rows.append((t, "POST", "/login", 302, ua)); t += float(gaps[i])
            continue
        url = _human_page(rng)
        status = 404 if rng.random() < 0.02 else (304 if rng.random() < 0.08 else 200)
        rows.append((t, "GET", url, status, ua))
        t += float(gaps[i])
    return rows


def _crawler(rng):
    n = int(rng.integers(30, 200))
    ua = CRAWLER_USER_AGENTS[rng.integers(len(CRAWLER_USER_AGENTS))]
    gap = float(rng.uniform(2, 5))
    rows, t = [(0.0, "GET", "/robots.txt", 200, ua)], 0.0
    for i in range(n):
        t += max(0.2, rng.normal(gap, 0.15 * gap))
        url = f"/products/{(i % N_PRODUCTS) + 1}" if i % 5 else STATIC_PAGES[i % len(STATIC_PAGES)]
        method = "HEAD" if rng.random() < 0.1 else "GET"
        status = 404 if rng.random() < 0.03 else 200
        rows.append((t, method, url, status, ua))
    return rows


def _scraper(rng):
    n = int(rng.integers(50, 300))
    ua = SCRIPT_USER_AGENTS[rng.integers(len(SCRIPT_USER_AGENTS))]
    product = int(rng.integers(1, N_PRODUCTS))
    rows, t = [], 0.0
    for _ in range(n):
        gap = float(rng.uniform(0.3, 1.5))
        t += gap
        product = product % N_PRODUCTS + 1                     # walks IDs in order
        status = 429 if gap < 0.5 and rng.random() < 0.3 else (404 if rng.random() < 0.04 else 200)
        rows.append((t, "GET", f"/products/{product}", status, ua))
    return rows


def _credential_stuffer(rng):
    n = int(rng.integers(20, 150))
    ua = BROWSER_USER_AGENTS[rng.integers(len(BROWSER_USER_AGENTS))]   # pretends to be a browser
    rows, t = [(0.0, "GET", "/login", 200, ua)], 0.0
    for _ in range(n):
        t += float(rng.lognormal(np.log(2.0), 0.3))
        status = 302 if rng.random() < 0.02 else 401          # ~2% of stolen passwords work
        rows.append((t, "POST", "/login", status, ua))
    return rows


def _vuln_scanner(rng):
    n = int(rng.integers(30, 120))
    ua = SCANNER_USER_AGENTS[rng.integers(len(SCANNER_USER_AGENTS))]
    rows, t = [], 0.0
    for _ in range(n):
        t += float(rng.uniform(0.1, 0.6))
        path = SCANNER_PATHS[rng.integers(len(SCANNER_PATHS))]
        status = int(rng.choice([404, 404, 404, 403, 401, 200]))
        method = "POST" if path.endswith(".php") and rng.random() < 0.3 else "GET"
        rows.append((t, method, path, status, ua))
    return rows


def _evasive_bot(rng):
    n = int(rng.integers(40, 200))
    ua = BROWSER_USER_AGENTS[rng.integers(len(BROWSER_USER_AGENTS))]
    rows, t = [], 0.0
    for _ in range(n):
        # Random delay to look human, but sigma 0.35 vs a person's 1.0.
        t += float(rng.lognormal(np.log(6.0), 0.35))
        url = _product_url(rng) if rng.random() < 0.85 else "/products"
        rows.append((t, "GET", url, 404 if rng.random() < 0.01 else 200, ua))
    return rows


def _stealth_bot(rng):
    """NOT part of the normal mix. Only used by the stress test (evaluate_model)
    to ask: what happens with a bot type the model never saw in training?
    It is slower and more varied than evasive_bot, browses a human-like mix
    of pages, and stays short, so it is genuinely hard to tell apart."""
    n = int(rng.integers(15, 60))
    ua = BROWSER_USER_AGENTS[rng.integers(len(BROWSER_USER_AGENTS))]
    rows, t = [], 0.0
    product = int(rng.integers(1, N_PRODUCTS))
    for _ in range(n):
        t += float(rng.lognormal(np.log(4.0), 0.6))
        if rng.random() < 0.6:
            product = product % N_PRODUCTS + 1                 # still walks the catalogue, but not always
            url = f"/products/{product}"
        else:
            url = _human_page(rng)
        rows.append((t, "GET", url, 200, ua))
    return rows


GENERATORS = {
    "human": _human,
    "crawler": _crawler,
    "scraper": _scraper,
    "credential_stuffer": _credential_stuffer,
    "vuln_scanner": _vuln_scanner,
    "evasive_bot": _evasive_bot,
    "stealth_bot": _stealth_bot,
}

# Traffic mix for the stress test: the normal mix plus 10% of a bot type the
# model has never seen.
STRESS_TEST_MIX = {**{k: v * 0.9 for k, v in TRAFFIC_MIX.items()}, "stealth_bot": 0.10}


# ------------------------------------------------------------------ main API
def generate_traffic(n_sessions=2000, seed=config.RANDOM_SEED, mix=None):
    """Return a DataFrame of synthetic requests (one row per request).

    The same seed always gives the same data, so results are reproducible.
    Some clients come back for several sessions on different days, which is
    why later phases must split train/test BY CLIENT to avoid leakage.
    """
    if n_sessions < 1:
        raise ValueError("n_sessions must be at least 1")
    rng = np.random.default_rng(seed)
    mix = mix or TRAFFIC_MIX
    types = list(mix)
    probabilities = list(mix.values())

    records = []
    session_number = 0
    client_number = 0
    while session_number < n_sessions:
        traffic_type = types[rng.choice(len(types), p=probabilities)]
        client_number += 1
        # 198.18.0.0/15 -> 198.18.x.y or 198.19.x.y (benchmark range, never real)
        ip = f"198.{18 + (client_number >> 16) % 2}.{(client_number >> 8) % 256}.{client_number % 256}"
        visits = int(rng.integers(1, 4))                       # 1-3 sessions per client
        days = rng.choice(DAYS, size=min(visits, DAYS), replace=False)
        for day in days:
            if session_number >= n_sessions:
                break
            session_number += 1
            start = _session_start(rng, day, human=(traffic_type == "human"))
            session_id = f"s{session_number:06d}"
            for offset, method, url, status, ua in GENERATORS[traffic_type](rng):
                records.append({
                    "timestamp": (start + timedelta(seconds=offset)).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                    "client_ip": ip,
                    "session_id": session_id,
                    "http_method": method,
                    "url": url,
                    "status_code": status,
                    "user_agent": ua,
                    "label": "human" if traffic_type == "human" else "bot",
                    "bot_type": traffic_type,
                })

    df = pd.DataFrame.from_records(records)
    return df.sort_values(["timestamp", "session_id"], kind="stable").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC web traffic (not real data).")
    parser.add_argument("--sessions", type=int, default=2000, help="number of sessions (default 2000)")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="random seed (default 42)")
    parser.add_argument("--out", type=Path, default=config.RAW_DATA_DIR / "synthetic_traffic.csv",
                        help="output CSV path")
    args = parser.parse_args()

    df = generate_traffic(args.sessions, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    sessions = df.drop_duplicates("session_id")
    print(f"SYNTHETIC data written to {args.out}")
    print(f"  requests: {len(df):,}   sessions: {len(sessions):,}   clients: {df['client_ip'].nunique():,}")
    print("  sessions by type:")
    for name, count in sessions["bot_type"].value_counts().items():
        print(f"    {name:<20}{count:>6}")


if __name__ == "__main__":
    main()
