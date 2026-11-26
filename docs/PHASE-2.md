# ML Web Bot Detector: Phase 2 (load and clean traffic data safely)

Status: built and tested in Claude's workspace on 25 November 2026 (49 tests pass on Python 3.13). Waiting for kimeu to run it on Windows and send back the outputs listed in section 7.

---

## 1. What we are building and why

**What.** The front door of the detector. Three pieces:

1. **A safe loader** (`data_loader.py`). Every CSV a user uploads is untrusted. The loader decides whether a file is safe and usable *before* anything else touches it.
2. **A cleaner** (`preprocessing.py`). Turns text into proper types (dates, numbers), throws out rows it can't trust, and removes personal data: IP addresses become anonymous IDs, and URL query strings are cut off.
3. **Data to work with.** A synthetic traffic generator (Track B), plus the download and check of the real AUTh dataset (Track A).

**Why this comes first.** Everything later (features, models, dashboard) trusts what this phase hands it. If a bad row gets through here, the model learns from garbage and nobody notices. In security terms this is **input validation**, the same control that stops injection attacks in web apps.

**Problems it solves.**

| Problem | What could go wrong | How Phase 2 handles it |
|---|---|---|
| Hostile or huge upload | A 5 GB file or a million columns freezes the laptop | Size, row, column and field-length limits, checked before parsing |
| Malformed CSV | Values land in the wrong column silently | Every row must have exactly the header's field count (see issue I5 below) |
| Binary or disguised file | An `.exe` renamed `.csv` | Extension check, null-byte check, UTF-8 check. Nothing is ever executed |
| Personal data | IPs and emails in query strings stored and shown | IPs replaced by salted hashes then deleted; query strings removed |
| Injection into the dashboard or terminal | Control characters or `<script>` in a user-agent | Control characters stripped; error messages never quote file content; the dashboard escapes text again in Phase 6 |
| Garbage rows | "not-a-date", status "abc" skew timing features | Rows dropped and **counted by reason**, so nothing disappears silently |

**A real bug this phase caught (issue I5).** While writing the tests, one test expected a malformed row to be rejected, and it wasn't. pandas, the most-used data library in Python, silently treats extra fields on the first data row as a row index and shifts every value one column to the left. Short rows get silently padded. Both would feed wrong values into the model with no error. The fix is a separate check with Python's built-in `csv` module that counts the fields on every row before pandas reads the file. Two regression tests now guard it. This is a good interview story: *a library's convenience behaviour became a data-integrity risk, a test caught it, and the fix is enforced by tests.*

---

## 2. Folder structure after Phase 2

```
ml-web-bot-detector/
├── data/
│   ├── raw/                       # simple_features.csv (AUTh) + synthetic_traffic.csv, not in Git
│   ├── processed/
│   └── sample/
│       └── synthetic_sample_traffic.csv   # 150 sessions, committed
├── docs/
│   ├── DATASET.md
│   ├── DECISIONS.md
│   └── ISSUES.md
├── src/
│   ├── __init__.py
│   ├── config.py                  # NEW: limits, schema, paths
│   ├── generate_synthetic_data.py # NEW: Track B generator
│   ├── data_loader.py             # NEW: safe CSV loading
│   ├── preprocessing.py           # NEW: cleaning + anonymisation
│   └── inspect_dataset.py         # NEW: profile the AUTh file
├── tests/
│   ├── __init__.py
│   ├── data/                      # NEW: 4 small test CSVs
│   ├── test_data_loader.py        # NEW: 28 tests
│   ├── test_preprocessing.py      # NEW: 12 tests
│   └── test_synthetic_data.py     # NEW: 9 tests
├── .gitignore                     # NEW
├── LICENSE                        # NEW (MIT for code; dataset stays CC BY 4.0)
├── pytest.ini                     # NEW
└── requirements.txt               # NEW
```

The three docs files are saved separately in your "project ex\bot detector" folder; copy them into `docs\` too.

---

## 3. Important functions and libraries, in plain words

**Libraries**
- **pandas**: a spreadsheet you control with code. A `DataFrame` is a table; a `Series` is one column.
- **numpy**: fast maths on arrays. The generator uses its random number generator.
- **pytest**: runs every function whose name starts with `test_` and reports which passed. `pytest.raises(X)` means "this code must fail with error X", which is how we prove bad input is rejected.
- **hashlib** (built in): SHA-256 hashing for anonymising IPs.
- **csv** (built in): a strict, simple CSV reader we use to check row shapes.

**`load_traffic_csv(source)`** in `data_loader.py`. Takes a file path or an uploaded file. Runs nine checks in order, cheapest first, so a bad file is refused as early as possible. Returns the table (all text) and a `LoadReport` saying which columns were kept or dropped. Raises `DataValidationError` with a message that is safe to show on screen.

**`_check_structure(text, max_rows)`**. The I5 fix. Reads the CSV row by row with the `csv` module and refuses any row whose field count differs from the header's.

**`clean_traffic(df)`** in `preprocessing.py`. Converts types, standardises values, anonymises, sorts by client and time. Returns the clean table and a `CleaningReport` like `dropped={'invalid timestamp': 1, 'missing client': 1}`.

**`anonymise(values, salt)`**. `SHA-256(salt + IP)`, first 16 hex characters, prefixed `c_`. **Why the salt matters:** there are only about 4.3 billion IPv4 addresses. Without a salt, anyone could hash them all in minutes and reverse every ID. With a secret salt they can't. The salt comes from the `BOTDETECT_SALT` environment variable if you set one (so the same IP gives the same ID every run), otherwise a random one per run (most private).

**`generate_traffic(n_sessions, seed)`** in `generate_synthetic_data.py`. Builds sessions of six types. The key design point: three bot types (credential stuffer, evasive bot, scanner) **pretend to be browsers**, because those are exactly the bots a user-agent rule misses. The evasive bot even adds random delays, but its timing spread (sigma 0.35) is still far tighter than a person's (sigma 1.0). That is the kind of behavioural signal Phase 3 will measure. All IPs come from 198.18.0.0/15, a range reserved for network testing that no real person has.

---

## 4. The code

Create each file below inside your project folder (`$HOME\Projects\ml-web-bot-detector`), with exactly the path shown. VS Code or Notepad both work; in Notepad choose **Save as type: All files** and **Encoding: UTF-8** so it doesn't add `.txt`.

`src\__init__.py` and `tests\__init__.py` stay empty (they exist from Phase 1). `LICENSE` is the standard MIT licence text with your GitHub name.

### `requirements.txt`

```text
# Exact versions so the project installs the same way on every machine.
# Phase 2 needs only these three; later phases add scikit-learn, streamlit, plotly.
pandas==3.1.1
numpy==2.5.5
pytest==9.2.0
```

### `pytest.ini`

```ini
[pytest]
testpaths = tests
pythonpath = .
```

### `.gitignore`

```text
# Python
__pycache__/
*.py[cod]
.pytest_cache/

# Virtual environment
.venv/

# Data: large or downloaded files stay out of Git (see docs/DATASET.md).
# Only the small synthetic sample in data/sample/ is committed.
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep

# Trained models are rebuilt with train_model.py
models/*.joblib

# Secrets and local settings
.env
*.local

# Editors / OS
.vscode/
.idea/
Thumbs.db
.DS_Store
```

### `src\config.py`

```python
"""Central settings for the bot detector.

Every number an analyst might want to tune lives here, so it is never a
"magic number" buried in the code. Later phases add model thresholds.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = PROJECT_ROOT / "models"

# ------------------------------------------------------ upload safety limits
# A web-log CSV bigger than this is refused before we try to read it, so a
# huge or hostile upload cannot exhaust the laptop's memory.
MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = 500_000            # rows (requests) per file
MAX_COLUMNS = 50              # a real access log has ~10; 1,000 columns is an attack or a mistake
MAX_FIELD_LENGTH = 2048       # longer URLs / user-agents are cut to this many characters

# --------------------------------------------------------- input schema
# Column names are normalised (lower case, spaces -> "_") before checking.
# A file must contain every REQUIRED column, plus ONE of the client columns.
REQUIRED_COLUMNS = ["timestamp", "http_method", "url", "status_code", "user_agent"]
CLIENT_COLUMNS = ["client_ip", "client_id"]      # raw IP (we anonymise it) or an already-anonymous ID
OPTIONAL_COLUMNS = ["session_id", "label", "bot_type"]
# Anything else in the file is dropped: we keep only what detection needs
# (data minimisation).
KNOWN_COLUMNS = REQUIRED_COLUMNS + CLIENT_COLUMNS + OPTIONAL_COLUMNS

ALLOWED_METHODS = {"GET", "POST", "HEAD", "PUT", "DELETE", "PATCH", "OPTIONS"}

# ------------------------------------------------------------ sessions
SESSION_TIMEOUT_MINUTES = 30   # same convention as the AUTh dataset

# ---------------------------------------------------------- privacy
# Optional secret used to turn IP addresses into stable anonymous IDs.
# It is read from an environment variable, never written in the code.
# If it is not set, a random one is made for each run (IDs then differ
# between runs, which is the safest default).
ANONYMISATION_SALT_ENV_VAR = "BOTDETECT_SALT"

# ---------------------------------------------------- reproducibility
RANDOM_SEED = 42
```

### `src\generate_synthetic_data.py`

```python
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


GENERATORS = {
    "human": _human,
    "crawler": _crawler,
    "scraper": _scraper,
    "credential_stuffer": _credential_stuffer,
    "vuln_scanner": _vuln_scanner,
    "evasive_bot": _evasive_bot,
}


# ------------------------------------------------------------------ main API
def generate_traffic(n_sessions=2000, seed=config.RANDOM_SEED):
    """Return a DataFrame of synthetic requests (one row per request).

    The same seed always gives the same data, so results are reproducible.
    Some clients come back for several sessions on different days, which is
    why later phases must split train/test BY CLIENT to avoid leakage.
    """
    if n_sessions < 1:
        raise ValueError("n_sessions must be at least 1")
    rng = np.random.default_rng(seed)
    types = list(TRAFFIC_MIX)
    probabilities = list(TRAFFIC_MIX.values())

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
```

### `src\data_loader.py`

```python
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
```

### `src\preprocessing.py`

```python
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
```

### `src\inspect_dataset.py`

```python
"""Print a quick profile of a CSV: size, columns, types, missing values.

Used in Phase 2 to check what the AUTh feature file really contains before
any code depends on it (the paper describes the features but not the exact
column names).

Usage:
    python -m src.inspect_dataset data/raw/simple_features.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def profile(df):
    """Return one row per column: type, missing count, distinct values, example."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "distinct": df.nunique(),
        "example": [str(df[c].dropna().iloc[0])[:40] if df[c].notna().any() else "" for c in df.columns],
    })


def main():
    parser = argparse.ArgumentParser(description="Profile a CSV file.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.path, low_memory=False)
    print(f"File: {args.path}")
    print(f"Rows: {len(df):,}   Columns: {len(df.columns)}\n")
    with pd.option_context("display.max_rows", 200, "display.width", 140):
        print(profile(df))

    candidates = [c for c in df.columns if df[c].nunique() == 2]
    print("\nColumns with exactly two values (possible labels):")
    for c in candidates:
        print(f"  {c}: {df[c].value_counts().to_dict()}")
    if not candidates:
        print("  none found")


if __name__ == "__main__":
    main()
```

### `tests\data\valid_small.csv`

```text
timestamp,client_ip,http_method,url,status_code,user_agent,label
2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,Mozilla/5.0 (Windows NT 10.0),human
2026-01-05T10:00:12Z,198.18.0.1,GET,/products/12,200,Mozilla/5.0 (Windows NT 10.0),human
2026-01-05T10:00:40Z,198.18.0.1,post,/login,302,Mozilla/5.0 (Windows NT 10.0),human
2026-01-05T10:01:00Z,198.18.0.2,GET,/products/1,200,python-requests/2.32.3,bot
2026-01-05T10:01:01Z,198.18.0.2,GET,/products/2,200,python-requests/2.32.3,bot
2026-01-05T10:01:02Z,198.18.0.2,GET,/products/3,429,python-requests/2.32.3,bot
```

### `tests\data\missing_columns.csv`

```text
timestamp,client_ip,url
2026-01-05T10:00:00Z,198.18.0.1,/
```

### `tests\data\malformed.csv`

```text
timestamp,client_ip,http_method,url,status_code,user_agent
2026-01-05T10:00:00Z,198.18.0.1,GET,/,200,Mozilla/5.0
2026-01-05T10:00:05Z,198.18.0.1,GET,/a,200,Mozilla/5.0,extra,fields,here
```

### `tests\data\dirty_values.csv`

```text
timestamp,client_ip,http_method,url,status_code,user_agent,label,notes
not-a-date,198.18.0.1,GET,/,200,Mozilla/5.0,human,x
2026-01-05T10:00:05Z,198.18.0.1,GET,/search?q=jane@example.com,200,Mozilla/5.0,human,x
2026-01-05T10:00:06Z,198.18.0.1,BREW,/cart,200,Mozilla/5.0,human,x
2026-01-05T10:00:07Z,198.18.0.1,get,/account#settings,200,,maybe,x
2026-01-05T10:00:08Z,,GET,/,200,Mozilla/5.0,bot,x
2026-01-05T10:00:09Z,198.18.0.1,GET,/,999,Mozilla/5.0,human,x
2026-01-05T10:00:10Z,198.18.0.1,GET,/,abc,Mozilla/5.0,human,x
```

### `tests\test_data_loader.py`

```python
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
```

### `tests\test_preprocessing.py`

```python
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
```

### `tests\test_synthetic_data.py`

```python
"""Tests for src/generate_synthetic_data.py.

These check the generator is reproducible, safe (no real IPs) and produces
data the loader accepts. They do NOT claim the synthetic data is realistic.
"""

import io
import ipaddress

import pytest

from src.data_loader import load_traffic_csv
from src.generate_synthetic_data import TRAFFIC_MIX, generate_traffic
from src.preprocessing import clean_traffic


@pytest.fixture(scope="module")
def traffic():
    return generate_traffic(n_sessions=300, seed=7)


def test_same_seed_gives_same_data():
    a = generate_traffic(n_sessions=50, seed=1)
    b = generate_traffic(n_sessions=50, seed=1)
    assert a.equals(b)


def test_session_count(traffic):
    assert traffic["session_id"].nunique() == 300


def test_traffic_mix_adds_up_to_one():
    assert abs(sum(TRAFFIC_MIX.values()) - 1.0) < 1e-9


def test_labels_match_bot_types(traffic):
    humans = traffic["bot_type"] == "human"
    assert (traffic.loc[humans, "label"] == "human").all()
    assert (traffic.loc[~humans, "label"] == "bot").all()
    assert traffic["bot_type"].nunique() >= 4


def test_all_ips_are_in_the_benchmark_range(traffic):
    reserved = ipaddress.ip_network("198.18.0.0/15")
    assert all(ipaddress.ip_address(ip) in reserved for ip in traffic["client_ip"].unique())


def test_each_session_belongs_to_one_client(traffic):
    assert (traffic.groupby("session_id")["client_ip"].nunique() == 1).all()


def test_some_clients_return_for_several_sessions(traffic):
    # This is what makes a grouped train/test split necessary later.
    assert (traffic.groupby("client_ip")["session_id"].nunique() > 1).any()


def test_output_passes_loader_and_cleaning_unchanged(traffic):
    buffer = io.BytesIO(traffic.to_csv(index=False).encode("utf-8"))
    buffer.name = "synthetic.csv"
    df, _ = load_traffic_csv(buffer)
    clean, report = clean_traffic(df)
    assert report.rows_out == len(traffic)
    assert report.dropped == {}


def test_invalid_session_count_is_rejected():
    with pytest.raises(ValueError):
        generate_traffic(n_sessions=0)
```


---

## 5. PowerShell commands, in order

Open PowerShell and go to the project:

```powershell
Set-Location "$HOME\Projects\ml-web-bot-detector"
.\.venv\Scripts\Activate.ps1
```

(If activation is blocked: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process`, then activate again.)

### Step 1. Check the Python version (new requirement)

```powershell
python --version
```

**Expected:** `Python 3.12.x`, `3.13.x` or `3.14.x`. **If it says 3.11 or older:** the pinned numpy needs 3.12+ (issue I7; Phase 1 said 3.10 was fine, which was wrong). Install Python 3.13 from python.org, then rebuild the environment. This deletes only the `.venv` folder inside the project, which holds installed libraries and nothing you wrote:

```powershell
deactivate
Remove-Item -Recurse -Force .\.venv
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

### Step 2. Create the folders that are new in this phase

```powershell
New-Item -ItemType Directory -Path "tests\data","data\sample" -Force | Out-Null
New-Item -ItemType File -Path "data\raw\.gitkeep","data\processed\.gitkeep","models\.gitkeep" -Force | Out-Null
```

Now create every file from section 4.

### Step 3. Install the libraries

```powershell
python -m pip install -r requirements.txt
```

**Expected:** ends with `Successfully installed ... numpy-2.5.5 pandas-3.1.1 pytest-9.2.0 ...`. Takes about a minute.

### Step 4. Run the tests

```powershell
python -m pytest
```

**Expected:**
```
collected 49 items

tests/test_data_loader.py ............................                   [ 57%]
tests/test_preprocessing.py ............                                 [ 81%]
tests/test_synthetic_data.py .........                                   [100%]

============================== 49 passed in 0.68s ==============================
```
Each dot is a passing test. An `F` is a failure, and pytest prints the details underneath.

### Step 5. Generate the synthetic data

```powershell
python -m src.generate_synthetic_data --sessions 2000
python -m src.generate_synthetic_data --sessions 150 --out data\sample\synthetic_sample_traffic.csv
```

**Expected** (same seed, so your numbers should match exactly):
```
SYNTHETIC data written to ...\data\raw\synthetic_traffic.csv
  requests: 80,509   sessions: 2,000   clients: 1,030
  sessions by type:
    human                 1470
    evasive_bot            176
    scraper                120
    crawler                108
    vuln_scanner            67
    credential_stuffer      59
```
and for the sample: `requests: 5,913   sessions: 150   clients: 83`.

Note the 1,030 clients for 2,000 sessions: many clients come back on several days. That is why Phase 4 must split train and test **by client**.

### Step 6. Run the full pipeline once on the synthetic file

```powershell
python -c "from src.data_loader import load_traffic_csv; from src.preprocessing import clean_traffic; df, r = load_traffic_csv('data/raw/synthetic_traffic.csv'); c, cr = clean_traffic(df); print(r); print(cr); print(c.head(3))"
```

**Expected:** a `LoadReport(rows=80509, ...)`, a `CleaningReport(rows_in=80509, rows_out=80509, dropped={}, ...)` with the note "IP addresses were anonymised and removed", and three rows whose `client_id` looks like `c_` followed by 16 letters and digits. No `client_ip` column, and no 198.18.x.x addresses anywhere.

### Step 7. Download the real AUTh dataset and verify it

```powershell
Invoke-WebRequest -Uri "https://zenodo.org/records/3477932/files/simple_features.csv?download=1" -OutFile "data\raw\simple_features.csv"
Get-FileHash "data\raw\simple_features.csv" -Algorithm MD5
```

**Expected:** a 15.9 MB file, and the hash `08C9B2EFEDDD5C15E1E4F66D127408F8`. That is the hash Zenodo publishes. If it matches, the file is exactly what the authors released, not corrupted or tampered with on the way. Analysts run the same integrity check on downloaded tools and evidence.

**If the download fails:** open https://zenodo.org/records/3477932 in your browser, download `simple_features.csv`, move it into `data\raw\`, then run the `Get-FileHash` line.

### Step 8. Look inside the AUTh file

```powershell
python -m src.inspect_dataset data\raw\simple_features.csv
```

**Expected:** the row and column count, a table of every column (type, missing values, distinct values, an example), and a list of columns with exactly two values. The label column should be in that list, with roughly 54,000 vs 13,500 if it matches the paper. **I haven't seen this output myself**, because the file couldn't be downloaded in my workspace. This step is the check.

### Step 9. Save your work in Git

```powershell
git add .
git status
git commit -m "Phase 2: safe CSV loading, cleaning, synthetic traffic generator, tests"
```

**Expected:** `git status` lists the new files and does **not** list `data\raw\simple_features.csv` or `synthetic_traffic.csv` (the `.gitignore` keeps them out). The commit prints something like `19 files changed`.

---

## 6. Troubleshooting

| You see | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Command run from the wrong folder | `Set-Location` into the project folder; use `python -m pytest`, not plain `pytest` |
| `ModuleNotFoundError: No module named 'pandas'` | Virtual environment not active | Run `.\.venv\Scripts\Activate.ps1`; the prompt must start with `(.venv)` |
| `No matching distribution found for numpy==2.5.5` | Python older than 3.12 | Step 1 |
| `FileNotFoundError ... tests\data\valid_small.csv` | Notepad saved it as `valid_small.csv.txt` | In File Explorer turn on View → File name extensions, and rename |
| Loader tests fail on the sample CSVs | The editor saved the file as UTF-16 | Re-save as UTF-8 |
| Generator numbers differ from step 5 | Different numpy version, or the generator was edited | `python -m pip show numpy` should say 2.5.5 |
| `Get-FileHash` gives a different hash | Download incomplete or changed | Download again; if it still differs, tell me and don't use the file |

---

## 7. What to send back

Paste the output of:
1. `python --version`
2. the last 5 lines of `python -m pytest`
3. `Get-FileHash` from step 7
4. **all** of `python -m src.inspect_dataset data\raw\simple_features.csv` (step 8). I need the real column names to design Phase 3.

Phase 3 then turns requests into sessions and builds the behavioural features, with a written reason for each one.
