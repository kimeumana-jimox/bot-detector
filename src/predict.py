"""Phase 5: score a traffic log from the command line.

  python -m src.predict path/to/access_log.csv
  python -m src.predict path/to/access_log.csv --out reports/predictions.csv

Runs the same pipeline as the dashboard: safe load -> clean + anonymise ->
sessions -> features -> detection engine. Writes one row per session.
Labels in the file, if any, are ignored for scoring.
"""

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.data_loader import DataValidationError, load_traffic_csv
from src.detection_engine import DetectionEngine, summarise
from src.feature_engineering import build_features
from src.model_store import ModelIntegrityError, load_bundle
from src.preprocessing import clean_traffic

EXPORT_COLUMNS = ["session_key", "client_id", "start", "end", "n_requests", "requests_per_min",
                  "failed_logins", "verdict", "risk", "p_bot", "unusual", "user_agent", "reasons"]

# A cell that starts with one of these is run as a formula by Excel and
# LibreOffice ("CSV injection"). The user-agent and URL come from the
# attacker, so exported text cells are defused with a leading quote (D35).
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(value):
    if isinstance(value, str) and value.startswith(_FORMULA_START):
        return "'" + value
    return value


def score_file(source, bundle=None):
    """Return (scored sessions, cleaning report, load report)."""
    bundle = bundle or load_bundle()
    raw, load_report = load_traffic_csv(source)
    clean, clean_report = clean_traffic(raw)
    features = build_features(clean)
    return DetectionEngine(bundle).score(features), clean_report, load_report


def to_export(scored):
    out = scored.reindex(columns=EXPORT_COLUMNS).copy()
    out["requests_per_min"] = out["requests_per_min"].astype(float).round(2)
    out["reasons"] = out["reasons"].map(lambda r: "; ".join(r) if isinstance(r, list) else r)
    # pandas 3 stores text as the "str" dtype, not object, so check for both
    # (I11: an "object only" check silently skipped every text column).
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = out[col].map(safe_cell)
    order = {"High": 0, "Medium": 1, "Low": 2, "None": 3}
    return out.sort_values(["risk", "p_bot"], key=lambda s: s.map(order) if s.name == "risk" else -s,
                           kind="stable").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Score a web traffic CSV for bots.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=config.REPORTS_DIR / "predictions.csv")
    args = parser.parse_args()
    try:
        scored, clean_report, _ = score_file(args.path)
    except (DataValidationError, ModelIntegrityError) as error:
        raise SystemExit(f"Error: {error}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_export(scored).to_csv(args.out, index=False)
    summary = summarise(scored)
    print(f"{clean_report.rows_out:,} requests -> {summary['sessions']:,} sessions")
    print("Verdicts:", summary["verdicts"])
    print("Risk:    ", summary["risks"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
