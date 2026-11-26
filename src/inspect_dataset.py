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
