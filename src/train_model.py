"""Phase 4: train the three models and save one bundle.

  python -m src.train_model                         # generate 4,000 synthetic sessions and train
  python -m src.train_model --data data/raw/my.csv  # train on your own labelled log
  python -m src.train_model --feedback reports/analyst_feedback.csv

What it does, in order:
  1. load + clean the log (data_loader, preprocessing), build session features
  2. split BY CLIENT into train (75%) and test (25%), so no client is on both
     sides (D5). The test part is saved and not touched again until
     evaluate_model.py.
  3. Logistic Regression (simple baseline) and Random Forest (primary
     candidate), both class-balanced because only ~25% of sessions are bots.
  4. choose each model's bot threshold on the TRAINING data with grouped
     cross-validation: best F1 whose human false positive rate is <=
     config.MAX_FALSE_POSITIVE_RATE (D26). The model with the better
     cross-validated F1 becomes the primary model.
  5. Isolation Forest trained on human training sessions only: it learns what
     normal looks like, and flags what is unlike it (D7, D27).
  6. record what normal human sessions look like (percentiles), used to write
     plain-English reasons for each alert.
  7. save everything in models/bot_detector.joblib plus a SHA-256 file.
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.data_loader import load_traffic_csv
from src.feature_engineering import FEATURE_COLUMNS, build_features
from src.generate_synthetic_data import generate_traffic
from src.model_store import save_bundle
from src.preprocessing import clean_traffic

# Counts and times are heavily skewed (2 requests vs 2,000); log1p makes the
# scale sensible for the linear model and the Isolation Forest. Every feature
# is >= 0, so log1p is always defined.
def _log_features():
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def make_models(seed=config.RANDOM_SEED):
    return {
        "logistic_regression": make_pipeline(
            _log_features(), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=seed),
    }


def make_anomaly_model(seed=config.RANDOM_SEED):
    return make_pipeline(_log_features(), StandardScaler(),
                         IsolationForest(n_estimators=300, contamination="auto", random_state=seed))


def anomaly_scores(model, X):
    """Higher = more unusual (scikit-learn's score_samples is the opposite)."""
    return -model.score_samples(X)


def choose_threshold(y_true, p_bot, max_fpr=config.MAX_FALSE_POSITIVE_RATE):
    """Best-F1 threshold among those that keep the human false positive rate
    at or below max_fpr. Returns (threshold, f1, fpr)."""
    y_true = np.asarray(y_true)
    humans = y_true == 0
    best = (0.5, -1.0, 1.0)
    for threshold in np.unique(np.round(np.r_[p_bot, 0.5], 4)):
        if threshold <= 0:
            continue
        predicted = p_bot >= threshold
        fpr = predicted[humans].mean() if humans.any() else 0.0
        if fpr > max_fpr:
            continue
        f1 = f1_score(y_true, predicted, zero_division=0)
        if f1 > best[1] or (f1 == best[1] and threshold > best[0]):
            best = (float(threshold), float(f1), float(fpr))
    return best


def out_of_fold_probabilities(model, X, y, groups, folds=config.CV_FOLDS):
    p = np.zeros(len(y))
    for train_idx, valid_idx in GroupKFold(n_splits=folds).split(X, y, groups):
        fitted = sklearn.base.clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        p[valid_idx] = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
    return p


def apply_feedback(features, feedback_path):
    """Analyst corrections override labels for matching sessions (D33).
    Only works when client IDs are stable, i.e. BOTDETECT_SALT is set."""
    feedback = pd.read_csv(feedback_path, dtype=str)
    corrections = (feedback.dropna(subset=["session_key", "analyst_label"])
                           .drop_duplicates("session_key", keep="last")
                           .set_index("session_key")["analyst_label"]
                           .str.lower().map({"human": 0, "bot": 1}).dropna())
    hits = features["session_key"].isin(corrections.index)
    features.loc[hits, "label"] = features.loc[hits, "session_key"].map(corrections).astype("Int64")
    return int(hits.sum())


TIMING_FEATURES = {"gap_mean_s", "gap_median_s", "gap_min_s", "gap_cv"}


def human_baseline(train):
    """Percentiles of each feature over human training sessions. Timing
    features use only sessions with 5+ requests: with 2-3 requests the
    "regularity" of the gaps means nothing (I9)."""
    humans = train[train["label"] == 0]
    longer = humans[humans["n_requests"] >= 5]
    baseline = {}
    for col in FEATURE_COLUMNS:
        source = longer if col in TIMING_FEATURES and len(longer) >= 20 else humans
        baseline[col] = {q: float(source[col].quantile(q / 100)) for q in (1, 5, 50, 95, 99)}
    return baseline


def train(features, seed=config.RANDOM_SEED, verbose=True):
    """Train on a labelled session-feature table. Returns (bundle, train, test)."""
    # Row order must not depend on the (random per run) client IDs either:
    # Random Forest bootstraps by row position (I10).
    labelled = (features[features["label"].notna()]
                .sort_values(["start", "n_requests", "duration_s"], kind="stable")
                .reset_index(drop=True))
    labelled["label"] = labelled["label"].astype(int)
    if labelled["label"].nunique() < 2:
        raise ValueError("Training needs both human and bot sessions.")

    # Client IDs are salted hashes that change every run unless BOTDETECT_SALT
    # is set, and GroupShuffleSplit orders groups by ID. Number clients by
    # when they were first seen instead, so the same data always gives the
    # same split (I10).
    first_seen = labelled.groupby("client_id")["start"].min().sort_values(kind="stable")
    client_number = labelled["client_id"].map({c: i for i, c in enumerate(first_seen.index)})
    split = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
    train_idx, test_idx = next(split.split(labelled, groups=client_number))
    train_set, test_set = labelled.iloc[train_idx], labelled.iloc[test_idx]
    assert not set(train_set["client_id"]) & set(test_set["client_id"]), "client leakage"

    X, y, groups = train_set[FEATURE_COLUMNS], train_set["label"], client_number.iloc[train_idx]
    models, cv = {}, {}
    for name, model in make_models(seed).items():
        p_oof = out_of_fold_probabilities(model, X, y, groups)
        threshold, f1, fpr = choose_threshold(y, p_oof)
        models[name] = model.fit(X, y)
        cv[name] = {"threshold": threshold, "cv_f1": round(f1, 4), "cv_false_positive_rate": round(fpr, 4)}
        if verbose:
            print(f"  {name:<20} cross-validated F1 {f1:.3f} at threshold {threshold:.3f} (FPR {fpr:.3%})")
    primary = max(cv, key=lambda name: (cv[name]["cv_f1"], name == "random_forest"))

    human_X = X[y == 0]
    anomaly = make_anomaly_model(seed).fit(human_X)
    anomaly_cutoff = float(np.percentile(anomaly_scores(anomaly, human_X), config.ANOMALY_HUMAN_PERCENTILE))

    importances = dict(zip(FEATURE_COLUMNS, models["random_forest"].feature_importances_.round(4).tolist()))
    bundle = {
        "format_version": 1,
        "feature_columns": FEATURE_COLUMNS,
        "models": models,
        "primary_model": primary,
        "thresholds": {name: cv[name]["threshold"] for name in cv},
        "cross_validation": cv,
        "anomaly_model": anomaly,
        "anomaly_cutoff": anomaly_cutoff,
        "human_baseline": human_baseline(train_set),
        "feature_importance": dict(sorted(importances.items(), key=lambda kv: -kv[1])),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_sessions": int(len(train_set)),
        "training_bot_share": round(float(y.mean()), 4),
        "sklearn_version": sklearn.__version__,
        "seed": seed,
    }
    return bundle, train_set, test_set


def load_labelled_features(path):
    raw, _ = load_traffic_csv(path)
    clean, report = clean_traffic(raw)
    if "label" not in clean.columns:
        raise ValueError("Training data needs a 'label' column (human / bot).")
    return build_features(clean), report


def main():
    parser = argparse.ArgumentParser(description="Train the bot detection models.")
    parser.add_argument("--data", help="labelled traffic CSV (default: generate synthetic data)")
    parser.add_argument("--sessions", type=int, default=4000, help="synthetic sessions if --data is not given")
    parser.add_argument("--feedback", help="analyst feedback CSV to apply before training")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    if args.data:
        source = args.data
    else:
        source = config.RAW_DATA_DIR / "synthetic_traffic.csv"
        source.parent.mkdir(parents=True, exist_ok=True)
        generate_traffic(args.sessions, args.seed).to_csv(source, index=False)
        print(f"Generated {args.sessions:,} SYNTHETIC sessions -> {source}")

    features, report = load_labelled_features(source)
    print(f"Loaded {report.rows_out:,} clean requests -> {len(features):,} sessions")
    if args.feedback:
        print(f"Applied {apply_feedback(features, args.feedback)} analyst corrections")

    bundle, train_set, test_set = train(features, args.seed)
    bundle["training_data"] = str(source)
    model_path, hash_path = save_bundle(bundle)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_set.to_csv(config.PROCESSED_DATA_DIR / "train_features.csv", index=False)
    test_set.to_csv(config.PROCESSED_DATA_DIR / "test_features.csv", index=False)

    print(f"Primary model: {bundle['primary_model']}")
    print(f"Train sessions {len(train_set):,} / test sessions {len(test_set):,} (split by client)")
    print(f"Saved {model_path} and {hash_path.name}")
    print("Top features:", json.dumps(dict(list(bundle["feature_importance"].items())[:6])))
    print("Next: python -m src.evaluate_model")


if __name__ == "__main__":
    main()
