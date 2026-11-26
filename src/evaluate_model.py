"""Phase 4: measure the models honestly on data they never saw.

  python -m src.evaluate_model

Three questions, three tests:

  1. Held-out test (25% of clients, never used in training or threshold
     choice): precision, recall, F1, false positive rate, ROC-AUC, PR-AUC,
     confusion matrix, and recall per bot type, for every model AND for two
     baselines it has to beat:
       - "always human": what 75% accuracy looks like with zero skill
       - user-agent rule: flag anything whose user-agent admits to being a
         bot. This is what many sites do today. It misses every bot that
         pretends to be a browser.
  2. Fresh data (new random seed, new clients): does it still work on
     traffic generated independently of the training run?
  3. Stress test: fresh data that also contains a bot type the models never
     saw ("stealth_bot"). This is the honest test of the Suspicious class.

Writes reports/metrics.json and reports/evaluation.md.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src import config
from src.detection_engine import DetectionEngine
from src.feature_engineering import FEATURE_COLUMNS, build_features
from src.generate_synthetic_data import STRESS_TEST_MIX, generate_traffic
from src.model_store import load_bundle
from src.preprocessing import clean_traffic
from src.train_model import anomaly_scores

FRESH_SEED = 2027
FRESH_SESSIONS = 2000


def binary_metrics(y_true, predicted, score=None):
    y_true, predicted = np.asarray(y_true).astype(int), np.asarray(predicted).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    result = {
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "accuracy": (tp + tn) / len(y_true),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if score is not None and len(set(y_true)) == 2:
        result["roc_auc"] = roc_auc_score(y_true, score)
        result["pr_auc"] = average_precision_score(y_true, score)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in result.items()}


def recall_by_type(frame, flagged):
    out = {}
    for bot_type, group in frame.groupby("bot_type"):
        rate = float(np.mean(flagged[group.index]))
        out[bot_type] = round(rate if bot_type != "human" else rate, 4)
    return out   # for "human" this is the share wrongly flagged


def evaluate_frame(bundle, features):
    """All models + baselines + the full engine on one labelled feature table."""
    features = features.reset_index(drop=True)
    y = features["label"].astype(int)
    X = features[FEATURE_COLUMNS].astype(float)
    results = {}

    results["baseline_always_human"] = binary_metrics(y, np.zeros(len(y)))
    ua_rule = features["declared_bot"].astype(bool).to_numpy()
    results["baseline_user_agent_rule"] = binary_metrics(y, ua_rule)
    results["baseline_user_agent_rule"]["detected_by_type"] = recall_by_type(features, ua_rule)

    for name, model in bundle["models"].items():
        p = model.predict_proba(X)[:, 1]
        flagged = p >= bundle["thresholds"][name]
        results[name] = binary_metrics(y, flagged, p)
        results[name]["threshold"] = bundle["thresholds"][name]
        results[name]["detected_by_type"] = recall_by_type(features, flagged)

    a = anomaly_scores(bundle["anomaly_model"], X)
    unusual = a > bundle["anomaly_cutoff"]
    results["isolation_forest"] = binary_metrics(y, unusual, a)
    results["isolation_forest"]["detected_by_type"] = recall_by_type(features, unusual)

    scored = DetectionEngine(bundle).score(features)
    bot = (scored["verdict"] == "Bot").to_numpy()
    flagged_any = (scored["verdict"] != "Human").to_numpy()
    results["engine_bot_verdict"] = binary_metrics(y, bot, scored["p_bot"])
    results["engine_bot_verdict"]["detected_by_type"] = recall_by_type(features, bot)
    results["engine_bot_or_suspicious"] = binary_metrics(y, flagged_any)
    results["engine_bot_or_suspicious"]["detected_by_type"] = recall_by_type(features, flagged_any)
    results["engine_verdicts_by_type"] = {
        t: g["verdict"].value_counts().to_dict() for t, g in scored.groupby(features["bot_type"])}
    return results


def fresh_features(seed, sessions, mix=None):
    raw = generate_traffic(sessions, seed, mix=mix).astype(str)
    clean, _ = clean_traffic(raw)
    return build_features(clean)


ROWS = [
    ("baseline_always_human", "Always say human (no skill)"),
    ("baseline_user_agent_rule", "User-agent rule (common practice)"),
    ("logistic_regression", "Logistic Regression"),
    ("random_forest", "Random Forest"),
    ("isolation_forest", "Isolation Forest (unsupervised)"),
    ("engine_bot_verdict", "Detection engine: Bot verdict"),
    ("engine_bot_or_suspicious", "Detection engine: Bot or Suspicious"),
]


def _table(results):
    lines = ["| Approach | Precision | Recall | F1 | False positive rate | ROC-AUC |",
             "|---|---|---|---|---|---|"]
    for key, label in ROWS:
        m = results[key]
        auc = f"{m['roc_auc']:.3f}" if "roc_auc" in m else "n/a"
        lines.append(f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                     f"{m['false_positive_rate']:.2%} | {auc} |")
    return "\n".join(lines)


def _type_table(results, keys):
    types = sorted(results[keys[0]]["detected_by_type"])
    header = "| Traffic type | " + " | ".join(label for k, label in ROWS if k in keys) + " |"
    lines = [header, "|---" * (len(keys) + 1) + "|"]
    for t in types:
        cells = [f"{results[k]['detected_by_type'][t]:.0%}" for k in keys]
        lines.append(f"| {t}{' (share wrongly flagged)' if t == 'human' else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(bundle, all_results, path):
    keys = ["baseline_user_agent_rule", "random_forest", "isolation_forest",
            "engine_bot_verdict", "engine_bot_or_suspicious"]
    held, fresh, stress = all_results["held_out_test"], all_results["fresh_data"], all_results["stress_test"]
    text = f"""# Evaluation results

Generated by `python -m src.evaluate_model`. **All data here is SYNTHETIC**
(see docs/DATASET.md): these numbers show the pipeline works and how the
pieces compare. They are not a claim about real-world accuracy.

- Primary model: **{bundle['primary_model']}** (bot threshold {bundle['thresholds'][bundle['primary_model']]:.3f}, chosen on training data by cross-validation)
- Training sessions: {bundle['training_sessions']:,} ({bundle['training_bot_share']:.0%} bots), trained {bundle['trained_at']}

## 1. Held-out test ({held['sessions']:,} sessions from clients never seen in training)

{_table(held)}

Share of each traffic type flagged:

{_type_table(held, keys)}

## 2. Fresh data (new seed {FRESH_SEED}, {fresh['sessions']:,} sessions)

{_table(fresh)}

## 3. Stress test: a bot type the models never saw ({stress['sessions']:,} sessions, 10% stealth_bot)

{_table(stress)}

Share of each traffic type flagged:

{_type_table(stress, keys)}

Engine verdicts for the unseen stealth bots: {json.dumps(stress['engine_verdicts_by_type'].get('stealth_bot', {}))}

## Top features (Random Forest importance)

| Feature | Importance |
|---|---|
""" + "\n".join(f"| {k} | {v:.3f} |" for k, v in list(bundle["feature_importance"].items())[:10]) + "\n"
    path.write_text(text, encoding="utf-8")


def main():
    bundle = load_bundle()
    test = pd.read_csv(config.PROCESSED_DATA_DIR / "test_features.csv")
    print("Evaluating on held-out test, fresh data and stress test (synthetic)...")
    all_results = {
        "held_out_test": evaluate_frame(bundle, test),
        "fresh_data": evaluate_frame(bundle, fresh_features(FRESH_SEED, FRESH_SESSIONS)),
        "stress_test": evaluate_frame(bundle, fresh_features(FRESH_SEED + 1, FRESH_SESSIONS, STRESS_TEST_MIX)),
    }
    all_results["held_out_test"]["sessions"] = len(test)
    all_results["fresh_data"]["sessions"] = FRESH_SESSIONS
    all_results["stress_test"]["sessions"] = FRESH_SESSIONS

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(all_results, indent=2, default=str), encoding="utf-8")
    write_report(bundle, all_results, config.REPORTS_DIR / "evaluation.md")
    for name, results in all_results.items():
        e, ua = results["engine_bot_verdict"], results["baseline_user_agent_rule"]
        print(f"  {name:<14} engine F1 {e['f1']:.3f}  FPR {e['false_positive_rate']:.2%}  "
              f"| user-agent rule F1 {ua['f1']:.3f}")
    print(f"Wrote {config.REPORTS_DIR / 'evaluation.md'} and metrics.json")


if __name__ == "__main__":
    main()
