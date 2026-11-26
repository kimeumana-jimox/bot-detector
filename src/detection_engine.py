"""Phase 5: turn model scores into decisions an analyst can act on.

For every session it returns:
  verdict      Human | Suspicious | Bot
  risk         None | Low | Medium | High
  p_bot        primary model's bot probability (0-1)
  unusual      True if the Isolation Forest says it is unlike human traffic
  reasons      plain-English reasons, each one checkable against the data

How the verdict is made (D30):
  Bot          p_bot >= the threshold chosen in training, or the user-agent
               openly says it is automated (an honest crawler is still a bot)
  Suspicious   not Bot, but any of: p_bot at least half the threshold; the
               Isolation Forest flags it as unusual; a rule fires (many
               failed logins, probing admin/secret paths)
  Human        none of the above

This is detection only. Nothing here blocks anyone (D1): a person reviews,
and can mark a verdict wrong in the dashboard (feedback loop, D33).
"""

import numpy as np
import pandas as pd

from src import config
from src.feature_engineering import FEATURE_COLUMNS
from src.train_model import anomaly_scores

VERDICTS = ["Human", "Suspicious", "Bot"]
RISKS = ["None", "Low", "Medium", "High"]

# Behaviour that is suspicious when HIGHER than almost all human sessions
# (above the human 99th percentile), with the sentence used to explain it.
HIGH_IS_ODD = {
    "requests_per_min": "{v:.1f} requests per minute (99% of people: {p:.1f} or fewer)",
    "n_requests": "{v:.0f} requests in one session (99% of people: {p:.0f} or fewer)",
    "pct_404": "{v:.0%} of requests were for pages that do not exist (people: {p:.0%} or less)",
    "pct_401_403": "{v:.0%} of requests were refused (401/403) (people: {p:.0%} or less)",
    "pct_429": "{v:.0%} of requests were rate limited (429)",
    "pct_post": "{v:.0%} of requests were POST (people: {p:.0%} or less)",
    "sequential_id_ratio": "walked through IDs in order ({v:.0%} of steps went to the next number)",
}
# Behaviour that is suspicious when LOWER than almost all human sessions.
LOW_IS_ODD = {
    "gap_cv": "timing between requests is unusually regular (variation {v:.2f}; 99% of people: {p:.2f} or more)",
    "gap_median_s": "typical pause between requests is {v:.1f}s (99% of people pause {p:.1f}s or more)",
}
# A value must also pass this floor before it becomes a reason, so a tiny
# difference from a human percentile of 0 (e.g. one sequential step) is not
# reported as evidence (I9).
REASON_FLOOR = {"sequential_id_ratio": 0.25, "pct_404": 0.10, "pct_401_403": 0.10,
                "pct_429": 0.02, "pct_post": 0.50}
BROWSER_HINT = ("Mozilla/", "AppleWebKit", "Gecko/")


def _explain(row, baseline):
    reasons = []
    for col, text in HIGH_IS_ODD.items():
        p99 = baseline[col][99]
        if row[col] > p99 and row[col] > REASON_FLOOR.get(col, 0):
            reasons.append(text.format(v=row[col], p=p99))
    for col, text in LOW_IS_ODD.items():
        p1 = baseline[col][1]
        if row[col] < p1 and row["n_requests"] >= 5:          # too few requests to judge timing
            reasons.append(text.format(v=row[col], p=p1))
    return reasons


class DetectionEngine:
    def __init__(self, bundle):
        self.bundle = bundle
        self.primary = bundle["primary_model"]
        self.model = bundle["models"][self.primary]
        self.threshold = bundle["thresholds"][self.primary]
        self.anomaly_model = bundle["anomaly_model"]
        self.anomaly_cutoff = bundle["anomaly_cutoff"]
        self.baseline = bundle["human_baseline"]

    def score(self, features):
        """Return a copy of the session features with decision columns added."""
        out = features.copy()
        if out.empty:
            for col in ("p_bot", "anomaly_score", "unusual", "verdict", "risk", "reasons"):
                out[col] = pd.Series(dtype=object)
            return out
        X = out[FEATURE_COLUMNS].astype(float)
        out["p_bot"] = self.model.predict_proba(X)[:, 1].round(4)
        out["anomaly_score"] = anomaly_scores(self.anomaly_model, X).round(4)
        out["unusual"] = out["anomaly_score"] > self.anomaly_cutoff

        decisions = [self._decide(row) for _, row in out.iterrows()]
        out["verdict"] = [d[0] for d in decisions]
        out["risk"] = [d[1] for d in decisions]
        out["reasons"] = [d[2] for d in decisions]
        return out

    def _decide(self, row):
        p = row["p_bot"]
        reasons = []
        failed = row["failed_logins"] >= config.FAILED_LOGIN_ALERT
        probing = row.get("probe_requests", 0) >= config.PROBE_PATH_ALERT
        declared = bool(row.get("declared_bot", False))
        looks_like_browser = str(row.get("user_agent", "")).startswith(BROWSER_HINT) and not declared

        if failed:
            reasons.append(f"{int(row['failed_logins'])} failed logins in one session "
                           "(credential stuffing or password guessing)")
        if probing:
            reasons.append(f"requested {int(row['probe_requests'])} admin panels or secret files "
                           "(/.env, /wp-admin, /.git ...): vulnerability scanning")
        reasons += _explain(row, self.baseline)

        if p >= self.threshold or declared:
            verdict = "Bot"
        elif p >= self.threshold * config.SUSPICIOUS_FRACTION_OF_THRESHOLD or row["unusual"] or failed or probing:
            verdict = "Suspicious"
        else:
            verdict = "Human"

        if p >= self.threshold:
            reasons.insert(0, f"model bot probability {p:.0%} (alert threshold {self.threshold:.0%})")
        elif verdict == "Suspicious" and p >= self.threshold * config.SUSPICIOUS_FRACTION_OF_THRESHOLD:
            reasons.insert(0, f"model is unsure: bot probability {p:.0%} (alert threshold {self.threshold:.0%})")
        if row["unusual"]:
            reasons.append("behaviour is unlike normal human traffic (anomaly detector)")
        if declared:
            reasons.append("user-agent says it is automated software")
            if row.get("robots_txt", False):
                reasons.append("read robots.txt first, as well-behaved crawlers do")
        elif verdict == "Bot" and looks_like_browser:
            reasons.append("claims to be a normal web browser but behaves like a bot (disguised)")

        harmful = failed or probing
        if verdict == "Bot":
            if harmful or (looks_like_browser and p >= config.HIGH_RISK_PROBABILITY):
                risk = "High"
            elif declared and row.get("robots_txt", False) and row["pct_4xx"] < 0.2 and row["pct_429"] == 0:
                risk = "Low"           # an honest, polite crawler: says what it is, reads robots.txt, not rate limited
            else:
                risk = "Medium"
        elif verdict == "Suspicious":
            risk = "Medium" if harmful else "Low"
        else:
            risk = "None"
        if verdict == "Human":
            reasons = reasons or ["no unusual behaviour found"]
        return verdict, risk, reasons


def summarise(scored):
    """Counts for dashboards and reports."""
    return {
        "sessions": int(len(scored)),
        "verdicts": {v: int((scored["verdict"] == v).sum()) for v in VERDICTS},
        "risks": {r: int((scored["risk"] == r).sum()) for r in RISKS},
    }
