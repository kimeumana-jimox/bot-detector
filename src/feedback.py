"""Analyst feedback: record when a verdict was wrong (D33).

Stored as a small CSV of anonymous session keys and the analyst's label.
No IPs, URLs or user-agents are written. train_model.py --feedback applies
these corrections at the next retraining.
"""

import csv
from datetime import datetime, timezone
from pathlib import Path

from src import config

FIELDS = ["recorded_at", "session_key", "model_verdict", "analyst_label", "note"]
MAX_NOTE = 200


def record(session_key, model_verdict, analyst_label, note="", path=config.FEEDBACK_FILE):
    if analyst_label not in ("human", "bot"):
        raise ValueError("analyst_label must be 'human' or 'bot'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    clean_note = " ".join(str(note).split())[:MAX_NOTE]
    if clean_note.startswith(("=", "+", "-", "@")):
        clean_note = "'" + clean_note
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_key": str(session_key)[:80],
            "model_verdict": str(model_verdict)[:20],
            "analyst_label": analyst_label,
            "note": clean_note,
        })
    return path
