# Phases 3 to 7: from clean data to a working detector

Phases 1 and 2 (dataset research, architecture, safe loading and cleaning)
are in `PHASE-1.md` and `PHASE-2.md`. This document covers the rest of the
build, in the same order: **what** was built, **why**, and **how to run it**.
Decisions are numbered as in `DECISIONS.md`, issues as in `ISSUES.md`.

## Phase 3: sessions and behaviour features

**What:** `src/feature_engineering.py` groups requests into sessions (same
client, no gap over 30 minutes) and computes 22 behaviour features per
session: speed, timing regularity, method and status-code mix, failed logins,
probes for admin/secret paths, and catalogue walking (`/products/41` then
`/products/42`).

**Why:** a session is the unit an analyst thinks in ("this visitor did X"),
and behaviour is what bots find hard to fake. The user-agent is deliberately
not a model feature (D24): changing it is one line of code for an attacker.

**Problems caught:** regex warnings (I8).

## Phase 4: training and honest evaluation

**What:** `src/train_model.py` trains Logistic Regression, Random Forest and
an Isolation Forest; `src/evaluate_model.py` measures them.

- Train/test split by client (no client on both sides, D5).
- Bot threshold chosen by grouped cross-validation on training data only,
  capped at 2% false positives on humans (D26).
- Isolation Forest trained on human sessions only, so it flags "unlike
  normal" rather than "like known bots" (D27).
- Evaluation on held-out clients, on fresh data, and on a stress test with a
  bot type the models never saw, always next to a user-agent rule baseline (D29).

**Problems caught:** results were not reproducible because of random client
IDs (I10); synthetic data is too easy and gives perfect held-out scores (I12),
which is why the stress test exists.

```
python -m src.train_model          # generates 4,000 synthetic sessions, trains, saves models/
python -m src.evaluate_model       # writes reports/evaluation.md and reports/metrics.json
```

## Phase 5: detection engine and command-line scoring

**What:** `src/detection_engine.py` turns scores into a verdict (Human /
Suspicious / Bot), a risk level (None / Low / Medium / High) and plain-English
reasons for each session. `src/predict.py` scores any CSV from the command line.

**Why:** an analyst needs to know what to look at first and why, not a raw
probability. "Bot" and "risky" are different (a polite search crawler is a
bot, but low risk), so they are separate fields (D30, D31, D32).

**Problems caught:** noisy reasons (I9), honest crawlers not recognised
(I13), CSV-injection defence not working under pandas 3 (I11).

```
python -m src.predict data/sample/synthetic_sample_traffic.csv   # writes reports/predictions.csv
```

## Phase 6: SOC dashboard

**What:** `dashboard/app.py` (Streamlit + Plotly). Upload a log or use the
synthetic sample; see KPIs, a filterable alert table, a per-session
investigation panel with reasons, charts, model performance, and buttons to
mark a verdict wrong (saved for the next retraining, D33).

```
streamlit run dashboard/app.py      # opens http://127.0.0.1:8501
```

## Phase 7: tests, hardening, documentation

**What:** test suite grown from 49 to 90 tests (features, models, engine,
export safety, feedback, and a dashboard smoke test); security review in
`SECURITY.md`; README with results and screenshots.

```
python -m pytest                    # 90 tests, about 25 seconds
```

## Windows (PowerShell) quick start

```powershell
cd $HOME\Projects
git clone https://github.com/kimeumana-jimox/bot-detector.git
cd bot-detector
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
python -m src.train_model
python -m src.evaluate_model
streamlit run dashboard\app.py
```
