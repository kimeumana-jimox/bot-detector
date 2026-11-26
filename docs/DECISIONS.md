# Engineering decisions

Each entry says what we decided, why, and what we gave up. Newest phase at the bottom.

## Phase 1: scope, data and architecture (25 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D1 | Detection and analysis only; no automatic blocking | A wrong block hurts a real user; a human stays in the loop. Required by the brief. | Slower response than an inline blocker. |
| D2 | AUTh Zenodo 3477932 as the real-world benchmark | The only public, labelled, CC BY 4.0, session-level web-robot dataset found; real traffic; already anonymised. | One site, one month, 2018, heuristic labels. |
| D3 | Add a clearly labelled synthetic generator (Track B) | No public dataset has per-request fields + failed logins + labels. | Synthetic results prove the code works, not that detection works. |
| D4 | On AUTh, exclude user-agent and robots.txt features | Those are the rules that created the labels; using them is label leakage. | Lower scores, but honest ones. |
| D5 | Split train/test by client | Same client on both sides inflates scores. | Slightly less training data. |
| D6 | Report precision, recall, F1, false positive rate, ROC-AUC | 80/20 imbalance: "always human" already scores 80% accuracy. | More numbers to explain. |
| D7 | Isolation Forest drives a separate "Suspicious" class | Supervised models only know labelled patterns. | More alerts to review. |
| D8 | Defer the 3.2 GB raw JSON | Too heavy for a first step on a laptop. | Cannot rebuild AUTh sessions ourselves yet. |
| D9 | `Set-ExecutionPolicy -Scope Process` | Least privilege: the change ends with the window. | Must repeat per window. |

## Phase 2: loading and cleaning data (25 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D10 | Read every value as text (`dtype=str`), convert types later in one place | Untrusted input should not be type-guessed; a stray value can silently turn a whole column into floats. Conversion in preprocessing is explicit and tested. | Two steps instead of one. |
| D11 | Check every row's field count with Python's `csv` module before pandas reads the file | pandas silently shifts or pads columns on bad rows (ISSUES I5). | One extra pass over the file (about 0.3 s for 80,000 rows). |
| D12 | Upload limits: 50 MB, 500,000 rows, 50 columns, 2,048 characters per field | Stops a huge or hostile file exhausting memory, and keeps one field from flooding the dashboard. Real access logs have about 10 columns. | Very large logs must be split first. |
| D13 | Keep only known columns; drop the rest | Data minimisation: we never hold data detection doesn't need. | Extra columns a user wanted are ignored (the report lists them). |
| D14 | Replace IPs with salted SHA-256 IDs, then delete the IP column | Detection needs "same client", not "who". A plain hash can be reversed by hashing all 4.3 billion IPv4 addresses; a secret salt prevents it. | Without `BOTDETECT_SALT` set, IDs differ between runs. |
| D15 | Salt from an environment variable, random by default | No secret is written in code (brief: no hardcoded credentials). Random-per-run is the most private default. | Analysts who want to track a client across files must set the variable. |
| D16 | Remove URL query strings | Query strings can contain emails, tokens and search terms. Path is enough for behaviour. | Search-term behaviour cannot be analysed. |
| D17 | Drop rows we can't trust (bad time, bad status, no client) and count why | Guessing would invent behaviour. Counting keeps it visible. | Some data is lost; the report shows how much. |
| D18 | Unusual HTTP methods become "OTHER"; blank user-agent becomes "(none)" | Keeps categories small and stable while preserving the signal that something odd was sent. | Exact unusual method name is lost. |
| D19 | Error messages never quote file content | A message shown in the dashboard could otherwise carry injected HTML or script from the file. | Messages say "line 3", not what was on it. |
| D20 | Pin exact dependency versions | Same install everywhere; no surprise upgrades. Supply-chain hygiene. | Manual upgrades. |
| D21 | Synthetic IPs from 198.18.0.0/15; fictional crawler names | Never points at a real person or imitates a real company's bot. | None. |
| D22 | Synthetic data includes bots with browser user-agents (credential stuffer, evasive bot, scanner) | Those are the cases a user-agent rule misses; the model must be tested on them. | Harder data, which is the point. |

## Phase 3: sessions and features (26 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D23 | Rebuild sessions from client + 30-minute idle gap instead of trusting a `session_id` column | Real access logs have no session IDs; the same code must work on any log. 30 minutes matches the AUTh dataset. | A client that pauses 31 minutes becomes two sessions. |
| D24 | 22 behaviour features; user-agent, robots.txt and "declared bot" kept OUT of the model | A bot changes its user-agent in one line. Speed, timing regularity, error mix and catalogue-walking are much harder to fake. Also prevents label leakage on AUTh (D4). | The model ignores an honest "I am a bot" signal; the engine uses it separately (D28). |
| D25 | Timing regularity as coefficient of variation (std / mean of gaps) | Bots that add "random" sleeps are still far more even than people. Scale-free, so it works for fast and slow bots. | Meaningless on 2-3 requests; handled with a neutral value and a 5-request minimum for explanations. |

## Phase 4: models and evaluation (26 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D26 | Threshold chosen by grouped 5-fold cross-validation on the training set: best F1 with human false positive rate at most 2% | The default 0.5 ignores the cost of flagging a person. Choosing on the test set would leak. | Thresholds move a little between training runs. |
| D27 | Isolation Forest trained on human sessions only; "unusual" = beyond the 99th percentile of humans | Learns "normal" rather than "known bots", so it can react to new bot types. The percentile fixes its false alarm rate at about 1%. | On its own it only catches loud bots (scanners, stuffers). |
| D28 | Primary model = best cross-validated F1, Random Forest on ties; Logistic Regression kept as the baseline | RF handles non-linear mixes of features and gives importances for explanations. LR shows whether complexity is needed. | Two models to maintain. |
| D29 | Evaluate three ways: held-out clients, fresh seed, stress test with an unseen bot type; always next to the user-agent baseline | Synthetic held-out scores are near-perfect and say little. The stress test and the baseline are where the real story is. | More output to read. |

## Phase 5: detection engine (26 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D30 | Verdict: Bot / Suspicious / Human. Suspicious = model unsure (at least half the threshold), anomaly, or a rule (5+ failed logins, 3+ probe paths) | A yes/no answer hides uncertainty; Suspicious sends the grey area to a person. | About 2% of humans land in Suspicious and need a look. |
| D31 | Risk High / Medium / Low separate from verdict: High needs harm (failed logins, probing) or a disguised browser user-agent | "Is it a bot" and "should I worry" are different questions. A polite search crawler is a bot with low risk. | Risk rules are hand-written; tunable in config.py. |
| D32 | Every alert carries plain-English reasons, compared to what 99% of people do in the training data | An analyst must be able to check a verdict, not trust a number. | Reasons describe the evidence, not the model's internal logic. |
| D33 | Analyst feedback stored as session key + label only; applied at the next retraining with `--feedback` | Closes the loop without storing URLs, IPs or user-agents. | Needs `BOTDETECT_SALT` set so session keys match between runs. |

## Phase 6 and 7: dashboard and hardening (26 Nov 2026)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| D34 | Models load only from `models/` and only if the SHA-256 matches the file written at training | joblib files are pickles and can run code on load. Never load a model from an upload. | Retraining is needed after moving files around by hand. |
| D35 | Exported CSV cells starting with `= + - @` get a leading `'` | User-agents and URLs are attacker-controlled; opened in Excel they could run formulas (CSV injection). | A real value starting with `-` shows a leading quote. |
| D36 | Dashboard binds to 127.0.0.1, 50 MB upload cap, no `unsafe_allow_html`, XSRF on | It has no login, so it must not be reachable from the network by default; text from logs is always shown as text. | Sharing it with a team needs a reverse proxy with authentication. |
| D37 | Streamlit + Plotly | Fast to build, Python only, interactive charts; fits a single-analyst tool. | Not a multi-user SOC platform. |
