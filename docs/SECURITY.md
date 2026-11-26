# Security review

The tool reads untrusted input (web logs, which attackers write into) and
shows it to an analyst. This is the threat model and what each control does.
Reviewed at the end of Phase 7, 26 November 2026.

## What we protect

| Asset | Why it matters |
|---|---|
| The analyst's machine | It opens files that attackers partly wrote. |
| Visitors' privacy | Logs hold IP addresses, and URLs can hold emails or tokens. |
| Trust in verdicts | A wrong "bot" verdict on a person, or a silently broken check, is a real harm. |

## Threats and controls

| Threat | Control | Where | Tested by |
|---|---|---|---|
| Huge or endless upload exhausts memory | 50 MB, 500,000 rows, 50 columns, 2,048 chars per field; read at most limit+1 bytes | `config.py`, `data_loader.py`, `.streamlit/config.toml` | `test_data_loader.py` |
| Binary or non-UTF-8 file, malformed rows silently shifting columns | Null-byte check, strict UTF-8, every row's field count checked before pandas | `data_loader.py` (ISSUES I5, I6) | `test_extra_fields_on_first_data_row_are_rejected_not_shifted` and others |
| Log injection / terminal escape codes in user-agents and URLs | Control characters stripped, lengths capped | `preprocessing.py` | `test_control_characters_are_removed_and_length_capped` |
| HTML/script in log fields shown in the dashboard (XSS) | Nothing rendered as HTML: no `unsafe_allow_html`; reasons shown with `st.text`; error messages never quote file content | `dashboard/app.py`, `data_loader.py` (D19) | `test_error_message_does_not_echo_file_content`, dashboard smoke test |
| CSV injection when an analyst opens an export in Excel | Text cells starting with `= + - @` prefixed with `'` (also feedback notes) | `predict.py`, `feedback.py` (D35, ISSUES I11) | `test_csv_injection_is_defused`, `test_export_defuses_attacker_controlled_user_agent` |
| Malicious model file (pickle runs code on load) | Load only from `models/`, only if SHA-256 matches; never from an upload | `model_store.py` (D34) | `test_model_round_trip_and_tamper_detection`, `test_models_outside_models_folder_are_refused` |
| Exposure of personal data | IPs replaced by salted SHA-256 IDs then deleted; query strings dropped; unknown columns dropped; feedback stores only session keys; predictions and feedback git-ignored | `preprocessing.py` (D13-D16), `feedback.py`, `.gitignore` | `test_raw_ip_is_removed_and_replaced_by_anonymous_id`, `test_query_strings_are_removed_for_privacy` |
| Secrets in code | Salt read from `BOTDETECT_SALT`; random per run when unset; `.env` git-ignored | `preprocessing.py` (D15) | `test_salt_from_environment_gives_stable_ids` |
| Dashboard reachable by others (it has no login) | Binds to 127.0.0.1; XSRF protection on; usage stats off | `.streamlit/config.toml` (D36) | manual check |
| Automated harm from a wrong verdict | Detection only, never blocks; Suspicious class for grey areas; analyst can correct verdicts | `detection_engine.py` (D1, D30) | `test_few_humans_are_flagged` |
| Supply chain | Exact dependency versions pinned | `requirements.txt` (D20) | n/a |

## Known limits

- A pickle is only as safe as the folder it lives in. Someone who can write
  both `models/bot_detector.joblib` and its `.sha256` file can run code. Keep
  the project folder writable only by you.
- The salted client ID is pseudonymous, not anonymous: with the salt, the same
  IP always gives the same ID. Treat `BOTDETECT_SALT` like a password.
- To share the dashboard with a team, put it behind a reverse proxy with
  authentication and HTTPS. Do not open port 8501 to the internet.
- A determined attacker who knows the features can slow down and randomise
  enough to look human (the stealth-bot stress test shows about 5% get through
  as Human). Behaviour detection raises the cost of attacking; it does not end it.
