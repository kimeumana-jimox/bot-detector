"""Phase 6: SOC-style dashboard.

  streamlit run dashboard/app.py

Upload an access-log CSV (or use the bundled SYNTHETIC sample), and the
dashboard runs the full pipeline and shows what an analyst needs: how many
sessions look automated, how risky they are, and WHY each one was flagged.

Security notes:
  - Uploads go through data_loader (size, structure, encoding checks) and are
    processed in memory; nothing uploaded is saved to disk.
  - No HTML from data is ever rendered (no unsafe_allow_html anywhere);
    tables and text are shown as plain text by Streamlit.
  - The model is only loaded from models/ after its SHA-256 check.
  - The dashboard is meant to run locally (127.0.0.1). It has no login, so do
    not expose it to the internet as-is (see docs/SECURITY.md).
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.data_loader import DataValidationError  # noqa: E402
from src.detection_engine import summarise  # noqa: E402
from src.feedback import record  # noqa: E402
from src.model_store import ModelIntegrityError, load_bundle  # noqa: E402
from src.predict import score_file, to_export  # noqa: E402

SAMPLE = config.SAMPLE_DATA_DIR / "synthetic_sample_traffic.csv"
VERDICT_COLOURS = {"Bot": "#b3261e", "Suspicious": "#e8a33d", "Human": "#4a8c5c"}
RISK_ORDER = ["High", "Medium", "Low", "None"]

st.set_page_config(page_title="Bot Detector", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data(show_spinner="Analysing traffic...")
def analyse(data, name):
    """Cached by file content, so re-clicks do not re-run the pipeline."""
    import io
    buffer = io.BytesIO(data)
    buffer.name = name
    scored, clean_report, load_report = score_file(buffer, get_bundle())
    return scored, clean_report, load_report


st.title("Web Bot Detector")
st.caption("Detection and analysis only: nothing is blocked automatically. "
           "Verdicts are leads for an analyst to review, not proof.")

try:
    bundle = get_bundle()
except ModelIntegrityError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Access-log CSV", type=["csv"],
                              help=f"Max {config.MAX_UPLOAD_MB} MB. Needs: timestamp, client_ip or client_id, "
                                   "http_method, url, status_code, user_agent.")
    st.caption("No file? The bundled SYNTHETIC sample (150 sessions) is used.")
    st.header("Model")
    primary = bundle["primary_model"]
    st.write(f"Primary: **{primary.replace('_', ' ')}**")
    st.write(f"Bot threshold: **{bundle['thresholds'][primary]:.0%}**")
    st.write(f"Trained: {bundle['trained_at'][:10]} on {bundle['training_sessions']:,} sessions")

if upload is not None:
    data, name, source_label = upload.getvalue(), upload.name, "uploaded file"
else:
    data, name, source_label = SAMPLE.read_bytes(), SAMPLE.name, "SYNTHETIC sample data"

try:
    scored, clean_report, load_report = analyse(data, name)
except DataValidationError as error:
    st.error(f"This file cannot be used: {error}")
    st.stop()

if scored.empty:
    st.warning("No valid sessions were found in this file.")
    st.stop()

summary = summarise(scored)
st.subheader(f"Overview: {source_label}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sessions", f"{summary['sessions']:,}")
c2.metric("Bots", summary["verdicts"]["Bot"])
c3.metric("Suspicious", summary["verdicts"]["Suspicious"])
c4.metric("High risk", summary["risks"]["High"])
c5.metric("Requests analysed", f"{clean_report.rows_out:,}")

if clean_report.dropped or load_report.columns_dropped:
    with st.expander("Data quality notes"):
        for reason, count in clean_report.dropped.items():
            st.write(f"- {count} rows dropped: {reason}")
        if load_report.columns_dropped:
            st.write(f"- Ignored columns: {', '.join(load_report.columns_dropped)}")
        for note in clean_report.notes:
            st.write(f"- {note}")

tab_alerts, tab_charts, tab_model = st.tabs(["Alerts", "Charts", "Model performance"])

with tab_alerts:
    left, right = st.columns([1, 1])
    verdicts = left.multiselect("Verdict", ["Bot", "Suspicious", "Human"], default=["Bot", "Suspicious"])
    risks = right.multiselect("Risk", RISK_ORDER, default=RISK_ORDER)
    view = to_export(scored)
    view = view[view["verdict"].isin(verdicts) & view["risk"].isin(risks)]
    st.dataframe(view[["session_key", "verdict", "risk", "p_bot", "n_requests", "requests_per_min",
                       "failed_logins", "start", "user_agent"]],
                 hide_index=True, use_container_width=True)
    st.download_button("Download results (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="bot_detector_results.csv", mime="text/csv")

    st.markdown("#### Investigate a session")
    if view.empty:
        st.info("No sessions match the filters.")
    else:
        key = st.selectbox("Session", view["session_key"].tolist())
        row = scored.set_index("session_key").loc[key]
        a, b, c = st.columns(3)
        a.metric("Verdict", row["verdict"])
        b.metric("Risk", row["risk"])
        c.metric("Bot probability", f"{row['p_bot']:.0%}")
        st.markdown("**Why:**")
        for reason in row["reasons"]:
            st.text(f"• {reason}")
        st.text(f"User-agent: {row['user_agent']}")

        st.markdown("**Was this verdict wrong?** Your correction is saved (session key only) "
                    "and used at the next retraining.")
        f1, f2, f3 = st.columns([1, 1, 2])
        note = f3.text_input("Note (optional)", max_chars=200, key=f"note_{key}")
        if f1.button("Actually human", key=f"h_{key}"):
            record(key, row["verdict"], "human", note)
            st.success("Saved as human.")
        if f2.button("Actually a bot", key=f"b_{key}"):
            record(key, row["verdict"], "bot", note)
            st.success("Saved as bot.")

with tab_charts:
    g1, g2 = st.columns(2)
    counts = scored["verdict"].value_counts().reindex(["Human", "Suspicious", "Bot"], fill_value=0)
    g1.plotly_chart(px.bar(x=counts.index, y=counts.values, color=counts.index,
                           color_discrete_map=VERDICT_COLOURS, labels={"x": "Verdict", "y": "Sessions"},
                           title="Sessions by verdict").update_layout(showlegend=False),
                    use_container_width=True)
    risk_counts = scored["risk"].value_counts().reindex(RISK_ORDER, fill_value=0)
    g2.plotly_chart(px.bar(x=risk_counts.index, y=risk_counts.values, labels={"x": "Risk", "y": "Sessions"},
                           title="Sessions by risk", color_discrete_sequence=["#7a1f2b"]),
                    use_container_width=True)
    plot = scored.assign(gap_cv=scored["gap_cv"].clip(upper=4))
    st.plotly_chart(px.scatter(plot, x="requests_per_min", y="gap_cv", color="verdict", log_x=True,
                               color_discrete_map=VERDICT_COLOURS, hover_data=["session_key", "n_requests"],
                               labels={"requests_per_min": "Requests per minute (log)",
                                       "gap_cv": "Timing irregularity (std/mean of gaps)"},
                               title="Speed vs timing regularity: bots sit fast and/or regular"),
                    use_container_width=True)
    timeline = scored.assign(hour=pd.to_datetime(scored["start"], utc=True).dt.floor("h"))
    per_hour = timeline.groupby(["hour", "verdict"]).size().reset_index(name="sessions")
    st.plotly_chart(px.bar(per_hour, x="hour", y="sessions", color="verdict",
                           color_discrete_map=VERDICT_COLOURS, title="Sessions over time (UTC)"),
                    use_container_width=True)

with tab_model:
    metrics_file = config.REPORTS_DIR / "metrics.json"
    st.caption("Measured on SYNTHETIC data. Shows the pipeline works and how methods compare, "
               "not real-world accuracy.")
    if metrics_file.exists():
        import json
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        names = {"baseline_user_agent_rule": "User-agent rule", "logistic_regression": "Logistic Regression",
                 "random_forest": "Random Forest", "isolation_forest": "Isolation Forest",
                 "engine_bot_verdict": "Engine (Bot)", "engine_bot_or_suspicious": "Engine (Bot or Suspicious)"}
        for test_name, label in [("held_out_test", "Held-out test"), ("stress_test", "Stress test (unseen bot type)")]:
            rows = [{"Approach": names[k], **{m: metrics[test_name][k][m] for m in
                     ("precision", "recall", "f1", "false_positive_rate")}} for k in names]
            st.markdown(f"**{label}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Run `python -m src.evaluate_model` to see metrics here.")
    importance = pd.Series(bundle["feature_importance"]).head(12)[::-1]
    st.plotly_chart(px.bar(x=importance.values, y=importance.index, orientation="h",
                           labels={"x": "Importance", "y": ""}, title="What the Random Forest relies on",
                           color_discrete_sequence=["#7a1f2b"]), use_container_width=True)
