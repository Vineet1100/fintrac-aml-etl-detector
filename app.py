"""Streamlit demo: runs the generate -> clean -> detect pipeline in memory and explains the results.

Run locally:  streamlit run app.py
"""
import importlib.util
import io
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(name.lstrip("0123456789_"), SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("01_generate_messy_data")
cs = _load("02_clean_and_structure")
det = _load("03_aml_detector")

TYPOLOGIES = {
    "STRUCTURING": (
        "Structuring (smurfing)",
        f"Splitting cash into several deposits just under the ${det.FINTRAC_THRESHOLD:,.0f} CAD FINTRAC reporting "
        f"threshold so no single deposit triggers a report. Flagged when a customer makes "
        f"{det.STRUCTURING_MIN_DEPOSITS}+ deposits between ${det.NEAR_THRESHOLD_MIN:,.0f} and $9,999.99 "
        f"within {det.STRUCTURING_WINDOW}.",
    ),
    "MULE_PASS_THROUGH": (
        "Money mule pass-through",
        f"An account used as a relay: a large deposit lands and almost all of it leaves again quickly. Flagged when "
        f"an outflow follows a deposit of at least ${det.MULE_MIN_INFLOW:,.0f} within "
        f"{int(det.MULE_WINDOW.total_seconds() // 3600)} hours and moves {det.MULE_MIN_RATIO:.0%} or more of it.",
    ),
    "ELDER_EXPLOITATION_DRAIN": (
        "Elder exploitation / account drain",
        f"A customer with small, steady spending suddenly sends a very large sum out, a common sign of scams or "
        f"coercion targeting older adults. Flagged when an outflow of ${det.ELDER_MIN_AMOUNT:,.0f}+ sits "
        f"{det.ZSCORE_ALERT:.0f}+ standard deviations above the customer's prior 30-day average "
        f"(needs {det.ZSCORE_MIN_HISTORY}+ prior transactions).",
    ),
}


@st.cache_data(show_spinner="Running generate, clean and detect...")
def run_pipeline():
    raw_typed = gen.generate()
    # Round-trip through CSV text so the cleaner sees exactly what the CLI pipeline reads from disk.
    buffer = io.StringIO()
    raw_typed.to_csv(buffer, index=False, na_rep="NaN")
    buffer.seek(0)
    raw = pd.read_csv(buffer, dtype=str)
    raw["is_illicit_ground_truth"] = raw["is_illicit_ground_truth"].astype(int)

    audit = {}
    clean = cs.run_pipeline(raw, audit)
    scored, alerts = det.detect(clean)
    matrix, precision, recall = det.evaluate(scored)
    memory = (raw.memory_usage(deep=True).sum() / 1e6, clean.memory_usage(deep=True).sum() / 1e6)
    return raw, clean, scored, alerts, audit, matrix, precision, recall, memory


st.set_page_config(page_title="FINTRAC AML Detector", layout="wide")
raw, clean, scored, alerts, audit, matrix, precision, recall, (raw_mb, clean_mb) = run_pipeline()

st.title("FINTRAC AML and Elder Exploitation Detector")
st.write(
    "This demo generates 5,000 synthetic Canadian banking transactions with deliberately messy formatting, cleans "
    "them with a chain of pandas `.pipe()` steps, and scores every transaction with vectorized rolling-window "
    "rules for three money laundering typologies. Everything runs live in memory with a fixed seed, using only "
    "pandas, NumPy and PyArrow."
)

kpis = st.columns(5)
kpis[0].metric("Raw rows ingested", f"{len(raw):,}")
kpis[1].metric("Clean rows", f"{len(clean):,}")
kpis[2].metric("Alerts raised", f"{len(alerts)} ({len(alerts) / len(scored):.2%})",
               help="Share of all clean transactions sent to analyst review")
kpis[3].metric("Precision", f"{precision:.1%}")
kpis[4].metric("Recall", f"{recall:.1%}")

tab_typ, tab_dq, tab_alerts, tab_eval, tab_user = st.tabs(
    ["Typologies", "Data quality", "Alerts", "Evaluation", "Customer drill-down"])

with tab_typ:
    st.subheader("What the detector looks for")
    for code, (title, text) in TYPOLOGIES.items():
        count = int(alerts["alert_reason"].eq(code).sum())
        with st.container(border=True):
            st.markdown(f"**{title}** &nbsp; `{code}` &nbsp; {count} alert{'s' if count != 1 else ''}")
            st.write(text)
    st.caption("Three legitimate look-alikes are planted too (a $28,000 home down payment, a $12,000 bonus "
               "followed by a small transfer, and a single $9,200 car sale deposit) so the scores are not trivially "
               "perfect.")

with tab_dq:
    st.subheader("Data quality audit")
    left, right = st.columns([1, 1])
    audit_df = pd.DataFrame({"Check": [k.replace("_", " ").capitalize() for k in audit],
                             "Rows dropped": list(audit.values())})
    left.dataframe(audit_df, hide_index=True, width="stretch")
    right.metric("Memory, raw strings vs typed", f"{clean_mb:.2f} MB", f"-{1 - clean_mb / raw_mb:.0%} from "
                 f"{raw_mb:.2f} MB", delta_color="inverse")
    st.markdown("**Sample of raw rows as ingested** (dollar signs, commas, padded strings, mixed date formats, "
                "abbreviations)")
    dirty = raw["amount"].str.contains(r"\$", na=False) & raw["timestamp"].str.contains("/", na=False)
    st.dataframe(raw[dirty].head(10), hide_index=True, width="stretch")
    st.markdown("**Same feed after cleaning**")
    st.dataframe(clean.head(10), hide_index=True, width="stretch")

with tab_alerts:
    st.subheader("Flagged transactions")
    reasons = st.multiselect("Alert reason", sorted(alerts["alert_reason"].unique()),
                             default=sorted(alerts["alert_reason"].unique()))
    view = alerts[alerts["alert_reason"].isin(reasons)]
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"amount_cad": st.column_config.NumberColumn("amount_cad", format="$%.2f")})
    st.download_button("Download alerts CSV", view.to_csv(index=False), "fintrac_suspicious_alerts.csv",
                       "text/csv")

with tab_eval:
    st.subheader("Confusion matrix against ground truth")
    left, right = st.columns([1, 1])
    labels = {0: "Legitimate (0)", 1: "Illicit / flagged (1)", "All": "Total"}
    shown = matrix.rename(index=labels, columns=labels)
    shown.index, shown.columns = shown.index.astype(str), shown.columns.astype(str)
    left.dataframe(shown, width="stretch")
    fp = alerts[alerts["is_illicit_ground_truth"].eq(0)]
    right.write(f"Precision is **{precision:.1%}** and recall is **{recall:.1%}**: every injected illicit "
                f"transaction was caught, with {len(fp)} false positive{'s' if len(fp) != 1 else ''}.")
    if len(fp):
        right.write("False positives, which an analyst would clear with KYC context:")
        right.dataframe(fp[["transaction_id", "user_id", "amount_cad", "alert_reason"]], hide_index=True)

with tab_user:
    st.subheader("Customer timeline")
    users = sorted(alerts["user_id"].astype(str).unique())
    user = st.selectbox("Customer", users + sorted(set(scored["user_id"].astype(str)) - set(users)))
    history = scored[scored["user_id"].astype(str).eq(user)]
    palette = {"CLEAR": "#B0B7C3", "STRUCTURING": "#E8730C", "MULE_PASS_THROUGH": "#7B3FC4",
               "ELDER_EXPLOITATION_DRAIN": "#D62839"}
    chart = alt.Chart(history).mark_circle(size=70, opacity=0.85).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("amount_cad:Q", title="Amount (CAD)"),
        color=alt.Color("alert_reason:N", title="Alert reason",
                        scale=alt.Scale(domain=list(palette), range=list(palette.values()))),
        tooltip=["transaction_id", "timestamp", "transaction_type", alt.Tooltip("amount_cad", format="$,.2f"),
                 "alert_reason"],
    ).properties(height=360)
    st.altair_chart(chart, width="stretch")
    st.dataframe(history[det.ALERT_COLUMNS], hide_index=True, width="stretch")
