"""Interactive Streamlit demo for the BSA/AML and FINTRAC transaction monitoring pipeline.

Visitors can generate fresh synthetic bank data, adjust every detection rule live, or upload their own
transaction CSV and run it through the same cleaning and detection code.

Run locally:  streamlit run app.py
"""
import hashlib
import importlib.util
import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent / "src"
MAX_UPLOAD_ROWS = 200_000
REQUIRED_COLUMNS = ["user_id", "timestamp", "transaction_type", "amount"]

# Plain-language names for the detector's alert codes (the CSV export keeps the codes).
CATEGORY = {
    "STRUCTURING": "Split cash deposits (structuring)",
    "MULE_PASS_THROUGH": "Money passed straight through (money mule)",
    "ELDER_EXPLOITATION_DRAIN": "Sudden large outflow (account drain)",
    "CLEAR": "No alert",
}
COLORS = {"Split cash deposits (structuring)": "#E8730C", "Money passed straight through (money mule)": "#7B3FC4",
          "Sudden large outflow (account drain)": "#D62839", "No alert": "#B0B7C3"}
COLOR_SCALE = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
COLUMN_NAMES = {
    "transaction_id": "Transaction ID", "user_id": "Customer", "timestamp": "Date and time",
    "transaction_type": "Type", "channel": "Channel", "amount": "Amount (as received)", "currency": "Currency",
    "amount_cad": "Amount (CAD)", "structuring_count_72h": "Near-$10k deposits in window",
    "zscore_30d": "Unusualness score", "prior_txn_count_30d": "Past transactions (30 days)",
    "minutes_since_prev": "Minutes since previous transaction", "alert_reason": "Alert category",
    "is_illicit_ground_truth": "Truly suspicious? (label)",
}
AUDIT_NAMES = {
    "missing_user_id": "Missing customer ID",
    "non_positive_or_unparseable_amount": "Amount missing, zero, negative or unreadable",
    "invalid_timestamp": "Date or time unreadable",
    "duplicate_webhook_retries": "Duplicate copies of the same payment",
}
RULE_KEYS = ["r_floor", "r_window", "r_count", "r_z", "r_hist", "r_drain", "r_mule_win", "r_mule_in", "r_mule_share"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name.lstrip("0123456789_"), SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load("01_generate_messy_data")
cs = _load("02_clean_and_structure")
det = _load("03_aml_detector")
GEN_DEFAULTS = dict(seed=42, n_transactions=5_000, n_users=50, n_structuring=1, n_elder=1, n_mule=1, n_decoys=3)


def _clean(raw):
    audit = {}
    clean = cs.run_pipeline(raw, audit)
    memory = (raw.memory_usage(deep=True).sum() / 1e6, clean.memory_usage(deep=True).sum() / 1e6)
    return raw, clean, audit, memory


@st.cache_data(show_spinner="Building and cleaning the dataset...", max_entries=8)
def load_synthetic(params):
    # Round-trip through CSV text so the cleaner sees exactly what the command-line pipeline reads from disk.
    raw = pd.read_csv(io.StringIO(gen.generate(**dict(params)).to_csv(index=False, na_rep="NaN")), dtype=str)
    raw["is_illicit_ground_truth"] = raw["is_illicit_ground_truth"].astype(int)
    return _clean(raw)


@st.cache_data(show_spinner="Cleaning your file...", max_entries=4)
def load_upload(data):
    raw = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    raw.columns = raw.columns.str.strip().str.lower()
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")
    if len(raw) > MAX_UPLOAD_ROWS:
        raise ValueError(f"{len(raw):,} rows; the demo accepts up to {MAX_UPLOAD_ROWS:,}")
    has_labels = "is_illicit_ground_truth" in raw.columns
    raw = pd.DataFrame({
        "transaction_id": raw.get("transaction_id", pd.Series([f"UPL_{i:07d}" for i in range(len(raw))])),
        "user_id": raw["user_id"],
        "timestamp": raw["timestamp"],
        "transaction_type": raw["transaction_type"],
        "amount": raw["amount"],
        "currency": raw.get("currency", pd.Series(np.nan, index=raw.index, dtype=object)),
        "channel": raw.get("channel", pd.Series("unknown", index=raw.index)),
        "is_illicit_ground_truth": pd.to_numeric(raw.get("is_illicit_ground_truth", pd.Series(0, index=raw.index)),
                                                 errors="coerce").fillna(0).clip(0, 1).astype(int),
    })
    return (*_clean(raw), has_labels)


@st.cache_data(show_spinner="Checking every transaction...", max_entries=32)
def score(_clean_df, source_key, rules):
    """Cached on (source_key, rules); the frame itself is skipped from hashing for speed."""
    return det.detect(_clean_df, rules)


def readable(df):
    """Plain-language column names and alert categories for display."""
    out = df.copy()
    if "alert_reason" in out:
        out["alert_reason"] = out["alert_reason"].map(CATEGORY)
    return out.rename(columns=COLUMN_NAMES)


def catch_rate_by_category(scored):
    """Share of planted cases caught, per category. A case's labelled rows reveal its type: deposits only means
    structuring, an outflow only means an account drain, both means a money mule."""
    illicit = scored[scored["is_illicit_ground_truth"].eq(1)]
    kinds = illicit.groupby("user_id", observed=True)["transaction_type"].agg(
        lambda t: CATEGORY["MULE_PASS_THROUGH"] if t.eq("deposit").any() and t.ne("deposit").any()
        else CATEGORY["STRUCTURING"] if t.eq("deposit").all() else CATEGORY["ELDER_EXPLOITATION_DRAIN"])
    return (illicit.assign(category=illicit["user_id"].map(kinds))
            .groupby("category").agg(planted=("is_flagged", "size"), caught=("is_flagged", "sum"))
            .assign(catch_rate=lambda d: (d["caught"] / d["planted"]).map("{:.0%}".format)).reset_index()
            .rename(columns={"category": "Alert category", "planted": "Planted", "caught": "Caught",
                             "catch_rate": "Catch rate"}))


def reset_rules():
    for key in RULE_KEYS:
        st.session_state.pop(key, None)


# ---------------------------------------------------------------- sidebar: data
st.set_page_config(page_title="AML Transaction Monitoring Detector", layout="wide")
st.sidebar.title("Controls")
source = st.sidebar.radio("Step 1. Choose the data", ["Generate sample bank data", "Upload my own file"],
                          help="Sample data is synthetic and comes with answer labels, so accuracy can be measured.")

if source == "Generate sample bank data":
    st.session_state.setdefault("gen", GEN_DEFAULTS.copy())
    g = st.session_state["gen"]
    with st.sidebar.form("generator"):
        st.markdown("**Build a sample dataset**")
        seed = st.number_input("Dataset number (random seed)", 0, 999_999, g["seed"],
                               help="The same number always produces the same data. Change it for a new dataset.")
        n_tx = st.slider("Number of transactions", 1_000, 50_000, g["n_transactions"], 1_000)
        n_users = st.slider("Number of customers", 30, 500, g["n_users"], 10)
        st.caption("Suspicious cases to plant in the data:")
        c1, c2 = st.columns(2)
        n_s = c1.number_input("Structuring", 0, 15, g["n_structuring"],
                              help="Customers who split cash into several deposits just under $10,000.")
        n_m = c2.number_input("Money mule", 0, 15, g["n_mule"],
                              help="Accounts that receive a large deposit and send almost all of it out quickly.")
        n_e = c1.number_input("Account drain", 0, 15, g["n_elder"],
                              help="Quiet accounts, often of older customers, that suddenly send out a large sum.")
        n_d = c2.number_input("Innocent look-alikes", 0, 30, g["n_decoys"],
                              help="Legitimate customers whose activity resembles a case, such as a house down "
                                   "payment. They test whether the rules raise false alarms.")
        submitted = st.form_submit_button("Build dataset", type="primary", width="stretch")
    if st.sidebar.button("New random dataset", width="stretch", help="Random seed and a random number of each case."):
        rng = np.random.default_rng()
        st.session_state["gen"] = dict(seed=int(rng.integers(0, 999_999)), n_transactions=g["n_transactions"],
                                       n_users=g["n_users"], n_structuring=int(rng.integers(1, 6)),
                                       n_elder=int(rng.integers(1, 5)), n_mule=int(rng.integers(1, 6)),
                                       n_decoys=int(rng.integers(2, 12)))
        st.rerun()
    if st.sidebar.button("Original dataset", width="stretch", help="The documented 5,000-transaction example."):
        st.session_state["gen"] = GEN_DEFAULTS.copy()
        st.rerun()
    if submitted:
        if n_s + n_e + n_m + n_d > n_users:
            st.sidebar.error("There are more planted cases than customers. Add customers or remove cases.")
        else:
            st.session_state["gen"] = dict(seed=int(seed), n_transactions=n_tx, n_users=n_users,
                                           n_structuring=int(n_s), n_elder=int(n_e), n_mule=int(n_m),
                                           n_decoys=int(n_d))
            st.rerun()
    params = tuple(sorted(st.session_state["gen"].items()))
    raw, clean, audit, (raw_mb, clean_mb) = load_synthetic(params)
    has_labels, source_key = True, str(params)
else:
    st.sidebar.markdown(
        "Required columns: **user_id, timestamp, transaction_type, amount**. Optional: transaction_id, currency, "
        "channel, and is_illicit_ground_truth (1 = suspicious, 0 = legitimate), which unlocks the accuracy "
        "check. Messy formatting is fine; the cleaning step handles it.")
    st.sidebar.download_button("Download an example file", gen.generate(n_transactions=1_000).to_csv(index=False),
                               "sample_raw_transactions.csv", "text/csv", width="stretch")
    upload = st.sidebar.file_uploader("Your transaction file (CSV)", type="csv")
    if upload is None:
        st.title("AML Transaction Monitoring Detector")
        st.info("Upload a CSV in the sidebar to run it through the cleaning and detection steps. Download the "
                "example file to see the expected format, edit it, and upload it back.")
        st.stop()
    data = upload.getvalue()
    try:
        raw, clean, audit, (raw_mb, clean_mb), has_labels = load_upload(data)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        st.error(f"Could not read that file: {exc}.")
        st.stop()
    if clean.empty:
        st.error("No rows were usable after cleaning. Check the user_id, timestamp and amount columns.")
        st.stop()
    source_key = hashlib.sha256(data).hexdigest()

# ---------------------------------------------------------------- sidebar: rules
st.sidebar.markdown("**Step 2. Adjust the detection rules**")
st.sidebar.caption("Results update as soon as you move a slider.")
st.sidebar.button("Reset rules to defaults", on_click=reset_rules, width="stretch")
with st.sidebar.expander("Split cash deposits (structuring)", expanded=True):
    floor = st.slider("Smallest deposit treated as 'just under $10,000' (CAD)", 5_000, 9_900,
                      int(det.NEAR_THRESHOLD_MIN), 100, key="r_floor",
                      help="Deposits from this amount up to $9,999.99 count toward the rule.")
    window = st.slider("Time window (hours)", 12, 168, 72, 12, key="r_window",
                       help="How far back to look when counting near-$10,000 deposits.")
    count = st.slider("Deposits needed to raise an alert", 2, 6, det.STRUCTURING_MIN_DEPOSITS, key="r_count")
with st.sidebar.expander("Sudden large outflow (account drain)", expanded=True):
    drain = st.slider("Smallest outflow considered (CAD)", 2_000, 50_000, int(det.ELDER_MIN_AMOUNT), 1_000,
                      key="r_drain")
    z = st.slider("How unusual it must be (standard deviations)", 2.0, 20.0, det.ZSCORE_ALERT, 0.5, key="r_z",
                  help="How far above the customer's normal 30-day spending the outflow must be. Higher is stricter.")
    hist = st.slider("Past transactions needed to judge 'normal'", 2, 15, det.ZSCORE_MIN_HISTORY, key="r_hist",
                     help="Customers with fewer transactions in the prior 30 days are not scored.")
with st.sidebar.expander("Money passed straight through (money mule)", expanded=True):
    mule_win = st.slider("Maximum time from money in to money out (minutes)", 15, 720, 120, 15, key="r_mule_win")
    mule_in = st.slider("Smallest incoming deposit considered (CAD)", 1_000, 20_000, int(det.MULE_MIN_INFLOW), 500,
                        key="r_mule_in")
    mule_share = st.slider("Share of the deposit that must leave", 0.50, 1.00, det.MULE_MIN_RATIO, 0.01,
                           key="r_mule_share", format="%.2f",
                           help="0.90 means at least 90% of the incoming money is sent back out.")

rules = det.Rules(near_threshold_min=float(floor), structuring_window=f"{window}h", structuring_min_deposits=count,
                  zscore_alert=z, zscore_min_history=hist, elder_min_amount=float(drain),
                  mule_window=pd.Timedelta(minutes=mule_win), mule_min_inflow=float(mule_in),
                  mule_min_ratio=mule_share)
scored, alerts = score(clean, source_key, rules)
matrix, precision, recall = det.evaluate(scored)
tuned = rules != det.DEFAULT_RULES
if tuned:
    base_scored, base_alerts = score(clean, source_key, det.DEFAULT_RULES)
    _, base_precision, base_recall = det.evaluate(base_scored)

# ---------------------------------------------------------------- header
st.title("AML Transaction Monitoring Detector")
st.write(
    "This tool screens bank transactions for three well-documented money laundering and fraud patterns. It "
    "follows the US Bank Secrecy Act (cash over $10,000 must be reported, splitting deposits to avoid that "
    "report is a federal offence, and alerts inform Suspicious Activity Report decisions) and the equivalent "
    "Canadian FINTRAC rules. Build or upload a dataset, adjust the rules in the sidebar, and see how many real "
    "cases are caught and how many false alarms are raised.")
if source == "Generate sample bank data":
    st.caption(f"Current dataset: number {g['seed']}, {g['n_transactions']:,} transactions, {g['n_users']} "
               f"customers, with {g['n_structuring']} structuring, {g['n_mule']} money mule and {g['n_elder']} "
               f"account drain case(s) planted, plus {g['n_decoys']} innocent look-alike(s)."
               + (" This is the original documented example." if g == GEN_DEFAULTS else ""))

kpis = st.columns(5)
kpis[0].metric("Rows received", f"{len(raw):,}", help="Raw records before cleaning, including duplicates and "
               "broken rows.")
kpis[1].metric("Rows after cleaning", f"{len(clean):,}", help="Records that passed every data quality check.")
kpis[2].metric("Alerts raised", f"{len(alerts):,}",
               f"{len(alerts) - len(base_alerts):+,} vs default rules" if tuned else None, delta_color="off",
               help="Transactions sent to an analyst for review.")
if has_labels:
    kpis[3].metric("Precision", f"{precision:.1%}", f"{precision - base_precision:+.1%}" if tuned else None,
                   help="Of all alerts raised, the share that were truly suspicious. Low precision means many "
                        "false alarms.")
    kpis[4].metric("Recall", f"{recall:.1%}", f"{recall - base_recall:+.1%}" if tuned else None,
                   help="Of all truly suspicious transactions, the share the rules caught. Low recall means "
                        "missed cases.")
else:
    kpis[3].metric("Alert rate", f"{len(alerts) / len(scored):.2%}", help="Share of transactions flagged.")
    kpis[4].metric("Customers flagged", f"{alerts['user_id'].nunique():,}")

tab_alerts, tab_eval, tab_user, tab_dq, tab_how = st.tabs(
    ["Alerts to review", "Accuracy check", "Customer history", "Data cleaning report", "How the rules work"])

# ---------------------------------------------------------------- tabs
with tab_alerts:
    st.caption("Every transaction the rules flagged, grouped by the pattern it matched.")
    if alerts.empty:
        st.info("No alerts with the current rules. Loosen a rule in the sidebar.")
    else:
        shown_alerts = readable(alerts)
        counts = shown_alerts["Alert category"].value_counts().rename_axis("category").reset_index(name="alerts")
        st.altair_chart(alt.Chart(counts).mark_bar().encode(
            x=alt.X("alerts:Q", title="Number of alerts", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("category:N", title=None, sort="-x", axis=alt.Axis(labelLimit=320)),
            color=alt.Color("category:N", legend=None, scale=COLOR_SCALE),
        ).properties(height=140), width="stretch")
        options = sorted(shown_alerts["Alert category"].unique())
        view = shown_alerts[shown_alerts["Alert category"].isin(
            st.multiselect("Show alert categories", options, options))]
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"Amount (CAD)": st.column_config.NumberColumn(format="$%.2f")})
        st.download_button("Download these alerts (CSV)", alerts.loc[view.index].to_csv(index=False),
                           "suspicious_activity_alerts.csv", "text/csv")

with tab_eval:
    if not has_labels:
        st.info("Your file has no is_illicit_ground_truth column, so accuracy can't be measured. Add a column "
                "with 1 for suspicious and 0 for legitimate transactions to see it.")
    else:
        st.caption("Compares the rules' decisions with the known answers in the data.")
        left, right = st.columns(2)
        shown = matrix.rename(index={0: "Actually legitimate", 1: "Actually suspicious", "All": "Total"},
                              columns={0: "Not flagged", 1: "Flagged", "All": "Total"})
        shown.index, shown.columns = shown.index.astype(str), shown.columns.astype(str)
        shown.index.name, shown.columns.name = None, None
        left.markdown("**Decisions vs. reality** (confusion matrix)")
        left.dataframe(shown, width="stretch")
        left.caption("Flagged + actually legitimate = false alarm. Not flagged + actually suspicious = missed case.")
        if source == "Generate sample bank data" and scored["is_illicit_ground_truth"].any():
            right.markdown("**Catch rate by category**")
            right.dataframe(catch_rate_by_category(scored), hide_index=True, width="stretch")
        fp = scored[scored["is_illicit_ground_truth"].eq(0) & scored["is_flagged"].eq(1)]
        fn = scored[scored["is_illicit_ground_truth"].eq(1) & scored["is_flagged"].eq(0)]
        cols = ["transaction_id", "user_id", "timestamp", "transaction_type", "amount_cad", "zscore_30d",
                "prior_txn_count_30d", "minutes_since_prev"]
        st.markdown(f"**False alarms ({len(fp)})**: legitimate activity an analyst would have to review and clear.")
        st.dataframe(readable(fp[cols + ["alert_reason"]]), hide_index=True, width="stretch")
        st.markdown(f"**Missed cases ({len(fn)})**: suspicious transactions no rule caught. The unusualness score "
                    "and past-transaction count show which condition was not met.")
        st.dataframe(readable(fn[cols]), hide_index=True, width="stretch")

with tab_user:
    st.caption("Every transaction for one customer over time. Flagged customers are listed first.")
    flagged_users = alerts["user_id"].astype(str).value_counts().index.tolist()
    others = sorted(set(scored["user_id"].astype(str)) - set(flagged_users))
    user = st.selectbox("Customer", flagged_users + others)
    history = readable(scored.loc[scored["user_id"].astype(str).eq(user), det.ALERT_COLUMNS])
    st.altair_chart(alt.Chart(history).mark_point(size=80, filled=True, opacity=0.85).encode(
        x=alt.X("Date and time:T", title=None),
        y=alt.Y("Amount (CAD):Q"),
        color=alt.Color("Alert category:N", scale=COLOR_SCALE),
        shape=alt.Shape("Type:N"),
        tooltip=["Transaction ID", "Date and time", "Type", alt.Tooltip("Amount (CAD)", format="$,.2f"),
                 "Unusualness score", "Alert category"],
    ).properties(height=360).interactive(), width="stretch")
    st.dataframe(history, hide_index=True, width="stretch")

with tab_dq:
    st.caption("Raw bank data arrives messy. These checks run before any rule is applied.")
    left, right = st.columns(2)
    left.markdown("**Rows removed and why**")
    left.dataframe(pd.DataFrame({"Check": [AUDIT_NAMES.get(k, k) for k in audit],
                                 "Rows removed": list(audit.values())}), hide_index=True, width="stretch")
    right.metric("Memory used after cleaning", f"{clean_mb:.2f} MB",
                 f"-{1 - clean_mb / raw_mb:.0%} vs. {raw_mb:.2f} MB raw" if raw_mb else None, delta_color="inverse",
                 help="Storing values as numbers, dates and categories instead of text makes the data smaller.")
    st.markdown("**Before cleaning**: dollar signs, commas, extra spaces, mixed date formats and abbreviations")
    dirty = raw["amount"].astype(str).str.contains(r"[\$,]", na=False)
    st.dataframe(readable(pd.concat([raw[dirty], raw[~dirty]]).head(12)), hide_index=True, width="stretch")
    st.markdown("**After cleaning**: consistent text, numeric amounts converted to CAD, and real dates")
    st.dataframe(readable(clean.head(12)), hide_index=True, width="stretch")

with tab_how:
    st.markdown(
        "**Why $10,000?** In the United States, banks must file a Currency Transaction Report with FinCEN for cash "
        "transactions over $10,000, and deliberately splitting deposits to avoid that report (structuring) is a "
        "federal offence under 31 USC 5324. In Canada, the equivalent is FINTRAC's Large Cash Transaction Report "
        "for $10,000 or more. Alerts from rules like these are the starting point for an analyst's decision on "
        "whether to file a Suspicious Activity Report (US) or Suspicious Transaction Report (Canada).")
    st.caption("All amounts are in CAD; US dollars are converted at a fixed rate of 1.38.")
    explain = {
        CATEGORY["STRUCTURING"]: (
            "Breaking a large amount of cash into several smaller deposits so that none reaches the $10,000 "
            f"reporting line. **Rule:** {rules.structuring_min_deposits} or more deposits between "
            f"${rules.near_threshold_min:,.0f} and $9,999.99 within {rules.structuring_window.rstrip('h')} hours. "
            "Every deposit in the group is flagged, not just the last one."),
        CATEGORY["MULE_PASS_THROUGH"]: (
            "An account used as a relay: money arrives and nearly all of it leaves again quickly, hiding where it "
            f"came from. **Rule:** money sent out within {int(rules.mule_window.total_seconds() // 60)} minutes of "
            f"a deposit of at least ${rules.mule_min_inflow:,.0f}, moving {rules.mule_min_ratio:.0%} or more of "
            "it. Both the incoming deposit and the outgoing payment are flagged."),
        CATEGORY["ELDER_EXPLOITATION_DRAIN"]: (
            "A customer with small, regular spending suddenly sends out a very large sum, a common sign of scams "
            "or financial abuse targeting older adults. **Rule:** an outflow of at least "
            f"${rules.elder_min_amount:,.0f} that is {rules.zscore_alert:g} or more standard deviations above the "
            f"customer's average for the previous 30 days. The customer needs at least {rules.zscore_min_history} "
            "past transactions in that period to establish what is normal."),
    }
    for title, text in explain.items():
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(text)
    st.markdown(
        "**How the data flows:** raw file → standardize text → clean amounts and convert currency → parse dates "
        "and remove duplicate payments → set efficient data types → calculate rolling per-customer measures → "
        "assign each transaction an alert category. All calculations are vectorized with pandas and NumPy, with "
        "no row-by-row loops.")
