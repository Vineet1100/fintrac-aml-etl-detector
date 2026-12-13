"""Vectorized AML / elder exploitation typology detection on the clean Parquet log.

Input:  data/clean_transactions.parquet
Output: outputs/fintrac_suspicious_alerts.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "clean_transactions.parquet"
ALERTS_PATH = ROOT / "outputs" / "fintrac_suspicious_alerts.csv"

FINTRAC_THRESHOLD = 10_000.00
NEAR_THRESHOLD_MIN = 8_000.00
STRUCTURING_WINDOW = "72h"
STRUCTURING_MIN_DEPOSITS = 3
ZSCORE_WINDOW = "30D"
ZSCORE_MIN_HISTORY = 5
ZSCORE_ALERT = 4.0
ELDER_MIN_AMOUNT = 10_000.00
MULE_WINDOW = pd.Timedelta("2h")
MULE_MIN_INFLOW = 5_000.00
MULE_MIN_RATIO = 0.90
OUTFLOW_TYPES = ["withdrawal", "transfer"]


def _rolling(df, col, window, how, **kwargs):
    """Per-user time-based rolling aggregate. df must be sorted by (user_id, timestamp), so the
    grouped result comes back in the same row order and can be realigned positionally."""
    r = df.groupby("user_id", observed=True).rolling(window, on="timestamp", **kwargs)[col]
    return pd.Series(getattr(r, how)().to_numpy(), index=df.index)


def add_structuring_features(df):
    """Count near-threshold cash deposits per user in a rolling 72h window, then flag the whole cluster."""
    out = df.copy()
    out["is_near_threshold_deposit"] = (out["transaction_type"].eq("deposit")
                                        & out["amount_cad"].between(NEAR_THRESHOLD_MIN, FINTRAC_THRESHOLD,
                                                                    inclusive="left")).astype("int8")
    out["structuring_count_72h"] = _rolling(out, "is_near_threshold_deposit", STRUCTURING_WINDOW, "sum").astype(int)
    trigger = out["is_near_threshold_deposit"].eq(1) & out["structuring_count_72h"].ge(STRUCTURING_MIN_DEPOSITS)
    # Back-fill the next trigger time so earlier deposits in the same 72h cluster are flagged too.
    next_trigger = out["timestamp"].where(trigger).groupby(out["user_id"], observed=True).bfill()
    out["flag_structuring"] = (out["is_near_threshold_deposit"].eq(1)
                               & (next_trigger - out["timestamp"]).le(pd.Timedelta(STRUCTURING_WINDOW)))
    return out


def add_behavioral_zscore(df):
    """Z-score of each transaction against the user's prior 30 days (needs >= 5 prior transactions)."""
    out = df.copy()
    prior = dict(closed="left")
    mean = _rolling(out, "amount_cad", ZSCORE_WINDOW, "mean", **prior)
    std = _rolling(out, "amount_cad", ZSCORE_WINDOW, "std", **prior)
    count = _rolling(out, "amount_cad", ZSCORE_WINDOW, "count", **prior)
    valid = count.ge(ZSCORE_MIN_HISTORY) & std.gt(0)
    out["rolling_mean_30d"] = mean.round(2)
    out["prior_txn_count_30d"] = count.fillna(0).astype(int)
    out["zscore_30d"] = ((out["amount_cad"] - mean) / std).where(valid).round(2)
    out["flag_elder_drain"] = (out["transaction_type"].isin(OUTFLOW_TYPES)
                               & out["amount_cad"].ge(ELDER_MIN_AMOUNT)
                               & out["zscore_30d"].ge(ZSCORE_ALERT))
    return out


def add_mule_features(df):
    """Outflow within 2h of the user's previous transaction, a deposit of >= $5k, moving >= 90% of it."""
    out = df.copy()
    g = out.groupby("user_id", observed=True)
    prev_type = g["transaction_type"].shift(1)
    prev_amount = g["amount_cad"].shift(1)
    prev_time = g["timestamp"].shift(1)
    out["minutes_since_prev"] = ((out["timestamp"] - prev_time).dt.total_seconds() / 60).round(1)
    mule_out = (out["transaction_type"].isin(OUTFLOW_TYPES)
                & prev_type.eq("deposit")
                & prev_amount.ge(MULE_MIN_INFLOW)
                & out["amount_cad"].ge(MULE_MIN_RATIO * prev_amount)
                & (out["timestamp"] - prev_time).le(MULE_WINDOW))
    # Flag the funding deposit as well: it is the row right before a pass-through outflow.
    mule_in = mule_out.astype("int8").groupby(out["user_id"], observed=True).shift(-1, fill_value=0).eq(1)
    out["flag_mule"] = mule_out | mule_in
    return out


def assign_alert_reason(df):
    """Most specific typology wins: structuring, then mule pass-through, then behavioral drain."""
    out = df.copy()
    out["alert_reason"] = np.select(
        [out["flag_structuring"], out["flag_mule"], out["flag_elder_drain"]],
        ["STRUCTURING", "MULE_PASS_THROUGH", "ELDER_EXPLOITATION_DRAIN"],
        default="CLEAR",
    )
    out["is_flagged"] = out["alert_reason"].ne("CLEAR").astype("int8")
    return out


def evaluate(df):
    matrix = pd.crosstab(df["is_illicit_ground_truth"], df["is_flagged"],
                         rownames=["ground_truth"], colnames=["flagged"], margins=True)
    tp = int(((df["is_flagged"] == 1) & (df["is_illicit_ground_truth"] == 1)).sum())
    fp = int(((df["is_flagged"] == 1) & (df["is_illicit_ground_truth"] == 0)).sum())
    fn = int(((df["is_flagged"] == 0) & (df["is_illicit_ground_truth"] == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return matrix, precision, recall


ALERT_COLUMNS = ["transaction_id", "user_id", "timestamp", "transaction_type", "channel", "amount_cad",
                 "structuring_count_72h", "zscore_30d", "minutes_since_prev", "alert_reason",
                 "is_illicit_ground_truth"]


def detect(clean):
    """Score every transaction and return (scored frame, flagged alerts)."""
    df = (clean
          .sort_values(["user_id", "timestamp"], kind="stable")
          .reset_index(drop=True)
          .pipe(add_structuring_features)
          .pipe(add_behavioral_zscore)
          .pipe(add_mule_features)
          .pipe(assign_alert_reason))
    alerts = df.loc[df["is_flagged"].eq(1), ALERT_COLUMNS].sort_values(["alert_reason", "user_id", "timestamp"])
    return df, alerts


def main():
    df, alerts = detect(pd.read_parquet(CLEAN_PATH))
    ALERTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(ALERTS_PATH, index=False)

    matrix, precision, recall = evaluate(df)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(f"Scanned {len(df):,} transactions across {df['user_id'].nunique()} users\n")
        print("FLAGGED ALERTS")
        print(alerts.to_string(index=False), "\n")
        print("CONFUSION MATRIX")
        print(matrix, "\n")
    print(f"Precision: {precision:.1%}   Recall: {recall:.1%}")
    print(f"Alert rate: {len(alerts) / len(df):.2%} of transactions sent to review")
    print(f"Wrote {len(alerts)} alerts to {ALERTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
