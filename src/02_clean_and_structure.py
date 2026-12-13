"""Clean the raw banking log with a chain of .pipe() steps and export typed Parquet.

Input:  data/raw_transactions.csv
Output: data/clean_transactions.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_transactions.csv"
CLEAN_PATH = ROOT / "data" / "clean_transactions.parquet"

USD_TO_CAD = 1.38
TYPE_MAP = {"dep": "deposit", "wire_out": "withdrawal", "xfer": "transfer"}
TEXT_COLUMNS = ["user_id", "transaction_type", "currency", "channel"]
CATEGORY_COLUMNS = ["user_id", "transaction_type", "currency", "channel"]
AMOUNT_JUNK = r"[\$,\s]"


def _log(audit, step, before, after):
    if audit is not None:
        audit[step] = before - after


def standardize_text_columns(df, audit=None):
    """Drop rows without a user, normalize casing/whitespace, expand abbreviations, impute CAD."""
    n = len(df)
    out = df.copy()
    for col in TEXT_COLUMNS:
        out[col] = out[col].str.strip()
    out = out[out["user_id"].fillna("").ne("")].copy()
    out["user_id"] = out["user_id"].str.upper()
    out["transaction_type"] = out["transaction_type"].str.lower().replace(TYPE_MAP)
    out["currency"] = out["currency"].str.upper().fillna("CAD")
    out["channel"] = out["channel"].str.lower()
    _log(audit, "missing_user_id", n, len(out))
    return out


def parse_and_normalize_amounts(df, audit=None):
    """Strip $, commas and whitespace, coerce to numeric, keep positive amounts, convert USD to CAD."""
    n = len(df)
    out = df.copy()
    out["amount"] = pd.to_numeric(out["amount"].str.replace(AMOUNT_JUNK, "", regex=True),
                                  errors="coerce").astype("float64")
    out = out[out["amount"] > 0].copy()
    out["amount_cad"] = np.where(out["currency"].eq("USD"), out["amount"] * USD_TO_CAD, out["amount"]).round(2)
    _log(audit, "non_positive_or_unparseable_amount", n, len(out))
    return out


def parse_dates_and_deduplicate(df, audit=None):
    """Parse mixed ISO / US timestamps, drop invalid dates and exact webhook retries, sort per user."""
    n = len(df)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], format="mixed", errors="coerce")
    out = out.dropna(subset=["timestamp"])
    _log(audit, "invalid_timestamp", n, len(out))
    n = len(out)
    out = out.drop_duplicates()
    _log(audit, "duplicate_webhook_retries", n, len(out))
    return out.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)


def enforce_dtypes(df, audit=None):
    """Cast low-cardinality strings to category and the label flag to int8."""
    out = df.astype({c: "category" for c in CATEGORY_COLUMNS})
    out["transaction_id"] = out["transaction_id"].astype("string")
    out["is_illicit_ground_truth"] = out["is_illicit_ground_truth"].astype("int8")
    return out


def run_pipeline(raw, audit=None):
    return (raw
            .pipe(standardize_text_columns, audit)
            .pipe(parse_and_normalize_amounts, audit)
            .pipe(parse_dates_and_deduplicate, audit)
            .pipe(enforce_dtypes, audit))


def print_audit(raw, clean, audit):
    raw_mb = raw.memory_usage(deep=True).sum() / 1e6
    clean_mb = clean.memory_usage(deep=True).sum() / 1e6
    print("=" * 60)
    print("DATA QUALITY AUDIT")
    print("=" * 60)
    print(f"{'Raw rows ingested':<38}{len(raw):>8,}")
    for step, dropped in audit.items():
        print(f"{'  - ' + step.replace('_', ' '):<38}{dropped:>8,}")
    print(f"{'Clean rows exported':<38}{len(clean):>8,}")
    print(f"{'Memory, raw strings vs typed':<38}{raw_mb:>5.2f} MB -> {clean_mb:.2f} MB ({1 - clean_mb / raw_mb:.0%} saved)")
    print("=" * 60)


def main():
    raw = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=True)
    raw["is_illicit_ground_truth"] = raw["is_illicit_ground_truth"].astype(int)
    audit = {}
    clean = run_pipeline(raw, audit)
    print_audit(raw, clean, audit)
    clean.to_parquet(CLEAN_PATH, engine="pyarrow", index=False)
    print(f"Wrote {CLEAN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
