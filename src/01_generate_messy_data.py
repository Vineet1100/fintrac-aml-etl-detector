"""Generate a deliberately messy synthetic banking log with injected AML typologies.

Output: data/raw_transactions.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_transactions.csv"

N_TRANSACTIONS = 5_000
N_DUPLICATE_RETRIES = 50
START = pd.Timestamp("2026-01-01")
N_DAYS = 60
USERS = [f"USER_{i:03d}" for i in range(1, 51)]
ELDER_USER, STRUCT_USER, MULE_USER = "USER_042", "USER_007", "USER_019"
COLUMNS = ["user_id", "timestamp", "transaction_type", "amount", "currency", "channel", "is_illicit_ground_truth"]


def _rows(user, offsets, types, amounts, channel, illicit):
    """Build a frame of hand-placed transactions for one user (offsets are pd.Timedelta-like)."""
    n = len(amounts)
    return pd.DataFrame({
        "user_id": user,
        "timestamp": START + pd.to_timedelta(offsets),
        "transaction_type": types,
        "amount": np.round(amounts, 2),
        "currency": "CAD",
        "channel": channel,
        "is_illicit_ground_truth": np.full(n, illicit),
    })


def build_injected():
    """Ground-truth illicit patterns plus a few legitimate high-value decoys."""
    struct = _rows(STRUCT_USER, ["20 days 10:15:00", "20 days 18:40:00", "21 days 16:05:00"], "deposit",
                   np.random.uniform(8_800, 9_850, 3), "branch", 1)

    base_days = np.sort(np.random.uniform(5, 50, 15))
    elder_base = _rows(ELDER_USER, pd.to_timedelta(base_days, unit="D").round("s"),
                       np.random.choice(["deposit", "withdrawal"], 15, p=[0.4, 0.6]),
                       np.random.uniform(60, 220, 15), "branch", 0)
    elder_drain = _rows(ELDER_USER, ["52 days 14:30:00"], "wire_out", [42_000.00], "wire", 1)

    mule = _rows(MULE_USER, ["33 days 09:05:00", "33 days 10:32:00"], ["deposit", "wire_out"],
                 [15_000.00, 14_600.00], "wire", 1)

    # Legitimate decoys so the evaluation is not trivially perfect.
    decoys = pd.concat([
        _rows("USER_023", ["40 days 11:00:00"], "wire_out", [28_000.00], "wire", 0),        # home down payment
        _rows("USER_011", ["25 days 09:00:00", "25 days 09:45:00"], ["deposit", "transfer"],
              [12_000.00, 3_000.00], "online", 0),                                       # bonus, partial transfer
        _rows("USER_030", ["15 days 13:20:00"], "deposit", [9_200.00], "branch", 0),         # one-off car sale
    ])
    return pd.concat([struct, elder_base, elder_drain, mule, decoys], ignore_index=True)


def corrupt(df):
    """Turn clean typed values into the kind of strings a real ingestion feed delivers."""
    n = len(df)
    out = df.copy()

    amt = out["amount"].map("{:.2f}".format)
    dirty = np.random.rand(n) < 0.20
    pad_l = pd.Series(np.random.choice(["", " ", "  "], n), index=out.index)
    pad_r = pd.Series(np.random.choice(["", " ", "  "], n), index=out.index)
    amt[dirty] = pad_l[dirty] + "$" + out.loc[dirty, "amount"].map("{:,.2f}".format) + pad_r[dirty]
    out["amount"] = amt

    us = np.random.rand(n) < 0.35
    out["timestamp"] = np.where(us, out["timestamp"].dt.strftime("%m/%d/%Y %I:%M %p"),
                                out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"))

    variants = {
        "deposit": ["deposit", "DEPOSIT", " Deposit ", "dep", "DEP "],
        "withdrawal": ["withdrawal", "Withdrawal ", "WITHDRAWAL"],
        "transfer": ["transfer", " Transfer", "xfer", "XFER"],
        "wire_out": ["wire_out", "WIRE_OUT", " Wire_Out "],
    }
    pick = np.random.randint(0, 5, n)
    out["transaction_type"] = [variants[t][k % len(variants[t])] for t, k in zip(out["transaction_type"], pick)]
    # Ordinary withdrawals sometimes arrive coded as wire_out too.
    recode = out["transaction_type"].eq("withdrawal") & (np.random.rand(n) < 0.15)
    out.loc[recode, "transaction_type"] = "wire_out"

    cur = out["currency"].copy()
    cad = cur.eq("CAD")
    cur[cad] = np.random.choice(["CAD", "cad", " cad ", "Cad"], cad.sum())
    cur[~cad] = np.random.choice(["USD", "usd", " USD"], (~cad).sum())
    cur[cad & (np.random.rand(n) < 0.08)] = np.nan
    out["currency"] = cur

    out["channel"] = np.where(np.random.rand(n) < 0.3, out["channel"].str.upper() + " ", out["channel"])
    out["user_id"] = np.where(np.random.rand(n) < 0.1, " " + out["user_id"].str.lower(), out["user_id"])
    return out


def corrupt_rows(start_id):
    """10 rows that must be rejected: missing user_id, invalid dates, negative amounts."""
    rows = pd.DataFrame({
        "user_id": [np.nan] * 4 + ["USER_013", "USER_027", "USER_036", "USER_004", "USER_045", "USER_018"],
        "timestamp": ["2026-01-12 10:00:00", "01/20/2026 03:15 PM", "2026-02-02 08:30:00", "2026-02-14 19:45:00",
                      "2026-13-45 25:61:00", "not_a_date", "", "2026-01-30 12:00:00", "2026-02-08 09:10:00",
                      "02/19/2026 11:05 AM"],
        "transaction_type": ["deposit", "xfer", "withdrawal", "dep", "deposit", "wire_out", "deposit",
                             "withdrawal", "transfer", "deposit"],
        "amount": ["120.00", " $540.00", "88.10", "2,300.00", "410.00", "975.50", "60.00",
                   "-450.00", " -$1,200.00 ", "-75.25"],
        "currency": "CAD",
        "channel": "online",
        "is_illicit_ground_truth": 0,
    })
    rows.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(start_id, start_id + len(rows))])
    return rows


def generate():
    """Return the messy raw log (genuine rows + webhook retries + corrupt rows), shuffled."""
    np.random.seed(42)
    injected = build_injected()

    n_base = N_TRANSACTIONS - len(injected)
    n_pool = n_base + 500
    users = [u for u in USERS if u != ELDER_USER]
    pool = pd.DataFrame({
        "user_id": np.random.choice(users, n_pool),
        "timestamp": START + pd.to_timedelta(np.random.randint(0, N_DAYS * 86_400, n_pool), unit="s"),
        "transaction_type": np.random.choice(["deposit", "withdrawal", "transfer"], n_pool, p=[0.45, 0.35, 0.20]),
        "amount": np.round(np.clip(np.random.lognormal(np.log(250), 0.9, n_pool), 5, 7_000), 2),
        "currency": np.random.choice(["CAD", "USD"], n_pool, p=[0.9, 0.1]),
        "channel": np.random.choice(["online", "mobile", "branch", "atm"], n_pool),
        "is_illicit_ground_truth": 0,
    })
    # 6h quiet zone around hand-placed events keeps sequence-based features unambiguous.
    pairs = pool.reset_index().merge(injected[["user_id", "timestamp"]], on="user_id", suffixes=("", "_inj"))
    clash = pairs.loc[(pairs["timestamp"] - pairs["timestamp_inj"]).abs() <= pd.Timedelta("6h"), "index"]
    baseline = pool.drop(index=clash.unique()).head(n_base)

    clean = pd.concat([baseline, injected], ignore_index=True).sort_values("timestamp", ignore_index=True)
    clean.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(1, len(clean) + 1)])

    raw = corrupt(clean)
    retries = raw.sample(N_DUPLICATE_RETRIES, random_state=42)
    raw = pd.concat([raw, retries, corrupt_rows(len(clean) + 1)], ignore_index=True)
    return raw.sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    raw = generate()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_PATH, index=False, na_rep="NaN")
    print(f"Wrote {len(raw):,} raw rows ({N_TRANSACTIONS:,} genuine, {N_DUPLICATE_RETRIES} webhook retries, "
          f"10 corrupt) to {RAW_PATH.relative_to(ROOT)}")
    print(f"Ground-truth illicit transactions: {int(raw.drop_duplicates()['is_illicit_ground_truth'].sum())}")


if __name__ == "__main__":
    main()
