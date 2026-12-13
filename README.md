# fintrac-aml-etl-detector

An end-to-end Anti-Money Laundering (AML) and elder financial exploitation pipeline built with **pandas, NumPy and PyArrow only**. It ingests a deliberately messy banking log, cleans it through modular `df.pipe()` steps into typed Parquet, and flags suspicious behaviour with fully vectorized rolling-window features. On a 5,000-transaction synthetic ledger it catches **all 6 ground-truth illicit transactions (100% recall)** at **85.7% precision**, sending only **0.14%** of activity to analyst review.

## Why FINTRAC

In Canada, reporting entities must file a [Large Cash Transaction Report](https://fintrac-canafe.canada.ca/guidance-directives/transaction-operation/lctr-doie/lctr-doie-eng) with FINTRAC for cash receipts of **$10,000 CAD or more** (including multiple amounts totalling $10,000+ within 24 hours under the [24-hour rule](https://fintrac-canafe.canada.ca/guidance-directives/transaction-operation/24hour/1-eng)), and a Suspicious Transaction Report whenever there are reasonable grounds to suspect laundering. Criminals respond by shaping their behaviour around those rules. This project models three of the typologies an AML analyst sees most:

| Typology | Injected scenario | Detection logic |
|---|---|---|
| **Structuring / smurfing** | `USER_007` makes 3 cash deposits of $8,800 to $9,850 within 48h | ≥3 deposits of $8,000 to $9,999.99 inside a rolling **72h** window per user |
| **Elder exploitation / account drain** | `USER_042` has 15 small transactions ($60 to $220), then wires out $42,000 | Outflow ≥ $10,000 with a **30-day behavioural Z-score ≥ 4** (needs ≥5 prior transactions) |
| **Money mule pass-through** | `USER_019` receives $15,000 and wires out $14,600 within 90 minutes | `groupby('user_id').shift(1)`: outflow within **2h** of a deposit ≥ $5,000, moving ≥ **90%** of it |

Three legitimate decoys are also planted (a $28,000 home down payment, a $12,000 bonus followed by a small transfer, a one-off $9,200 car sale deposit) so the evaluation is not trivially perfect.

## Architecture

```
 ┌──────────────────────┐     ┌───────────────────────────────┐     ┌──────────────────────┐     ┌──────────────────────────────┐
 │  Raw CSV (5,060 rows)│     │   Pandas .pipe() Cleaning     │     │  Parquet (5,000 rows)│     │  Vectorized Rolling Detection│
 │  data/raw_           │────▶│  standardize_text_columns     │────▶│  data/clean_         │────▶│  72h structuring velocity    │
 │  transactions.csv    │     │  parse_and_normalize_amounts  │     │  transactions.parquet│     │  30D behavioural Z-score     │
 │                      │     │  parse_dates_and_deduplicate  │     │  category + int8     │     │  2h mule pass-through (shift)│
 │  $ signs, commas,    │     │  enforce_dtypes               │     │  dtypes, pyarrow     │     │  np.select alert reasons     │
 │  mixed dates, dupes  │     │  + data quality audit         │     │                      │     │                              │
 └──────────────────────┘     └───────────────────────────────┘     └──────────────────────┘     └──────────────┬───────────────┘
        01_generate_messy_data.py        02_clean_and_structure.py                                              │ 03_aml_detector.py
                                                                                                                ▼
                                                                              outputs/fintrac_suspicious_alerts.csv + confusion matrix
```

## Quickstart

```bash
git clone https://github.com/Vineet1100/fintrac-aml-etl-detector.git
cd fintrac-aml-etl-detector
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/01_generate_messy_data.py     # writes data/raw_transactions.csv
python src/02_clean_and_structure.py     # prints audit, writes data/clean_transactions.parquet
python src/03_aml_detector.py            # prints alerts + metrics, writes outputs/fintrac_suspicious_alerts.csv
pytest -q                                # 10 unit tests for the cleaning pipeline
```

Everything is seeded (`np.random.seed(42)`), so every run reproduces the numbers below. Steps 02 and 03 together run in about 1 second.

## Live demo app

`app.py` is a Streamlit front end that runs the same generate, clean and detect functions in memory and shows the data quality audit, the alerts table (with CSV download), the confusion matrix with precision and recall, a plain-language explainer for each typology, and a per-customer timeline chart. Streamlit is the only extra dependency, and the pipeline scripts themselves still need only pandas, NumPy and PyArrow.

**Run locally**

```bash
pip install -r requirements.txt
streamlit run app.py        # opens http://localhost:8501
```

**Deploy free on Streamlit Community Cloud**

1. Push this repo to GitHub (public, or private with Streamlit's GitHub access granted).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, click **Create app**, then **Yup, I have an app**.
3. Set repository to this repo, branch `main` and file path `app.py`. Optionally pick a subdomain under **App URL**, such as `fintrac-aml-detector`. Under **Advanced settings** keep Python 3.12 or newer.
4. Click **Deploy**. Streamlit installs `requirements.txt` and the app is live at `https://<subdomain>.streamlit.app` in a few minutes. Every push to `main` redeploys automatically.

The app needs no secrets, API keys or data files, because it regenerates the seeded dataset on startup.

## What the cleaning stage fixes

The generator corrupts the feed the way real payment integrations do: 20% of amounts arrive as strings like `" $9,400.00 "`, 35% of timestamps use `MM/DD/YYYY HH:MM AM/PM` instead of ISO, transaction types come in as `dep`, `wire_out`, `xfer` with random casing, currencies show up as ` cad `, `usd` or `NaN`, and the gateway replays 50 webhooks.

```
============================================================
DATA QUALITY AUDIT
============================================================
Raw rows ingested                        5,060
  - missing user id                          4
  - non positive or unparseable amount       3
  - invalid timestamp                        3
  - duplicate webhook retries               50
Clean rows exported                      5,000
Memory, raw strings vs typed           0.63 MB -> 0.24 MB (62% saved)
============================================================
```

Memory savings depend on the pandas version: 62% on pandas 3.0 (which already stores strings efficiently) and **78% (2.07 MB to 0.45 MB) on pandas 2.2** with object strings. The Parquet file is 57% smaller than the raw CSV (152 KB vs 351 KB).

## Sample output

`python src/03_aml_detector.py`

| transaction_id | user_id | timestamp | type | amount_cad | count_72h | zscore_30d | min_since_prev | alert_reason | ground_truth |
|---|---|---|---|---:|---:|---:|---:|---|:-:|
| TXN_001708 | USER_007 | 2026-01-21 10:15 | deposit | 9,193.27 | 1 | 19.64 | 1880.0 | STRUCTURING | 1 |
| TXN_001741 | USER_007 | 2026-01-21 18:40 | deposit | 9,798.25 | 2 | 5.09 | 505.0 | STRUCTURING | 1 |
| TXN_001821 | USER_007 | 2026-01-22 16:05 | deposit | 9,568.59 | 3 | 3.44 | 1285.0 | STRUCTURING | 1 |
| TXN_002814 | USER_019 | 2026-02-03 09:05 | deposit | 15,000.00 | 0 | 49.15 | 576.5 | MULE_PASS_THROUGH | 1 |
| TXN_002818 | USER_019 | 2026-02-03 10:32 | withdrawal | 14,600.00 | 0 | 6.80 | 87.0 | MULE_PASS_THROUGH | 1 |
| TXN_004394 | USER_042 | 2026-02-22 14:30 | withdrawal | 42,000.00 | 0 | 914.46 | 5700.0 | ELDER_EXPLOITATION_DRAIN | 1 |
| TXN_003394 | USER_023 | 2026-02-10 11:00 | withdrawal | 28,000.00 | 0 | 83.55 | 1408.4 | ELDER_EXPLOITATION_DRAIN | 0 |

```
CONFUSION MATRIX
flagged          0  1   All
ground_truth
0             4993  1  4994
1                0  6     6
All           4993  7  5000

Precision: 85.7%   Recall: 100.0%
Alert rate: 0.14% of transactions sent to review
```

The single false positive is the planted home down payment: a large, out-of-pattern wire looks the same as an account drain on amount and Z-score alone. In production that alert would be resolved with KYC context (age, new payees, recent contact changes), which is exactly the kind of signal to add next. The $12,000 bonus (only 25% moved on) and the lone $9,200 deposit (1 of 3 needed) are correctly cleared.

## Design notes

- **No row loops in detection.** Every feature uses `groupby().rolling()` on a time index, `groupby().shift()`, boolean masks and `np.select`.
- **Whole-cluster structuring flags.** A rolling count only reaches 3 on the third deposit, so the detector back-fills the next trigger time per user and flags every near-threshold deposit in that 72h cluster, not just the last one.
- **No look-ahead in Z-scores.** The 30-day window uses `closed="left"`, so a transaction is never scored against itself.
- **Both legs of a mule hop are flagged.** The outflow is found with `shift(1)`, and the funding deposit with a `shift(-1)` of that flag.
- **Most specific reason wins.** `np.select` checks structuring, then mule pass-through, then the behavioural drain.

## Project structure

```
fintrac-aml-etl-detector/
├── data/                         # generated by script 01 and 02 (git-ignored)
├── outputs/                      # alerts generated by script 03 (git-ignored)
├── src/
│   ├── 01_generate_messy_data.py
│   ├── 02_clean_and_structure.py
│   └── 03_aml_detector.py
├── tests/
│   └── test_cleaning_pipeline.py
├── .streamlit/config.toml        # light theme, usage stats off
├── app.py                        # Streamlit demo
├── .gitignore
├── requirements.txt
└── README.md
```

## Limitations

The data is synthetic and the rules are hand-set thresholds, so the metrics show the pipeline works as designed, not how it would score on a real bank's ledger. The ground truth contains 6 illicit rows, which makes precision and recall coarse. Next steps would be testing on a public benchmark such as IBM's AMLworld synthetic transactions and tuning thresholds against a larger labelled set.
