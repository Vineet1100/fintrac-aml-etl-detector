# fintrac-aml-etl-detector

**One $9,800 cash deposit is boring. Three of them in two days, from the same customer, is one of the oldest tricks in money laundering.**

Banks in Canada and the US have to report cash of $10,000 or more, so people who want to stay invisible split their cash into deposits just under the line. This project is my version of the monitoring a bank runs to catch that. It takes a deliberately ugly transaction log (dollar signs in the amounts, three date formats, duplicated webhooks), cleans it into typed Parquet, and flags three patterns an AML analyst sees all the time: structuring, money mule pass-through and sudden account drains that often hit older customers.

On a 5,000 transaction synthetic ledger it catches all 6 planted illicit transactions (100% recall) at 85.7% precision, and sends only 0.14% of activity to an analyst. The one false alarm is a legitimate home down payment, and the write-up below explains why that case is genuinely hard.

## At a glance

| | |
|---|---|
| **Field** | Financial crime compliance (AML), FinTech, data engineering |
| **Language** | Python |
| **Libraries** | pandas, NumPy, PyArrow, Streamlit, pytest |
| **Techniques** | ETL with `df.pipe()`, time-based rolling windows, behavioural Z-scores, rule threshold tuning |
| **Regulation it maps to** | FINTRAC (Canada), Bank Secrecy Act and FinCEN (US) |
| **Data** | Synthetic, seeded and fully reproducible |

## Why the $10,000 line matters (BSA/AML and FINTRAC)

Both countries draw a cash reporting line at $10,000, and both treat dodging it as a red flag:

- **United States (BSA/AML).** Banks file a [Currency Transaction Report](https://www.ecfr.gov/current/title-31/subtitle-B/chapter-X/part-1010/subpart-C/section-1010.311) with FinCEN for cash transactions of more than $10,000, aggregating same-day activity by the same person. Breaking deposits up to stay under that line is **structuring**, a federal crime under [31 USC 5324](https://www.law.cornell.edu/uscode/text/31/5324) even when the money itself is clean. Alerts like the ones this pipeline raises feed the **Suspicious Activity Report** decision: banks file a SAR for suspicious transactions of $5,000 or more where a subject is identified, within 30 days of detection ([FinCEN SAR thresholds](https://www.fincen.gov/resources/sar/sar-thresholds-and-triggers/)).
- **Canada (FINTRAC).** Reporting entities file a [Large Cash Transaction Report](https://fintrac-canafe.canada.ca/guidance-directives/transaction-operation/lctr-doie/lctr-doie-eng) for cash of $10,000 CAD or more, including amounts that add up to $10,000 within 24 hours under the [24-hour rule](https://fintrac-canafe.canada.ca/guidance-directives/transaction-operation/24hour/1-eng), plus a Suspicious Transaction Report when there are reasonable grounds to suspect laundering.

Amounts are normalized to CAD (USD converted at a fixed 1.38), and the near-threshold band ($8,000 to $9,999.99) sits under both lines. The detector models three typologies a transaction monitoring analyst sees constantly:

| Pattern (plain name and alert code) | Injected scenario | Detection logic |
|---|---|---|
| **Split cash deposits** (structuring), `STRUCTURING`: cash broken into deposits just under $10,000 to avoid a report | `USER_007` makes 3 cash deposits of $8,800 to $9,850 within 48h | ≥3 deposits of $8,000 to $9,999.99 inside a rolling **72h** window per user |
| **Sudden large outflow** (account drain), `ELDER_EXPLOITATION_DRAIN`: a quiet account, often an older customer's, suddenly sends out a large sum | `USER_042` has 15 small transactions ($60 to $220), then wires out $42,000 | Outflow ≥ $10,000 with a **30-day behavioural Z-score ≥ 4** (needs ≥5 prior transactions) |
| **Money passed straight through** (money mule), `MULE_PASS_THROUGH`: an account used as a relay that forwards almost everything it receives | `USER_019` receives $15,000 and wires out $14,600 within 90 minutes | `groupby('user_id').shift(1)`: outflow within **2h** of a deposit ≥ $5,000, moving ≥ **90%** of it |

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
python src/04_rule_sweep.py              # optional: threshold sweep behind the tuning memo (~1 min)
pytest -q                                # 13 unit tests (cleaning pipeline + detector)
```

Everything is seeded (`np.random.seed(42)`), so every run reproduces the numbers below. Steps 02 and 03 together run in about 1 second.

## Rule tuning memo

[`docs/rule_tuning_memo.md`](docs/rule_tuning_memo.md) is a one-page analyst memo to a Fraud & Disputes team. It sweeps every threshold across 20 random ledgers (400,000 transactions, 681 illicit) with `src/04_rule_sweep.py` and covers current rule performance, false positive and miss analysis, and recommended changes. Headline: lowering the drain rule's history requirement from 5 to 3 and tiering its floor at $20k moves recall from 99.7% to **100%** and precision from 92.1% to **93.0%**. It also shows that amount and Z-score alone cannot separate legitimate home purchases from account drains.

## Live demo app

`app.py` is an interactive Streamlit app that runs the same generate, clean and detect code in the browser:

- **Generate new ledgers.** Pick a seed, up to 50,000 transactions and 500 customers, and how many structuring rings, mule accounts, elder victims and legitimate look-alikes to plant. Anything other than the spec defaults places every case on random customers at random times, so the detector has to find them.
- **Tune the rules live.** Sliders for every threshold (near-threshold floor, structuring window and count, Z-score cutoff and history, drain minimum, mule window, inflow and share moved). Alerts, precision and recall update instantly, with the change against the default rules.
- **Upload your own CSV.** Any file with `user_id, timestamp, transaction_type, amount` (messy values welcome) goes through the cleaner and detector. Add an `is_illicit_ground_truth` column to get precision and recall.
- **Inspect results.** Alerts table with CSV download, confusion matrix, recall by typology, false positives and missed cases side by side, per-customer timeline chart, and the data quality audit.

Streamlit is the only extra dependency; the pipeline scripts themselves still need only pandas, NumPy and PyArrow.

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
│   ├── 03_aml_detector.py
│   └── 04_rule_sweep.py
├── docs/
│   └── rule_tuning_memo.md
├── tests/
│   ├── test_cleaning_pipeline.py
│   └── test_detector.py
├── .streamlit/config.toml        # light theme, usage stats off
├── app.py                        # Streamlit demo
├── .gitignore
├── requirements.txt
└── README.md
```

## Limitations

The data is synthetic and the rules are hand-set thresholds, so the metrics show the pipeline works as designed, not how it would score on a real bank's ledger. The ground truth contains 6 illicit rows, which makes precision and recall coarse. Next steps would be testing on a public benchmark such as IBM's AMLworld synthetic transactions and tuning thresholds against a larger labelled set.
