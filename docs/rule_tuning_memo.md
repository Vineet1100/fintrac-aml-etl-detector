# Rule tuning memo: structuring, mule pass-through and account-drain rules

**To:** Fraud & Disputes Team
**From:** Vineet, Fraud & Compliance Analytics
**Data:** 20 synthetic ledgers (seeds 100 to 119), 400,000 clean transactions, 4,000 customers, 681 labelled illicit transactions. Reproduce with `python src/04_rule_sweep.py` (about 1 minute); full results land in `outputs/rule_sweep.csv`.

## Bottom line

The current rules catch 679 of 681 illicit transactions (**99.7% recall**) at **92.1% precision**, alerting on 0.18% of activity (737 alerts). Every one of the 58 false alarms comes from the sudden-large-outflow (account drain) rule. I recommend two threshold changes that take recall to **100%** and precision to **93.0%** with 5 fewer alerts (732), and one design change to the drain rule, which thresholds alone cannot fix.

## Current performance

| Rule | What it looks for | Current settings | False alarms | Missed |
|---|---|---|---:|---:|
| **Split cash deposits** (structuring) | Cash broken up to stay under the $10,000 CTR / LCTR reporting line, an offence in itself under 31 USC 5324 | 3+ deposits of $8,000 to $9,999.99 within 72 hours | 0 | 0 |
| **Money passed straight through** (money mule) | Accounts used as relays to hide where funds came from | Outflow within 2 hours that moves ≥90% of a deposit of ≥$5,000 | 0 | 0 |
| **Sudden large outflow** (account drain) | Scams and financial abuse of older or quiet customers | Outflow ≥$10,000 that is ≥4 standard deviations above the customer's prior 30-day average, given ≥5 past transactions | 58 | 2 |

*Precision* is the share of alerts that were truly suspicious (the inverse of the false-alarm rate). *Recall* is the share of truly suspicious transactions that were caught.

## What's going wrong

**Misses (2).** Both are large drains ($34,184 and $65,271) from customers with only 3 transactions in the prior 30 days. The rule needs 5 to compute a Z-score, so it never scored them. Quiet accounts are exactly the profile of many elderly customers, so this gap matters more than its size suggests.

**False alarms (58).** All 58 are legitimate large wires (home and car purchases, $15,071 to $44,875). Their unusualness scores (Z-scores, the number of standard deviations above the customer's normal spending) run from 16.8 to 248.8 with a median of 81.6, far above any reasonable cutoff. Raising the Z-score threshold from 4 to 10 removes zero false alarms. Amount and Z-score simply cannot tell a down payment from a drain.

## Threshold sweep (one parameter changed at a time)

| Change | Alerts | Precision | Recall | Verdict |
|---|---:|---:|---:|---|
| Baseline | 737 | 92.1% | 99.7% | |
| Past transactions needed to judge normal spending, 5 → **3** | 740 | 92.0% | **100%** | **Adopt.** Recovers both misses for 1 extra alert |
| Smallest outflow considered by the drain rule, $10k → **$20k** | 730 | **93.0%** | 99.7% | **Adopt with a tier** (see caveat) |
| How unusual an outflow must be, 4 → 10 standard deviations | 737 | 92.1% | 99.7% | No effect; the cutoff isn't doing the work |
| Deposits needed for a structuring alert, 3 → 2 | 769 | 88.3% | 99.7% | Reject: +32 false alarms |
| Deposits needed for a structuring alert, 3 → 4 | 638 | 90.9% | 85.2% | Reject: misses 101 deposits |
| Structuring time window, 72h → 24h | 567 | 89.8% | 74.7% | Reject: rings spread over 2 days slip through |
| Maximum time from money in to money out, 2h → 30 min | 625 | 90.7% | 83.3% | Reject: misses 114 mule legs |
| Share of the deposit that must leave, 90% → 95% | 681 | 91.5% | 91.5% | Reject: misses 58 mule legs |
| Smallest outflow considered by the drain rule, $10k → $5k | 833 | 81.5% | 99.7% | Reject: +96 false alarms |

**Combined recommendation** (history 3, drain minimum $20k): **732 alerts, 93.0% precision, 100% recall.**

**Caveat on the $20k floor.** The synthetic drains all start at $20,000, so this sweep cannot show what the higher floor would miss in real data. I would route $10k to $20k drains to a lower-priority review queue rather than drop them, then measure how many convert to SARs before raising the floor outright.

## Recommendations

1. **Lower prior-history requirement to 3 transactions.** Closes the only recall gap for +1 alert.
2. **Tier the drain rule:** $20k+ goes to the priority queue, $10k to $20k goes to a secondary queue.
3. **Add a non-amount signal to the drain rule.** Candidates: first payment to a new beneficiary, a channel the customer has never used, a recent phone, email or address change, and customer age from KYC. This is the only way to cut the 51 to 58 down-payment false alarms.
4. **Leave structuring and mule thresholds alone.** Every tightening tested cost 8 to 25 points of recall.

## Limits and next steps

These numbers come from synthetic data generated alongside the rules, so they show the rules behave as designed, not how they would perform on a real portfolio. Before any change goes live, I would (a) run above-the-line and below-the-line testing on production alerts, (b) track the alert-to-SAR conversion rate per rule as the real measure of precision, and (c) backtest on a public labelled benchmark such as IBM's AMLworld data, which would also need new fan-in and fan-out rules for the network typologies it contains.
