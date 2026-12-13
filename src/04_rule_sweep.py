"""Sweep detection thresholds across many random synthetic ledgers and report precision / recall.

Output: outputs/rule_sweep.csv (one row per rule variant) and a printed summary.
Numbers in docs/rule_tuning_memo.md come from this script.
"""
import importlib.util
import io
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SWEEP_PATH = ROOT / "outputs" / "rule_sweep.csv"
SEEDS = range(100, 120)
LEDGER = dict(n_transactions=20_000, n_users=200, n_structuring=5, n_elder=4, n_mule=5, n_decoys=12)
GRID = {
    "near_threshold_min": [7_000.0, 8_000.0, 9_000.0],
    "structuring_window": ["24h", "48h", "72h", "120h", "168h"],
    "structuring_min_deposits": [2, 3, 4],
    "zscore_alert": [2.0, 3.0, 4.0, 6.0, 10.0],
    "zscore_min_history": [2, 3, 5, 8],
    "elder_min_amount": [5_000.0, 10_000.0, 15_000.0, 20_000.0],
    "mule_window": [pd.Timedelta(m, "min") for m in (30, 60, 120, 240)],
    "mule_min_ratio": [0.80, 0.90, 0.95],
}


def _load(name):
    spec = importlib.util.spec_from_file_location(name.lstrip("0123456789_"), ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen, cs, det = _load("01_generate_messy_data"), _load("02_clean_and_structure"), _load("03_aml_detector")


def build_ledgers():
    """Clean every seed's ledger once; the sweep then only re-runs detection."""
    ledgers = []
    for seed in SEEDS:
        raw = pd.read_csv(io.StringIO(gen.generate(seed=seed, **LEDGER).to_csv(index=False, na_rep="NaN")), dtype=str)
        raw["is_illicit_ground_truth"] = raw["is_illicit_ground_truth"].astype(int)
        ledgers.append(cs.run_pipeline(raw))
    return ledgers


def evaluate_rules(ledgers, rules):
    scored = pd.concat([det.detect(ledger, rules)[0] for ledger in ledgers], ignore_index=True)
    truth, flagged = scored["is_illicit_ground_truth"].eq(1), scored["is_flagged"].eq(1)
    tp, fp, fn = int((truth & flagged).sum()), int((~truth & flagged).sum()), int((truth & ~flagged).sum())
    fp_by_reason = scored.loc[~truth & flagged, "alert_reason"].value_counts().to_dict()
    return dict(tp=tp, fp=fp, fn=fn, alerts=tp + fp,
                precision=round(tp / (tp + fp), 4) if tp + fp else 0.0,
                recall=round(tp / (tp + fn), 4) if tp + fn else 0.0,
                fp_structuring=fp_by_reason.get("STRUCTURING", 0),
                fp_mule=fp_by_reason.get("MULE_PASS_THROUGH", 0),
                fp_elder=fp_by_reason.get("ELDER_EXPLOITATION_DRAIN", 0))


def main():
    ledgers = build_ledgers()
    n_rows = sum(len(x) for x in ledgers)
    rows = [dict(parameter="baseline", value="default", **evaluate_rules(ledgers, det.DEFAULT_RULES))]
    for param, values in GRID.items():
        for value in values:
            rules = replace(det.DEFAULT_RULES, **{param: value})
            shown = f"{int(value.total_seconds() // 60)}min" if isinstance(value, pd.Timedelta) else value
            rows.append(dict(parameter=param, value=shown, **evaluate_rules(ledgers, rules)))
    sweep = pd.DataFrame(rows)
    SWEEP_PATH.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(SWEEP_PATH, index=False)
    print(f"{len(ledgers)} ledgers, {n_rows:,} clean transactions, "
          f"{int(rows[0]['tp'] + rows[0]['fn'])} illicit transactions\n")
    with pd.option_context("display.width", 160, "display.max_rows", 100):
        print(sweep.to_string(index=False))
    print(f"\nWrote {SWEEP_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
