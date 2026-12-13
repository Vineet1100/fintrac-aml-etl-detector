import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "02_clean_and_structure.py"
_spec = importlib.util.spec_from_file_location("clean_and_structure", SRC)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def _raw(**overrides):
    row = {"transaction_id": "TXN_000001", "user_id": "USER_001", "timestamp": "2026-01-05 10:00:00",
           "transaction_type": "deposit", "amount": "100.00", "currency": "CAD", "channel": "online",
           "is_illicit_ground_truth": 0}
    row.update(overrides)
    return row


@pytest.mark.parametrize("dirty, expected", [
    (" $9,400.00 ", 9400.00),
    ("$1,234,567.89", 1234567.89),
    ("  250.5", 250.50),
    ("$15,000.00  ", 15000.00),
])
def test_currency_regex_stripping(dirty, expected):
    out = cs.parse_and_normalize_amounts(pd.DataFrame([_raw(amount=dirty)]))
    assert out["amount"].iloc[0] == pytest.approx(expected)


def test_non_positive_and_garbage_amounts_are_dropped():
    df = pd.DataFrame([_raw(amount="-450.00"), _raw(amount=" -$1,200.00 "), _raw(amount="abc"), _raw(amount="0")])
    assert cs.parse_and_normalize_amounts(df).empty


def test_usd_converted_to_cad_at_fixed_rate():
    df = pd.DataFrame([_raw(amount="100.00", currency="USD"), _raw(amount="100.00", currency="CAD")])
    out = cs.parse_and_normalize_amounts(df)
    assert out["amount_cad"].tolist() == pytest.approx([100 * cs.USD_TO_CAD, 100.00])


def test_missing_currency_imputed_to_cad_and_abbreviations_mapped():
    df = pd.DataFrame([_raw(currency=None, transaction_type=" DEP "), _raw(currency=" usd ", transaction_type="xfer"),
                       _raw(transaction_type="WIRE_OUT"), _raw(user_id=None)])
    out = cs.standardize_text_columns(df)
    assert len(out) == 3
    assert out["currency"].tolist() == ["CAD", "USD", "CAD"]
    assert out["transaction_type"].tolist() == ["deposit", "transfer", "withdrawal"]


def test_deduplication_removes_webhook_retries_after_normalization():
    retry = _raw(transaction_id="TXN_000002", timestamp="2026-01-05 10:00:00")
    df = pd.DataFrame([_raw(), retry, retry, _raw(transaction_id="TXN_000003", timestamp="not_a_date")])
    out = cs.parse_dates_and_deduplicate(df)
    assert out["transaction_id"].tolist() == ["TXN_000001", "TXN_000002"]


def test_mixed_timestamp_formats_parse_to_same_instant():
    df = pd.DataFrame([_raw(timestamp="2026-02-03 14:30:00"),
                       _raw(transaction_id="TXN_000002", timestamp="02/03/2026 02:30 PM")])
    out = cs.parse_dates_and_deduplicate(df)
    assert out["timestamp"].nunique() == 1
    assert out["timestamp"].iloc[0] == pd.Timestamp("2026-02-03 14:30:00")


def test_full_pipeline_dtypes():
    raw = pd.DataFrame([_raw(amount=" $9,400.00 ", currency=" cad "), _raw(transaction_id="TXN_000002", currency="USD")])
    out = cs.run_pipeline(raw)
    assert all(str(out[c].dtype) == "category" for c in cs.CATEGORY_COLUMNS)
    assert out["is_illicit_ground_truth"].dtype == "int8"
