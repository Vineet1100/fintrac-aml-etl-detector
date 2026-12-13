import importlib.util
import io
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(name.lstrip("0123456789_"), SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen, cs, det = _load("01_generate_messy_data"), _load("02_clean_and_structure"), _load("03_aml_detector")


def _score(rules=det.DEFAULT_RULES, **gen_kwargs):
    raw = pd.read_csv(io.StringIO(gen.generate(**gen_kwargs).to_csv(index=False, na_rep="NaN")), dtype=str)
    raw["is_illicit_ground_truth"] = raw["is_illicit_ground_truth"].astype(int)
    return det.detect(cs.run_pipeline(raw), rules)


def test_spec_scenario_catches_every_typology():
    scored, alerts = _score()
    assert set(alerts["alert_reason"]) == {"STRUCTURING", "MULE_PASS_THROUGH", "ELDER_EXPLOITATION_DRAIN"}
    _, precision, recall = det.evaluate(scored)
    assert recall == 1.0 and precision > 0.8


def test_random_scenario_scales_with_injected_cases():
    scored, _ = _score(seed=7, n_users=120, n_structuring=4, n_elder=3, n_mule=4, n_decoys=6)
    assert scored["is_illicit_ground_truth"].sum() >= 4 * 3 + 3 + 4 * 2
    assert det.evaluate(scored)[2] >= 0.8


def test_stricter_rules_raise_fewer_alerts():
    _, loose = _score()
    _, strict = _score(det.Rules(structuring_min_deposits=6, zscore_alert=1_000.0, mule_min_ratio=1.0))
    assert len(strict) < len(loose)
