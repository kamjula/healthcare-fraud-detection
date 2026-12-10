"""Tests for the rule engine."""
import copy

import pandas as pd
import pytest

from src.features.engineer import build_features
from src.config import load_rules
from src.rules.engine import apply_rules


def _toy_claims():
    # Two providers: one imaging-heavy (fraud-like), one normal.
    rows = []
    # Imaging-heavy provider: 30 imaging claims.
    for i in range(30):
        rows.append({
            "claim_id": f"A{i:04d}", "provider_id": "PRV1", "npi": 1,
            "provider_specialty": "Radiology", "patient_id": f"P{i}",
            "cpt_code": 70450, "icd10_code": "R51.9",
            "claim_date": "2024-01-01", "units": 1,
            "billed_amount": 800.0, "paid_amount": 300.0,
        })
    # Normal provider: 30 office visits.
    for i in range(30):
        rows.append({
            "claim_id": f"B{i:04d}", "provider_id": "PRV2", "npi": 2,
            "provider_specialty": "Family Practice", "patient_id": f"Q{i}",
            "cpt_code": 99213, "icd10_code": "Z00.00",
            "claim_date": "2024-02-01", "units": 1,
            "billed_amount": 150.0, "paid_amount": 90.0,
        })
    return pd.DataFrame(rows)


def test_imaging_overutilization_flags_heavy_imager():
    df = build_features(_toy_claims())
    flagged = apply_rules(df)
    prv1 = flagged[flagged["provider_id"] == "PRV1"]
    prv2 = flagged[flagged["provider_id"] == "PRV2"]
    assert prv1["flag_imaging_overutilization"].all() == 1
    assert prv2["flag_imaging_overutilization"].sum() == 0


def test_excessive_units_flag():
    df = build_features(_toy_claims())
    df.loc[0, "units"] = 20
    flagged = apply_rules(df)
    assert flagged.loc[0, "flag_excessive_units"] == 1


def test_rule_score_is_normalized():
    df = build_features(_toy_claims())
    flagged = apply_rules(df)
    assert flagged["rule_score"].between(0, 1).all()


def test_zero_rule_weights_fail_loudly():
    # All-zero weights used to divide by zero: every rule_score was NaN
    # and no claim could ever flag, with no error anywhere.
    cfg = copy.deepcopy(load_rules())
    for rule in cfg["rules"].values():
        rule["weight"] = 0
    with pytest.raises(ValueError, match="weight must be a positive number"):
        apply_rules(build_features(_toy_claims()), cfg)


def test_negative_rule_weight_fails_loudly():
    # A negative weight pushed rule_score below 0, breaking the
    # documented 0..1 normalization the hybrid scorer relies on.
    cfg = copy.deepcopy(load_rules())
    cfg["rules"]["imaging_overutilization"]["weight"] = -3.0
    with pytest.raises(ValueError, match="imaging_overutilization"):
        apply_rules(build_features(_toy_claims()), cfg)
