"""Tests for feature engineering and data preparation."""
import pandas as pd
import pytest

from src.data.prepare import prepare
from src.features.engineer import build_features, is_imaging


def _minimal_df():
    return pd.DataFrame([{
        "claim_id": "C1", "provider_id": "PRV1", "npi": 1,
        "provider_specialty": "Radiology", "patient_id": "P1",
        "cpt_code": 70450, "icd10_code": "R51.9",
        "claim_date": "2024-01-01", "units": 1,
        "billed_amount": 800.0, "paid_amount": 300.0,
    }])


def test_is_imaging_detects_radiology_range():
    s = pd.Series([70450, 99213, 79999, 69999])
    assert list(is_imaging(s)) == [True, False, True, False]


def test_build_features_adds_expected_columns():
    feats = build_features(_minimal_df())
    for col in ["is_imaging", "billed_to_paid", "provider_imaging_ratio",
                "billed_vs_cpt_median"]:
        assert col in feats.columns


def test_prepare_rejects_missing_columns():
    bad = pd.DataFrame([{"claim_id": "C1"}])
    with pytest.raises(ValueError):
        prepare(bad)


def test_prepare_drops_nonpositive_billed():
    df = _minimal_df()
    df.loc[0, "billed_amount"] = 0
    assert len(prepare(df)) == 0


def test_prepare_drops_negative_or_missing_paid():
    for paid in (-50.0, None):
        df = _minimal_df()
        df.loc[0, "paid_amount"] = paid
        assert len(prepare(df)) == 0


def test_prepare_keeps_zero_paid_denied_claim():
    df = _minimal_df()
    df.loc[0, "paid_amount"] = 0.0
    assert len(prepare(df)) == 1


def test_denied_claim_has_no_billed_to_paid_ratio():
    # One normal claim (800/300) and one denied claim (paid 0) from the
    # same provider: the denied one must not read as an 800x ratio or
    # pull the provider average up.
    df = pd.concat([_minimal_df(), _minimal_df()], ignore_index=True)
    df.loc[1, "claim_id"] = "C2"
    df.loc[1, "paid_amount"] = 0.0
    feats = build_features(prepare(df))
    assert pd.isna(feats.loc[1, "billed_to_paid"])
    assert feats.loc[0, "provider_avg_billed_to_paid"] == 800.0 / 300.0
