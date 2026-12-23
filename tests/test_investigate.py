"""Tests for the single-claim investigation report."""
import pandas as pd
import pytest

from src.investigate import investigate


def _scored(tmp_path, rows):
    path = tmp_path / "scored_claims.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _claim(claim_id="C1", billed=100.0, score=0.91):
    return {
        "claim_id": claim_id, "provider_id": "PRV1",
        "provider_specialty": "Cardiology", "billed_amount": billed,
        "paid_amount": 80.0, "cpt_code": 99213,
        "final_risk_score": score, "ml_probability": 0.9,
        "rule_score": 0.8, "rule_reasons": "high billed amount",
        "flagged": True, "is_imaging": False,
    }


def test_investigate_reports_the_claim(tmp_path):
    path = _scored(tmp_path, [_claim(), _claim("C2", billed=50.0)])
    report = investigate("C1", path)
    assert report["billed_amount"] == 100.0
    assert report["final_risk_score"] == 0.91
    assert report["provider_context"]["total_claims"] == 2


def test_investigate_rejects_a_duplicate_claim_id(tmp_path):
    # Same id, very different rows: reporting the first would hide the clash.
    path = _scored(tmp_path, [_claim(), _claim(billed=9999.0, score=0.05)])
    with pytest.raises(ValueError, match="appears 2 times"):
        investigate("C1", path)


def test_investigate_rejects_a_missing_claim_id(tmp_path):
    path = _scored(tmp_path, [_claim()])
    with pytest.raises(ValueError, match="not found"):
        investigate("C404", path)
