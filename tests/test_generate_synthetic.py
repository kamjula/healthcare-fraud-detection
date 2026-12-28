"""Tests for the synthetic claims generator."""
import pytest

from src.data.generate_synthetic import generate


def test_zero_fraud_rate_makes_a_clean_dataset():
    df = generate(n_providers=10, fraud_rate=0)
    assert len(df) > 0
    assert df["is_fraud"].sum() == 0


def test_positive_fraud_rate_still_marks_fraud_providers():
    df = generate(n_providers=20, fraud_rate=0.1)
    assert df.loc[df["is_fraud"] == 1, "provider_id"].nunique() >= 1


@pytest.mark.parametrize("rate", [-0.1, 1.5, float("nan"), float("inf")])
def test_fraud_rate_outside_zero_to_one_is_rejected(rate):
    with pytest.raises(ValueError, match="fraud_rate"):
        generate(n_providers=10, fraud_rate=rate)


@pytest.mark.parametrize("count", [0, -5, 10.5, True])
def test_provider_count_must_be_a_positive_integer(count):
    with pytest.raises(ValueError, match="n_providers"):
        generate(n_providers=count)
