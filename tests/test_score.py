"""Tests for scoring-config validation."""
import pytest

from src.models.score import validate_scoring


def _cfg(ml=0.6, rule=0.4, threshold=0.5):
    return {"scoring": {"ml_weight": ml, "rule_weight": rule,
                        "flag_threshold": threshold}}


def test_valid_scoring_config():
    assert validate_scoring(_cfg()) == (0.6, 0.4, 0.5)


def test_weight_above_one_rejected():
    with pytest.raises(ValueError, match="ml_weight"):
        validate_scoring(_cfg(ml=2.0))


def test_negative_weight_rejected():
    with pytest.raises(ValueError, match="rule_weight"):
        validate_scoring(_cfg(rule=-0.4))


def test_both_weights_zero_rejected():
    with pytest.raises(ValueError, match="both be 0"):
        validate_scoring(_cfg(ml=0, rule=0))


def test_threshold_outside_zero_to_one_rejected():
    with pytest.raises(ValueError, match="flag_threshold"):
        validate_scoring(_cfg(threshold=1.5))
