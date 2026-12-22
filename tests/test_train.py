"""Tests for training-label validation."""
import pandas as pd
import pytest

import src.models.train as train_module
from src.features.engineer import FEATURE_COLUMNS
from src.models.train import train


def _frame(labels):
    df = pd.DataFrame(
        {col: [float(i % 3) for i in range(len(labels))]
         for col in FEATURE_COLUMNS})
    df["is_fraud"] = labels
    return df


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(train_module, "MODEL_PATH", path)
    monkeypatch.setattr(train_module, "ensure_dirs", lambda: None)
    return path


def test_one_class_labels_do_not_save_a_model(model_path):
    with pytest.raises(ValueError, match="at least 4 rows of each class"):
        train(_frame([0] * 20))
    assert not model_path.exists()


def test_too_few_fraud_rows_are_rejected(model_path):
    # 2 fraud rows both land in the training split, leaving a holdout
    # with one class and roc_auc=nan.
    with pytest.raises(ValueError, match="2 fraud"):
        train(_frame([0] * 18 + [1, 1]))
    assert not model_path.exists()


def test_labels_outside_zero_and_one_are_rejected(model_path):
    with pytest.raises(ValueError, match="must be 0 or 1"):
        train(_frame([0] * 10 + [2] * 10))
    with pytest.raises(ValueError, match="must be 0 or 1"):
        train(_frame([0] * 10 + [1] * 9 + [None]))
    assert not model_path.exists()


def test_balanced_labels_still_train(model_path):
    metrics = train(_frame([0] * 20 + [1] * 20))
    assert metrics["n_train"] + metrics["n_test"] == 40
    assert metrics["roc_auc"] == metrics["roc_auc"]  # not nan
    assert model_path.exists()
