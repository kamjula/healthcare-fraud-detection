"""Score claims: combine ML fraud probability with the rule score."""
from __future__ import annotations

import math

import pandas as pd

from src.config import load_rules
from src.models.train import load_model


def validate_scoring(cfg: dict) -> tuple[float, float, float]:
    """Return (ml_weight, rule_weight, flag_threshold) from the config.

    Both inputs to the final score are in 0..1, so the weights and the
    threshold have to be too -- otherwise the final score leaves 0..1
    or the threshold flags everything / nothing, with no error.
    """
    scoring = cfg.get("scoring") if isinstance(cfg, dict) else None
    if not isinstance(scoring, dict):
        raise ValueError("config is missing the 'scoring' section")

    values = {}
    for name in ("ml_weight", "rule_weight", "flag_threshold"):
        value = scoring.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(
                f"scoring '{name}' must be a number between 0 and 1, "
                f"got {value!r}")
        values[name] = float(value)

    if values["ml_weight"] == 0 and values["rule_weight"] == 0:
        raise ValueError(
            "scoring 'ml_weight' and 'rule_weight' cannot both be 0")
    return values["ml_weight"], values["rule_weight"], values["flag_threshold"]


def score(df: pd.DataFrame, rules_cfg: dict | None = None) -> pd.DataFrame:
    """Add ml_probability, rule_score (assumed present), and final_risk_score.

    `df` must already have engineered features and rule columns applied.
    """
    cfg = load_rules() if rules_cfg is None else rules_cfg
    ml_w, rule_w, threshold = validate_scoring(cfg)
    bundle = load_model()
    model, features = bundle["model"], bundle["features"]

    df = df.copy()
    df["ml_probability"] = model.predict_proba(df[features])[:, 1].round(4)

    df["final_risk_score"] = (
        ml_w * df["ml_probability"] + rule_w * df["rule_score"]).round(4)
    df["flagged"] = (df["final_risk_score"] >= threshold).astype(int)
    return df.sort_values("final_risk_score", ascending=False)
