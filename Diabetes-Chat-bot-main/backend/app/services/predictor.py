"""Prediction layer: load the trained pipeline and map a feature vector to a risk tier.

The scikit-learn pipeline handles median imputation + standardisation internally, so a
missing (None) feature is passed through as NaN and imputed with the training median.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import settings

_ACTIONS = {
    "low": "Routine annual screening",
    "moderate": "Schedule an ophthalmology review",
    "high": "Prompt ophthalmology consultation — please see an eye specialist soon",
}


@lru_cache(maxsize=1)
def load_artifact() -> dict[str, Any]:
    path = settings.model_artifact_path
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m ml.train` in the backend directory first."
        )
    return joblib.load(path)


def build_frame(features: dict[str, float | None]) -> pd.DataFrame:
    """Single-row DataFrame in model-column order; missing values become NaN for imputation."""
    columns = load_artifact()["features"]
    row = {col: (np.nan if features.get(col) is None else float(features[col])) for col in columns}
    return pd.DataFrame([row], columns=columns).astype(float)


def predict_probability(features: dict[str, float | None]) -> float:
    pipeline = load_artifact()["pipeline"]
    return float(pipeline.predict_proba(build_frame(features))[0, 1])


def risk_tier(probability: float) -> tuple[str, str]:
    thresholds = load_artifact()["risk_thresholds"]
    if probability < thresholds["low"]:
        tier = "low"
    elif probability <= thresholds["moderate"]:
        tier = "moderate"
    else:
        tier = "high"
    return tier, _ACTIONS[tier]
