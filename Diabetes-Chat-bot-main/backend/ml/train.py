"""Train and export the DR risk-prediction model.

Reproduces `docs/reference/DR_Model_Comparison.ipynb`: loads the NHANES dataset,
cleans it, compares four classifiers, and deploys the best one (Logistic
Regression). The exported artifact is what the FastAPI backend serves.

Run from the backend directory:  python -m ml.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Exactly the four clinical features (see CLAUDE.md). OPDURET/DIQ010/DID040/SEQN are excluded:
# they are label leakage, constant, redundant, and meaningless respectively.
FEATURES = ["RIDAGEYR", "DM_DURATION", "BPXSY1", "BPXDI1", "HBA1C"]
TARGET = "DR_PRESENT"

FEATURE_RANGES = {
    "RIDAGEYR": (18, 100),
    "DM_DURATION": (0, 70),
    "BPXSY1": (70, 250),
    "BPXDI1": (40, 150),
    "HBA1C": (4, 18),
}
RISK_THRESHOLDS = {"low": 0.30, "moderate": 0.60}
MODIFIABLE_FEATURES = ["BPXSY1", "BPXDI1"]
CF_PERMITTED_RANGES = {"BPXSY1": [100, 180], "BPXDI1": [60, 110]}

# Prefer the pooled 2005-2008 dataset (built by `python -m ml.build_pooled_dataset`) for a larger,
# cross-cycle-validated training set; fall back to the original 2005-2006 file if it isn't present.
_POOLED_PATH = Path(__file__).resolve().parents[2] / "docs" / "reference" / "nhanes_pooled_dataset.csv"
_ORIGINAL_PATH = Path(__file__).resolve().parent.parent / "data" / "nhanes_final_dataset.csv"
DATA_PATH = _POOLED_PATH if _POOLED_PATH.exists() else _ORIGINAL_PATH
ARTIFACT_DIR = Path(__file__).resolve().parent / "model_artifact"
ARTIFACT_PATH = ARTIFACT_DIR / "dr_model.pkl"


def _make_pipeline(model, scale: bool = True) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", model))
    return Pipeline(steps)


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # Drop rows with missing/invalid duration (DID040 sentinels -> NaN or negative).
    before = len(df)
    df = df[df["DM_DURATION"] >= 0].copy()
    src = "pooled 2005-2008" if DATA_PATH == _POOLED_PATH else "2005-2006"
    print(f"Loaded {before} rows from the {src} dataset; kept {len(df)} after dropping invalid durations.")
    return df


def build_models(y_train: pd.Series) -> dict[str, Pipeline]:
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    models: dict[str, Pipeline] = {
        "Logistic Regression": _make_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"),
            scale=True,
        ),
        "Random Forest": _make_pipeline(
            RandomForestClassifier(
                n_estimators=200, max_depth=6, random_state=RANDOM_STATE, class_weight="balanced"
            ),
            scale=False,
        ),
        "Neural Network (MLP)": _make_pipeline(
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=RANDOM_STATE),
            scale=True,
        ),
    }
    # XGBoost is a comparison baseline only; skip gracefully if it is not installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = _make_pipeline(
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                scale_pos_weight=pos_weight,
            ),
            scale=False,
        )
    except Exception as exc:  # ImportError, or XGBoostError if OpenMP/libomp is missing
        print(f"XGBoost baseline unavailable ({type(exc).__name__}) — skipping it.")
    return models


def evaluate(models, X_train, X_test, y_train, y_test) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        rows.append(
            {
                "Model": name,
                "CV AUC mean": round(cv_auc.mean(), 3),
                "CV AUC std": round(cv_auc.std(), 3),
                "Accuracy": round(accuracy_score(y_test, y_pred), 3),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
                "Recall": round(recall_score(y_test, y_pred), 3),
                "F1": round(f1_score(y_test, y_pred), 3),
                "AUC": round(roc_auc_score(y_test, y_proba), 3),
                "Brier": round(brier_score_loss(y_test, y_proba), 3),
            }
        )
    return pd.DataFrame(rows), fitted


def main() -> None:
    df = load_and_clean()
    X, y = df[FEATURES].copy(), df[TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = build_models(y_train)
    results, fitted = evaluate(models, X_train, X_test, y_train, y_test)
    # Selection: highest test AUC, recall as tiebreaker (catch true cases in a triage setting).
    results = results.sort_values(["AUC", "Recall"], ascending=False).reset_index(drop=True)
    print("\n=== Model comparison (test set) ===")
    print(results.to_string(index=False))

    best_name = results.iloc[0]["Model"]
    best_pipe = fitted[best_name]
    print(f"\nDeployed model: {best_name}")

    # Refit the deployed model on ALL data for the production artifact (notebook §14).
    best_pipe.fit(X, y)

    artifact = {
        "pipeline": best_pipe,
        "features": FEATURES,
        "best_model_name": best_name,
        "feature_ranges": FEATURE_RANGES,
        "risk_thresholds": RISK_THRESHOLDS,
        "modifiable_features": MODIFIABLE_FEATURES,
        "cf_permitted_ranges": CF_PERMITTED_RANGES,
        "training_n": int(len(X)),
        "positive_rate": float(y.mean()),
        "training_data": df[FEATURES + [TARGET]].reset_index(drop=True),  # needed by DiCE
        "comparison_table": results.to_dict(orient="records"),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    (ARTIFACT_DIR / "model_comparison.json").write_text(json.dumps(results.to_dict(orient="records"), indent=2))
    print(f"\nSaved artifact -> {ARTIFACT_PATH}")

    # Sanity check against the notebook's three reference patients.
    print("\n=== Sanity check (reference patients) ===")
    patients = pd.DataFrame(
        [
            {"RIDAGEYR": 45, "DM_DURATION": 3, "BPXSY1": 120, "BPXDI1": 78, "HBA1C": 5.8},
            {"RIDAGEYR": 65, "DM_DURATION": 15, "BPXSY1": 150, "BPXDI1": 92, "HBA1C": 7.5},
            {"RIDAGEYR": 70, "DM_DURATION": 25, "BPXSY1": 165, "BPXDI1": 95, "HBA1C": 9.0},
        ]
    )[FEATURES]
    probs = best_pipe.predict_proba(patients)[:, 1]
    low, mod = RISK_THRESHOLDS["low"], RISK_THRESHOLDS["moderate"]
    for (_, row), p in zip(patients.iterrows(), probs):
        tier = "LOW" if p < low else ("HIGH" if p > mod else "MODERATE")
        print(
            f"  Age={row.RIDAGEYR:.0f}, duration={row.DM_DURATION:.0f}y, "
            f"BP={row.BPXSY1:.0f}/{row.BPXDI1:.0f} -> P(DR)={p:.2f} ({tier})"
        )


if __name__ == "__main__":
    main()
