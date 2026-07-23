"""The four clinical features the chatbot elicits, in the order it asks for them.

`key` is the model column name; `name` is the API-facing identifier. Ranges mirror the
validation table in the design document (§3.2.2). Age and diabetes duration are required and
immutable; blood-pressure values are modifiable (used for counterfactuals) and may be
median-imputed if the user cannot provide them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    key: str          # model column, e.g. "RIDAGEYR"
    name: str         # API identifier, e.g. "age"
    label: str        # human-readable label
    unit: str
    question: str
    min_value: float
    max_value: float
    required: bool     # if False, may be skipped and median-imputed
    modifiable: bool   # eligible for counterfactual recourse
    immutable: bool = False  # patient cannot change it (age, duration) — shown descriptively, no risk verdict


FEATURES: list[FeatureSpec] = [
    FeatureSpec(
        key="RIDAGEYR", name="age", label="age", unit="years",
        question="First, how old are you?",
        min_value=18, max_value=100, required=True, modifiable=False, immutable=True,
    ),
    FeatureSpec(
        key="DM_DURATION", name="diabetes_duration", label="diabetes duration", unit="years",
        question="How many years ago were you diagnosed with diabetes?",
        min_value=0, max_value=70, required=True, modifiable=False, immutable=True,
    ),
    FeatureSpec(
        key="HBA1C", name="hba1c", label="HbA1c", unit="%",
        question="What was your most recent HbA1c (sometimes written as 'A1c')? "
                 "If you're not sure, just say so and I'll use a typical value.",
        min_value=4, max_value=18, required=False, modifiable=False,
    ),
    FeatureSpec(
        key="BPXSY1", name="systolic_bp", label="systolic blood pressure", unit="mmHg",
        question="What was your most recent systolic blood pressure — the higher (top) number? "
                 "If you're not sure, just say so and I'll use a typical value.",
        min_value=70, max_value=250, required=False, modifiable=True,
    ),
    FeatureSpec(
        key="BPXDI1", name="diastolic_bp", label="diastolic blood pressure", unit="mmHg",
        question="And the diastolic — the lower (bottom) number?",
        min_value=40, max_value=150, required=False, modifiable=True,
    ),
]

FEATURE_BY_NAME: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}
FEATURE_BY_KEY: dict[str, FeatureSpec] = {f.key: f for f in FEATURES}
