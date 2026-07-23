"""Pydantic request/response models. The frontend's TypeScript types mirror these."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

State = Literal["collecting", "result", "faq"]
Tier = Literal["low", "moderate", "high"]
Urgency = Literal["none", "days", "emergency"]


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1)


class Contribution(BaseModel):
    feature: str            # API name, e.g. "diabetes_duration"
    label: str              # human label
    direction: Literal["increases", "decreases"]
    magnitude: float        # |standardised coefficient contribution|
    value: float | None = None      # the user's actual value for this feature
    unit: str = ""
    position: float | None = None   # 0–1 position of the value within its plausible range
    # For actionable features: "higher"/"lower" vs typical, only set when it agrees with `direction`
    # (avoids telling a user their high BP is "good" when the model's coefficient is counterintuitive).
    # For immutable features: purely descriptive (value vs typical), independent of the coefficient sign.
    comparison: Literal["higher", "lower"] | None = None
    # Immutable factors (age, diabetes duration) are shown descriptively — no "raising your risk"
    # verdict, since the patient cannot act on them and a counterintuitive coefficient would mislead.
    immutable: bool = False


class CounterfactualChange(BaseModel):
    feature: str
    label: str
    from_value: float
    to_value: float


class Counterfactual(BaseModel):
    changes: list[CounterfactualChange]
    new_probability: float
    method: Literal["dice", "deterministic"]


class SymptomAdjustment(BaseModel):
    category: str                    # fixed vocabulary code, e.g. "sudden_floaters"
    label: str                       # plain-language description
    likelihood_ratio: float          # LR+ applied at this step
    probability_before: float        # risk before this symptom was applied
    probability_after: float         # risk after this symptom was applied
    red_flag: bool                   # an acute, urgency-driving symptom


class RiskResult(BaseModel):
    probability: float               # symptom-adjusted posterior risk
    prior_probability: float         # risk from clinical factors alone (ML model)
    tier: Tier                       # tier of the posterior
    action: str                      # triage action (chronic tier + acute urgency)
    urgency: Urgency = "none"        # acute-urgency axis from red-flag symptoms
    urgency_reason: str | None = None
    symptom_adjustments: list[SymptomAdjustment] = Field(default_factory=list)
    contributions: list[Contribution]
    counterfactuals: list[Counterfactual]
    collected_features: dict[str, float | None]
    imputed_features: list[str]
    disclaimer: str


class ChatResponse(BaseModel):
    session_id: str
    state: State
    messages: list[str]
    awaiting: str | None = None   # feature name currently being elicited, if any
    result: RiskResult | None = None
    collected: int = 0            # required features gathered so far (drives progress rail)
    total: int = 0


class SessionStartResponse(BaseModel):
    session_id: str
    state: State
    messages: list[str]
    awaiting: str | None = None
    collected: int = 0
    total: int = 0
