"""Validation layer: deterministic gate between the LLM parser and the model.

Applies the design document's rules (§3.2.2): plausible-range checks, low-confidence
clarification, and missing-value handling (required features are re-asked; blood-pressure
features may be skipped and median-imputed by the pipeline).
"""
from __future__ import annotations

from dataclasses import dataclass

from app.features import FeatureSpec
from app.services.parser import ParseResult


@dataclass
class ValidationOutcome:
    accepted: bool
    value: float | None = None
    imputed: bool = False
    message: str | None = None   # clarification / re-ask text when not accepted


def validate(feature: FeatureSpec, parse: ParseResult) -> ValidationOutcome:
    if parse.skip or parse.value is None or parse.confidence == "low":
        if not feature.required and parse.skip:
            return ValidationOutcome(accepted=True, value=None, imputed=True)
        return ValidationOutcome(
            accepted=False,
            message=(
                f"Sorry, I didn't catch your {feature.label}. "
                f"Could you give me a number in {feature.unit} "
                f"(roughly {feature.min_value:g}–{feature.max_value:g})?"
            ),
        )

    if not (feature.min_value <= parse.value <= feature.max_value):
        return ValidationOutcome(
            accepted=False,
            message=(
                f"A {feature.label} of {parse.value:g} {feature.unit} is outside the range I can work "
                f"with ({feature.min_value:g}–{feature.max_value:g} {feature.unit}). "
                "Could you double-check and tell me again?"
            ),
        )

    return ValidationOutcome(accepted=True, value=float(parse.value))


def cross_field_message(features: dict[str, float | None]) -> str | None:
    """Catch clinically impossible combinations that single-field ranges can't.

    Diabetes duration cannot exceed the patient's age (no diagnosis before birth).
    Returns a clarification message when the values conflict, else None.
    """
    age = features.get("RIDAGEYR")
    duration = features.get("DM_DURATION")
    if age is not None and duration is not None and duration > age:
        return (
            f"Those two don't line up — you've said you're {age:g} but have had diabetes for "
            f"{duration:g} years, which would mean being diagnosed before birth. "
            "How many years ago were you diagnosed? (Or if your age was off, tell me the right one.)"
        )
    return None
