"""Symptom fusion layer (deterministic) — see docs/SYMPTOM_FUSION_DESIGN.md.

The LLM extracts symptom *category codes* from free text (language only). This module applies
literature likelihood ratios to the ML prior to produce a symptom-adjusted posterior risk, and
derives a separate acute-urgency level from red-flag symptoms. No LLM, no diagnosis — all
arithmetic lives here so the LLM never computes or alters a clinical number.

The likelihood ratios are CANDIDATE/provisional values (SYMPTOM_FUSION_DESIGN.md §5), pending a
literature pass and supervisor sign-off. They are trivially tunable in one place below.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.schemas import SymptomAdjustment

UrgencyLevel = str  # "none" | "days" | "emergency"


@dataclass(frozen=True)
class SymptomSpec:
    category: str
    label: str          # plain-language description shown to the user
    lr: float           # positive likelihood ratio LR+ (>1 raises odds, <1 lowers)
    red_flag: bool
    urgency: str         # "" for chronic; "days" or "emergency" for red-flags


# The fixed vocabulary — six main categories (see docs/SYMPTOM_FUSION_DESIGN.md §4).
# Closely-related presentations are merged (a curtain/shadow into sudden loss; floaters and flashes
# together) to keep the LLM's mapping unambiguous. The LLM may only emit these category codes.
SYMPTOMS: dict[str, SymptomSpec] = {
    # --- Acute red-flags: drive URGENCY (and raise the odds) ---
    "sudden_vision_loss": SymptomSpec(
        "sudden_vision_loss", "a sudden loss of vision, or a curtain/shadow across it", 6.0, True, "emergency"
    ),
    "floaters_or_flashes": SymptomSpec(
        "floaters_or_flashes", "new floaters or flashes of light", 3.0, True, "days"
    ),
    # --- Chronic / gradual: adjust the POSTERIOR only ---
    "central_blur": SymptomSpec("central_blur", "blurred central vision", 2.0, False, ""),
    "metamorphopsia": SymptomSpec("metamorphopsia", "straight lines looking wavy or bent", 3.0, False, ""),
    "scotoma": SymptomSpec("scotoma", "a dark or empty patch in your vision", 2.0, False, ""),
    "none_denied": SymptomSpec("none_denied", "no visual symptoms", 0.8, False, ""),
}

CATEGORIES: tuple[str, ...] = tuple(SYMPTOMS)

MAX_TOTAL_LR = 12.0            # cap total upward odds inflation from a long symptom list
_CLAMP = (0.01, 0.99)         # never assert 0% or 100%
_URGENCY_RANK = {"none": 0, "days": 1, "emergency": 2}

_TIER_ACTION = {
    "low": "Routine annual screening",
    "moderate": "Schedule an ophthalmology review soon",
    "high": "Prompt ophthalmology consultation — please see an eye specialist soon",
}


def clean(categories: list[str]) -> list[str]:
    """Validate, de-duplicate, resolve contradictions, and order for stable display."""
    seen: list[str] = []
    for c in categories:
        if c in SYMPTOMS and c not in seen:
            seen.append(c)
    if len(seen) > 1 and "none_denied" in seen:  # "no symptoms" + a symptom -> trust the symptom
        seen = [c for c in seen if c != "none_denied"]
    seen.sort(key=lambda c: SYMPTOMS[c].lr, reverse=True)  # strongest movers first
    return seen


def fuse(prior: float, categories: list[str]) -> tuple[float, list[SymptomAdjustment]]:
    """Bayesian LR update: posterior odds = prior odds × ∏ LR. Returns (posterior, per-symptom steps)."""
    cats = clean(categories)
    if not cats:
        return round(prior, 3), []

    p0 = min(max(prior, _CLAMP[0]), _CLAMP[1])
    base_odds = p0 / (1 - p0)
    adjustments: list[SymptomAdjustment] = []
    cum_lr = 1.0
    p_before = round(prior, 3)
    for c in cats:
        spec = SYMPTOMS[c]
        cum_lr = min(cum_lr * spec.lr, MAX_TOTAL_LR)
        odds = base_odds * cum_lr
        p_after = round(min(max(odds / (1 + odds), _CLAMP[0]), _CLAMP[1]), 3)
        adjustments.append(
            SymptomAdjustment(
                category=c,
                label=spec.label,
                likelihood_ratio=spec.lr,
                probability_before=p_before,
                probability_after=p_after,
                red_flag=spec.red_flag,
            )
        )
        p_before = p_after
    return p_before, adjustments


def urgency(categories: list[str]) -> UrgencyLevel:
    """Highest-severity red-flag among reported symptoms (can override a low risk tier)."""
    level = "none"
    for c in clean(categories):
        u = SYMPTOMS[c].urgency
        if u and _URGENCY_RANK[u] > _URGENCY_RANK[level]:
            level = u
    return level


def urgency_reason(categories: list[str], level: UrgencyLevel) -> str | None:
    if level == "none":
        return None
    driver = next((SYMPTOMS[c].label for c in clean(categories) if SYMPTOMS[c].urgency == level), "a symptom")
    if level == "emergency":
        return (
            f"You mentioned {driver} — that can signal a sight-threatening problem and is treated as "
            "an emergency regardless of the risk estimate."
        )
    return (
        f"You mentioned {driver} — worth an ophthalmologist's review within days regardless of the "
        "risk estimate."
    )


def triage_action(tier: str, level: UrgencyLevel) -> str:
    """Combine the chronic-risk tier with the acute-urgency axis into one recommended action."""
    if level == "emergency":
        return "Seek emergency eye care now — go to an eye casualty or accident & emergency department."
    if level == "days":
        return "See an ophthalmologist within the next few days."
    return _TIER_ACTION[tier]
