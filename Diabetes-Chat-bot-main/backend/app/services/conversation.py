"""Orchestrator: the deterministic conversation state machine (design doc §3).

Drives the flow GREET -> elicit each feature -> RESULT -> FAQ, wiring together the parser,
validator, predictor, and explainer. All framing messages are templated (not LLM-generated).
"""
from __future__ import annotations

from dataclasses import dataclass

from app.features import FEATURES
from app.schemas import RiskResult
from app.services import knowledge, parser, predictor, symptoms, validator
from app.services.explainer import counterfactuals, feature_contributions
from app.session import Session

GREETING = (
    "Hello — I'm a diabetic retinopathy (DR) risk assessment assistant. I can estimate your risk of "
    "developing diabetic retinopathy from a few clinical details. I am not a doctor and cannot diagnose "
    "any condition. Let's begin with a few questions."
)

ACKNOWLEDGEMENT = "Thank you. Let me work out your risk estimate now."

CLOSING = (
    "You can ask me general questions about what these results mean, why a factor matters, or how often "
    "to get screened. For diagnosis or treatment, please consult a clinician."
)

DISCLAIMER = (
    "This is a risk estimate from a research prototype, not a diagnosis. It does not replace an eye "
    "examination. Please use it only as a guide for seeking professional screening."
)


@dataclass
class Turn:
    messages: list[str]
    awaiting: str | None = None
    result: RiskResult | None = None


def start(session: Session) -> Turn:
    first = FEATURES[0]
    return Turn(messages=[GREETING, first.question], awaiting=first.name)


def handle(session: Session, message: str) -> Turn:
    session.history.append({"role": "user", "content": message})
    if session.state == "collecting":
        return _collect(session, message)
    return Turn(messages=[knowledge.answer(message)], awaiting=None, result=None)


def _collect(session: Session, message: str) -> Turn:
    feature = FEATURES[session.step]
    parsed = parser.extract(feature, message)
    outcome = validator.validate(feature, parsed)

    if not outcome.accepted:
        return Turn(messages=[outcome.message], awaiting=feature.name)

    session.features[feature.key] = outcome.value
    if outcome.imputed:
        session.imputed.append(feature.key)

    # Cross-field guard (e.g. diabetes duration > age): discard the conflicting value and re-ask.
    conflict = validator.cross_field_message(session.features)
    if conflict:
        session.features.pop(feature.key, None)
        if feature.key in session.imputed:
            session.imputed.remove(feature.key)
        return Turn(messages=[conflict], awaiting=feature.name)

    session.step += 1
    messages: list[str] = []
    if outcome.imputed:
        messages.append(f"No problem — I'll use a typical value for your {feature.label}.")

    if session.step < len(FEATURES):
        nxt = FEATURES[session.step]
        messages.append(nxt.question)
        return Turn(messages=messages, awaiting=nxt.name)

    # All features collected -> predict and explain.
    result = _build_result(session)
    session.result = result.model_dump()
    session.state = "faq"
    messages.append(ACKNOWLEDGEMENT)
    return Turn(messages=messages + [CLOSING], awaiting=None, result=result)


def _build_result(session: Session) -> RiskResult:
    features = session.features
    reported = session.symptoms

    # Prior from the ML model (risk factors only); symptoms then adjust it deterministically.
    prior = predictor.predict_probability(features)
    posterior, adjustments = symptoms.fuse(prior, reported)
    tier, _ = predictor.risk_tier(posterior)
    level = symptoms.urgency(reported)
    action = symptoms.triage_action(tier, level)

    # Counterfactuals act on the ML model (BP is the modifiable input); their target risks are
    # re-fused through the same symptoms so the before→after shown to the user is consistent.
    prior_tier, _ = predictor.risk_tier(prior)
    cfs = counterfactuals(features, prior, prior_tier)
    for cf in cfs:
        cf.new_probability = symptoms.fuse(cf.new_probability, reported)[0]

    return RiskResult(
        probability=round(posterior, 3),
        prior_probability=round(prior, 3),
        tier=tier,
        action=action,
        urgency=level,
        urgency_reason=symptoms.urgency_reason(reported, level),
        symptom_adjustments=adjustments,
        contributions=feature_contributions(features),
        counterfactuals=cfs,
        collected_features={k: features.get(k) for k in predictor.load_artifact()["features"]},
        imputed_features=list(session.imputed),
        disclaimer=DISCLAIMER,
    )
