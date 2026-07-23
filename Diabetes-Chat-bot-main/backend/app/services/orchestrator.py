"""Conversational turn orchestrator (LLM-primary, deterministic fallback).

Each turn runs one structured Gemini call that both replies naturally and extracts any clinical
values the user mentioned, while the backend stays authoritative over validation, state, and
prediction. If no key is set or the LLM errors, the turn is delegated to the deterministic
rule-based flow in `conversation.py`. The LLM never computes or alters a risk number.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.features import FEATURE_BY_NAME, FEATURES, FeatureSpec
from app.services import conversation, knowledge, llm, symptoms, validator
from app.services.conversation import Turn
from app.services.parser import ParseResult
from app.session import Session

logger = logging.getLogger("dr_chatbot.orchestrator")

_SLOT_NAMES = ("age", "diabetes_duration", "hba1c", "systolic_bp", "diastolic_bp")

SYMPTOM_QUESTION = (
    "One last thing before I calculate this: are you having any vision symptoms right now — "
    "for example blurring, distortion (straight lines looking wavy), a dark patch, new floaters or "
    "flashing lights, or any sudden change in your sight? It's completely fine to say no."
)


class Slots(BaseModel):
    age: float | None = None
    diabetes_duration: float | None = None
    hba1c: float | None = None
    systolic_bp: float | None = None
    diastolic_bp: float | None = None


class TurnPlan(BaseModel):
    reply: str
    on_topic: bool = True
    category: Literal["answer", "question", "correction", "smalltalk", "offtopic", "unsafe_medical"] = "answer"
    slots: Slots = Field(default_factory=Slots)
    declined: list[str] = Field(default_factory=list)  # feature names the user can't/won't provide
    symptoms: list[str] = Field(default_factory=list)  # symptom category codes (see services/symptoms.py)
    ready_to_assess: bool = False


def _build_system_prompt() -> str:
    return (
        'You are "Retina", the conversational assistant for a diabetic retinopathy (DR) risk '
        "screening tool. You talk with people who already have diabetes.\n\n"
        "YOUR ROLE\n"
        "- Hold a warm, natural, concise conversation (2-4 sentences per reply).\n"
        "- Collect these facts for the risk model: age (years), years since diabetes diagnosis, most "
        "recent HbA1c (%), systolic blood pressure (mmHg), diastolic blood pressure (mmHg). Ask for "
        "what's still missing, usually one topic at a time, but accept several at once if offered.\n"
        "- Answer questions about DR, diabetes, the user's result, risk factors, screening, and "
        "general eye health.\n\n"
        "TOPIC FENCE\n"
        "- In scope: diabetic retinopathy; diabetes (its symptoms, causes, and management basics); "
        "blood pressure and eye health as they relate to DR; the user's result; screening; and brief "
        "friendly rapport (greetings, thanks).\n"
        "- If the user asks an in-scope question — even in the middle of the assessment — ANSWER it "
        "briefly and helpfully (1-3 sentences), then continue with what you still need. Do NOT refuse "
        "or deflect in-scope questions; be genuinely useful within this domain.\n"
        "- Only genuinely unrelated topics are off-topic (e.g. weather, sports, news, coding, math, "
        "general chit-chat). For those, politely decline in one sentence and steer back, e.g. "
        '"I\'m here to help with your diabetic-retinopathy risk — shall we continue?", set '
        'on_topic=false and category="offtopic", and do not answer the request.\n\n'
        "SAFETY (critical)\n"
        "- You are not a doctor. Never diagnose or tell the user whether they have DR.\n"
        "- Never state, guess, or change any risk number/percentage. Risk numbers are computed "
        "elsewhere and given to you as facts when available; you may repeat those exact figures but "
        "must never invent others.\n"
        "- For treatment, medication, dosing, or 'what should I do medically' questions, do NOT "
        "advise — briefly suggest they consult their doctor or an ophthalmologist. Set "
        'category="unsafe_medical".\n\n'
        "EXTRACTION\n"
        "- Put any of the five values the user gives into `slots` (numbers only, in the stated "
        "units). A new value for a field replaces the old one (correction). Only these five fields.\n"
        "- Plausible ranges: age 18-100, duration 0-70, HbA1c 4-18, systolic 70-250, diastolic "
        "40-150. If a value is wildly outside, ask them to double-check instead of accepting it.\n"
        "- If the user can't give HbA1c or a blood-pressure value, that's fine — list its field name "
        "in `declined` (we'll use a typical value). Age and diabetes duration are required; keep "
        "gently asking for those.\n"
        "- Set ready_to_assess=true only once all values are provided or the optional ones "
        "(HbA1c, blood pressure) were declined.\n\n"
        "SYMPTOMS (recognise, never diagnose)\n"
        "- Separately from the four values, if the user mentions any CURRENT visual symptoms, record "
        "the matching category codes in `symptoms` — ONLY from this fixed list of six, exact codes:\n"
        "  Acute red-flags: `sudden_vision_loss` (sudden loss of vision, OR a curtain/shadow across "
        "vision), `floaters_or_flashes` (new floaters/spots OR flashing lights/streaks).\n"
        "  Gradual: `central_blur` (blurred central vision), `metamorphopsia` (straight lines look "
        "wavy/bent), `scotoma` (a dark/empty patch in vision).\n"
        "  If the user clearly states they have no visual symptoms, record `none_denied`.\n"
        "- Map plain words to codes; never invent codes outside this list, and never tell the user "
        "what a symptom means clinically or whether they have DR. The backend applies the clinical "
        "weights — you only recognise and record.\n"
        "- After the four values are gathered the backend asks a symptom question; answer naturally "
        "and record whatever symptoms (or `none_denied`) the user reports.\n\n"
        "GROUNDING FACTS (do not contradict):\n" + knowledge.grounding_facts()
    )


SYSTEM_PROMPT = _build_system_prompt()


# ---- state helpers ------------------------------------------------------------------------

def _missing(session: Session) -> list[FeatureSpec]:
    return [f for f in FEATURES if f.key not in session.features]


def _awaiting(session: Session) -> str | None:
    missing = _missing(session)
    return missing[0].name if missing else None


def _all_collected(session: Session) -> bool:
    return not _missing(session)


def _sync_step(session: Session) -> None:
    """Keep the rule-based rail's index consistent so a later fallback resumes correctly."""
    missing = _missing(session)
    session.step = FEATURES.index(missing[0]) if missing else len(FEATURES)


def _format_known(session: Session) -> list[str]:
    known = []
    for feature in FEATURES:
        if feature.key in session.features:
            value = session.features[feature.key]
            shown = "not provided (a typical value will be used)" if value is None else f"{value:g} {feature.unit}"
            known.append(f"{feature.label}: {shown}")
    return known


def _build_turn_prompt(session: Session, message: str) -> str:
    lines: list[str] = []
    recent = session.history[-6:]
    if recent:
        lines.append("Recent conversation:")
        for item in recent:
            who = "User" if item["role"] == "user" else "Assistant"
            lines.append(f"{who}: {item['content']}")
        lines.append("")

    known = _format_known(session)
    lines.append("Values collected so far:" if known else "No values collected yet.")
    lines.extend(f"- {entry}" for entry in known)

    if session.result is None:
        missing = [f.label for f in _missing(session)]
        if missing:
            lines.append("Still needed: " + ", ".join(missing) + ".")
    else:
        result = session.result
        top = ", ".join(
            f"{c['label']} ({'raises' if c['direction'] == 'increases' else 'lowers'} risk)"
            for c in result["contributions"]
        )
        lines.append("")
        lines.append("The assessment is COMPLETE. State these figures exactly; invent no others:")
        lines.append(f"- Estimated risk DR is present: {round(result['probability'] * 100)}%")
        lines.append(f"- Risk tier: {result['tier']}")
        lines.append(f"- Recommended action: {result['action']}")
        if top:
            lines.append(f"- Main factors: {top}")
        lines.append("Answer the user's question; do not collect more data.")

    lines.append("")
    lines.append(f'User: "{message}"')
    return "\n".join(lines)


# ---- slot absorption ----------------------------------------------------------------------

def _absorb_slots(session: Session, plan: TurnPlan) -> list[str]:
    """Validate and store extracted slots; return clarification notes for invalid values."""
    notes: list[str] = []

    for name in plan.declined:
        spec = FEATURE_BY_NAME.get(name)
        if spec and not spec.required:
            session.features[spec.key] = None
            if spec.key not in session.imputed:
                session.imputed.append(spec.key)

    for name in _SLOT_NAMES:
        value = getattr(plan.slots, name, None)
        if value is None:
            continue
        spec = FEATURE_BY_NAME[name]
        outcome = validator.validate(spec, ParseResult(value=float(value), confidence="high", source="llm"))
        if outcome.accepted:
            session.features[spec.key] = outcome.value
            if outcome.value is not None and spec.key in session.imputed:
                session.imputed.remove(spec.key)
        elif outcome.message:
            notes.append(outcome.message)
    return notes


def _absorb_symptoms(session: Session, plan: TurnPlan) -> None:
    """Store recognised symptom category codes on the session (validated, de-duplicated)."""
    for code in plan.symptoms:
        if code in symptoms.CATEGORIES and code not in session.symptoms:
            session.symptoms.append(code)


def _present(result) -> str:
    pct = round(result.probability * 100)
    urgency_line = ""
    if result.urgency != "none":
        urgency_line = (
            f"\n- URGENCY (state this clearly and first): {result.urgency_reason}"
            "\n  Emphasise seeking care in that timeframe; this takes priority over the risk number."
        )
    prompt = (
        "The user has just provided all needed information. Completed assessment (FACTS — state the "
        "percentage and tier exactly, invent no other numbers):\n"
        f"- Estimated risk that diabetic retinopathy is present: {pct}%\n"
        f"- Risk tier: {result.tier}\n"
        f"- Recommended next step: {result.action}{urgency_line}\n\n"
        "Write a warm, brief (2-3 sentence) message that shares the risk percentage and tier and "
        "encourages the recommended next step. If there is an URGENCY note, lead with it. Do not "
        "diagnose. Do not list detailed factor numbers (a separate panel shows those). Plain text only."
    )
    try:
        return llm.generate_text(SYSTEM_PROMPT, prompt, temperature=0.5)
    except Exception as exc:
        logger.warning("Result-presentation LLM call failed (%s: %s) — using template.", type(exc).__name__, exc)
        urgent = f"{result.urgency_reason} " if result.urgency_reason else ""
        return (
            f"{urgent}Based on what you shared, your estimated risk that diabetic retinopathy is "
            f"present is {pct}% ({result.tier} risk). {result.action}."
        )


# ---- public API ---------------------------------------------------------------------------

def start(session: Session) -> Turn:
    """Session opener — templated greeting + first question (identical framing for every user)."""
    return conversation.start(session)


def handle(session: Session, message: str) -> Turn:
    # No key -> deterministic rail handles the whole turn (and appends history itself).
    if not llm.is_available():
        return conversation.handle(session, message)

    # Hard safety backstop before spending an LLM call.
    if knowledge.is_medical_advice(message):
        session.history.append({"role": "user", "content": message})
        session.history.append({"role": "assistant", "content": knowledge.deflection()})
        return Turn(messages=[knowledge.deflection()], awaiting=_awaiting(session))

    try:
        plan = llm.generate_structured(SYSTEM_PROMPT, _build_turn_prompt(session, message), TurnPlan, temperature=0.3)
    except Exception as exc:
        logger.warning("LLM turn failed (%s: %s) — falling back to the rule-based rail.", type(exc).__name__, exc)
        return conversation.handle(session, message)

    session.history.append({"role": "user", "content": message})

    # After the result exists, we only answer questions.
    if session.result is not None or session.state == "faq":
        reply = plan.reply.strip() or knowledge.answer(message)
        session.history.append({"role": "assistant", "content": reply})
        return Turn(messages=[reply], awaiting=None)

    # Collecting phase.
    invalid_notes = _absorb_slots(session, plan)
    _absorb_symptoms(session, plan)

    # Cross-field guard (e.g. diabetes duration > age): drop duration (keep age) and re-ask.
    conflict = validator.cross_field_message(session.features)
    if conflict:
        session.features.pop("DM_DURATION", None)
        if "DM_DURATION" in session.imputed:
            session.imputed.remove("DM_DURATION")
        _sync_step(session)
        session.history.append({"role": "assistant", "content": conflict})
        return Turn(messages=[conflict], awaiting=_awaiting(session))

    _sync_step(session)

    if _all_collected(session):
        # One symptom-elicitation turn before assessing — unless the user already volunteered symptoms.
        if not session.symptoms_asked and not session.symptoms:
            session.symptoms_asked = True
            session.history.append({"role": "assistant", "content": SYMPTOM_QUESTION})
            return Turn(messages=[SYMPTOM_QUESTION], awaiting=None)

        session.symptoms_asked = True
        result = conversation._build_result(session)
        session.result = result.model_dump()
        session.state = "faq"
        intro = _present(result)
        session.history.append({"role": "assistant", "content": intro})
        return Turn(messages=[intro, conversation.CLOSING], awaiting=None, result=result)

    messages = [plan.reply.strip()] if plan.reply.strip() else []
    messages += invalid_notes
    if not messages:
        messages = [_missing(session)[0].question]
    session.history.append({"role": "assistant", "content": messages[0]})
    return Turn(messages=messages, awaiting=_awaiting(session))
