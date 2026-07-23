"""Static knowledge base for the session-end Q&A (design doc §3.5).

Answers general questions about DR, the factors, and screening. Deflects anything that
would amount to diagnosis, treatment, or medication advice to "consult a clinician".
"""
from __future__ import annotations

import re

_DEFLECT = (
    "That's an important question, but it's beyond what I can safely advise on — it depends on your "
    "individual medical situation. Please discuss it with your doctor or an ophthalmologist."
)

_DEFLECT_PATTERNS = re.compile(
    r"\b(treat|treatment|medication|medicine|drug|dose|dosage|surgery|inject|prescri|cure|"
    r"should i take|do i have|diagnos)\b",
    re.IGNORECASE,
)

# (keywords, answer). First matching entry wins.
_FAQ: list[tuple[tuple[str, ...], str]] = [
    (
        ("what is", "diabetic retinopathy", "dr", "explain"),
        "Diabetic retinopathy is damage to the blood vessels in the retina caused by high blood sugar "
        "over time. It's a leading cause of vision loss in people with diabetes, but early detection "
        "and good control of risk factors can prevent serious damage.",
    ),
    (
        ("duration", "how long", "years",),
        "The number of years you've had diabetes is the strongest risk factor in this model — the "
        "longer the exposure to high blood sugar, the higher the risk of retinal damage.",
    ),
    (
        ("blood pressure", "bp", "systolic", "diastolic", "hypertension"),
        "High blood pressure adds strain to the small vessels in the retina, which is why it raises DR "
        "risk. Keeping blood pressure in a healthy range is one of the modifiable ways to lower risk.",
    ),
    (
        ("age", "older", "how old"),
        "Age is a contributing factor: risk tends to rise with age, though it usually matters less than "
        "how long you've had diabetes.",
    ),
    (
        ("screen", "how often", "eye test", "check", "exam"),
        "General guidance is a dilated eye exam at least once a year for people with diabetes, or sooner "
        "if a clinician advises it. Your result above suggests how soon to seek a review.",
    ),
    (
        ("counterfactual", "lower", "reduce", "what can i do", "prevent", "improve"),
        "The suggestions above show how lowering your blood pressure could reduce the model's estimated "
        "risk. Blood pressure and blood-sugar control, together with regular screening, are the main "
        "levers — a clinician can help you plan the specifics.",
    ),
    (
        ("accurate", "reliable", "how good", "trust", "certain"),
        "This is a research prototype trained on a small dataset (346 people), so treat the percentage as "
        "a rough guide, not a diagnosis. It's meant to help you decide how soon to seek professional "
        "screening.",
    ),
]


def is_medical_advice(message: str) -> bool:
    """True if the message is asking for diagnosis/treatment/medication advice."""
    return bool(_DEFLECT_PATTERNS.search(message))


def deflection() -> str:
    return _DEFLECT


def grounding_facts() -> str:
    """Curated facts the conversational LLM must stay consistent with."""
    return "\n".join(f"- {response}" for _, response in _FAQ)


def answer(message: str) -> str:
    text = message.lower()
    if _DEFLECT_PATTERNS.search(text):
        return _DEFLECT
    for keywords, response in _FAQ:
        if any(keyword in text for keyword in keywords):
            return response
    return (
        "I can answer general questions about diabetic retinopathy, why age, diabetes duration, or blood "
        "pressure matter, or how often to get screened. For anything about diagnosis or treatment, please "
        "consult a clinician."
    )
