"""Conversational layer: extract ONE numeric feature value from a free-text reply.

Uses the Gemini API when a key is configured, otherwise a deterministic regex fallback so
the app is fully functional offline. Per the design's central rule, the LLM may only
*extract* — it never advises, interprets, or diagnoses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from app.config import settings
from app.features import FeatureSpec
from app.services import llm

_CONFIDENCE = {"high", "medium", "low"}

_SKIP_RE = re.compile(
    r"\b(don'?t know|do not know|not sure|no idea|dunno|unknown|can'?t remember|"
    r"skip|prefer not|no clue|unsure)\b",
    re.IGNORECASE,
)
_BP_RE = re.compile(r"(\d{2,3})\s*(?:/|over|on)\s*(\d{2,3})", re.IGNORECASE)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SYSTEM_PROMPT = (
    "You are a strict data-extraction component in a medical chatbot. Your ONLY job is to extract a "
    "single numeric value for the clinical feature named in the request, from the user's message. "
    "You must NOT give medical advice, interpret the value, ask questions, or extract anything else. "
    'Respond with ONLY a JSON object: {"value": <number or null>, "confidence": "high"|"medium"|"low"}. '
    "Use null if no clear value is present. Report the numeric value in the requested unit."
)


@dataclass
class ParseResult:
    value: float | None
    confidence: str          # high / medium / low
    source: str              # "llm" | "fallback"
    skip: bool = False       # user declined to provide a value


def _spelled_number(text: str) -> float | None:
    tokens = re.findall(r"[a-z]+", text.lower())
    total, current, found = 0, 0, False
    for token in tokens:
        if token in _WORD_NUMBERS:
            found = True
            current += _WORD_NUMBERS[token]
        elif token in ("hundred", "hundreds") and found:
            current = max(current, 1) * 100
    total += current
    return float(total) if found else None


def _fallback(feature: FeatureSpec, text: str) -> ParseResult:
    match = _BP_RE.search(text)
    if match:
        value = float(match.group(1) if feature.name == "systolic_bp" else match.group(2))
        return ParseResult(value, "high", "fallback")

    numbers = _NUM_RE.findall(text)
    if numbers:
        return ParseResult(float(numbers[0]), "high" if len(numbers) == 1 else "medium", "fallback")

    spelled = _spelled_number(text)
    if spelled is not None:
        return ParseResult(spelled, "medium", "fallback")

    return ParseResult(None, "low", "fallback")


class _Extraction(BaseModel):
    value: float | None = None
    confidence: Literal["high", "medium", "low"] = "low"


def _llm(feature: FeatureSpec, text: str) -> ParseResult:
    prompt = (
        f"Feature to extract: {feature.label} in {feature.unit} "
        f"(plausible range {feature.min_value:g}-{feature.max_value:g}).\n"
        f'User message: "{text}"'
    )
    result = llm.generate_structured(_SYSTEM_PROMPT, prompt, _Extraction, temperature=0.0)
    confidence = result.confidence if result.confidence in _CONFIDENCE else "low"
    return ParseResult(value=result.value, confidence=confidence, source="llm")


def extract(feature: FeatureSpec, text: str) -> ParseResult:
    """Extract the currently-elicited feature from the user's reply."""
    if _SKIP_RE.search(text):
        return ParseResult(None, "low", "fallback", skip=True)

    if settings.llm_enabled:
        try:
            return _llm(feature, text)
        except Exception:  # network/JSON/SDK errors -> deterministic fallback keeps the app working
            pass
    return _fallback(feature, text)
