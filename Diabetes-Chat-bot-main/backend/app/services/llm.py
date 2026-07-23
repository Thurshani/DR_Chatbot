"""Thin shared wrapper around the Google Gemini (google-genai) client.

Both the conversational orchestrator and the fallback per-feature parser go through here so
there is a single place that constructs the client and applies model/config settings.
Every call raises on failure; callers decide how to fall back.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from pydantic import BaseModel

from app.config import settings

T = TypeVar("T", bound=BaseModel)


def is_available() -> bool:
    """True when an API key is configured, i.e. the LLM path may be used."""
    return settings.llm_enabled


@lru_cache(maxsize=1)
def _client():
    # Cache the client: google-genai's Client closes its underlying httpx client on GC, so a
    # throwaway `genai.Client(...).models...` fails with "client has been closed". Hold a reference.
    from google import genai

    return genai.Client(api_key=settings.gemini_api_key)


def generate_text(system_instruction: str, prompt: str, *, temperature: float = 0.4) -> str:
    """Plain-text completion. Raises on empty/failed response."""
    from google.genai import types

    client = _client()
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction, temperature=temperature
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Empty response from Gemini")
    return text


def generate_structured(system_instruction: str, prompt: str, schema: type[T], *, temperature: float = 0.2) -> T:
    """Structured completion validated against a Pydantic `schema`. Raises on failure."""
    from google.genai import types

    client = _client()
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Empty response from Gemini")
    return schema.model_validate_json(text)
