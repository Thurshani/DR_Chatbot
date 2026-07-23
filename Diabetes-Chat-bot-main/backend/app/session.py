"""In-memory session store. Sufficient for the prototype; swap for Redis/DB to scale."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    id: str
    step: int = 0                                   # index into features.FEATURES
    features: dict[str, float | None] = field(default_factory=dict)
    imputed: list[str] = field(default_factory=list)
    state: str = "collecting"
    history: list[dict[str, str]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    symptoms: list[str] = field(default_factory=list)   # symptom category codes (see services/symptoms.py)
    symptoms_asked: bool = False                          # have we run the symptom-elicitation step?


_SESSIONS: dict[str, Session] = {}


def create() -> Session:
    session = Session(id=uuid.uuid4().hex)
    _SESSIONS[session.id] = session
    return session


def get(session_id: str) -> Session | None:
    return _SESSIONS.get(session_id)


def drop(session_id: str) -> None:
    _SESSIONS.pop(session_id, None)
