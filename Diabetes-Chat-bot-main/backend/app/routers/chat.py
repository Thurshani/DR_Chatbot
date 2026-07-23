"""Chat API: start a session, exchange messages, reset."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app import session as session_store
from app.features import FEATURES
from app.schemas import ChatRequest, ChatResponse, SessionStartResponse
from app.services import orchestrator

router = APIRouter(prefix="/api", tags=["chat"])

TOTAL_FEATURES = len(FEATURES)


def _collected(session: session_store.Session) -> int:
    return sum(1 for feature in FEATURES if feature.key in session.features)


@router.post("/session", response_model=SessionStartResponse)
def start_session() -> SessionStartResponse:
    session = session_store.create()
    turn = orchestrator.start(session)
    return SessionStartResponse(
        session_id=session.id,
        state=session.state,
        messages=turn.messages,
        awaiting=turn.awaiting,
        collected=_collected(session),
        total=TOTAL_FEATURES,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    session = session_store.get(request.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session_id — start a new session.")
    turn = orchestrator.handle(session, request.message)
    return ChatResponse(
        session_id=session.id,
        state=session.state,
        messages=turn.messages,
        awaiting=turn.awaiting,
        result=turn.result,
        collected=_collected(session),
        total=TOTAL_FEATURES,
    )


@router.delete("/session/{session_id}", status_code=204)
def end_session(session_id: str) -> None:
    session_store.drop(session_id)
