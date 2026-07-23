"""FastAPI application entry point."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import chat
from app.services import predictor

app = FastAPI(
    title="Diabetic Retinopathy Risk Prediction Chatbot",
    description="Conversational DR risk triage. The LLM handles language only; clinical decisions "
    "come from a deterministic scikit-learn model. Not a diagnostic device.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)


@app.get("/health", tags=["health"])
def health() -> dict[str, object]:
    try:
        artifact = predictor.load_artifact()
        model_ready, model_name = True, artifact.get("best_model_name")
    except FileNotFoundError:
        model_ready, model_name = False, None
    return {
        "status": "ok",
        "model_ready": model_ready,
        "model": model_name,
        "llm_enabled": settings.llm_enabled,
        "llm_model": settings.gemini_model if settings.llm_enabled else None,
    }
