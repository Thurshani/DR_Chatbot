"""Orchestrator tests with the Gemini call mocked (no network).

Covers multi-slot extraction, corrections, the topic fence, medical-advice deflection,
completion, and the no-key / LLM-error fallback to the deterministic rail.
"""
from __future__ import annotations

import pytest

from app import session as session_store
from app.services import orchestrator
from app.services.orchestrator import Slots, TurnPlan


def _use_llm(monkeypatch, plans, text="Here is your estimate."):
    """Force the LLM path and feed a queue of canned TurnPlans."""
    queue = list(plans)
    monkeypatch.setattr("app.services.llm.is_available", lambda: True)
    monkeypatch.setattr("app.services.llm.generate_text", lambda *a, **k: text)
    monkeypatch.setattr(
        "app.services.llm.generate_structured", lambda *a, **k: queue.pop(0)
    )


def test_multi_slot_extraction_completes(monkeypatch):
    _use_llm(
        monkeypatch,
        [
            TurnPlan(reply="Got it.", slots=Slots(age=70, diabetes_duration=25, hba1c=8.0, systolic_bp=165, diastolic_bp=95), ready_to_assess=True),
            TurnPlan(reply="Thanks.", symptoms=["none_denied"]),
        ],
    )
    s = session_store.create()
    turn = orchestrator.handle(s, "I'm 70, diagnosed 25 years ago, A1c 8, BP 165 over 95")
    # A one-turn symptom question is asked before the assessment is computed.
    assert turn.result is None and s.state == "collecting"
    turn = orchestrator.handle(s, "no symptoms")
    assert s.state == "faq"
    assert turn.result is not None
    assert turn.result.tier == "high"
    assert {"RIDAGEYR", "DM_DURATION", "BPXSY1", "BPXDI1"} <= set(s.features)


def test_symptom_raises_risk_and_sets_urgency(monkeypatch):
    _use_llm(
        monkeypatch,
        [
            TurnPlan(reply="Got it.", slots=Slots(age=52, diabetes_duration=8, hba1c=7.0, systolic_bp=130, diastolic_bp=82), ready_to_assess=True),
            TurnPlan(reply="Noted.", symptoms=["floaters_or_flashes"]),
        ],
    )
    s = session_store.create()
    orchestrator.handle(s, "52, 8 years, A1c 7, 130/82")  # -> asks the symptom question
    turn = orchestrator.handle(s, "I suddenly have a shower of new floaters")
    r = turn.result
    assert r is not None
    assert r.probability > r.prior_probability            # the symptom raised the estimate
    assert r.urgency == "days"                             # red-flag drives the urgency axis
    assert any(a.category == "floaters_or_flashes" for a in r.symptom_adjustments)


def test_correction_overwrites_previous_value(monkeypatch):
    _use_llm(
        monkeypatch,
        [
            TurnPlan(reply="Thanks.", slots=Slots(age=70)),
            TurnPlan(reply="Updated.", slots=Slots(age=60)),
        ],
    )
    s = session_store.create()
    orchestrator.handle(s, "I'm 70")
    assert s.features["RIDAGEYR"] == 70
    orchestrator.handle(s, "actually I'm 60")
    assert s.features["RIDAGEYR"] == 60


def test_offtopic_captures_nothing(monkeypatch):
    _use_llm(
        monkeypatch,
        [TurnPlan(reply="I'm here to help with your DR risk — shall we continue?", on_topic=False, category="offtopic", slots=Slots())],
    )
    s = session_store.create()
    turn = orchestrator.handle(s, "who won the football match?")
    assert s.features == {}
    assert s.state == "collecting"
    assert "DR" in turn.messages[0] or "continue" in turn.messages[0].lower()


def test_declined_bp_is_imputed(monkeypatch):
    _use_llm(monkeypatch, [TurnPlan(reply="No problem.", slots=Slots(), declined=["systolic_bp"])])
    s = session_store.create()
    orchestrator.handle(s, "I don't know my blood pressure")
    assert s.features.get("BPXSY1") is None
    assert "BPXSY1" in s.imputed


def test_medical_advice_deflected_without_calling_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM must not be called for medical-advice deflection")

    monkeypatch.setattr("app.services.llm.is_available", lambda: True)
    monkeypatch.setattr("app.services.llm.generate_structured", boom)
    s = session_store.create()
    turn = orchestrator.handle(s, "what medication should I take for this?")
    assert s.features == {}
    assert "doctor" in turn.messages[0].lower() or "ophthalmologist" in turn.messages[0].lower()


def test_no_key_falls_back_to_rule_based(monkeypatch):
    monkeypatch.setattr("app.services.llm.is_available", lambda: False)
    s = session_store.create()
    turn = orchestrator.handle(s, "70")  # rule-based rail asks age first, so this fills age
    assert s.features["RIDAGEYR"] == 70
    assert turn.awaiting == "diabetes_duration"


def test_llm_error_falls_back_to_rule_based(monkeypatch):
    monkeypatch.setattr("app.services.llm.is_available", lambda: True)
    monkeypatch.setattr("app.services.llm.generate_structured", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    s = session_store.create()
    turn = orchestrator.handle(s, "70")
    assert s.features["RIDAGEYR"] == 70  # deterministic rail recovered the turn
    assert turn.awaiting == "diabetes_duration"


def test_cross_field_conflict_drops_duration_and_reasks(monkeypatch):
    _use_llm(monkeypatch, [TurnPlan(reply="Got it.", slots=Slots(age=20, diabetes_duration=21))])
    s = session_store.create()
    turn = orchestrator.handle(s, "I'm 20 and have had diabetes for 21 years")
    assert turn.result is None
    assert "DM_DURATION" not in s.features       # impossible duration dropped
    assert s.features.get("RIDAGEYR") == 20       # age kept
    assert "line up" in turn.messages[0].lower() or "before birth" in turn.messages[0].lower()


def test_faq_answers_after_result(monkeypatch):
    _use_llm(
        monkeypatch,
        [
            TurnPlan(reply="Got it.", slots=Slots(age=70, diabetes_duration=25, hba1c=8.0, systolic_bp=165, diastolic_bp=95), ready_to_assess=True),
            TurnPlan(reply="Thanks.", symptoms=["none_denied"]),
            TurnPlan(reply="Mostly your long diabetes duration is driving it.", category="question"),
        ],
    )
    s = session_store.create()
    orchestrator.handle(s, "70, 25 years, A1c 8, 165/95")   # -> asks the symptom question
    orchestrator.handle(s, "no symptoms")            # -> builds the result
    turn = orchestrator.handle(s, "why is my risk high?")
    assert turn.result is None
    assert "duration" in turn.messages[0].lower()
