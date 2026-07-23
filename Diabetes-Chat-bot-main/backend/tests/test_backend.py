"""Backend verification: model, parser fallback, validation, and a full chat session.

Run from the backend directory:  pytest -q
These tests use the deterministic fallback parser (no API key required).
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.features import FEATURE_BY_NAME
from app.main import app
from app.services import parser, predictor, validator

client = TestClient(app)


# ---- Model ----

def test_reference_patients_map_to_expected_tiers():
    high = {"RIDAGEYR": 70, "DM_DURATION": 25, "BPXSY1": 165, "BPXDI1": 95}
    low_profile = {"RIDAGEYR": 30, "DM_DURATION": 1, "BPXSY1": 110, "BPXDI1": 70}
    p_high = predictor.predict_probability(high)
    p_low = predictor.predict_probability(low_profile)
    assert p_high > p_low
    assert predictor.risk_tier(p_high)[0] == "high"


def test_missing_bp_is_imputed_not_crashing():
    features = {"RIDAGEYR": 60, "DM_DURATION": 10, "BPXSY1": None, "BPXDI1": None}
    prob = predictor.predict_probability(features)
    assert 0.0 <= prob <= 1.0


# ---- Parser (fallback) ----

def test_parser_extracts_plain_number():
    result = parser.extract(FEATURE_BY_NAME["age"], "I'm 65 years old")
    assert result.value == 65 and result.source == "fallback"


def test_parser_splits_blood_pressure():
    sys = parser.extract(FEATURE_BY_NAME["systolic_bp"], "my bp is 150/92")
    dia = parser.extract(FEATURE_BY_NAME["diastolic_bp"], "150 over 92")
    assert sys.value == 150 and dia.value == 92


def test_parser_detects_skip():
    result = parser.extract(FEATURE_BY_NAME["systolic_bp"], "I don't know")
    assert result.skip is True


def test_parser_spelled_number():
    result = parser.extract(FEATURE_BY_NAME["age"], "about sixty")
    assert result.value == 60


# ---- Validation ----

def test_validator_rejects_out_of_range():
    parsed = parser.extract(FEATURE_BY_NAME["age"], "300")
    outcome = validator.validate(FEATURE_BY_NAME["age"], parsed)
    assert not outcome.accepted and outcome.message


def test_validator_imputes_skipped_bp():
    parsed = parser.extract(FEATURE_BY_NAME["systolic_bp"], "not sure")
    outcome = validator.validate(FEATURE_BY_NAME["systolic_bp"], parsed)
    assert outcome.accepted and outcome.imputed and outcome.value is None


def test_validator_reasks_skipped_required_feature():
    parsed = parser.extract(FEATURE_BY_NAME["age"], "no idea")
    outcome = validator.validate(FEATURE_BY_NAME["age"], parsed)
    assert not outcome.accepted


def test_cross_field_rejects_duration_over_age():
    assert validator.cross_field_message({"RIDAGEYR": 20, "DM_DURATION": 21}) is not None
    assert validator.cross_field_message({"RIDAGEYR": 40, "DM_DURATION": 10}) is None
    assert validator.cross_field_message({"RIDAGEYR": 20, "DM_DURATION": 20}) is None  # equal is allowed


def test_duration_over_age_is_reasked_in_conversation():
    sid = client.post("/api/session").json()["session_id"]
    client.post("/api/chat", json={"session_id": sid, "message": "20"})  # age
    body = client.post("/api/chat", json={"session_id": sid, "message": "21 years ago"}).json()  # duration
    assert body["result"] is None
    assert body["awaiting"] == "diabetes_duration"  # duration rejected, re-asked
    assert "line up" in body["messages"][0].lower() or "before birth" in body["messages"][0].lower()


# ---- Suggestion engine: contributions & counterfactuals ----

# Patients that land in moderate/high tiers, so counterfactual recourse is generated.
_RECOURSE_PATIENTS = [
    {"RIDAGEYR": 70, "DM_DURATION": 20, "HBA1C": 9.0, "BPXSY1": 150, "BPXDI1": 70},
    {"RIDAGEYR": 60, "DM_DURATION": 15, "HBA1C": 8.0, "BPXSY1": 140, "BPXDI1": 65},
    {"RIDAGEYR": 65, "DM_DURATION": 18, "HBA1C": 8.5, "BPXSY1": 160, "BPXDI1": 60},
]


def test_counterfactuals_never_recommend_increasing_a_value():
    """Recourse must be actionable *and* safe: it may only ever suggest lowering blood pressure,
    never raising it (a diabetic must not be told to increase their BP), and must reduce risk."""
    from app.services import explainer

    for patient in _RECOURSE_PATIENTS:
        p = predictor.predict_probability(patient)
        tier = predictor.risk_tier(p)[0]
        for cf in explainer.counterfactuals(patient, p, tier):
            for ch in cf.changes:
                assert ch.to_value <= ch.from_value, f"recourse raised {ch.label}: {ch.from_value}->{ch.to_value}"
            # Must lower the estimate by a *visible* amount — never a no-op "32% -> 32%" card.
            assert round(cf.new_probability * 100) < round(p * 100), "recourse must visibly lower the estimate"


def test_immutable_factors_are_flagged_and_not_given_a_risk_verdict():
    """Age & diabetes duration are immutable: they're shown descriptively (vs a typical value),
    not with a 'raising your risk' verdict — even when the model's coefficient sign is
    clinically counterintuitive (e.g. a young age carrying a positive contribution)."""
    from app.services import explainer

    young = {"RIDAGEYR": 35, "DM_DURATION": 1, "HBA1C": 7.0, "BPXSY1": 120, "BPXDI1": 80}
    by_feature = {c.feature: c for c in explainer.feature_contributions(young)}

    for name in ("age", "diabetes_duration"):
        if name in by_feature:
            assert by_feature[name].immutable is True
    # A below-typical immutable value is described as "lower", purely descriptively —
    # independent of the coefficient's (possibly backwards) sign.
    if "age" in by_feature and by_feature["age"].value is not None:
        assert by_feature["age"].comparison == "lower"
    # Actionable clinical measurements keep the immutable=False flag.
    for name in ("hba1c", "systolic_bp", "diastolic_bp"):
        if name in by_feature:
            assert by_feature[name].immutable is False


# ---- Symptom fusion (deterministic) ----

def test_symptom_fusion_math_and_urgency():
    from app.services import symptoms

    # A red-flag with LR>1 raises the estimate and records one adjustment step.
    post, adj = symptoms.fuse(0.34, ["floaters_or_flashes"])
    assert post > 0.34
    assert len(adj) == 1 and adj[0].category == "floaters_or_flashes" and adj[0].red_flag

    # No symptoms -> posterior equals prior; explicit denial nudges it down.
    assert symptoms.fuse(0.5, [])[0] == 0.5
    assert symptoms.fuse(0.5, ["none_denied"])[0] < 0.5

    # Urgency axis + triage override.
    assert symptoms.urgency(["floaters_or_flashes"]) == "days"
    assert symptoms.urgency(["sudden_vision_loss", "central_blur"]) == "emergency"
    assert symptoms.urgency(["central_blur"]) == "none"
    assert "emergency" in symptoms.triage_action("low", "emergency").lower()

    # Unknown / dropped codes are ignored, not fused.
    assert symptoms.fuse(0.5, ["eye_pain_redness", "flashes"])[0] == 0.5

    # Posterior is clamped below 1 even with a strong symptom on a high prior.
    assert symptoms.fuse(0.95, ["sudden_vision_loss"])[0] <= 0.99


# ---- Full API flow ----

def test_full_high_risk_session_returns_result_with_explanations():
    start = client.post("/api/session").json()
    sid = start["session_id"]
    assert start["awaiting"] == "age"

    answers = ["70", "diagnosed 25 years ago", "9", "165", "95"]  # age, duration, HbA1c, systolic, diastolic
    result = None
    state = start["state"]
    for answer in answers:
        body = client.post("/api/chat", json={"session_id": sid, "message": answer}).json()
        state = body["state"]
        if body["result"]:
            result = body["result"]

    assert state == "faq"
    assert result is not None
    assert result["tier"] == "high"
    assert len(result["contributions"]) == 3
    assert len(result["counterfactuals"]) >= 1
    # Every counterfactual must actually lower the risk.
    assert all(cf["new_probability"] < result["probability"] for cf in result["counterfactuals"])


def test_out_of_range_answer_is_reasked():
    sid = client.post("/api/session").json()["session_id"]
    body = client.post("/api/chat", json={"session_id": sid, "message": "300"}).json()
    assert body["awaiting"] == "age" and body["result"] is None


def test_faq_after_result():
    sid = client.post("/api/session").json()["session_id"]
    for answer in ["70", "25", "9", "165", "95"]:
        client.post("/api/chat", json={"session_id": sid, "message": answer})
    body = client.post("/api/chat", json={"session_id": sid, "message": "what is diabetic retinopathy?"}).json()
    assert "retina" in body["messages"][0].lower()


def test_unknown_session_returns_404():
    assert client.post("/api/chat", json={"session_id": "nope", "message": "hi"}).status_code == 404
