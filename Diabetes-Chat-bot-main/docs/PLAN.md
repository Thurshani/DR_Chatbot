# DR Risk Prediction Chatbot — Implementation Plan

## Context

Team SmartEdge's design document specifies a **conversational system that estimates a diabetic
patient's risk of diabetic retinopathy (DR)** from a few clinical inputs, explains which factors
drove the estimate, and gives actionable counterfactual guidance. The provided Colab notebook
already trains/compares four models on the NHANES CSV (346 patients, 4 features) and finds
**Logistic Regression** best (test AUC 0.76, recall 0.67). What does *not* yet exist is the running
application: the conversational, validation, prediction-serving, and explanation layers, plus a UI.

This plan builds that application as **React (frontend) + FastAPI (backend) + scikit-learn model**,
faithfully implementing the design document's central safety principle: **the LLM handles language
only and never makes a clinical decision.** Scope is the risk-prediction chatbot only (image
analysis and stage classification are out of scope). The parser uses an LLM with a deterministic
regex fallback so the app runs with or without an API key. The model is trained locally from the CSV.

## Architecture — 4-layer pipeline (from design doc §2.3)

```
User (React chat) ──HTTP──▶ FastAPI
                              │
        ┌─────────────────────┼──────────────────────────────────────┐
        │ 1. Conversational   │  LLM parser (Gemini) OR regex fallback │  free text ─▶ {value, confidence}
        │ 2. Validation       │  Pydantic + range/missing rules        │  clinical-plausibility gate
        │ 3. Prediction       │  loaded sklearn LR pipeline            │  features ─▶ P(DR), risk tier
        │ 4. Explanation      │  LR coef contributions + DiCE CFs      │  top factors + recourse
        └────────────────────────────────────────────────────────────┘
```
The LLM appears **only** in layer 1 (parsing) and optionally in final response polishing — never in
prediction or explanation. Every hand-off between layers is a typed, validated boundary.

## Repository layout

```
NLP_Diabe/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app, CORS, routers
│   │   ├── config.py              # pydantic-settings (GOOGLE_API_KEY, model path)
│   │   ├── schemas.py             # Pydantic: FeatureName, ChatRequest/Response, RiskResult
│   │   ├── session.py             # in-memory session store + conversation state
│   │   ├── routers/chat.py        # POST /api/chat, POST /api/session (reset)
│   │   └── services/
│   │       ├── conversation.py    # deterministic state machine / orchestrator
│   │       ├── parser.py          # LLM (Gemini) extractor + regex fallback
│   │       ├── validator.py       # range checks, median-impute, clarify branch
│   │       ├── predictor.py       # load dr_model.pkl → probability + tier
│   │       ├── explainer.py       # coefficient contributions + DiCE counterfactuals
│   │       └── knowledge.py       # static FAQ knowledge base (session-end Q&A)
│   ├── ml/
│   │   └── train.py               # reproduces notebook → model_artifact/dr_model.pkl
│   ├── data/nhanes_final_dataset.csv   # copied from project root
│   ├── requirements.txt
│   └── .env.example               # GOOGLE_API_KEY=...
├── frontend/                      # React + Vite + TypeScript
│   └── src/
│       ├── App.tsx
│       ├── api/client.ts          # fetch wrapper to /api/chat
│       ├── types.ts
│       └── components/            # ChatWindow, MessageBubble, RiskResultCard,
│                                  # ContributionList, CounterfactualCard, Disclaimer
└── README.md                      # setup + run instructions for both tiers
```

## Backend details

### ML training (`ml/train.py`) — reproduces the notebook
- Load `nhanes_final_dataset.csv`; drop the row with `DM_DURATION < 0` (the DID040=666 sentinel error).
- `FEATURES = ['RIDAGEYR','DM_DURATION','BPXSY1','BPXDI1']`, `TARGET = 'DR_PRESENT'`.
- Pipeline = `SimpleImputer(median)` → `StandardScaler` → `LogisticRegression(class_weight='balanced', max_iter=1000)`.
- Fit on **all** rows (deployment artifact, per notebook §14). Pickle a dict matching the notebook's
  `deployment_artifact`: `pipeline`, `features`, `best_model_name`, `feature_ranges`,
  `risk_thresholds {low:0.30, moderate:0.60}`, `training_n`, `positive_rate`.
- Also persist the cleaned training DataFrame (needed by DiCE) alongside the artifact.
- Run once during setup: `python -m ml.train`.

### Conversation state machine (`services/conversation.py`)
Deterministic order (design doc §3): `GREET → ASK_AGE → ASK_DURATION → ASK_SYSTOLIC → ASK_DIASTOLIC
→ RESULT → FAQ`. Session state = `{feature dict, current_step, history}` kept server-side keyed by
`session_id`. Opening/step messages are **templated, not LLM-generated** (identical framing per doc §3.1).

### Parser (`services/parser.py`)
- If `GOOGLE_API_KEY` present: call Gemini (`google-generativeai`, JSON mode) with a system prompt
  constrained to *extract the one currently-elicited feature* and self-report `confidence`
  (high/medium/low). Reject/retry on malformed JSON (doc §3.2.1, §5.4).
- Fallback (always available): regex numeric extraction, with `"120/80"` split into systolic/diastolic.
- Output: `{feature, value, confidence, source}`.

### Validation (`services/validator.py`)
Ranges from doc §3.2.2: age 18–100, duration 0–70, systolic 70–250, diastolic 40–150. Out-of-range →
re-ask & confirm; low confidence / parse fail → clarify; missing BP → median-impute from training
median (predictor handles this, pipeline already median-imputes).

### Predictor (`services/predictor.py`)
Load artifact once at startup. `predict_proba` → `P(DR)`. Map to tier (doc §3.3):
`<0.30 Low → routine annual`, `0.30–0.60 Moderate → schedule ophthalmology review`,
`>0.60 High → prompt ophthalmology consultation`.

### Explainer (`services/explainer.py`)
- **Contributions:** `LR.coef_` (standardised space) × standardised feature values; report top-3 with
  direction (increases/decreases risk) — doc §3.4.
- **Counterfactuals (DiCE):** vary **only** `BPXSY1`/`BPXDI1` (age & duration immutable), permitted
  range systolic 100–180 / diastolic 60–110, request 2 diverse CFs flipping to low-risk (doc §5.3).
  **Deterministic fallback** if DiCE fails: search minimal BP reductions that push `P(DR)` below 0.30.
  Only generated for Moderate/High results.

### API contract
`POST /api/chat  {session_id, message}` → `{session_id, state, bot_messages[], result?}` where
`result = {probability, tier, action, contributions[], counterfactuals[]}`. `POST /api/session` resets.
Auto-docs at `/docs`. CORS open to the Vite dev origin.

## Frontend details
React + Vite + TypeScript single-page chat. Persistent **disclaimer banner** ("not a doctor, does not
diagnose", doc §2.2). Components: message list (user/bot bubbles), a rich **RiskResultCard**
(tier-coloured risk %, action line), **ContributionList** (top-3 factors), **CounterfactualCard**
(each recourse path as "if systolic 150→135, risk drops to X%"), and the input box. State: session_id
in memory, message history, loading indicator. `api/client.ts` calls the backend; no ML logic client-side.
I'll load the `frontend-design` skill before building UI for a polished, theme-aware result.

## Build order
1. `backend/ml/train.py` → produce & sanity-check `dr_model.pkl` (verify with the notebook's 3 test patients).
2. Predictor + Pydantic schemas + FastAPI skeleton with a hardcoded feature vector → confirm end-to-end predict.
3. Validation + conversation state machine + parser (fallback first, then Gemini) → full text pipeline.
4. Explainer (contributions, then DiCE + fallback).
5. React chat UI wired to `/api/chat`.
6. FAQ knowledge base + response polishing + README.

## Verification
- **Model:** `python -m ml.train` then assert the notebook's 3 sample patients yield the expected
  Low/Moderate/High tiers; confirm artifact keys.
- **Backend:** `uvicorn app.main:app --reload`; exercise `/api/chat` via `/docs` through a full session
  (typed answers like "I'm 65", "diagnosed 15 years ago", "150 over 92") → returns a High-tier result
  with 3 contributions and ≥1 valid counterfactual. Test messy input ("about sixty") and out-of-range
  ("age 300") → clarify/re-ask. Run once with and once without `GOOGLE_API_KEY` to prove the fallback.
- **Frontend:** `npm run dev`; complete a session in the browser; confirm disclaimer, tier colour,
  factors, and counterfactual cards render.

## Planned extension — symptom capture & fusion (design-only)

Detailed in `SYMPTOM_FUSION_DESIGN.md`. Adds a conversational symptom step whose values feed a
**deterministic** Bayesian fusion (`posterior odds = ML prior odds × ∏ literature LRs`) plus an
acute-urgency axis — the LLM only extracts symptom categories from free text, never decides.
Presented as two axes (chronic risk × urgency). Awaiting supervisor sign-off on the likelihood-ratio
values before implementation. Companion data prep (`backend/ml/nhanes_viq_merge.py` →
`reference/nhanes_final_with_vision.csv`, notes in `reference/VISION_MERGE_NOTES.md`) merges the
NHANES Vision Questionnaire onto our patients for later LR calibration; it does not change the model.

## Notes / non-goals
- Not a diagnostic device; advisory triage only, with disclaimers surfaced every session.
- Out of scope: retinal image CNN, stage classification, user-auth, production deployment.
- Persistence: session state in-memory for the prototype (SQLite logging can be added later per doc §6).
