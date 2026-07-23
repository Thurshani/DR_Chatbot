# CLAUDE.md — Diabetic Retinopathy Risk Prediction Chatbot

Guidance for Claude Code (and human contributors) when working in this repository.

## What this project is

A conversational system that estimates a **diabetic patient's risk of developing diabetic
retinopathy (DR)** from a few clinical inputs, explains which factors drove the estimate, and offers
actionable counterfactual guidance. It is a **research prototype and triage/risk-communication tool
— it does not diagnose and does not replace an ophthalmological examination.**

Monorepo:
- `frontend/` — React + Vite + TypeScript chat UI.
- `backend/` — Python FastAPI service: conversational parsing, validation, ML prediction, explanation.
- `backend/ml/` — training script that reproduces the model from the NHANES dataset.
- `docs/` — design document, interim report, notebook, dataset, and `PLAN.md`.

## The one non-negotiable architectural rule

**The LLM handles natural language ONLY. It never makes a clinical decision.**

The LLM may converse, extract values, and narrate results *within the diabetic-retinopathy topic
fence* — but it never computes or alters a risk number, never diagnoses, and deflects
treatment/medication questions to a clinician. Prediction and explanation stay deterministic.

The system is a 4-layer pipeline with typed, validated hand-offs between layers:

1. **Conversational** (`services/orchestrator.py`, with `services/parser.py` as fallback) — when a
   key is set, a single structured Gemini call per turn replies naturally and extracts any of the
   four features mentioned (in any order, with corrections), while the backend validates and stores
   them. It stays fenced to DR/diabetes and refuses off-topic input. With no key (or on any LLM
   error) the turn falls back to the deterministic rule-based flow in `conversation.py`, which uses
   the per-feature regex parser. The LLM never computes risk, chooses tiers, or diagnoses.
2. **Validation** (`services/validator.py`) — deterministic range/plausibility checks; re-ask or
   clarify on failure. Nothing reaches the model until it has passed here.
3. **Prediction** (`services/predictor.py`) — the trained scikit-learn Logistic Regression pipeline
   returns a calibrated `P(DR)`, mapped to a Low/Moderate/High risk tier.
4. **Explanation** (`services/explainer.py`) — logistic-regression coefficient contributions (top-3
   factors) plus DiCE counterfactuals over the **modifiable** features only.

When editing, preserve this separation. Do not let the LLM compute risk, choose tiers, generate
recommendations, or alter any numeric output. If the LLM is used to polish the final wording, it must
never change numbers, factor lists, or recommendations.

## Model & data facts (keep these consistent)

- Dataset: NHANES, diabetics only. The **deployed model now trains on the pooled 2005-2008 set
  (~877 usable patients)** — built by `python -m ml.build_pooled_dataset`, which re-derives the same
  4 features + `DR_PRESENT` label from both the 2005-2006 and 2007-2008 retinal-imaging cycles (the
  2005-2006 re-derivation is verified identical to the original **346-patient** core). `train.py`
  prefers the pooled CSV if present, else falls back to the original. Pooling **doesn't raise AUC**
  (the 4 features cap it at ~0.74) but is cross-cycle validated and more robust — see
  `docs/reference/POOLED_EVALUATION_RESULTS.md`.
- Features (five): `RIDAGEYR` (age), `DM_DURATION` (years since diagnosis), `HBA1C` (most recent
  HbA1c %), `BPXSY1` (systolic BP), `BPXDI1` (diastolic BP). HbA1c was added after an ablation showed
  it lifts recall 0.58→0.66 (`docs/reference/RISKFACTOR_ABLATION_RESULTS.md`); BMI/smoking added
  nothing and a fancier model didn't beat LR. Like BP, HbA1c is **optional** — if the user doesn't
  know it, it's median-imputed. Age and diabetes duration remain required.
- Target: `DR_PRESENT` (derived from `OPDURET`; 10 = none, else present). **Never** feed `OPDURET`,
  `DIQ010`, `DID040`, or `SEQN` into the model — that is leakage / meaningless.
- Deployed model: **Logistic Regression** (median-impute → standardize → LR, class-balanced).
  Baselines (RF, XGBoost, MLP) exist for comparison only.
- Risk tiers: `< 0.30` Low, `0.30–0.60` Moderate, `> 0.60` High.
- Modifiable features for counterfactuals: **only** `BPXSY1` / `BPXDI1` (age & duration are immutable);
  plausible CF ranges: systolic 100–180, diastolic 60–110.

## Symptom fusion & research extensions

- **Symptom capture + evidence-based fusion** (`services/symptoms.py`, design in
  `docs/SYMPTOM_FUSION_DESIGN.md`) — **implemented**. The LLM *extracts* symptom category codes from
  free text (language only); the deterministic `services/symptoms.py` applies **likelihood ratios** to
  the ML prior (`posterior odds = prior odds × ∏ LR`, clamped/capped) and derives an **acute-urgency**
  axis from red-flag symptoms. The orchestrator asks one symptom question once the four values are in,
  then `conversation._build_result` fuses: `prior_probability` (model) → `probability` (posterior),
  plus `urgency`/`urgency_reason`/`symptom_adjustments` on `RiskResult`. The rule-based fallback has no
  symptom step (fusion is a no-op there). The LR magnitudes are **provisional/candidate values pending
  supervisor sign-off** — tune them in one place (`SYMPTOMS` in `symptoms.py`). The LLM never computes/
  alters a number or diagnoses; it only recognises and records codes from a fixed vocabulary.
- **NHANES vision merge** (`backend/ml/nhanes_viq_merge.py`, output
  `docs/reference/nhanes_final_with_vision.csv`, dictionary `docs/reference/VISION_MERGE_NOTES.md`) —
  a standalone data-prep utility that left-joins the NHANES 2005–2006 Vision Questionnaire (`VIQ_D`)
  onto our patients by `SEQN` (100% match). It is **not part of the model pipeline** and does not
  change the deployed model; it exists to enable future calibration of symptom likelihood ratios.
  Raw `.xpt` files and the download cache are gitignored (re-fetched by the script).

## Conventions

### Backend (Python)
- Python 3.11+. FastAPI + Pydantic v2. scikit-learn pipelines (imputation/scaling live *inside* the
  pipeline so inference takes raw inputs).
- Config via `pydantic-settings` reading `.env` (see `backend/.env.example`). **Never hardcode or
  commit API keys.** The default LLM model is `gemini-flash-lite-latest` (an alias for the cheapest
  current flash-lite — avoids breakage when a specific version is retired), overridable with
  `GEMINI_MODEL`.
- Type-hint everything. Keep the four service layers decoupled — a layer imports only the layer(s)
  directly below it, never reaches around them.
- Comments sparingly — only for non-obvious clinical/ML logic. The code should read cleanly on its own.
- Run the model trainer before starting the API: `cd backend && python -m ml.train`.

### Frontend (React)
- React + Vite + TypeScript, function components + hooks. No client-side ML or clinical logic — the UI
  only renders what the backend returns.
- The safety disclaimer is always visible.
- Keep API types in `src/types.ts` mirroring the backend Pydantic schemas.

## Local development

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ml.train                      # produces ml/model_artifact/dr_model.pkl
cp .env.example .env                     # add GEMINI_API_KEY (optional — fallback works without it)
uvicorn app.main:app --reload --port 8010   # http://localhost:8010  (docs at /docs)
                                            # (port 8010 avoids Cursor's default :8000)

# Frontend (separate terminal)
cd frontend
npm install
npm run dev                              # http://localhost:5173
```

The app is fully functional **without** an API key (the deterministic parser fallback handles input);
the key only enables richer natural-language understanding.

## Git practices

- **Remote:** `origin` → `https://github.com/Hari25483/Diabetes-Chat-bot.git`. `main` is the default,
  always-releasable branch.
- **Branch per unit of work:** `feat/…`, `fix/…`, `docs/…`, `chore/…`. Never commit features straight
  to `main`; open a PR (or merge with `--no-ff`) so history shows the unit of work.
- **Atomic commits** with imperative subjects (`Add DiCE counterfactual explainer`), body explaining
  *why* when non-obvious. Each commit should build.
- **Never commit** secrets (`.env`), `node_modules/`, virtualenvs, or trained `*.pkl` artifacts — all
  are in `.gitignore`. Regenerate the model with `python -m ml.train`.
- Keep `frontend/` and `backend/` changes in separate commits when practical.
- Commits authored here include a `Co-Authored-By: Claude` trailer.

## Testing / verification

- Model sanity: after `python -m ml.train`, risk must increase monotonically across the three
  reference patients (young/normal < older/hypertensive < high-risk), with the high-risk profile in
  the High tier. (On the pooled model the young/normal profile sits at the Low/Moderate boundary —
  the larger balanced sample is slightly more cautious — so assert ordering + the High tier, not a
  fixed tier for the low profile.)
- Backend: exercise `POST /api/chat` through a full session via `/docs`; verify a High-risk profile
  returns a probability, three contributions, and at least one valid counterfactual. Test messy input
  ("about sixty") and out-of-range ("age 300") → clarify/re-ask. Confirm it works with and without a key.
- Frontend: `npm run dev`, complete a session, confirm disclaimer + result card + counterfactual cards.
