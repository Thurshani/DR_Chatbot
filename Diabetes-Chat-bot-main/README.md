# Diabetic Retinopathy Risk Prediction Chatbot

A conversational tool that estimates a **diabetic patient's risk of diabetic retinopathy (DR)** from a
few clinical inputs, explains the contributing factors, and suggests actionable changes. Built as a
monorepo: **React** chat UI + **FastAPI** backend + a **scikit-learn** risk model, with a **Gemini**
LLM used strictly for parsing natural language (never for clinical decisions).

> ⚠️ **Not a medical device.** This is a research prototype for risk communication and triage. It does
> **not** diagnose DR and does not replace an ophthalmological examination.

## Architecture

A four-layer pipeline with typed, validated hand-offs — the LLM handles language only:

| Layer | Module | Responsibility |
|-------|--------|----------------|
| Conversational | `backend/app/services/orchestrator.py` | Gemini (cheapest flash-lite) drives a fenced conversation + slot-filling; regex/rule fallback with no key |
| Validation | `backend/app/services/validator.py` | Clinical range/plausibility checks; re-ask/clarify |
| Prediction | `backend/app/services/predictor.py` | Logistic Regression pipeline → `P(DR)` → Low/Moderate/High tier |
| Explanation | `backend/app/services/explainer.py` | Top-3 coefficient contributions + DiCE counterfactuals |

**Model:** trained on the NHANES dataset (346 diabetics; features = age, diabetes duration, systolic &
diastolic BP). Logistic Regression is the deployed model (test AUC ≈ 0.76).

## Repository layout

```
├── frontend/          React + Vite + TypeScript chat UI
├── backend/
│   ├── app/           FastAPI application (routers + service layers)
│   ├── ml/            Model training script (reproduces the notebook)
│   ├── data/          nhanes_final_dataset.csv
│   └── tests/
└── docs/              Design document, interim report, notebook, PLAN.md
```

## Quick start

### Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ml.train                 # → ml/model_artifact/dr_model.pkl
cp .env.example .env               # optionally add GEMINI_API_KEY
uvicorn app.main:app --reload --port 8010   # http://localhost:8010  (Swagger at /docs)
```

### Frontend
```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

The chatbot works **without** an API key (a deterministic parser handles input). Adding
`GEMINI_API_KEY` enables richer natural-language understanding.

## License / attribution

Research project — Team SmartEdge, University of Moratuwa. Dataset: NHANES (public).
See `docs/` for the full design document and interim report.
