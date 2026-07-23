# NHANES Vision-Questionnaire Merge — Data Dictionary & Caveats

Companion to `nhanes_final_with_vision.csv`, produced by `backend/ml/nhanes_viq_merge.py`.

## What this is

Our core dataset (`nhanes_final_dataset.csv`, 349 diabetic patients) preserves the NHANES
person id **`SEQN`**, so it can be joined back to any other NHANES 2005–2006 file for the same
people. This merge pulls in the **self-reported vision items** from the Vision Questionnaire and
attaches them to our patients — real data for the same individuals, no fabrication.

**This does not change the deployed model.** It's a research artifact for exploring whether
self-reported vision symptoms add signal, and for later *calibrating* symptom likelihood ratios
against real DR outcomes (see `../SYMPTOM_FUSION_DESIGN.md`).

## Source

| Item | Value |
|---|---|
| Cycle | NHANES 2005–2006 ("D") — our SEQN range 31132–41468 falls inside it |
| File | `VIQ_D.xpt` — Vision Questionnaire (self-report) |
| URL | `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/VIQ_D.xpt` |
| Codebook | `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/VIQ_D.htm` |
| Join key | `SEQN` (left join — all 349 patients kept) |
| **Match rate** | **349 / 349 (100%)** — every patient has vision-questionnaire data; **0 missing** on all merged columns |

To reproduce: `cd backend && python -m ml.nhanes_viq_merge` (re-downloads the XPT to a
gitignored cache and rewrites the CSV).

## Merged variables

### Self-reported vision *symptoms / function* — usable as candidate features

These describe how the person experiences their vision. Genuine self-reported symptoms.

| Variable | Meaning | Coding |
|---|---|---|
| `VIQ031` | General condition of eyesight (self-rated) | 1 Excellent · 2 Good · 3 Fair · 4 Poor · 5 Very poor · 7 Refused · 9 Don't know |
| `VIQ041` | How much of the time worry about eyesight | 0 None · 1 A little · 2 Some · 3 Most · 4 All of the time · 7/9 Ref/DK |
| `VIQ051A` | Difficulty reading ordinary newsprint | 1 None · 2 A little · 3 Moderate · 4 Extreme · 5 Unable due to eyesight · 6 Doesn't do (other) · 77/99 Ref/DK |
| `VIQ051B` | Difficulty with up-close work / hobbies | same 1–6 scale as VIQ051A |
| `VIQ051C` | Difficulty on steps/curbs in dim light | same 1–6 scale |
| `VIQ051D` | Difficulty noticing objects to the side (peripheral) | same 1–6 scale |
| `VIQ051E` | Difficulty finding an object on a crowded shelf | same 1–6 scale |
| `VIQ056` | Difficulty driving in daytime, familiar places | 1–6 scale + 7 Never drove |
| `VIQ061` | Vision limits how long can do daily activities | 0 None · 1 A little · 2 Some · 3 Most · 4 All · 7/9 Ref/DK |

**Descriptive signal (illustrative, not causal):** DR-present rate rises monotonically with
worse self-rated eyesight — 40% (Excellent) → 46% (Good) → 45% (Fair) → 68% (Poor) → 75% (Very
poor). Encouraging, but see the caveat below: this largely reflects *established* disease.

### Self-reported *diagnosed comorbidities* — use with care (confounders, not symptoms)

These are other diagnosed eye conditions, not symptoms and not DR. They may confound.

| Variable | Meaning | Coding | In our 349 |
|---|---|---|---|
| `VIQ071` | Ever had a cataract operation | 1 Yes · 2 No · 7/9 Ref/DK | 72 yes |
| `VIQ090` | Ever told had glaucoma | 1 Yes · 2 No · 7/9 Ref/DK | 38 yes |
| `VIQ310` | Ever told had (age-related) macular degeneration | 1 Yes · 2 No · 7/9 Ref/DK | 16 yes |

## ⚠️ Leakage & validity caveats — READ before modeling

1. **No direct label leakage from VIQ_D.** The Vision Questionnaire contains **no**
   "ever told you had diabetic retinopathy / diabetic eye disease" item, so nothing here *is*
   the label `DR_PRESENT` (which is derived from the ophthalmology exam `OPDURET`). Good.

2. **Reverse causation / late-disease signal.** Self-reported vision items reflect *current*
   visual function, which is degraded by **advanced** DR (and by cataract, AMD, refractive
   error, ageing). So they are better markers of *established/advanced* disease than of *early
   risk*. Treating them as risk *predictors* risks learning "bad vision ⇒ already has DR,"
   which is circular for a screening tool meant to flag people *before* they notice symptoms.
   This is exactly why the design uses symptoms as an **urgency / posterior-adjustment layer**,
   not as raw model features. See `../SYMPTOM_FUSION_DESIGN.md`.

3. **Comorbidity confounding.** `VIQ071/090/310` (cataract, glaucoma, AMD) independently harm
   vision and correlate with age; don't let them proxy for DR.

4. **Sentinel codes.** `7/77` = Refused, `9/99` = Don't know, `.` = Missing. These must be
   handled (dropped or explicitly modeled) — never averaged in as if numeric. (In *our* 349
   the merged columns happen to have 0 missing, but any refit code must still guard them.)

5. **Do NOT merge measured visual acuity (`VIX_D`) as a feature.** The Vision *Exam* file
   (`VIX_D.xpt`) has objective acuity (`VIDRVA`/`VIDLVA`) — an even stronger late-disease proxy
   and closer to leakage. It is intentionally **not** merged here.

## Bottom line

The join is clean and complete (100% match, 0 missing). The self-reported items are legitimate
real data and useful for research, **but they signal advanced disease** — so the sound use is a
transparent symptom/urgency layer on top of the validated risk model, not a fifth risk feature.
If you later want the model itself to be symptom-aware, this file is the starting point, with the
caveats above applied.
