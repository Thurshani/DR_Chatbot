# Design Spec — Conversational Symptom Capture & Evidence-Based Fusion

**Status:** **implemented** (`backend/app/services/symptoms.py` + orchestrator/result wiring).
The likelihood-ratio magnitudes in §5 remain **provisional/candidate values pending supervisor +
literature sign-off** — they live in one place (`SYMPTOMS` in `symptoms.py`) and are trivially tunable.
**Author:** SmartEdge DR chatbot team · **Scope:** the risk-prediction chatbot (no image analysis).
**Companion data work:** `reference/VISION_MERGE_NOTES.md` (NHANES vision merge, for later LR calibration).

---

## 1. Why — and the honest reframing of the novelty

The project's intended novelty is *"including symptoms in the chatbot."* A naïve version of that
("if the user mentions floaters, print an urgent message") is just hard-coded rules and undersells
the idea. The interim report itself criticises existing tools for *"rule-based logic and subjective
symptom scoring without structured ML."*

So we state the novelty precisely and defensibly:

> **A conversational, multi-signal DR triage that fuses a calibrated ML risk estimate (from clinical
> risk factors) with an evidence-based symptom assessment, keeps the two mathematically separated
> and auditable, and communicates them together as risk × urgency.**

That is exactly the gap the interim report identifies, and — crucially — it is achievable *honestly*
with the data and evidence we can actually obtain.

## 2. The one hard constraint we must respect

**We cannot learn symptom weights from our 349 NHANES patients.** That dataset has no symptom fields
paired with the DR label; inventing them would be fabricating data. Two consequences shape the whole
design:

1. **Symptom weights come from published evidence (likelihood ratios), not from fitting our data.**
2. **Early DR is usually asymptomatic.** Symptoms (floaters, blur, sudden loss) mark *advanced /
   sight-threatening* disease far better than *early risk*. Therefore symptoms belong as an
   **urgency layer and a posterior adjustment**, never as a fifth raw feature in the risk model.
   (Our NHANES vision merge confirms the trap: self-rated "very poor" eyesight co-occurs with a 75%
   DR rate vs 40% for "excellent" — a strong signal that is mostly *established disease*, i.e. the
   thing a screening tool is supposed to catch *before* it shows up. See `VISION_MERGE_NOTES.md` §⚠️.)

## 3. Architecture — symptoms slot into the existing safety pipeline unchanged

The non-negotiable rule stands: **the LLM handles language only; it never computes or alters a
clinical number.** Symptoms add one language step and one deterministic step — nothing else moves.

```
                         ┌──────────────── LANGUAGE (LLM) ────────────────┐
User free text  ──▶  Orchestrator turn: reply + extract risk-factor slots  + extract SYMPTOM mentions
                         └────────────────────────────────────────────────┘
                                              │  (structured, validated hand-off)
        ┌─────────────────────────── DETERMINISTIC (no LLM) ───────────────────────────┐
        │  predictor.py         → P(DR) prior from risk factors (unchanged)             │
        │  symptoms.py  (NEW)   → map symptom categories → likelihood ratios            │
        │                       → Bayesian fusion: posterior odds = prior × ∏ LR        │
        │                       → red-flag scan → acute-urgency level                   │
        │  explainer.py         → per-symptom shift ("floaters: 34%→61%") + factors     │
        └──────────────────────────────────────────────────────────────────────────────┘
                                              │
                            Dual-axis result: chronic risk × acute urgency  →  action + timeframe
```

The LLM's *only* new job is turning *"things look wavy in the middle and there are little dark
specks drifting"* into structured categories `{metamorphopsia, floaters}`. That is language
extraction — identical in spirit to how it already extracts age/BP. The clinical mathematics
(which LR, how it moves the number, what urgency it triggers) live in a new deterministic module.

## 4. Symptom taxonomy (what we ask about / recognise)

> **Implemented set (6 categories).** To keep the LLM's free-text→code mapping unambiguous, the
> vocabulary was trimmed to six, merging closely-related presentations:
> `sudden_vision_loss` (incl. a curtain/shadow, **emergency**), `floaters_or_flashes` (**days**),
> `central_blur`, `metamorphopsia`, `scotoma` (chronic), and `none_denied`. Dropped as
> low-specificity or redundant: `eye_pain_redness`, `impaired_color`, `fluctuating_vision` (and the
> separate `curtain_shadow`/`flashes` codes, now folded into the two above). The fuller clinical menu
> below is retained as rationale; the live `SYMPTOMS` table in `symptoms.py` is the source of truth.

Two clinically distinct groups. The distinction is the backbone of the "two axes" design.

**A. Acute red-flags → drive URGENCY (can override a low risk score).** These suggest
sight-threatening events (vitreous haemorrhage, tractional retinal detachment) needing prompt care.

| Category | Plain-language cues the LLM maps from |
|---|---|
| `sudden_vision_loss` | "lost vision suddenly", "went dark", "can't see out of one eye since today" |
| `curtain_shadow` | "a curtain / shadow coming across", "part of my vision is blocked" |
| `flashes` | "flashing lights", "lightning streaks", "sparkles" |
| `sudden_floaters` | "a shower of new spots/specks", "sudden cobwebs", "lots of new floaters" |
| `eye_pain_redness` | "painful red eye", "severe eye ache" (neovascular-glaucoma flag) |

**B. Chronic/gradual → nudge the RISK posterior (usually indicate macular oedema / established DR).**

| Category | Plain-language cues |
|---|---|
| `central_blur` | "blurry in the middle", "hard to read / see faces" |
| `metamorphopsia` | "straight lines look wavy/bent", "distortion" |
| `scotoma` | "a dark/empty patch in my vision" |
| `fluctuating_vision` | "vision changes with my blood sugar", "blurry some days" |
| `impaired_color` | "colours look washed out" |
| `none_denied` | user explicitly reports no visual symptoms |

## 5. Likelihood ratios — the evidence layer

Fusion uses **positive likelihood ratios (LR+)** for reported symptoms. An LR > 1 raises the odds of
DR-being-present; ≈ 1 is uninformative; < 1 lowers them.

> ⚠️ **These magnitudes are CANDIDATE / illustrative values — not yet literature-locked.** Published
> LRs for *symptom → DR-present* specifically are sparse (most DR is asymptomatic and screened by
> exam, not symptoms). The numbers below encode **direction and rough strength** for review; each
> must be justified against a targeted literature pass and signed off by the supervisor before it
> drives a shown number. They can later be *calibrated* against real outcomes using the NHANES
> vision merge (§8). **This uncertainty is disclosed, not hidden — it is the honest-limitations
> story the paper needs.**

| Symptom category | Candidate LR+ | Rationale (to be cited) | Also a red-flag? |
|---|---:|---|:--:|
| `sudden_vision_loss` | 6.0 | Strongly associated with vitreous haemorrhage / advanced PDR | ✔ |
| `curtain_shadow` | 6.0 | Classic retinal-detachment symptom | ✔ |
| `flashes` | 2.5 | Vitreoretinal traction; non-specific alone | ✔ |
| `sudden_floaters` | 3.0 | New-onset shower suggests haemorrhage | ✔ |
| `metamorphopsia` | 3.0 | Fairly specific for macular oedema | |
| `central_blur` | 2.0 | Common in DMO but many other causes | |
| `scotoma` | 2.0 | Focal retinal involvement | |
| `impaired_color` | 1.5 | Weak, non-specific | |
| `fluctuating_vision` | 1.2 | Largely osmotic (glucose/lens); weakly informative | |
| `none_denied` | 0.8 | Mild negative evidence (asymptomatic ≠ DR-free) | |

**Candidate evidence base (for the citation pass, not yet pinned to specific LR values):**
AAO *Preferred Practice Pattern: Diabetic Retinopathy* (Flaxel et al., *Ophthalmology* 2020);
Wong TY et al., *Diabetic retinopathy*, *Nat Rev Dis Primers* 2016; Solomon SD et al., ADA position
statement, *Diabetes Care* 2017. General symptom→retinal-emergency associations (vitreous
haemorrhage, retinal detachment) from standard ophthalmology references.

## 6. The fusion math (deterministic, in `symptoms.py`)

Work in **odds**, multiply independent LRs (naïve-Bayes assumption), convert back to probability:

```
p0        = predictor P(DR)                      # ML prior from age/duration/BP
odds0     = p0 / (1 - p0)
odds_post = odds0 · ∏ LR(reported symptomⱼ)      # only categories the user actually reports
p_post    = odds_post / (1 + odds_post)
p_post    = clamp(p_post, 0.01, 0.99)            # guard the extremes
```

Design rules that keep it honest and safe:
- Only **reported** symptoms contribute; unmentioned ≠ absent (we don't down-weight silence, except
  the explicit `none_denied`).
- **Cap the total upward shift** (e.g. posterior may not exceed prior by more than a set factor) so a
  chatty symptom list can't manufacture near-certainty from thin evidence.
- The **risk tiers stay `<0.30 / 0.30–0.60 / >0.60`** — applied to `p_post`.
- Naïve independence is **disclosed** as a limitation (symptoms co-occur; LRs aren't truly
  independent). Acceptable and standard for a transparent triage prior.

## 7. Two axes, not one number

Symptoms answer a different question than risk factors, so we show both and fuse them into an action.

- **Chronic risk** = `p_post` (symptom-adjusted ML estimate) → *how likely DR is present.*
- **Acute urgency** = highest-severity red-flag reported → *how fast to act.* This can **override** a
  low chronic risk (a sudden curtain with a "low" score is still an emergency).

**Triage matrix → recommended action + timeframe (deterministic):**

| | No red-flag | Red-flag: flashes / new floaters | Red-flag: sudden loss / curtain / painful red eye |
|---|---|---|---|
| **Low** chronic | Routine annual screening | See an ophthalmologist **within days** | **Emergency** — seek care **now** |
| **Moderate** chronic | Book an eye check **soon** | Ophthalmologist **within days** | **Emergency** — seek care **now** |
| **High** chronic | Prompt ophthalmology referral | Ophthalmologist **within days** | **Emergency** — seek care **now** |

The red-flag column wins on timeframe regardless of the risk tier. This decoupling is itself a clean,
memorable design contribution.

## 8. Explainability (extends the existing `explainer.py`)

We already show top-3 risk-factor contributions + counterfactuals. Add:
- **Per-symptom shift:** *"new floaters raised your estimate from 34% → 61%."* (Sequential odds
  application makes each symptom's contribution reportable.)
- **Urgency reason:** *"a sudden shadow across vision is treated as an emergency regardless of the
  score."*
This makes the fusion transparent end-to-end — reviewers value visible reasoning over a black box.

## 9. Implementation touch-points (for when we build — concrete, minimal)

- **`orchestrator.py`** — extend the `Slots` model (or add a parallel `symptoms: list[str]` field to
  `TurnPlan`) so the single structured Gemini call also returns recognised symptom categories;
  extend the system prompt with the taxonomy in §4. No new LLM call.
- **`services/symptoms.py`** *(new, deterministic)* — the LR table, `fuse(prior, symptoms) → posterior`,
  and `urgency(symptoms) → level`. Pure functions, unit-testable, no LLM.
- **`predictor.py`** — unchanged (still returns the prior `P(DR)`).
- **`explainer.py`** — add per-symptom shift + urgency-reason strings.
- **`schemas.py`** — `RiskResult` gains `prior_probability`, `symptom_adjustments: list[...]`, and
  `urgency: Literal["routine","soon","days","emergency"]`; `probability` becomes the posterior.
- **Frontend `RiskResultCard.tsx`** — a second axis (urgency banner) above the existing risk gauge;
  a "symptoms you reported" strip showing each shift. Reuses the current calm Anthropic styling.
- **Safety** — the deterministic medical-advice deflection and "never diagnose / never invent a
  number" rules are untouched; symptoms never let the LLM name a diagnosis.

## 10. Evaluation plan (what goes in the paper)

1. **LLM symptom-extraction accuracy** — a labelled set of plain-language descriptions → expected
   categories; report precision/recall (a 4th results table alongside the parser eval).
2. **Fusion sensitivity analysis** — how `p_post` and the tier move as symptoms are added, across
   prior levels (show the cap working).
3. **Triage-matrix face validity** — clinician review of the action/timeframe cells.
4. **Honest limitations** (below) stated plainly.

## 11. Limitations (disclosed up front)

- Symptom LRs are **literature-/expert-derived, not locally validated** (candidate values in §5).
- **Naïve independence** among symptoms is assumed.
- Symptoms indicate **advanced disease**, so the symptom layer mainly improves *urgency triage*, not
  *early detection* — stated clearly to users and reviewers.
- Self-reported symptoms are noisy and vary with health literacy.

## 12. Future work — making the model itself symptom-aware (optional, research-grade)

The NHANES vision merge (`VISION_MERGE_NOTES.md`) gives self-reported vision items paired with the
real DR label for the *same* 349 patients. That enables a future step: **empirically calibrate**
(or learn) symptom likelihood ratios / a symptom sub-model against real outcomes, replacing the
literature priors — with the reverse-causation caveat handled explicitly. That's a clean
"future work" arc, and the merged dataset is already prepared for it.

**Already done — the ablation + calibration experiment (`VISION_ABLATION_RESULTS.md`).** We ran it:
(1) adding the vision variables to the risk model *reduced* cross-validated AUC (−0.028) — a decisive
result that the vision items **do not belong in the risk model**, empirically as well as clinically;
(2) the empirical LR+ for the *chronic* vision symptoms are **weak** (mostly 1.1–2.5), confirming they
are noisy late markers. The **acute red-flags** in §5 (sudden loss, curtain, flashes, new floaters)
are absent from NHANES and so **stay literature-based**. Net: this validates the two-axis design —
keep the 4-feature risk model, put symptoms on the urgency axis, and source red-flag LRs from
literature (with these chronic-item LRs as a directional sanity check).

## 13. Open decisions for supervisor sign-off

1. **The LR magnitudes in §5** — approve / adjust each, and confirm the citation for each.
2. **The upward-shift cap** — what maximum posterior inflation is acceptable?
3. **Which symptoms to *actively ask* about** vs only *recognise if volunteered* (asking about
   red-flags proactively is safer but lengthens the chat).
4. **Urgency wording/timeframes** — align with local referral pathways.
5. Whether to pursue §12 (learned/calibrated LRs from the vision merge) for this iteration or defer.
