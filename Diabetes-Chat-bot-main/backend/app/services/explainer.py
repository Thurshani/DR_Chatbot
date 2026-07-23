"""Explanation layer: which factors drove the risk, and what change would lower it.

- Feature contributions: logistic-regression coefficients (standardised space) times the
  patient's standardised feature values; the top three are reported (design doc §3.4).
- Counterfactuals: DiCE is the preferred generator (§5.3), constrained to modifiable
  blood-pressure features only. A deterministic recourse search is used when DiCE is
  unavailable or does not apply, so recourse is always attempted robustly.
"""
from __future__ import annotations

from app.features import FEATURE_BY_KEY
from app.schemas import Contribution, Counterfactual, CounterfactualChange
from app.services import predictor


def feature_contributions(features: dict[str, float | None]) -> list[Contribution]:
    artifact = predictor.load_artifact()
    pipeline = artifact["pipeline"]
    steps = pipeline.named_steps
    clf = steps.get("clf")
    if clf is None or not hasattr(clf, "coef_"):
        return []  # non-linear deployed model — contributions handled elsewhere / omitted

    transformed = predictor.build_frame(features)
    if "imputer" in steps:
        transformed = steps["imputer"].transform(transformed)
    scaler = steps.get("scaler")
    if scaler is not None:
        transformed = scaler.transform(transformed)

    signed = clf.coef_[0] * transformed[0]
    means = getattr(scaler, "mean_", None)  # typical (training-mean) value per feature

    items: list[Contribution] = []
    for index, column in enumerate(artifact["features"]):
        spec = FEATURE_BY_KEY[column]
        contribution = float(signed[index])
        direction = "increases" if contribution >= 0 else "decreases"
        raw = features.get(column)
        value = None if raw is None else float(raw)

        position = None
        if value is not None:
            span = spec.max_value - spec.min_value
            if span:
                position = round(min(1.0, max(0.0, (value - spec.min_value) / span)), 3)

        comparison = None
        if value is not None and means is not None:
            above_typical = value > float(means[index])
            if spec.immutable:
                # Descriptive only: where the value sits vs typical, never a risk verdict. The
                # coefficient sign for age/duration can be clinically backwards in this small
                # cohort, so we deliberately don't translate it into "raises/lowers your risk".
                comparison = "higher" if above_typical else "lower"
            else:
                helps = direction == "decreases"
                if helps and not above_typical:
                    comparison = "lower"
                elif not helps and above_typical:
                    comparison = "higher"

        items.append(
            Contribution(
                feature=spec.name,
                label=spec.label,
                direction=direction,
                magnitude=round(abs(contribution), 4),
                value=value,
                unit=spec.unit,
                position=position,
                comparison=comparison,
                immutable=spec.immutable,
            )
        )
    items.sort(key=lambda item: item.magnitude, reverse=True)
    return items[:3]


def _change(key: str, from_value: float, to_value: float) -> CounterfactualChange:
    spec = FEATURE_BY_KEY[key]
    return CounterfactualChange(
        feature=spec.name, label=spec.label, from_value=round(from_value), to_value=round(to_value)
    )


def _minimal_single(features: dict[str, float | None], key: str, floor: float, target: float) -> float | None:
    """Smallest downward change to `key` (1 mmHg steps) that pushes P(DR) below `target`."""
    current = features[key]
    value = int(round(current))
    while value - 1 >= floor:
        value -= 1
        if predictor.predict_probability({**features, key: float(value)}) < target:
            return float(value)
    return None


def _minimal_both(features: dict[str, float | None], floors: dict[str, float], target: float):
    sys0, dia0 = features["BPXSY1"], features["BPXDI1"]
    max_delta = int(min(sys0 - floors["BPXSY1"], dia0 - floors["BPXDI1"]))
    for delta in range(1, max_delta + 1):
        trial = {**features, "BPXSY1": sys0 - delta, "BPXDI1": dia0 - delta}
        if predictor.predict_probability(trial) < target:
            return float(sys0 - delta), float(dia0 - delta)
    return None


def _deterministic_candidates(features, floors, target) -> list[Counterfactual]:
    out: list[Counterfactual] = []
    for key in ("BPXSY1", "BPXDI1"):
        new_value = _minimal_single(features, key, floors[key], target)
        if new_value is not None:
            prob = predictor.predict_probability({**features, key: new_value})
            out.append(
                Counterfactual(
                    changes=[_change(key, features[key], new_value)],
                    new_probability=round(prob, 3),
                    method="deterministic",
                )
            )
    if len(out) < 2:
        both = _minimal_both(features, floors, target)
        if both:
            sys_v, dia_v = both
            prob = predictor.predict_probability({**features, "BPXSY1": sys_v, "BPXDI1": dia_v})
            out.append(
                Counterfactual(
                    changes=[_change("BPXSY1", features["BPXSY1"], sys_v), _change("BPXDI1", features["BPXDI1"], dia_v)],
                    new_probability=round(prob, 3),
                    method="deterministic",
                )
            )
    return out


def _max_reduction(features, floors) -> list[Counterfactual]:
    """Last resort: the largest plausible BP reduction, even if it doesn't cross a tier."""
    sys0, dia0 = features["BPXSY1"], features["BPXDI1"]
    sys_v, dia_v = min(sys0, floors["BPXSY1"]), min(dia0, floors["BPXDI1"])
    if sys_v >= sys0 and dia_v >= dia0:
        return []
    prob = predictor.predict_probability({**features, "BPXSY1": sys_v, "BPXDI1": dia_v})
    return [
        Counterfactual(
            changes=[_change("BPXSY1", sys0, sys_v), _change("BPXDI1", dia0, dia_v)],
            new_probability=round(prob, 3),
            method="deterministic",
        )
    ]


def _dice(features: dict[str, float | None]) -> list[Counterfactual]:
    import dice_ml

    artifact = predictor.load_artifact()
    columns = list(artifact["features"])
    data = dice_ml.Data(
        dataframe=artifact["training_data"], continuous_features=columns, outcome_name="DR_PRESENT"
    )
    model = dice_ml.Model(model=artifact["pipeline"], backend="sklearn")
    explainer = dice_ml.Dice(data, model, method="random")
    # Recourse is only clinically actionable as a *reduction* in blood pressure, so cap each
    # modifiable feature's search range at the patient's current value. Otherwise DiCE, exploiting
    # a counterintuitive (negative) diastolic coefficient, would "reduce risk" by *raising* BP.
    permitted_range = {}
    for key, (lo, hi) in artifact["cf_permitted_ranges"].items():
        current = features.get(key)
        upper = min(float(hi), float(current)) if current is not None else float(hi)
        if upper > float(lo):
            permitted_range[key] = [float(lo), upper]
    result = explainer.generate_counterfactuals(
        predictor.build_frame(features),
        total_CFs=2,
        desired_class=0,
        features_to_vary=list(artifact["modifiable_features"]),
        permitted_range=permitted_range,
    )
    cf_df = result.cf_examples_list[0].final_cfs_df
    if cf_df is None or cf_df.empty:
        return []

    out: list[Counterfactual] = []
    for _, row in cf_df.iterrows():
        new_features = {col: float(row[col]) for col in columns}
        changes = [
            _change(key, features[key], float(row[key]))
            for key in artifact["modifiable_features"]
            if abs(features[key] - float(row[key])) >= 1
        ]
        if changes:
            out.append(
                Counterfactual(
                    changes=changes,
                    new_probability=round(predictor.predict_probability(new_features), 3),
                    method="dice",
                )
            )
    return out


def counterfactuals(features: dict[str, float | None], probability: float, tier: str) -> list[Counterfactual]:
    # Already low-risk, or blood pressure was not provided (nothing modifiable to act on).
    if tier == "low" or features.get("BPXSY1") is None or features.get("BPXDI1") is None:
        return []

    artifact = predictor.load_artifact()
    thresholds = artifact["risk_thresholds"]
    floors = {key: float(rng[0]) for key, rng in artifact["cf_permitted_ranges"].items()}

    def valid(cf: Counterfactual) -> bool:
        # A counterfactual is only shown if it (a) lowers the estimate by a *visible* amount — the
        # displayed whole-percent must actually change, so we never render a useless "32% -> 32%"
        # card — and (b) never recommends *raising* a value. This is the single safety net every
        # generator passes through, so no path can tell a patient to increase their blood pressure.
        lowers_visibly = round(cf.new_probability * 100) < round(probability * 100)
        return lowers_visibly and all(ch.to_value <= ch.from_value for ch in cf.changes)

    # Preferred generator: DiCE (design doc §5.3), keeping only safe, risk-reducing CFs.
    try:
        dice = [cf for cf in _dice(features) if valid(cf)]
        if dice:
            return sorted(dice, key=lambda cf: cf.new_probability)[:2]
    except Exception:
        pass

    # Deterministic recourse: aim to reach a lower tier. Only targets strictly below the current
    # probability are meaningful (otherwise a moderate case gets a trivial 1-unit "recourse").
    for target in (thresholds["low"], thresholds["moderate"]):
        if target >= probability:
            continue
        candidates = [cf for cf in _deterministic_candidates(features, floors, target) if valid(cf)]
        if candidates:
            return candidates[:2]

    return [cf for cf in _max_reduction(features, floors) if valid(cf)]
