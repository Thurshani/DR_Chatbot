"""Produce human-readable copies of the (vision-merged) NHANES DR dataset.

The raw NHANES columns are coded (`RIDAGEYR`, `VIQ031`, ...) and the categorical
values are numbers (`1`, `2`, ...). This is unreadable for analysis and reporting.
This utility emits two derived files WITHOUT touching the coded source (the deployed
model and `train.py` depend on the original column names):

  * `nhanes_with_vision_labeled.csv`  — columns renamed to readable names, values kept
                                        NUMERIC (best for stats / ML analysis).
  * `nhanes_with_vision_readable.csv` — same rename, PLUS categorical codes decoded to
                                        text (e.g. 1 -> "Excellent"); best for reading.

The mapping is also documented in `docs/reference/COLUMN_LABELS.md`.

Run from the backend directory:  python -m ml.label_dataset
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "docs" / "reference" / "nhanes_final_with_vision.csv"
OUT_LABELED = REPO_ROOT / "docs" / "reference" / "nhanes_with_vision_labeled.csv"
OUT_READABLE = REPO_ROOT / "docs" / "reference" / "nhanes_with_vision_readable.csv"

# --- coded column name -> readable name -------------------------------------------------
COLUMN_NAMES: dict[str, str] = {
    "SEQN": "participant_id",
    "RIDAGEYR": "age_years",
    "DIQ010": "diabetes_status",
    "DID040": "age_at_diabetes_diagnosis_years",
    "BPXSY1": "systolic_bp_mmhg",
    "BPXDI1": "diastolic_bp_mmhg",
    "OPDURET": "retinopathy_grade_code",
    "DM_DURATION": "diabetes_duration_years",
    "DR_PRESENT": "dr_present",
    "VIQ031": "eyesight_self_rating",
    "VIQ041": "eyesight_worry_frequency",
    "VIQ051A": "difficulty_reading_newsprint",
    "VIQ051B": "difficulty_close_work",
    "VIQ051C": "difficulty_steps_dim_light",
    "VIQ051D": "difficulty_side_objects",
    "VIQ051E": "difficulty_finding_object_shelf",
    "VIQ056": "difficulty_driving_daytime",
    "VIQ061": "vision_limits_activity_time",
    "VIQ071": "cataract_surgery_history",
    "VIQ090": "glaucoma_diagnosed",
    "VIQ310": "macular_degeneration_diagnosed",
}

# --- reusable NHANES value code sets ----------------------------------------------------
_DIFFICULTY = {
    1: "No difficulty", 2: "A little difficulty", 3: "Moderate difficulty",
    4: "Extreme difficulty", 5: "Unable to do because of eyesight",
    6: "Does not do (other reasons)", 77: "Refused", 99: "Don't know",
}
_FREQUENCY = {
    0: "None of the time", 1: "A little of the time", 2: "Some of the time",
    3: "Most of the time", 4: "All of the time", 7: "Refused", 9: "Don't know",
}
_YES_NO = {1: "Yes", 2: "No", 7: "Refused", 9: "Don't know"}

# --- value decode maps, keyed by the CODED column name ----------------------------------
VALUE_LABELS: dict[str, dict[float, str]] = {
    "DR_PRESENT": {0: "No DR", 1: "DR present"},
    "DIQ010": {1: "Yes", 2: "No", 3: "Borderline", 7: "Refused", 9: "Don't know"},
    "VIQ031": {1: "Excellent", 2: "Good", 3: "Fair", 4: "Poor", 5: "Very poor",
               7: "Refused", 9: "Don't know"},
    "VIQ041": _FREQUENCY,
    "VIQ051A": _DIFFICULTY, "VIQ051B": _DIFFICULTY, "VIQ051C": _DIFFICULTY,
    "VIQ051D": _DIFFICULTY, "VIQ051E": _DIFFICULTY,
    "VIQ056": {**_DIFFICULTY, 7: "Never drove"},  # 7 is a distinct code here
    "VIQ061": _FREQUENCY,
    "VIQ071": _YES_NO, "VIQ090": _YES_NO, "VIQ310": _YES_NO,
}


def main() -> None:
    df = pd.read_csv(SRC)
    print(f"Loaded {SRC.name}: {len(df)} rows, {len(df.columns)} columns")

    # 1) Numeric, renamed.
    labeled = df.rename(columns=COLUMN_NAMES)
    labeled.to_csv(OUT_LABELED, index=False)
    print(f"Saved {OUT_LABELED.name} (renamed, numeric)")

    # 2) Renamed + decoded categoricals. Unmapped codes are left visible (as the raw value)
    #    so nothing is silently dropped; continuous columns are untouched.
    readable = df.copy()
    for coded_col, mapping in VALUE_LABELS.items():
        if coded_col in readable.columns:
            readable[coded_col] = readable[coded_col].map(
                lambda v, m=mapping: m.get(v, v if pd.isna(v) else v)
            )
    readable = readable.rename(columns=COLUMN_NAMES)
    readable.to_csv(OUT_READABLE, index=False)
    print(f"Saved {OUT_READABLE.name} (renamed, decoded text)")

    print("\nColumn rename map:")
    for coded, name in COLUMN_NAMES.items():
        decoded = " (decoded)" if coded in VALUE_LABELS else ""
        print(f"  {coded:10s} -> {name}{decoded}")


if __name__ == "__main__":
    main()
