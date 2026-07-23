# Column Labels & Value Codebook

Maps the coded NHANES columns to readable names, and the numeric value codes to their meaning.
Generated/applied by `backend/ml/label_dataset.py`.

## Files

| File | Columns | Values |
|---|---|---|
| `nhanes_final_with_vision.csv` | coded (`RIDAGEYR`, `VIQ031`…) | numeric codes | ← source, used by tooling |
| `nhanes_with_vision_labeled.csv` | **readable names** | numeric codes | best for stats / ML |
| `nhanes_with_vision_readable.csv` | **readable names** | **decoded text** | best for reading/reports |

> ⚠️ The **coded** source is intentionally kept — `backend/ml/train.py` and the deployed model
> depend on the original column names (`RIDAGEYR`, `DM_DURATION`, `BPXSY1`, `BPXDI1`, `DR_PRESENT`).
> The labeled/readable files are derived views, not a replacement.

## Column rename map

| Coded | Readable name | Meaning |
|---|---|---|
| `SEQN` | `participant_id` | NHANES respondent id (join key) |
| `RIDAGEYR` | `age_years` | Age in years |
| `DIQ010` | `diabetes_status` | Self-reported: ever told had diabetes |
| `DID040` | `age_at_diabetes_diagnosis_years` | Age when diabetes was diagnosed |
| `BPXSY1` | `systolic_bp_mmhg` | Systolic blood pressure (mmHg) |
| `BPXDI1` | `diastolic_bp_mmhg` | Diastolic blood pressure (mmHg) |
| `OPDURET` | `retinopathy_grade_code` | Ophthalmology retinopathy grade (basis of the label) |
| `DM_DURATION` | `diabetes_duration_years` | Years since diagnosis (age − diagnosis age) |
| `DR_PRESENT` | `dr_present` | **Target**: diabetic retinopathy present |
| `VIQ031` | `eyesight_self_rating` | Self-rated general eyesight |
| `VIQ041` | `eyesight_worry_frequency` | How often worries about eyesight |
| `VIQ051A` | `difficulty_reading_newsprint` | Difficulty reading ordinary newsprint |
| `VIQ051B` | `difficulty_close_work` | Difficulty with up-close work / hobbies |
| `VIQ051C` | `difficulty_steps_dim_light` | Difficulty on steps/curbs in dim light |
| `VIQ051D` | `difficulty_side_objects` | Difficulty noticing objects to the side |
| `VIQ051E` | `difficulty_finding_object_shelf` | Difficulty finding an object on a crowded shelf |
| `VIQ056` | `difficulty_driving_daytime` | Difficulty driving in daytime, familiar places |
| `VIQ061` | `vision_limits_activity_time` | Vision limits how long can do daily activities |
| `VIQ071` | `cataract_surgery_history` | Ever had a cataract operation |
| `VIQ090` | `glaucoma_diagnosed` | Ever told had glaucoma |
| `VIQ310` | `macular_degeneration_diagnosed` | Ever told had (age-related) macular degeneration |

## Value codings (decoded in the `_readable.csv`)

**`dr_present`** — `0` → No DR · `1` → DR present

**`diabetes_status`** — `1` Yes · `2` No · `3` Borderline · `7` Refused · `9` Don't know

**`eyesight_self_rating`** — `1` Excellent · `2` Good · `3` Fair · `4` Poor · `5` Very poor · `7` Refused · `9` Don't know

**`eyesight_worry_frequency`, `vision_limits_activity_time`** — `0` None of the time · `1` A little · `2` Some · `3` Most · `4` All of the time · `7` Refused · `9` Don't know

**Difficulty items** (`difficulty_reading_newsprint`, `_close_work`, `_steps_dim_light`, `_side_objects`, `_finding_object_shelf`) — `1` No difficulty · `2` A little · `3` Moderate · `4` Extreme · `5` Unable to do because of eyesight · `6` Does not do (other reasons) · `77` Refused · `99` Don't know

**`difficulty_driving_daytime`** — same 1–6 as above, plus `7` Never drove · `77` Refused · `99` Don't know

**`cataract_surgery_history`, `glaucoma_diagnosed`, `macular_degeneration_diagnosed`** — `1` Yes · `2` No · `7` Refused · `9` Don't know

## Columns left numeric (no decode)

`participant_id`, `age_years`, `systolic_bp_mmhg`, `diastolic_bp_mmhg`, `diabetes_duration_years`
are continuous. Two carry NHANES sentinels to watch for on the full data:
- `age_at_diabetes_diagnosis_years` (`DID040`): `666` = less than 1 year, `777` Refused, `999` Don't know.
- `retinopathy_grade_code` (`OPDURET`): `10` = no retinopathy; other graded values = retinopathy present
  (this is what `dr_present` is derived from — do **not** use it as a feature, it is the label source).

To regenerate: `cd backend && python -m ml.label_dataset`.
