"""Merge the NHANES 2005-2006 Vision questionnaire (VIQ_D) onto our DR dataset.

This is a *data-preparation* utility, NOT part of the model pipeline. It takes the
existing 4-feature DR dataset (which preserves the NHANES person id `SEQN`) and
left-joins the self-reported vision items from the same participants, producing a
symptom-enriched dataset for research (e.g. exploring whether self-reported vision
symptoms add signal, or calibrating symptom likelihood ratios later).

Nothing here retrains or changes the deployed model. The merged file is written to
`docs/reference/nhanes_final_with_vision.csv`; see `docs/reference/VISION_MERGE_NOTES.md`
for the variable dictionary and the leakage caveats.

Run from the backend directory:  python -m ml.nhanes_viq_merge
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

# NHANES 2005-2006 (cycle "D"). Our SEQN range (31132-41468) sits inside this cycle.
CYCLE_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles"
VIQ_URL = f"{CYCLE_BASE}/VIQ_D.xpt"  # Vision questionnaire = self-reported items

# Self-reported vision items worth carrying. VIQ031 + the VIQ051x/VIQ056/VIQ061 functional
# items are genuine self-reported vision *symptoms/limitations*; the VIQ071/090/310 items are
# self-reported *diagnosed* comorbid eye conditions (not DR). See the notes file for codings.
SELF_REPORT_VARS = [
    "VIQ031",   # general condition of eyesight (self-rated, 1 excellent .. 5 very poor)
    "VIQ041",   # how much of the time worry about eyesight
    "VIQ051A",  # difficulty reading ordinary newsprint
    "VIQ051B",  # difficulty with up-close work / hobbies
    "VIQ051C",  # difficulty on steps/curbs in dim light
    "VIQ051D",  # difficulty noticing objects to the side (peripheral)
    "VIQ051E",  # difficulty finding an object on a crowded shelf
    "VIQ056",   # difficulty driving in daytime, familiar places
    "VIQ061",   # vision limits how long can do daily activities
    "VIQ071",   # ever had a cataract operation (diagnosed comorbidity)
    "VIQ090",   # ever told had glaucoma (diagnosed comorbidity)
    "VIQ310",   # ever told had macular degeneration (diagnosed comorbidity)
]

REPO_ROOT = Path(__file__).resolve().parents[2]
OUR_DATASET = REPO_ROOT / "docs" / "reference" / "nhanes_final_dataset.csv"
OUT_PATH = REPO_ROOT / "docs" / "reference" / "nhanes_final_with_vision.csv"
CACHE_DIR = Path(__file__).resolve().parent / ".nhanes_cache"  # raw XPTs (gitignored)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest.name}")
        return dest
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed, trusted CDC host
    print(f"  -> {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    ours = pd.read_csv(OUR_DATASET)
    ours["SEQN"] = ours["SEQN"].astype(int)
    print(f"Loaded our dataset: {len(ours)} patients")

    viq_path = _download(VIQ_URL, CACHE_DIR / "VIQ_D.xpt")
    viq = pd.read_sas(viq_path, format="xport")
    viq["SEQN"] = viq["SEQN"].astype(int)

    keep = ["SEQN"] + [c for c in SELF_REPORT_VARS if c in viq.columns]
    missing = set(SELF_REPORT_VARS) - set(viq.columns)
    if missing:
        print(f"WARNING: variables not found in VIQ_D and skipped: {sorted(missing)}")

    merged = ours.merge(viq[keep], on="SEQN", how="left")
    matched = merged[keep[1]].notna().sum() if len(keep) > 1 else 0
    print(f"VIQ_D rows: {len(viq)}; matched {matched}/{len(ours)} patients "
          f"({matched / len(ours) * 100:.1f}%)")

    merged.to_csv(OUT_PATH, index=False)
    print(f"\nSaved merged dataset -> {OUT_PATH}")
    print(f"Columns ({len(merged.columns)}): {list(merged.columns)}")


if __name__ == "__main__":
    main()
