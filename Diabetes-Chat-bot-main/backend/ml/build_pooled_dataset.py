"""Build a pooled NHANES DR dataset from the 2005-2006 AND 2007-2008 cycles.

The deployed model trains on 2005-2006 only (346 diabetics). The retinal-imaging exam that gives
our DR label (`OPDURET`) also ran in 2007-2008, so we can re-derive the SAME four features and the
SAME label for that cycle and pool them — roughly doubling the sample without adding any new feature.

Derivation (identical per cycle, validated to reproduce the existing 2005-2006 dataset exactly on
the four features + label):
  * source files per cycle: DEMO (age), DIQ (diabetes status + age at diagnosis), BPX (BP),
    OPXRET (retinopathy grading).
  * keep diagnosed diabetics (DIQ010 == 1) who have a retinal grading (OPDURET not missing).
  * DM_DURATION = RIDAGEYR - DID040, with DID040 sentinels {666,777,999} -> NaN (invalid).
  * DR_PRESENT = 1 if OPDURET != 10 (10 = no retinopathy), else 0.

Run from the backend directory:  python -m ml.build_pooled_dataset
Writes docs/reference/nhanes_pooled_dataset.csv
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

# cycle -> (url year segment, file suffix)
CYCLES = {"2005-2006": ("2005", "D"), "2007-2008": ("2007", "E")}
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
DID040_SENTINELS = {666, 777, 999}  # "<1 year" / refused / don't know — not a valid diagnosis age

REPO_ROOT = Path(__file__).resolve().parents[2]
EXISTING = REPO_ROOT / "docs" / "reference" / "nhanes_final_dataset.csv"
OUT = REPO_ROOT / "docs" / "reference" / "nhanes_pooled_dataset.csv"
CACHE = Path(__file__).resolve().parent / ".nhanes_cache"

COLUMNS = ["SEQN", "RIDAGEYR", "DIQ010", "DID040", "BPXSY1", "BPXDI1", "HBA1C", "OPDURET", "DM_DURATION", "DR_PRESENT"]


def _get(year: str, name: str) -> pd.DataFrame:
    dest = CACHE / f"{name}.xpt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size > 0):
        url = BASE.format(year=year, name=name)
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed, trusted CDC host
    return pd.read_sas(dest, format="xport")


def build_cycle(label: str) -> pd.DataFrame:
    year, sfx = CYCLES[label]
    demo = _get(year, f"DEMO_{sfx}")[["SEQN", "RIDAGEYR"]]
    diq = _get(year, f"DIQ_{sfx}")[["SEQN", "DIQ010", "DID040"]]
    bpx = _get(year, f"BPX_{sfx}")[["SEQN", "BPXSY1", "BPXDI1"]]
    ghb = _get(year, f"GHB_{sfx}")[["SEQN", "LBXGH"]].rename(columns={"LBXGH": "HBA1C"})
    op = _get(year, f"OPXRET_{sfx}")[["SEQN", "OPDURET"]]

    df = demo.merge(diq, on="SEQN", how="inner").merge(bpx, on="SEQN", how="left")
    df = df.merge(ghb, on="SEQN", how="left").merge(op, on="SEQN", how="inner")
    df = df[(df["DIQ010"] == 1) & df["OPDURET"].notna()].copy()  # diabetics with a retinal grading

    did = df["DID040"].where(~df["DID040"].isin(DID040_SENTINELS))
    df["DM_DURATION"] = df["RIDAGEYR"] - did
    df["DR_PRESENT"] = (df["OPDURET"] != 10).astype(int)
    df["CYCLE"] = label

    for col in ("SEQN", "RIDAGEYR", "DIQ010", "DR_PRESENT"):
        df[col] = df[col].astype("Int64") if col != "RIDAGEYR" else df[col].astype(int)
    print(f"  {label}: {len(df)} diabetics with grading | DR rate {df['DR_PRESENT'].mean():.3f}")
    return df[COLUMNS + ["CYCLE"]]


def _verify_2005(df05: pd.DataFrame) -> None:
    """Guard: the 2005-2006 re-derivation must match the existing dataset on the 4 features + label."""
    existing = pd.read_csv(EXISTING)
    a = df05.set_index("SEQN"); b = existing.set_index("SEQN")
    assert set(a.index) == set(b.index), (
        f"SEQN set differs: only-new={len(set(a.index) - set(b.index))}, "
        f"only-existing={len(set(b.index) - set(a.index))}"
    )
    shared = b.index
    for col in ["RIDAGEYR", "BPXSY1", "BPXDI1", "OPDURET", "DR_PRESENT"]:
        mism = int((a.loc[shared, col].fillna(-999).values != b.loc[shared, col].fillna(-999).values).sum())
        assert mism == 0, f"{col} mismatch on {mism} rows vs existing 2005-2006 dataset"
    print("  ✓ 2005-2006 re-derivation matches the existing dataset on all 4 features + label")


def main() -> None:
    print("Building pooled NHANES DR dataset (2005-2006 + 2007-2008):")
    df05 = build_cycle("2005-2006")
    _verify_2005(df05)
    df07 = build_cycle("2007-2008")

    pooled = pd.concat([df05, df07], ignore_index=True)
    pooled.to_csv(OUT, index=False)

    usable = pooled[pooled["DM_DURATION"] >= 0]
    print(f"\nPooled: {len(pooled)} rows ({len(usable)} usable after dropping missing/invalid duration).")
    print(f"  by cycle: {pooled['CYCLE'].value_counts().to_dict()}")
    print(f"  DR rate pooled: {pooled['DR_PRESENT'].mean():.3f}")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
