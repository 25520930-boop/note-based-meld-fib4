#!/usr/bin/env python3
"""Test synthetic cho inr_baseline_meld.py: du lieu gia trong thu muc tam, dap an tinh tay."""
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def make(tmp):
    rows, preds = [], []
    # note A: du lab, INR LLM = oracle -> pure giu tier
    # note B: INR LLM null, oracle INR 1.0 -> pure khong tinh duoc; impute1 giu tier
    # note C: INR LLM null, oracle INR 3.0 (tier cao) -> impute1/fixed1 sai tier; hybrid giu
    base = dict(creatinine=1.0, bilirubin=1.0, sodium=137, albumin=3.5, alt=30, ast=30, platelet=200)
    for nid, inr_o, inr_p in (("99000001-DS-1", 1.0, 1.0), ("99000002-DS-1", 1.0, None), ("99000003-DS-1", 3.0, None)):
        rows.append(dict(note_id=nid, inr=inr_o, **base))
        p = {f"{k}_pred": v for k, v in base.items()}
        p.update(note_id=nid, inr_pred=inr_p, model="m", error="")
        preds.append(p)
    pd.DataFrame(rows).to_csv(tmp / "mimic_cohort_500.csv", index=False)
    pd.DataFrame([dict(note_id=r["note_id"], dataset_split="dev_tuning", gender="M", age_at_admission=50) for r in rows]
                 ).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    pd.DataFrame(preds).to_csv(tmp / "v5_m_dev_tuning_ctx16384.csv", index=False)


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        make(tmp)
        out = subprocess.run([sys.executable, str(HERE / "inr_baseline_meld.py"), "--models", "m"],
                             env={**os.environ, "MELD_DATA_DIR": str(tmp)}, capture_output=True, text=True)
        txt = out.stdout + out.stderr
        checks = {
            "pure: 1 tinh duoc, giu 1/3": "pure         tinh_duoc=1/3  giu_tier_ITS=1/3" in txt,
            "impute1: 3 tinh duoc, giu 2/3": "inr_impute1  tinh_duoc=3/3  giu_tier_ITS=2/3" in txt,
            "fixed1: giu 2/3": "inr_fixed1   tinh_duoc=3/3  giu_tier_ITS=2/3" in txt,
            "hybrid: giu 3/3": "hybrid       tinh_duoc=3/3  giu_tier_ITS=3/3" in txt,
            "khong in note_id": "99000001" not in txt,
            "chan held-out": subprocess.run([sys.executable, str(HERE / "inr_baseline_meld.py"), "--split", "test_heldout"],
                                            env={**os.environ, "MELD_DATA_DIR": str(tmp)}, capture_output=True).returncode != 0,
        }
        for k, v in checks.items():
            print(("PASS " if v else "FAIL ") + k)
        if not all(checks.values()):
            print(txt)
            sys.exit(1)
        print("ALL PASS")


if __name__ == "__main__":
    main()
