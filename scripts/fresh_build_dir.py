#!/usr/bin/env python3
"""DUNG THU MUC DU LIEU cho TAP TEST MOI (PREREG 1.6). Tap test moi, theo PREREG (outputs/PREREG_fresh_test_draft.md).

Doc trong --out-dir (tao boi fresh_select.py):
  fresh_selection.csv  (480 dong, co fresh_rank, age_at_admission, 8 lab, note_length)
  fresh_notes.csv      (ket qua SQL nguoi dung tai ve tu fresh_note_ids.sql: cot note_id, text)
Kiem: 480/480 note co text, do dai text == note_length cua backup (in so khop). Sai la dung, khong ghi file.
Ghi vao --out-dir, DUNG DINH DANG cohort goc (cung ten cot, thu tu cot):
  mimic_cohort_500.csv        : note_id, note_text, age_at_admission, ast, alt, platelet, creatinine, bilirubin, sodium, inr, albumin
  mimic_cohort_split_500.csv  : note_id, subject_id, hadm_id, gender, age_at_admission, dataset_split  (480 dong, toan bo = test_heldout; khong co dev)
Tu choi neu --out-dir da co v5_*.csv hoac c1_*.csv (thu muc phai sach) hoac da co mimic_cohort_*.csv.
Stdout chi in so dem.

Chay that (cong G0, sau khi nguoi dung tai fresh_notes.csv ve):
  python3 scripts/fresh_build_dir.py --out-dir <thu muc moi ngoai workspace>
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh_check_backup as C  # noqa: E402

N_DRAW = 480
COHORT_COLS = ["note_id", "note_text", "age_at_admission", "ast", "alt", "platelet",
               "creatinine", "bilirubin", "sodium", "inr", "albumin"]
# same columns as the original split file (results/2026-10-17/cohort_description.txt:2): sex and age are read from it
# by the frozen score scripts (score_impact_v5.py, run_c1.py), subject_id by patient-level checks
SPLIT_COLS = ["note_id", "subject_id", "hadm_id", "gender", "age_at_admission", "dataset_split"]
SPLIT_NAME = "test_heldout"
COHORT_OUT = "mimic_cohort_500.csv"
SPLIT_OUT = "mimic_cohort_split_500.csv"
RESULT_GLOBS = ["v5_*.csv", "c1_*.csv"]


def refuse(msg):
    print(msg)
    sys.exit(2)


def check_outdir(raw):
    out = Path(raw).expanduser().resolve()
    if out == C.WORKSPACE.resolve() or C.WORKSPACE.resolve() in out.parents:
        refuse("THU MUC DAU RA nam trong workspace: khong duoc phep.")
    if not out.is_dir():
        refuse("THU MUC DAU RA khong ton tai (chay fresh_select.py truoc).")
    for pat in RESULT_GLOBS:
        if any(out.glob(pat)):
            refuse("THU MUC DA CO file ket qua v5/c1: phai sach (PREREG 1.6). Dung.")
    for f in (COHORT_OUT, SPLIT_OUT):
        if (out / f).exists():
            refuse(f"THU MUC DA CO {f}: khong ghi de. Dung.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = check_outdir(a.out_dir)

    sel = pd.read_csv(out / "fresh_selection.csv", dtype=str)
    notes = pd.read_csv(out / "fresh_notes.csv", dtype=str, keep_default_na=False)
    if not {"note_id", "text"} <= set(notes.columns):
        refuse("fresh_notes.csv thieu cot note_id hoac text.")
    if notes["note_id"].duplicated().any():
        refuse("fresh_notes.csv co note_id trung. Dung.")
    if len(sel) != N_DRAW or not sel["note_id"].is_unique:
        refuse(f"fresh_selection.csv khong dung {N_DRAW} note duy nhat. Dung.")

    m = sel.merge(notes[["note_id", "text"]], on="note_id", how="left")
    m["fresh_rank"] = m["fresh_rank"].astype(int)
    m = m.sort_values("fresh_rank", kind="mergesort")
    has_text = int(sum(isinstance(t, str) and t != "" for t in m["text"]))
    len_ok = int(sum(isinstance(t, str) and len(t) == int(float(nl))
                     for t, nl in zip(m["text"], m["note_length"])))
    print(f"note co text: {has_text}/{N_DRAW}")
    print(f"do dai text == note_length: {len_ok}/{N_DRAW}")
    if has_text != N_DRAW or len_ok != N_DRAW:
        refuse("KIEM TRA THAT BAI: text thieu hoac do dai khong khop. Khong ghi file. Dung.")

    cohort = m[["note_id", "text"] + COHORT_COLS[2:]].rename(columns={"text": "note_text"})[COHORT_COLS]
    split = m[["note_id", "subject_id", "hadm_id", "gender", "age_at_admission"]].copy()
    split["dataset_split"] = SPLIT_NAME
    split = split[SPLIT_COLS]
    cohort.to_csv(out / COHORT_OUT, index=False)
    split.to_csv(out / SPLIT_OUT, index=False)

    n_test = int((split["dataset_split"] == SPLIT_NAME).sum())
    n_dev = int((split["dataset_split"] == "dev_tuning").sum())
    print(f"da ghi {COHORT_OUT}: {len(cohort)} dong")
    print(f"da ghi {SPLIT_OUT}: {len(split)} dong; {SPLIT_NAME}: {n_test}; dev_tuning: {n_dev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
