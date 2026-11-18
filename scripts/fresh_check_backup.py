#!/usr/bin/env python3
"""CONG TAI TAO (PREREG 1.2) cho TAP TEST MOI, theo PREREG (outputs/PREREG_fresh_test_draft.md).

Tap test moi, theo PREREG. Chi IN SO DEM / DAU PASS-FAIL. Khong in note_id, subject_id, hadm_id, gia tri lab, note.
Doc tu thu muc du lieu (bien moi truong MELD_DATA_DIR, mac dinh data_synth/):
  layer_a_eligible_backup.csv  (ban sao lưu layer_a_cohort, co hash_rank, note_id, subject_id, hadm_id, 8 lab, note_length)
  mimic_cohort_500.csv         (chi doc cot can: note_id, lab, age, gender neu co; KHONG doc note_text)
  mimic_cohort_split_500.csv   (note_id, dataset_split; subject_id/hadm_id/gender neu co)

Exit 0 chi khi: 500/500 note cohort goc nam trong 500 dong dau (hash_rank <= 500) VA 4000/4000 gia tri khop
(8 lab x 500, |diff| <= 1e-6), hash_rank lien tuc 1..N, note_id duy nhat, va cac cot gender/age/subject_id/hadm_id
(neu co trong cohort goc) khop 100%. Nguoc lai exit 2 va in "CONG TAI TAO: KHONG DAT".
Cot tham chieu nao khong co trong cohort goc thi ghi "KHONG DOI CHIEU DUOC" (khong tinh la fail).

Chay that (cong G0, nguoi dung chay tren may ho):
  MELD_DATA_DIR=<thu muc du lieu> python3 scripts/fresh_check_backup.py
"""
import os
import sys
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
BACKUP_FILE = "layer_a_eligible_backup.csv"
COHORT_FILE = "mimic_cohort_500.csv"
SPLIT_FILE = "mimic_cohort_split_500.csv"
LABS = ["creatinine", "sodium", "inr", "bilirubin", "albumin", "alt", "ast", "platelet"]
ATTR_COLS = ["gender", "age_at_admission", "subject_id", "hadm_id"]
BACKUP_REQ = ["hash_rank", "note_id", "subject_id", "hadm_id", "gender", "age_at_admission", "note_length"] + LABS
N_NOTES = 500
N_TOP = 500
TOL = 1e-6


def data_dir():
    return Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()


def read_backup(d):
    return pd.read_csv(d / BACKUP_FILE, dtype=str)


def read_reference(d):
    """-> (cohort goc co cot tham chieu, split goc). Khong doc note_text."""
    coh_cols = pd.read_csv(d / COHORT_FILE, nrows=0).columns
    want = ["note_id"] + [c for c in LABS + ATTR_COLS if c in coh_cols]
    ref = pd.read_csv(d / COHORT_FILE, dtype=str, usecols=want)
    sp_cols = pd.read_csv(d / SPLIT_FILE, nrows=0).columns
    sp_want = ["note_id", "dataset_split"] + [c for c in ATTR_COLS if c in sp_cols]
    sp = pd.read_csv(d / SPLIT_FILE, dtype=str, usecols=sp_want)
    for c in ATTR_COLS:
        if c not in ref.columns and c in sp.columns:
            ref = ref.merge(sp[["note_id", c]], on="note_id", how="left")
    return ref, sp


def _eq_num(a, b):
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) <= TOL


def _eq_str(a, b):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return str(a).strip() == str(b).strip()


def run_check(d):
    """Tra ve dict so dem + res['ok']. Khong in gi. d: Path thu muc du lieu."""
    res = {"ok": False, "errors": []}
    try:
        bk = read_backup(d)
    except FileNotFoundError as e:
        res["errors"].append(f"thieu file: {Path(e.filename).name}")
        return res
    try:
        ref, sp = read_reference(d)
    except FileNotFoundError as e:
        res["errors"].append(f"thieu file: {Path(e.filename).name}")
        return res
    miss = [c for c in BACKUP_REQ if c not in bk.columns]
    if miss:
        res["errors"].append("thieu cot trong backup: " + ", ".join(miss))
        return res
    miss_ref = [c for c in LABS if c not in ref.columns]
    if miss_ref:
        res["errors"].append("thieu cot gia tri tham chieu trong cohort goc: " + ", ".join(miss_ref))
        return res

    n_backup = len(bk)
    rank = pd.to_numeric(bk["hash_rank"], errors="coerce")
    res["n_backup"] = n_backup
    res["rank_contiguous"] = bool(rank.notna().all() and sorted(rank.astype(int)) == list(range(1, n_backup + 1)))
    res["note_id_unique"] = bool(bk["note_id"].is_unique)
    res["n_ref"] = len(ref)
    res["ref_note_id_unique"] = bool(ref["note_id"].is_unique)
    res["split_n"] = len(sp)
    res["split_same_ids_as_ref"] = bool(set(sp["note_id"]) == set(ref["note_id"]))

    top = bk[rank <= N_TOP]
    top_row = {nid: i for i, nid in zip(top.index, top["note_id"])}
    res["n_top"] = len(top)

    n_in_top = 0
    val_ok = 0
    attr_ok = {c: 0 for c in ATTR_COLS if c in ref.columns}
    for _, r in ref.iterrows():
        i = top_row.get(r["note_id"])
        if i is None:
            continue
        n_in_top += 1
        b = bk.loc[i]
        for lab in LABS:
            if _eq_num(pd.to_numeric(r[lab], errors="coerce"), pd.to_numeric(b[lab], errors="coerce")):
                val_ok += 1
        for c in attr_ok:
            if c == "age_at_admission":
                good = _eq_num(pd.to_numeric(r[c], errors="coerce"), pd.to_numeric(b[c], errors="coerce"))
            else:
                good = _eq_str(r[c], b[c])
            if good:
                attr_ok[c] += 1
    res["n_ref_in_top"] = n_in_top
    res["n_ref_not_in_top"] = len(ref) - n_in_top
    res["n_val_ok"] = val_ok
    res["n_val_total"] = len(ref) * len(LABS)
    res["attr"] = {c: (attr_ok[c], len(ref)) for c in attr_ok}
    res["attr_unavailable"] = [c for c in ATTR_COLS if c not in ref.columns]

    attr_fail = any(ok != len(ref) for ok, _ in res["attr"].values())
    res["ok"] = bool(
        len(ref) == N_NOTES and n_in_top == N_NOTES and res["n_ref_not_in_top"] == 0
        and val_ok == N_NOTES * len(LABS) and res["rank_contiguous"] and res["note_id_unique"]
        and res["ref_note_id_unique"] and not attr_fail)
    return res


def print_report(res):
    if res["errors"]:
        for e in res["errors"]:
            print(e)
        return
    print(f"so dong backup: {res['n_backup']}")
    print(f"hash_rank lien tuc 1..N: {'CO' if res['rank_contiguous'] else 'KHONG'}")
    print(f"note_id duy nhat trong backup: {'CO' if res['note_id_unique'] else 'KHONG'}")
    print(f"so note cohort goc: {res['n_ref']} (ky vong {N_NOTES}); co trong split: {res['split_n']}; "
          f"split cung tap note_id voi cohort: {'CO' if res['split_same_ids_as_ref'] else 'KHONG'}")
    print(f"so dong co hash_rank <= {N_TOP}: {res['n_top']}")
    print(f"note trong {N_TOP} dong dau trung note_id cohort goc: {res['n_ref_in_top']}/{N_NOTES}")
    print(f"note cohort goc KHONG nam trong {N_TOP} dong dau: {res['n_ref_not_in_top']}")
    print(f"gia tri tham chieu khop (8 lab x {N_NOTES}, |diff|<=1e-6): {res['n_val_ok']}/{res['n_val_total']}")
    for c, (ok, n) in res["attr"].items():
        print(f"{c} khop: {ok}/{n}")
    for c in res["attr_unavailable"]:
        print(f"{c}: KHONG DOI CHIEU DUOC (cot khong co trong cohort goc)")


def main():
    d = data_dir()
    res = run_check(d)
    print_report(res)
    if res["ok"]:
        print("CONG TAI TAO: DAT")
        return 0
    print("CONG TAI TAO: KHONG DAT")
    return 2


if __name__ == "__main__":
    sys.exit(main())
