#!/usr/bin/env python3
"""G0: kiem loi khai cach chia dev/held-out: df.sample(n=20, random_state=42) tren cohort 500 co tai lap dung 20 ca dev hien hanh khong.
CHI IN SO DEM (khong in note_id/subject_id/hadm_id/note_text; khong ghi file; khong sua gi).

Doc: mimic_cohort_500.csv (CHI cot note_id, giu thu tu dong trong file) va mimic_cohort_split_500.csv (note_id, dataset_split).
Thu ca hai thu tu dong (file cohort, file split) vi khong biet split duoc tao tu file nao.
sample() chi phu thuoc so dong + thu tu dong + seed, nen neu thu tu file da doi sau khi chia thi se KHONG khop (khong ket luan loi khai sai).
Them: so ca dev / held-out nam trong 200 dong DAU cua moi thu tu (chi y nghia neu 200 dong dau = dot query dau, chua kiem).

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/verify_split_reproduction.py
"""
import csv
import os
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_SPLIT = "mimic_cohort_split_500.csv"
FILE_COHORT = "mimic_cohort_500.csv"
N_DEV, SEED, N_FIRST = 20, 42, 200


def is_dev(v):
    return str(v).strip().lower().startswith("dev")


def check(order_ids, dev_ids, name, out=print):
    df = pd.DataFrame({"note_id": order_ids})
    out(f"== thu tu dong: {name} (n dong={len(df)}, duy nhat={df['note_id'].nunique()}) ==")
    if len(df) < N_DEV:
        out("  qua it dong, bo qua")
        return
    pick = set(df.sample(n=N_DEV, random_state=SEED)["note_id"])
    k = len(pick & dev_ids)
    out(f"  sample(n={N_DEV}, random_state={SEED}) trung tap dev hien hanh: {k}/{len(dev_ids)}"
        + ("  -> TAI LAP DUNG" if k == len(dev_ids) == N_DEV else "  -> KHONG tai lap"))
    first = set(df["note_id"].iloc[:N_FIRST])
    out(f"  trong {N_FIRST} dong dau: dev={len(first & dev_ids)}, khong-dev={len(first - dev_ids)}")


def main(data_dir=None, out=print):
    d = Path(data_dir) if data_dir else DATA_DIR
    for f in (FILE_SPLIT, FILE_COHORT):
        if not (d / f).exists():
            raise SystemExit(f"Thieu file: {f}")
    with open(d / FILE_COHORT, newline="", encoding="utf-8-sig") as fh:
        if "note_id" not in next(csv.reader(fh), []):
            raise SystemExit(f"{FILE_COHORT} thieu cot note_id")
    co = pd.read_csv(d / FILE_COHORT, dtype=str, usecols=["note_id"])
    sp = pd.read_csv(d / FILE_SPLIT, dtype=str, usecols=["note_id", "dataset_split"])
    dev_ids = set(sp.loc[sp["dataset_split"].map(is_dev), "note_id"])
    out(f"split: n={len(sp)}, dev={len(dev_ids)}, nhan={sp['dataset_split'].value_counts().to_dict()}")
    out(f"cohort: n={len(co)}; note_id trong cohort nhung khong co trong split={len(set(co['note_id']) - set(sp['note_id']))}; nguoc lai={len(set(sp['note_id']) - set(co['note_id']))}")
    out(f"pandas {pd.__version__}")
    check(list(co["note_id"]), dev_ids, FILE_COHORT, out)
    check(list(sp["note_id"]), dev_ids, FILE_SPLIT, out)


if __name__ == "__main__":
    main()
