#!/usr/bin/env python3
"""G0: mo ta cohort 500 (CHI IN SO DEM / TONG HOP; khong in note_id, subject_id, hadm_id, note_text; khong ghi file).

Doc (chi cot can thiet, KHONG doc note_text):
  mimic_cohort_split_500.csv : note_id, dataset_split, subject_id, hadm_id, [gender], [age_at_admission], [anchor_year_group]
  mimic_cohort_500.csv       : note_id, [age_at_admission], [gender], [anchor_year_group]   (cot nao thieu o split thi lay o day)
  --patients-file <ten.csv>  : tuy chon, trong thu muc du lieu; cot subject_id + anchor_year_group (va/hoac gender, anchor_age);
                               dung khi anchor_year_group khong co trong 2 file tren (xem RUN_REQUEST_g0_cohort_description.md)
Khong sua gi trong cohort. Cot nao khong tim thay thi bao "KHONG CO CONG", khong doan.

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/g0_cohort_description.py [--patients-file g0_patients.csv]
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_SPLIT = "mimic_cohort_split_500.csv"
FILE_COHORT = "mimic_cohort_500.csv"
OPTIONAL = ["gender", "age_at_admission", "anchor_year_group"]


def header(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f), [])


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else f"{n}/0"


def med_iqr(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return "n=0"
    q1, m, q3 = x.quantile([.25, .5, .75])
    return f"n={len(x)} trung vi={m:g} IQR=[{q1:g}, {q3:g}] min={x.min():g} max={x.max():g}"


def smd(a, b):
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else float("nan")


def norm_gender(s):
    g = s.astype(str).str.strip().str.upper().str[:1]
    return g.where(s.notna() & g.isin(["F", "M"]), "THIEU/KHAC")


def load(patients_file=None, data_dir=None):
    d = Path(data_dir) if data_dir else DATA_DIR
    miss = [f for f in (FILE_SPLIT, FILE_COHORT) if not (d / f).exists()]
    if miss:
        raise SystemExit(f"Thieu file: {miss}")
    hs, hc = header(d / FILE_SPLIT), header(d / FILE_COHORT)
    need = {"note_id", "dataset_split"}
    if not need <= set(hs):
        # chi in ten cot (khong in gia tri)
        raise SystemExit(f"{FILE_SPLIT} thieu cot {sorted(need - set(hs))}; cot hien co: {', '.join(hs)}")
    sp = pd.read_csv(d / FILE_SPLIT, dtype=str, usecols=[c for c in hs if c in {"note_id", "dataset_split", "subject_id", "hadm_id", *OPTIONAL}])
    src = {c: FILE_SPLIT for c in OPTIONAL if c in sp.columns}
    extra = [c for c in OPTIONAL if c not in sp.columns and c in hc]
    if extra:
        co = pd.read_csv(d / FILE_COHORT, dtype=str, usecols=["note_id"] + extra)
        sp = sp.merge(co, on="note_id", how="left")
        src.update({c: FILE_COHORT for c in extra})
    if patients_file:
        pf = d / patients_file
        if not pf.exists():
            raise SystemExit(f"Khong thay --patients-file: {patients_file}")
        hp = header(pf)
        if "subject_id" not in hp or "subject_id" not in sp.columns:
            raise SystemExit("patients-file / split can cot subject_id")
        add = [c for c in ("anchor_year_group", "gender", "anchor_age") if c in hp and c not in sp.columns]
        if add:
            pt = pd.read_csv(pf, dtype=str, usecols=["subject_id"] + add).drop_duplicates("subject_id")
            sp = sp.merge(pt, on="subject_id", how="left")
            src.update({c: patients_file for c in add})
    return sp, src


def describe(sp, src, out=print):
    n = len(sp)
    out("== 0. Nguon cot ==")
    out(f"  dong split={n}; cot: {', '.join(sp.columns)}")
    for c in OPTIONAL + ["anchor_age"]:
        out(f"  {c}: " + (f"lay tu {src[c]}" if c in src else "KHONG CO CONG (khong doan)"))
    out("== 1. Don vi (1 ca = ?) ==")
    out(f"  note_id: {n} dong, {sp['note_id'].nunique()} duy nhat")
    has_ids = {"subject_id", "hadm_id"} <= set(sp.columns)
    if not has_ids:
        out("  subject_id/hadm_id: KHONG CO CONG -> khong tra loi duoc 1 ca = 1 hadm hay 1 bn")
    else:
        ns, nh = sp["subject_id"].nunique(), sp["hadm_id"].nunique()
        out(f"  subject_id duy nhat={ns}; hadm_id duy nhat={nh}; (subject_id,hadm_id) duy nhat={len(sp.drop_duplicates(['subject_id', 'hadm_id']))}")
        out(f"  hadm_id lap lai (so hadm co >1 note)={int((sp['hadm_id'].value_counts() > 1).sum())}; thieu subject_id={int(sp['subject_id'].isna().sum())}, thieu hadm_id={int(sp['hadm_id'].isna().sum())}")
        per = sp.groupby("subject_id")["hadm_id"].nunique()
        out(f"  so benh nhan co >1 hadm_id: {pct(int((per > 1).sum()), ns)}; phan bo so hadm/benh nhan: {per.value_counts().sort_index().to_dict()}")
        per_n = sp.groupby("subject_id")["note_id"].nunique()
        out(f"  so benh nhan co >1 note: {pct(int((per_n > 1).sum()), ns)}; so ca thuoc benh nhan co >1 ca: {int(per_n[per_n > 1].sum())}")
        sub_split = sp.groupby("subject_id")["dataset_split"].nunique()
        out(f"  benh nhan xuat hien o >1 split (ro ri dev/held-out theo benh nhan): {int((sub_split > 1).sum())}")
    out("== 2. Split ==")
    out(f"  dataset_split: {sp['dataset_split'].value_counts(dropna=False).to_dict()}")

    sp = sp.copy()
    if "age_at_admission" in sp.columns:
        sp["age"] = pd.to_numeric(sp["age_at_admission"], errors="coerce")
    elif "anchor_age" in sp.columns:
        sp["age"] = pd.to_numeric(sp["anchor_age"], errors="coerce")
        out("  (tuoi lay tu anchor_age, KHONG phai age_at_admission)")
    if "gender" in sp.columns:
        sp["sex"] = norm_gender(sp["gender"])
    groups = [("TOAN COHORT", sp)] + [(f"split={s}", g) for s, g in sp.groupby("dataset_split")]

    out("== 3. Tuoi ==")
    if "age" not in sp.columns:
        out("  KHONG CO CONG")
    else:
        for name, g in groups:
            out(f"  {name}: {med_iqr(g['age'])}; <18={int((g['age'] < 18).sum())} >89={int((g['age'] > 89).sum())} thieu={int(g['age'].isna().sum())}")
    out("== 4. Gioi ==")
    if "sex" not in sp.columns:
        out("  KHONG CO CONG")
    else:
        for name, g in groups:
            out(f"  {name}: F={pct(int((g['sex'] == 'F').sum()), len(g))} M={pct(int((g['sex'] == 'M').sum()), len(g))} thieu/khac={int((g['sex'] == 'THIEU/KHAC').sum())}")
    out("== 5. anchor_year_group ==")
    if "anchor_year_group" not in sp.columns:
        out("  KHONG CO CONG")
    else:
        sp["ayg"] = sp["anchor_year_group"].fillna("THIEU")
        cats = sorted(sp["ayg"].unique())
        for name, g in [("TOAN COHORT", sp)] + [(f"split={s}", g) for s, g in sp.groupby("dataset_split")]:
            out(f"  {name}: " + "; ".join(f"{c}: {pct(int((g['ayg'] == c).sum()), len(g))}" for c in cats))
    out("== 6. dev vs held-out (mo ta; dev chi ~20 ca nen KHONG kiem dinh) ==")
    splits = sorted(sp["dataset_split"].unique())
    if set(splits) == {"dev_tuning", "test_heldout"}:
        dv, ho = sp[sp["dataset_split"] == "dev_tuning"], sp[sp["dataset_split"] == "test_heldout"]
        out(f"  n: dev={len(dv)} held-out={len(ho)}")
        if "age" in sp.columns:
            ma, mb = pd.to_numeric(dv['age'], errors="coerce").mean(), pd.to_numeric(ho['age'], errors="coerce").mean()
            # SMD compares MEANS (pooled SD); it can be ~0 even when medians differ (skewed small dev set)
            out(f"  tuoi: dev {med_iqr(dv['age'])} | held-out {med_iqr(ho['age'])} | mean dev={ma:.1f} held-out={mb:.1f} | SMD (means)={smd(dv['age'], ho['age']):.2f}")
        if "sex" in sp.columns:
            out(f"  nu: dev {pct(int((dv['sex'] == 'F').sum()), len(dv))} | held-out {pct(int((ho['sex'] == 'F').sum()), len(ho))}")
        if "ayg" in sp.columns:
            for c in cats:
                out(f"  {c}: dev {pct(int((dv['ayg'] == c).sum()), len(dv))} | held-out {pct(int((ho['ayg'] == c).sum()), len(ho))}")
    else:
        out(f"  khong co dung 2 nhan dev_tuning/test_heldout (co: {splits})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients-file", default=None)
    a = ap.parse_args(argv)
    sp, src = load(a.patients_file)
    describe(sp, src)


if __name__ == "__main__":
    main()
