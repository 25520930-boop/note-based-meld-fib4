#!/usr/bin/env python3
"""Chan doan C1 dev (cong G0, chay tren may nguoi dung). CHI IN SO TONG HOP; khong in note_id/note/gia tri tung ca. Khong ghi file.

1. Tuoi (DECISIONS 2026-10-13 de xuat a): dem age_at_admission <18 va >89 (va thieu) tren toan cohort va theo split.
2. Kiem noi tuoi-gioi-don vi: so dong/note_id trung/thieu tuoi, thieu gioi, tan so gioi; note_id c1 khong khop cohort;
   phan vi (p5/p50/p95) lab GT va lab model trich, ty so trung vi model/GT moi bien (lech ~1000x, ~10x... = nghi sai don vi);
   MELD: so ca diem bao khop calculator voi gioi nhu da noi vs gioi dao nguoc (nghi sai noi gioi).
3. Ty so diem bao / calculator(lab model trich): MELD, FIB-4 -> n, trung vi, p5, p95, so ca ty so ==1 / >1,5 / <0,67.
Chay: MELD_DATA_DIR=/Volumes/meld_data python3 scripts/diag_c1.py --models qwen3:4b qwen3:14b --split dev_tuning
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v5_multimodel as R  # noqa: E402
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)
from meld_calculator import calculate_meld_3_0  # noqa: E402

LABS = S.MELD_VARS + S.FIB4_VARS


def q(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return "n=0" if s.empty else f"n={len(s)} p5/p50/p95={s.quantile(.05):.3g}/{s.median():.3g}/{s.quantile(.95):.3g}"


def age_counts(age):
    a = pd.to_numeric(age, errors="coerce")
    return f"N={len(a)} thieu={int(a.isna().sum())} <18={int((a < 18).sum())} >89={int((a > 89).sum())}"


def ratio_line(name, rep, calc):
    rep = pd.to_numeric(rep, errors="coerce")
    ok = rep.notna() & calc.notna() & (calc != 0)
    if not ok.any():
        return f"  ty so {name}: n=0"
    r = rep[ok] / calc[ok]
    return (f"  ty so {name} (bao/calculator): n={int(ok.sum())} trung vi={r.median():.3f} p5={r.quantile(.05):.3f} "
            f"p95={r.quantile(.95):.3f} ==1: {int((np.isclose(r, 1)).sum())} >1,5: {int((r > 1.5).sum())} "
            f"<0,67: {int((r < 0.67).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    a = ap.parse_args()
    S.DATA_DIR = R.DATA_DIR
    full = pd.read_csv(R.DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(R.DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    # 1. tuoi
    extra = [c for c in ("gender", "age_at_admission") if c in sp.columns and c not in full.columns]
    allc = full.merge(sp[["note_id", "dataset_split"] + extra], on="note_id", how="left")
    print("== 1. Tuoi (age_at_admission) ==")
    print(f"  toan cohort: {age_counts(allc['age_at_admission'])}")
    for s_, g in allc.groupby("dataset_split"):
        print(f"  split={s_}: {age_counts(g['age_at_admission'])}")
    # 2. noi tuoi-gioi
    print("== 2. Kiem noi ==")
    print(f"  cohort dong={len(full)} note_id duy nhat={full['note_id'].nunique()}; split dong={len(sp)} "
          f"duy nhat={sp['note_id'].nunique()}; cohort khong co trong split={int((~full['note_id'].isin(sp['note_id'])).sum())}")
    g = allc["gender"].astype(str).str.upper().str[0].where(allc["gender"].notna(), "THIEU")
    print(f"  gioi (toan cohort): {g.value_counts().to_dict()}")
    cohort = S.load(a.split, False)
    print(f"  split={a.split} N={len(cohort)}; phan vi lab GT: " + "; ".join(f"{v} {q(cohort[v])}" for v in LABS))
    for m in a.models:
        f = R.DATA_DIR / f"c1_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        print(f"--- {m} | dong c1={len(pred)} note_id c1 khong co trong cohort split={int((~pred['note_id'].isin(cohort['note_id'])).sum())} ---")
        df = cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
        df = S.scores(df)
        print("  ty so trung vi lab model/GT: " + ", ".join(
            f"{v}={pd.to_numeric(df[f'{v}_pred'], errors='coerce').median() / pd.to_numeric(df[v], errors='coerce').median():.3g}"
            for v in LABS))
        print("  phan vi lab model: " + "; ".join(f"{v} {q(df[f'{v}_pred'])}" for v in LABS))
        # 3. ty so
        print(ratio_line("MELD", df["meld_3_0_pred"], df["meld_pure"]))
        print(ratio_line("FIB4", df["fib4_pred"], df["fib4_pure"]))
        # noi gioi: khop calculator voi gioi cohort vs gioi dao
        rep = pd.to_numeric(df["meld_3_0_pred"], errors="coerce")
        labs = df[[f"{v}_pred" for v in S.MELD_VARS]].apply(pd.to_numeric, errors="coerce")
        same = flip = n = 0
        for r, (_, l), fem in zip(rep, labs.iterrows(), df["is_female"]):
            if pd.isna(r) or l.isna().any():
                continue
            n += 1
            same += calculate_meld_3_0(*l.tolist(), is_female=int(fem)) == r
            flip += calculate_meld_3_0(*l.tolist(), is_female=1 - int(fem)) == r
        print(f"  MELD khop calculator voi gioi cohort: {same}/{n}; voi gioi DAO NGUOC: {flip}/{n}")


if __name__ == "__main__":
    main()
