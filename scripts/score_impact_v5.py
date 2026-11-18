#!/usr/bin/env python3
"""Tac dong lam sang muc DIEM (MELD 3.0, FIB-4) cho output v5. File moi; DANG KY TRUOC held-out.

MELD 3.0: dung calculate_meld_3_0 cua calculator DONG BANG (chi import). Tier: <=14 / 15-24 / >=25.
FIB-4 = tuoi x AST / (PLT x sqrt(ALT)) (cong thuc nhu clinical_impact_analysis_comprehensive.py).
  Tier chinh: <1,30 / 1,30-2,67 / >2,67. Sensitivity: nguong duoi 2,0 neu tuoi >=65.
Dieu kien (GT = Layer A, lab co cau truc):
  oracle  : moi bien tu GT (doi chieu, = Condition 4)
  pure    : moi bien lab tu LLM (Condition 2)
  hybrid  : MELD = LLM + INR oracle; FIB-4 = LLM AST/ALT + PLT oracle (giu lien tuc voi pilot)
Ca khong tinh duoc diem (thieu bien, dong loi) -> bao cao bang do phu (coverage), khong bo im lang.
Gioi va tuoi lay tu cohort/split (cot gender = 'F' la nu; age_at_admission). Loc mau: gia dinh khong dialysis.
Stdout chi in so tong hop. Khong in note_id, note, gia tri tung ca. Khong ghi file.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/score_impact_v5.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meld_calculator import calculate_meld_3_0  # noqa: E402  (dong bang, chi import)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
MELD_VARS = ["bilirubin", "inr", "creatinine", "sodium", "albumin"]
FIB4_VARS = ["ast", "alt", "platelet"]


def meld_tier(s):
    if pd.isna(s):
        return np.nan
    return 0 if s <= 14 else (1 if s <= 24 else 2)


def fib4(age, ast, alt, plt):
    try:
        a, s, l, p = float(age), float(ast), float(alt), float(plt)
    except (TypeError, ValueError):
        return np.nan
    if any(math.isnan(x) for x in (a, s, l, p)) or l <= 0 or p <= 0:
        return np.nan
    return a * s / (p * math.sqrt(l))


def fib4_tier(s, age=None, age_adjusted=False):
    if pd.isna(s):
        return np.nan
    low = 2.0 if (age_adjusted and age is not None and not pd.isna(age) and float(age) >= 65) else 1.30
    return 0 if s < low else (1 if s <= 2.67 else 2)


def load(split, allow_heldout):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Chi chay sau khi dong bang v5, them --allow-heldout.")
    cohort = pd.read_csv(DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    extra = [c for c in ("gender", "age_at_admission") if c in sp.columns and c not in cohort.columns]
    df = cohort.merge(sp[["note_id", "dataset_split"] + extra], on="note_id")
    if "gender" not in df.columns:
        sys.exit("Thieu cot gender (can cho MELD 3.0).")
    df["is_female"] = (df["gender"].astype(str).str.upper().str[0] == "F").astype(int)
    return df[df["dataset_split"] == split].reset_index(drop=True)


def scores(df):
    """Them cot diem cho 3 dieu kien. Cot GT: <var>; cot LLM: <var>_pred."""
    def src(r, var, cond, oracle_vars):
        return r[var] if cond == "oracle" or var in oracle_vars else r[f"{var}_pred"]
    out = {}
    for cond, m_or, f_or in (("oracle", (), ()), ("pure", (), ()), ("hybrid", ("inr",), ("platelet",))):
        out[f"meld_{cond}"] = [calculate_meld_3_0(*(src(r, v, cond, m_or) for v in MELD_VARS), is_female=r["is_female"])
                               for _, r in df.iterrows()]
        out[f"fib4_{cond}"] = [fib4(r["age_at_admission"], *(src(r, v, cond, f_or) for v in FIB4_VARS))
                               for _, r in df.iterrows()]
    return df.assign(**out)


def compare(gt, pred, tier_gt, tier_pred):
    ok = gt.notna() & pred.notna()
    n_gt = int(gt.notna().sum())
    n = int(ok.sum())
    if n == 0:
        return {"N_gt": n_gt, "N": 0}
    err = (pred[ok] - gt[ok]).astype(float)
    d = (tier_pred[ok] - tier_gt[ok]).astype(int)
    over, under = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(over, over + under, 0.5).pvalue if over + under else float("nan")
    return {"N_gt": n_gt, "N": n, "coverage": n / n_gt if n_gt else float("nan"),
            "MAE": err.abs().mean(), "MedAE": err.abs().median(), "bias": err.mean(),
            "tier_same": (d == 0).mean(), "over": over, "under": under, "p_sign": p,
            "shift": pd.crosstab(tier_gt[ok].astype(int).rename("GT"), tier_pred[ok].astype(int).rename("pred"))
                      .reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)}


def fmt(name, r):
    if r["N"] == 0:
        return f"  {name:<14} N=0/{r['N_gt']}"
    return (f"  {name:<14} N={r['N']}/{r['N_gt']} (phu {100 * r['coverage']:.1f}%)  MAE={r['MAE']:.2f}  "
            f"MedAE={r['MedAE']:.2f}  bias={r['bias']:+.2f}  tier_giu={100 * r['tier_same']:.1f}%  "
            f"over/under={r['over']}/{r['under']}  p_sign={r['p_sign']:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--show-shift", action="store_true", help="in ma tran chuyen tier 3x3 (chi so dem)")
    a = ap.parse_args()
    cohort = load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} num_ctx={a.num_ctx}; MELD 3.0 tier <=14/15-24/>=25; "
          f"FIB-4 <1,30/1,30-2,67/>2,67 (sens: 2,0 neu tuoi>=65)")
    for m in a.models:
        f = DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
        df = cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
        n_err = int(df["error"].fillna("").astype(str).ne("").sum())
        n_missing = int(df["model"].isna().sum())
        df = scores(df)
        print(f"--- {m} | dong loi={n_err} | chua chay={n_missing} ---")
        for score, tierf in (("meld", lambda s, r: meld_tier(s)), ("fib4", lambda s, r: fib4_tier(s))):
            gt = df[f"{score}_oracle"]
            tg = pd.Series([tierf(s, r) for s, (_, r) in zip(gt, df.iterrows())])
            for cond in ("pure", "hybrid"):
                pr = df[f"{score}_{cond}"]
                tp = pd.Series([tierf(s, r) for s, (_, r) in zip(pr, df.iterrows())])
                res = compare(gt, pr, tg, tp)
                print(fmt(f"{score.upper()} {cond}", res))
                if a.show_shift and res["N"]:
                    print("    shift (hang=GT tier, cot=pred tier):\n" + res["shift"].to_string().replace("\n", "\n    "))
        # sensitivity FIB-4 theo tuoi
        age = df["age_at_admission"]
        tg = pd.Series([fib4_tier(s, g, True) for s, g in zip(df["fib4_oracle"], age)])
        for cond in ("pure", "hybrid"):
            tp = pd.Series([fib4_tier(s, g, True) for s, g in zip(df[f"fib4_{cond}"], age)])
            print(fmt(f"FIB4 {cond} age", compare(df["fib4_oracle"], df[f"fib4_{cond}"], tg, tp)))


if __name__ == "__main__":
    main()
