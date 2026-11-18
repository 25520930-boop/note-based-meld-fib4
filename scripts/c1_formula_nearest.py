#!/usr/bin/env python3
"""C1 PHU, MO TA, post-hoc (DECISIONS 2026-10-13): nhan cong thuc FIB-4 "gan nhat" + sensitivity bo ca tuoi >89.
Khong thay the nhan da dang ky cua eval_c1.py (file dong bang; chi import, khong sua).
Chi in so tong hop; khong in note_id/gia tri tung ca; khong ghi file.

1. FIB-4 gan nhat: voi moi diem FIB-4 model bao khi du tuoi + 3 lab model trich (AST, ALT, PLT), tinh 3 bien the
   {chuan = tuoi*AST/(PLT*sqrt(ALT)), bo_can_ALT = tuoi*AST/(PLT*ALT), dao_AST_ALT = tuoi*ALT/(PLT*sqrt(AST))};
   gan bien the co sai so tuong doi |bao-tinh|/|tinh| nho nhat; hoa -> khong_xac_dinh; co CO neu sai so nho nhat > 25%.
   Bao them trung vi sai so tuong doi nho nhat.
2. Sensitivity (HAN CHE FIB-4: tuoi >89 bi che trong MIMIC): FIB-4 e2e (vs oracle) tren toan bo va sau khi bo ca tuoi >89.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/c1_formula_nearest.py --models qwen3:4b qwen3:14b --split dev_tuning
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v5_multimodel as R  # noqa: E402
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)

FLAG = 0.25
AGE_MAX = 89


def fib4_variants(age, ast, alt, plt):
    """Tra ve dict ten -> gia tri (khong tinh duoc thi bo)."""
    out = {}
    if alt > 0 and plt > 0 and ast > 0:
        out["chuan"] = age * ast / (plt * np.sqrt(alt))
        out["bo_can_ALT"] = age * ast / (plt * alt)
        out["dao_AST_ALT"] = age * alt / (plt * np.sqrt(ast))
    return out


def nearest(rep, age, ast, alt, plt):
    """(nhan, sai so tuong doi nho nhat) hoac None neu khong tinh duoc."""
    v = fib4_variants(age, ast, alt, plt)
    if not v:
        return None
    err = {k: abs(rep - x) / abs(x) for k, x in v.items() if x != 0}
    if not err:
        return None
    m = min(err.values())
    best = [k for k, e in err.items() if e - m <= 1e-9]
    return (best[0] if len(best) == 1 else "khong_xac_dinh"), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    S.DATA_DIR = R.DATA_DIR
    cohort = S.load(a.split, a.allow_heldout)
    n_old = int((pd.to_numeric(cohort["age_at_admission"], errors="coerce") > AGE_MAX).sum())
    print(f"split={a.split} N={len(cohort)} (C1 phu, MO TA post-hoc); ca tuoi >{AGE_MAX}: {n_old}")
    for m in a.models:
        f = R.DATA_DIR / f"c1_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        df = cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
        df = S.scores(df)
        print(f"--- {m} ---")
        # 1. nhan gan nhat
        rep = pd.to_numeric(df["fib4_pred"], errors="coerce")
        age = pd.to_numeric(df["age_at_admission"], errors="coerce")
        labs = df[[f"{v}_pred" for v in S.FIB4_VARS]].apply(pd.to_numeric, errors="coerce")  # ast, alt, platelet
        cnt, errs, flagged = {}, [], 0
        for r, ag, (_, l) in zip(rep, age, labs.iterrows()):
            if pd.isna(r) or pd.isna(ag) or l.isna().any():
                continue
            res = nearest(r, ag, *l.tolist())
            if res is None:
                continue
            lab, e = res
            cnt[lab] = cnt.get(lab, 0) + 1
            errs.append(e)
            flagged += e > FLAG
        n = len(errs)
        print("  FIB4 cong thuc GAN NHAT (diem bao, du tuoi + 3 lab): " + (", ".join(f"{k}={v}" for k, v in sorted(cnt.items())) or "N=0")
              + f" | n={n} | CO sai so nho nhat >{int(FLAG * 100)}%: {flagged}"
              + (f" | trung vi sai so tuong doi nho nhat={np.median(errs):.3f}" if n else ""))
        # 2. sensitivity bo tuoi >89
        gt = df["fib4_oracle"]
        rp = pd.to_numeric(df["fib4_pred"], errors="coerce")
        res_all = S.compare(gt, rp, gt.map(S.fib4_tier), rp.map(S.fib4_tier))
        print(S.fmt("FIB4 e2e tat ca", res_all))
        keep = ~(age > AGE_MAX)
        g2, r2 = gt[keep], rp[keep]
        print(S.fmt(f"FIB4 e2e bo>{AGE_MAX}", S.compare(g2, r2, g2.map(S.fib4_tier), r2.map(S.fib4_tier))))


if __name__ == "__main__":
    main()
