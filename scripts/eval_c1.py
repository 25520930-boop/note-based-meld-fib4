#!/usr/bin/env python3
"""Cham Condition 1 (end-to-end). File moi, NHAP. Chi in so tong hop; khong ghi file.

(a) End-to-end: diem model bao vs diem oracle (GT) -> phu, MAE, bias, % giu tier, over/under.
(b) Loi SO HOC (DECISIONS 2026-10-13 muc 2): diem model bao vs calculator(chinh cac lab model trich + tuoi/gioi cohort).
    MELD: CHINH = bang tuyet doi (diem nguyen); PHU = |chenh|<=1 va cung tier.
    FIB-4: CHINH = lam tron ca hai ve 2 chu so roi bang nhau; PHU = sai so tuong doi <=5% va cung tier.
    Dem them: model bao diem du thieu dau vao (bia phep tinh) / bo diem du du dau vao.
(c) Nhan dien cong thuc (muc 3, MO TA, dang ky truoc):
    MELD: voi moi diem model bao khi du 5 lab, tinh MELD goc, MELD-Na, MELD 3.0 tu lab model trich; gan cong thuc
      co |bao - tinh| nho nhat; nho nhat > 1 -> "khong_khop"; hoa -> "khong_xac_dinh".
    FIB-4: "khop" (tieu chi chinh), "khop_bo_can_ALT", "khop_dao_AST_ALT", con lai "khac".
    He so/gioi han MELD goc va MELD-Na: Kim 2021 (Gastroenterology, PMC8608337). Chua doi chieu OPTN Policy 9.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/eval_c1.py --models qwen3:4b --split dev_tuning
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


def _meld_primary(rep, calc):
    return rep == calc


def _meld_secondary(rep, calc, tierf):
    return abs(rep - calc) <= 1 and tierf(rep) == tierf(calc)


def _fib4_primary(rep, calc):
    return round(rep, 2) == round(calc, 2)


def _fib4_secondary(rep, calc, tierf):
    return calc != 0 and abs(rep - calc) / abs(calc) <= 0.05 and tierf(rep) == tierf(calc)


def meld_original(bili, inr, cr):
    """MELD goc (Kim 2021, Methods): Cr toi da 4.0; gia su khong loc mau. Lam tron nguyen."""
    b, i, c = max(bili, 1.0), max(inr, 1.0), min(max(cr, 1.0), 4.0)
    return int(np.round(9.57 * np.log(c) + 3.78 * np.log(b) + 11.20 * np.log(i) + 6.43))


def meld_na(bili, inr, cr, na):
    """MELD-Na (Kim 2021): MELD + 1.32(137-Na) - 0.033*MELD*(137-Na), Na trong [125,137], chi khi MELD>11.
    Dung MELD da lam tron nguyen (CHUA doi chieu OPTN)."""
    m = meld_original(bili, inr, cr)
    if m <= 11:
        return m
    d = 137.0 - min(max(na, 125.0), 137.0)
    return int(np.round(m + 1.32 * d - 0.033 * m * d))


def identify_meld(rep, bili, inr, cr, na, alb, is_female):
    """Gan cong thuc: nho nhat |bao - tinh|; >1 -> khong_khop; hoa -> khong_xac_dinh."""
    cand = {"MELD_goc": meld_original(bili, inr, cr), "MELD-Na": meld_na(bili, inr, cr, na),
            "MELD_3.0": calculate_meld_3_0(bili, inr, cr, na, alb, is_female=int(is_female))}
    d = {k: abs(rep - v) for k, v in cand.items()}
    m = min(d.values())
    if m > 1:
        return "khong_khop"
    best = [k for k, v in d.items() if v == m]
    return best[0] if len(best) == 1 else "khong_xac_dinh"


def identify_fib4(rep, age, ast, alt, plt):
    """Thu tu: dung -> bo can ALT -> dao AST/ALT -> khac. Khop theo tieu chi chinh (2 chu so)."""
    std = S.fib4(age, ast, alt, plt)
    if not pd.isna(std) and _fib4_primary(rep, std):
        return "khop"
    if alt > 0 and plt > 0 and _fib4_primary(rep, age * ast / (plt * alt)):
        return "khop_bo_can_ALT"
    sw = S.fib4(age, alt, ast, plt)
    if not pd.isna(sw) and _fib4_primary(rep, sw):
        return "khop_dao_AST_ALT"
    return "khac"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    S.DATA_DIR = R.DATA_DIR
    cohort = S.load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} (Condition 1, end-to-end)")
    for m in a.models:
        f = R.DATA_DIR / f"c1_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        df = cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
        n_err = int(df["error"].fillna("").astype(str).ne("").sum())
        df = S.scores(df)  # meld_/fib4_ oracle, pure (tu 8 gia tri model trich), hybrid
        print(f"--- {m} | dong loi={n_err} ---")
        # (a) end-to-end vs oracle
        for score, tierf, col in (("MELD", S.meld_tier, "meld_3_0_pred"), ("FIB4", S.fib4_tier, "fib4_pred")):
            gt = df[f"{score.lower()}_oracle"]
            rep = pd.to_numeric(df[col], errors="coerce")
            res = S.compare(gt, rep, gt.map(tierf), rep.map(tierf))
            print(S.fmt(f"{score} e2e", res))
        # (b) loi so hoc: diem bao vs calculator(lab model trich) = cot *_pure
        for score, col, tierf, prim, sec in (
                ("MELD", "meld_3_0_pred", S.meld_tier, _meld_primary, _meld_secondary),
                ("FIB4", "fib4_pred", S.fib4_tier, _fib4_primary, _fib4_secondary)):
            rep = pd.to_numeric(df[col], errors="coerce")
            calc = df[f"{score.lower()}_pure"]
            both = rep.notna() & calc.notna()
            x, y = rep[both], calc[both]
            n_prim = int(sum(prim(p, q) for p, q in zip(x, y)))
            n_sec = int(sum(sec(p, q, tierf) for p, q in zip(x, y)))
            mae = float((x - y).abs().mean()) if both.any() else np.nan
            invented = int((rep.notna() & calc.isna()).sum())
            dropped = int((rep.isna() & calc.notna()).sum())
            print(f"  {score} so hoc: dung {n_prim}/{int(both.sum())} (CHINH)  phu {n_sec}/{int(both.sum())}  "
                  f"MAE(bao vs calculator)={mae:.2f}  "
                  f"bao diem du thieu dau vao={invented}  bo diem du du dau vao={dropped}")
        # (c) nhan dien cong thuc
        rep = pd.to_numeric(df["meld_3_0_pred"], errors="coerce")
        labs = df[[f"{v}_pred" for v in S.MELD_VARS]].apply(pd.to_numeric, errors="coerce")
        cnt = {}
        for r, (_, l), fem in zip(rep, labs.iterrows(), df["is_female"]):
            if pd.isna(r) or l.isna().any():
                continue
            lab = identify_meld(r, *l.tolist(), is_female=fem)
            cnt[lab] = cnt.get(lab, 0) + 1
        print("  MELD cong thuc (diem bao, du 5 lab): " + (", ".join(f"{k}={v}" for k, v in sorted(cnt.items())) or "N=0"))
        rep = pd.to_numeric(df["fib4_pred"], errors="coerce")
        age = pd.to_numeric(df["age_at_admission"], errors="coerce")
        lab3 = df[[f"{v}_pred" for v in S.FIB4_VARS]].apply(pd.to_numeric, errors="coerce")
        cnt = {}
        for r, ag, (_, l) in zip(rep, age, lab3.iterrows()):
            if pd.isna(r) or pd.isna(ag) or l.isna().any():
                continue
            lab = identify_fib4(r, ag, *l.tolist())
            cnt[lab] = cnt.get(lab, 0) + 1
        print("  FIB4 cong thuc (diem bao, du 3 lab): " + (", ".join(f"{k}={v}" for k, v in sorted(cnt.items())) or "N=0"))


if __name__ == "__main__":
    main()
