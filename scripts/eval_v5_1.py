#!/usr/bin/env python3
"""Cham v5 theo taxonomy v2 KHOA - ban phan tich 5.1 (sau review phuong phap 2026-10-11, TRUOC khi xem held-out).

Khong doi taxonomy: import nguyen cac ham da chep tu file khoa trong eval_v5.py (dong bang).
Thay doi so voi eval_v5.py:
  - NO_GT xet TRUOC loi model (dong loi ma GT trong -> NO_GT, khong vao mau so).
  - Loi tam thoi (timeout, mat ket noi...) KHONG phai MODEL_ERROR: bao rieng; QC yeu cau = 0 truoc khi phan tich.
  - Kiem cot sau khi ghep (khong cot *_run; cohort khong co *_pred/error/model).
  - In ty le kem Wilson 95%: Match = M / co_GT; Temporal A = T / (M + T) (dinh nghia cua file khoa);
    Temporal B = T / GROUNDED (dong GT co trong note). Dinh nghia nao chinh: xem outputs/analysis_plan.md.
Chi in so tong hop. Khong ghi file.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/eval_v5_1.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

LABELS = ["MATCH", "TEMPORAL_ERROR", "EXTRACTION_ERROR", "FABRICATION", "OMISSION", "FAITHFUL_MISSING",
          "GT_STALE", "MODEL_ERROR", "TRANSIENT", "NO_GT"]
SHORT = dict(zip(LABELS, ["Match", "Temp", "Extr", "Fab", "Omis", "Faith", "Stale", "Err", "Trans", "NoGT"]))


def check_columns(cohort, merged):
    bad = [c for c in cohort.columns if c.endswith("_pred") or c in ("error", "model")]
    if bad:
        sys.exit(f"Cohort co cot trung ten voi output model: {bad}")
    run = [c for c in merged.columns if c.endswith("_run")]
    if run:
        sys.exit(f"Ghep bang tao cot trung: {run}")


def label_rows(cohort, pred, var, mode, tol):
    """-> list (label, ground_type) cho moi dong."""
    df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
    check_columns(cohort, df)
    out = []
    for _, r in df.iterrows():
        ctxs = E.get_contexts(r["note_text"], var, mode)
        vals = E.numbers_in(ctxs)
        gtype = E.ground_type(r[var], ctxs, vals, tol)
        err = "" if pd.isna(r["error"]) else str(r["error"])
        if pd.isna(r[var]):
            lab = "NO_GT"
        elif err and err not in R.MODEL_OUTPUT_ERRORS:
            lab = "TRANSIENT"
        elif err:
            lab = "MODEL_ERROR"
        else:
            lab = E.classify(r[var], r[f"{var}_pred"], vals, tol)
        out.append((lab, gtype))
    return out


def rate(k, n):
    if n == 0:
        return "   -   "
    lo, hi = E_wilson(k, n)
    return f"{100 * k / n:5.1f}% [{100 * lo:.1f},{100 * hi:.1f}] ({k}/{n})"


def E_wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (c - a) / d, (c + a) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--mode", default="tight", choices=["tight", "legacy"])
    ap.add_argument("--sens", action="store_true",
                    help="sensitivity da dang ky: tol 1,0 cho sodium va platelet (SENS_TOL), 0,1 cho bien khac")
    a = ap.parse_args()
    cohort = E.load(a.split, a.allow_heldout)
    tol_desc = f"sens {E.SENS_TOL}, con lai {E.PRIMARY_TOL}" if a.sens else E.PRIMARY_TOL
    print(f"split={a.split} N={len(cohort)} mode={a.mode} tol={tol_desc} (taxonomy v2 khoa; phan tich 5.1)")
    for m in a.models:
        f = E.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"\n--- {m}: CHUA CO file ---")
            continue
        pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
        missing = len(set(cohort["note_id"]) - set(pred["note_id"]))
        print(f"\n--- {m} | thieu ket qua: {missing} note ---")
        rows = []
        for var in E.ALL_VARS:
            tol = E.SENS_TOL.get(var, E.PRIMARY_TOL) if a.sens else E.PRIMARY_TOL
            lr = label_rows(cohort, pred, var, a.mode, tol)
            c = pd.Series([l for l, _ in lr]).value_counts()
            grounded = sum(g == "GROUNDED" for l, g in lr if l != "NO_GT")
            n_gt = len(lr) - int(c.get("NO_GT", 0))
            M, T = int(c.get("MATCH", 0)), int(c.get("TEMPORAL_ERROR", 0))
            rows.append({"var": var, **{SHORT[k]: int(c.get(k, 0)) for k in LABELS},
                         "Match_rate": rate(M, n_gt), "TempA=T/(M+T)": rate(T, M + T), "TempB=T/grounded": rate(T, grounded)})
        df = pd.DataFrame(rows)
        if df["Trans"].sum():
            print(f"!! QC: {int(df['Trans'].sum() // len(E.ALL_VARS))} note co loi tam thoi -> chay lai lenh suy luan truoc khi phan tich")
        pd.set_option("display.width", 250)
        print(df[["var"] + list(SHORT.values())].to_string(index=False))
        print(df[["var", "Match_rate", "TempA=T/(M+T)", "TempB=T/grounded"]].to_string(index=False))


if __name__ == "__main__":
    main()
