#!/usr/bin/env python3
"""C1 PHU, MO TA (DECISIONS 2026-10-13, duyet them TRUOC held-out SAU KHI xem dev): tach loi trich xuat vs so hoc cua C1.
Chi import cac file dong bang (eval_v5, eval_v5_1, run_v5_multimodel, score_impact_v5); khong sua. Chi in so tong hop;
khong in note_id/note/gia tri tung ca; khong ghi file.

1. TRICH XUAT: nhan taxonomy v2 (tight, tol chinh) cua tung lab C1 so voi GT theo bien; Match = M / co_GT, Wilson 95%
   (dung label_rows/rate cua eval_v5_1.py).
2. GIU TIER (MELD, FIB-4), 3 phep do: (i) C1 tu tinh vs oracle; (ii) calculator(lab C1) vs oracle (chi loi trich xuat);
   (iii) C1 tu tinh vs calculator(lab C1) (chi loi so hoc). In tren tung tap co mat va tren tap ca ba deu co.
   Phan bo ca (co oracle) theo nguyen nhan, O=tier oracle, P=tier calc(lab C1), R=tier C1 tu bao:
     giu (R=O) | so_hoc (R!=O, P=O) | trich_xuat (R!=O, P!=O, R=P) | ca_hai (R!=O, P!=O, R!=P)
     | khong_tinh_duoc: khong_bao_diem_du_dau_vao (R thieu, P co) / khong_bao_diem_thieu_dau_vao (R thieu, P thieu)
       / bao_diem_thieu_dau_vao (R co, P thieu).
3. C1 e2e vs v5 pure, CUNG model, CUNG note: SO SANH HAI QUY TRINH (khac ca prompt: C1 = prompt c1 + model tu tinh;
   v5 pure = prompt v5 + calculator ngoai tren lab v5), KHONG phai tac dong rieng cua viec tinh toan. Mo ta, khong kiem dinh.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/c1_decompose.py --models qwen3:4b qwen3:14b --split dev_tuning
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import eval_v5_1 as E1  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)

CAUSES = ["giu", "so_hoc", "trich_xuat", "ca_hai", "khong_bao_diem_du_dau_vao",
          "khong_bao_diem_thieu_dau_vao", "bao_diem_thieu_dau_vao"]
NOT_COMPUTABLE = CAUSES[4:]


def attribute(o, p, r):
    """o = tier oracle (da biet), p = tier calc(lab C1) hoac NaN, r = tier C1 tu bao hoac NaN."""
    if pd.isna(r):
        return "khong_bao_diem_du_dau_vao" if not pd.isna(p) else "khong_bao_diem_thieu_dau_vao"
    if r == o:
        return "giu"
    if pd.isna(p):
        return "bao_diem_thieu_dau_vao"
    if p == o:
        return "so_hoc"
    return "trich_xuat" if r == p else "ca_hai"


def keep(a, b):
    ok = a.notna() & b.notna()
    n = int(ok.sum())
    return n, int((a[ok] == b[ok]).sum())


def fmt_keep(name, a, b):
    n, k = keep(a, b)
    return f"    {name}: n={n} " + (f"giu tier={E1.rate(k, n)}" if n else "-")


def load_pred(path):
    return R.latest_rows(pd.read_csv(path, dtype={"note_id": str}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    S.DATA_DIR = R.DATA_DIR
    E.DATA_DIR = R.DATA_DIR
    lab_cohort = E.load(a.split, a.allow_heldout)
    cohort = S.load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} (C1 phu, MO TA; tach loi trich xuat / so hoc)")
    for m in a.models:
        tag = m.replace(":", "_").replace("/", "_")
        f1 = R.DATA_DIR / f"c1_{tag}_{a.split}_ctx{a.num_ctx}.csv"
        if not f1.exists():
            print(f"--- {m}: chua co file C1 ---")
            continue
        c1 = load_pred(f1)
        print(f"--- {m} ---")
        # 1. trich xuat
        print("  [1] Nhan taxonomy v2 cua lab C1 vs GT (tight, tol chinh)")
        for var in E.ALL_VARS:
            lr = E1.label_rows(lab_cohort, c1, var, "tight", E.PRIMARY_TOL)
            c = pd.Series([l for l, _ in lr]).value_counts()
            n_gt = len(lr) - int(c.get("NO_GT", 0))
            cnt = ", ".join(f"{E1.SHORT[k]}={int(c.get(k, 0))}" for k in E1.LABELS if int(c.get(k, 0)))
            print(f"    {var:<11} {cnt} | Match {E1.rate(int(c.get('MATCH', 0)), n_gt)}")
        # 2. giu tier + nguyen nhan
        df = S.scores(cohort.merge(c1, on="note_id", how="left", suffixes=("", "_run")))
        print("  [2] Giu tier va nguyen nhan mat tier (so sanh voi oracle; calc = calculator tren lab C1)")
        for score, tierf, col in (("MELD", S.meld_tier, "meld_3_0_pred"), ("FIB4", S.fib4_tier, "fib4_pred")):
            O = df[f"{score.lower()}_oracle"].map(tierf)
            P = df[f"{score.lower()}_pure"].map(tierf)
            Rr = pd.to_numeric(df[col], errors="coerce").map(tierf)
            print(f"   {score}: ca co oracle={int(O.notna().sum())}/{len(df)}")
            print(fmt_keep("(i)   C1 tu tinh vs oracle        ", Rr, O))
            print(fmt_keep("(ii)  calc(lab C1) vs oracle      ", P, O))
            print(fmt_keep("(iii) C1 tu tinh vs calc(lab C1)  ", Rr, P))
            tri = O.notna() & P.notna() & Rr.notna()
            n3 = int(tri.sum())
            if n3:
                print(f"    tap ca ba deu co (n={n3}): giu tier (i)={int((Rr[tri] == O[tri]).sum())}, "
                      f"(ii)={int((P[tri] == O[tri]).sum())}, (iii)={int((Rr[tri] == P[tri]).sum())}")
            cause = Counter(attribute(o, p, r) for o, p, r in zip(O, P, Rr) if not pd.isna(o))
            n_o = sum(cause.values())
            print("    nguyen nhan (tren ca co oracle, n=%d): " % n_o + ", ".join(f"{k}={cause.get(k, 0)}" for k in CAUSES))
            print(f"    gom: giu={cause.get('giu', 0)} so_hoc={cause.get('so_hoc', 0)} trich_xuat={cause.get('trich_xuat', 0)} "
                  f"ca_hai={cause.get('ca_hai', 0)} khong_tinh_duoc={sum(cause.get(k, 0) for k in NOT_COMPUTABLE)}")
        # 3. C1 vs v5 pure
        f5 = R.DATA_DIR / f"v5_{tag}_{a.split}_ctx{a.num_ctx}.csv"
        print("  [3] C1 e2e vs v5 pure, cung model, cung note. LUU Y: SO SANH HAI QUY TRINH (khac ca prompt), "
              "KHONG phai tac dong rieng cua viec tinh toan.")
        if not f5.exists():
            print("    chua co file v5 cung model/split")
            continue
        v5 = load_pred(f5)
        common = set(c1["note_id"]) & set(v5["note_id"])
        d5 = S.scores(cohort.merge(v5, on="note_id", how="left", suffixes=("", "_run")))
        for score, tierf, col in (("MELD", S.meld_tier, "meld_3_0_pred"), ("FIB4", S.fib4_tier, "fib4_pred")):
            mask = df["note_id"].isin(common)
            O = df[f"{score.lower()}_oracle"].map(tierf)[mask]
            Rr = pd.to_numeric(df[col], errors="coerce").map(tierf)[mask]
            V = d5[f"{score.lower()}_pure"].map(tierf)[mask.values]
            V.index = O.index
            print(f"   {score}: ca chung={int(mask.sum())}, co oracle={int(O.notna().sum())}")
            print(fmt_keep("C1 tu tinh vs oracle   ", Rr, O))
            print(fmt_keep("v5 pure (calc ngoai) vs oracle", V, O))
            both = O.notna() & Rr.notna() & V.notna()
            if both.any():
                c_ok, v_ok = (Rr[both] == O[both]), (V[both] == O[both])
                print(f"    cap ca ca hai quy trinh deu co diem (n={int(both.sum())}): "
                      f"ca hai giu={int((c_ok & v_ok).sum())}, chi C1 giu={int((c_ok & ~v_ok).sum())}, "
                      f"chi v5 giu={int((~c_ok & v_ok).sum())}, ca hai mat={int((~c_ok & ~v_ok).sum())}")
            else:
                print("    cap ca ca hai quy trinh deu co diem: n=0")


if __name__ == "__main__":
    main()
