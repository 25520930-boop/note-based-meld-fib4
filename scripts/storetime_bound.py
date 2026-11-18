#!/usr/bin/env python3
"""POST HOC (mo ta, khong dang ky truoc). Storetime cua lab va cua note: co the 'tac gia note thay lab' khong?

File moi. Khong sua eval_v5.py, note_structured_discrepancy_v5.py, taxonomy_v2_locked*.py (chi import).

Dau vao:
  DATA_DIR/storetime_labs.csv  : do make_storetime_sql.py sinh + nguoi dung chay tren console (cot: note_id, var,
                                 valuenum, lab_charttime, lab_storetime, note_charttime, note_storetime, dischtime).
  DATA_DIR/mimic_cohort_500.csv + mimic_cohort_split_500.csv : nap qua eval_v5.load (G6: test_heldout can --allow-heldout).
Ground type: note_structured_discrepancy_v5.grounded_types(cohort, var)['tight'] -> GROUNDED / STALE /
  MENTION_NO_VALUE / ABSENT / NO_GT (cung dinh nghia tight cua note_structured_discrepancy_v5; khong dung legacy).

Thoi gian: parse voi utc=True cho ca charttime lan storetime (tranh loi so sanh naive/aware). Hieu so theo gio.

In:
  (a) nhat quan GT: so cap valuenum khop GT cohort (|diff| <= 1e-6) / tong, theo bien, kem cac loai lech.
  (b) theo bien va gop, chia theo ground_type: N cap; N co lab; n (%) lab_storetime > note_storetime
      ("tac gia note khong the thay"); n (%) lab_charttime > note_storetime; n thieu storetime (lab hoac note).
  (c) trung vi [IQR] gio (note_storetime - lab_storetime) theo ground_type, gop cac bien.

LUU Y: storetime cua note chua duoc tai lieu hoa ro -> ket qua chi la CAN (bound), khong phai thoi diem viet.
Stdout chi in so dem/ti le/trung vi. Khong in note_id, subject_id, hadm_id, note_text, gia tri tung ca. Khong ghi file.

Chay (KHONG chay trong workspace voi du lieu that):
  MELD_DATA_DIR=<thu muc du lieu> python3 scripts/storetime_bound.py --allow-heldout
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402  (chi import; G6 guard nam trong E.load)
import note_structured_discrepancy_v5 as D  # noqa: E402  (chi import; grounded_types)

WORKSPACE = HERE.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_STORE = "storetime_labs.csv"
REQ_COLS = ["note_id", "var", "valuenum", "lab_charttime", "lab_storetime", "note_charttime", "note_storetime", "dischtime"]
TIME_COLS = ["lab_charttime", "lab_storetime", "note_charttime", "note_storetime", "dischtime"]
TOL = 1e-6
CATS = ["GROUNDED", "STALE", "MENTION_NO_VALUE", "ABSENT", "NO_GT"]
CAVEAT = ("LUU Y: storetime cua note chua duoc tai lieu hoa ro -> cac so duoi day la CAN (bound), "
          "KHONG phai thoi diem tac gia viet note.")


def load_storetime(data_dir):
    path = data_dir / FILE_STORE
    if not path.exists():
        sys.exit(f"Thieu {FILE_STORE} trong thu muc du lieu. Chay make_storetime_sql.py roi tai CSV ve.")
    st = pd.read_csv(path, dtype={"note_id": str, "var": str})
    miss = [c for c in REQ_COLS if c not in st.columns]
    if miss:
        sys.exit(f"CSV thieu cot: {miss}")
    st["note_id"] = st["note_id"].astype(str).str.strip()
    st["var"] = st["var"].astype(str).str.strip()
    st["valuenum"] = pd.to_numeric(st["valuenum"], errors="coerce")
    for c in TIME_COLS:
        st[c] = pd.to_datetime(st[c], errors="coerce", utc=True)
    return st[REQ_COLS]


def build_long(cohort, st):
    """Luoi (note x 8 bien) gan GT + ground_type(tight) + cot storetime. 1 dong = 1 cap (note, bien)."""
    base = []
    for var in E.ALL_VARS:
        gtype = D.grounded_types(cohort, var)["tight"].to_numpy()
        base.append(pd.DataFrame({"note_id": cohort["note_id"].to_numpy(), "var": var,
                                  "gt": pd.to_numeric(cohort[var], errors="coerce").to_numpy(dtype=float),
                                  "gtype": gtype}))
    long = pd.concat(base, ignore_index=True)
    st_in = st[st["note_id"].isin(set(cohort["note_id"]))]
    dup = int(st_in.duplicated(["note_id", "var"]).sum())
    if dup:
        sys.exit(f"CSV co {dup} dong (note, bien) trung lap. Kiem SQL (1 dong moi cap).")
    out = long.merge(st_in, on=["note_id", "var"], how="left", indicator=True)
    out["has_row"] = out["_merge"].eq("both")
    n_no_row = int((~out["has_row"]).sum())
    out = out.drop(columns="_merge")
    dropped = len(st) - len(st_in)
    return out, {"no_row": n_no_row, "dropped_not_in_split": int(dropped)}


def match_breakdown(df):
    """(a) nhat quan GT tren 1 tap cap. Tra ve dict dem (tong = so cap)."""
    gt, v = df["gt"], df["valuenum"]
    both_missing = gt.isna() & v.isna()
    gt_only_missing = gt.isna() & v.notna()
    lab_only_missing = gt.notna() & v.isna()
    both = gt.notna() & v.notna()
    diff_ok = both & ((v - gt).abs() <= TOL)
    diff_bad = both & ~diff_ok
    return {"N": len(df), "khop": int(diff_ok.sum()), "ca_hai_thieu": int(both_missing.sum()),
            "GT_thieu_co_lab": int(gt_only_missing.sum()), "lab_thieu_co_GT": int(lab_only_missing.sum()),
            "gia_tri_lech": int(diff_bad.sum())}


def pct(k, n):
    return "n/a" if n == 0 else f"{k} ({100.0 * k / n:.1f}%)"


def summarize(df):
    """(b) cho 1 tap cap (1 bien hoac gop). Tra ve DataFrame theo ground_type."""
    rows = []
    for g in CATS + ["ALL"]:
        s = df if g == "ALL" else df[df["gtype"] == g]
        lab = s[s["valuenum"].notna()]
        ls = lab["lab_storetime"].notna() & lab["note_storetime"].notna()
        cs = lab["lab_charttime"].notna() & lab["note_storetime"].notna()
        a = int((lab.loc[ls, "lab_storetime"] > lab.loc[ls, "note_storetime"]).sum())
        b = int((lab.loc[cs, "lab_charttime"] > lab.loc[cs, "note_storetime"]).sum())
        miss = int((~ls).sum())
        rows.append({"gtype": g, "N_cap": len(s), "N_co_lab": len(lab), "N_so_sanh_A": int(ls.sum()),
                     "A_lab_store>note_store": a, "N_so_sanh_B": int(cs.sum()),
                     "B_lab_charttime>note_store": b, "thieu_storetime": miss})
    return pd.DataFrame(rows)


def fmt_bound_table(t):
    lines = [f"  {'ground_type':<18}{'N cap':>7}{'co lab':>8}{'A: lab_store>note_store':>30}"
             f"{'B: lab_charttime>note_store':>32}{'thieu storetime':>17}"]
    for _, r in t.iterrows():
        lines.append(f"  {r['gtype']:<18}{r['N_cap']:>7}{r['N_co_lab']:>8}"
                     f"{pct(r['A_lab_store>note_store'], r['N_so_sanh_A']):>30}"
                     f"{pct(r['B_lab_charttime>note_store'], r['N_so_sanh_B']):>32}{r['thieu_storetime']:>17}")
    return "\n".join(lines)


def gap_hours(df):
    """(note_storetime - lab_storetime) theo gio, chi cap co du hai storetime."""
    s = df[df["valuenum"].notna() & df["lab_storetime"].notna() & df["note_storetime"].notna()]
    return s["gtype"].to_numpy(), ((s["note_storetime"] - s["lab_storetime"]).dt.total_seconds() / 3600.0).to_numpy()


def med_iqr(x):
    if len(x) == 0:
        return "n=0"
    q1, m, q3 = np.percentile(x, [25, 50, 75])
    return f"n={len(x)} trung vi={m:.2f} h [IQR {q1:.2f}, {q3:.2f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cận storetime cho lab Layer A (POST HOC, mo ta).")
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)

    E.DATA_DIR = DATA_DIR  # eval_v5.load doc module-level DATA_DIR
    cohort = E.load(a.split, a.allow_heldout)  # G6 guard nam trong E.load
    if len(cohort) == 0:
        sys.exit(f"split={a.split}: 0 dong.")
    st = load_storetime(DATA_DIR)
    long, info = build_long(cohort, st)
    print(f"split={a.split} N_note={len(cohort)} N_cap={len(long)} (note x {len(E.ALL_VARS)} bien) "
          f"| cap khong co dong trong CSV={info['no_row']} | dong CSV ngoai split={info['dropped_not_in_split']}")
    print(CAVEAT)

    print("\n(a) Nhat quan GT: valuenum co khop GT cohort (|diff|<=1e-6)? (khop = tren cap co ca hai)")
    tot = {k: 0 for k in ("N", "khop", "ca_hai_thieu", "GT_thieu_co_lab", "lab_thieu_co_GT", "gia_tri_lech")}
    for var in E.ALL_VARS:
        m = match_breakdown(long[long["var"] == var])
        for k in tot:
            tot[k] += m[k]
        print(f"  {var:<11} khop {m['khop']}/{m['N']} | ca hai thieu {m['ca_hai_thieu']} | "
              f"GT thieu nhung co lab {m['GT_thieu_co_lab']} | lab thieu nhung co GT {m['lab_thieu_co_GT']} | "
              f"gia tri lech {m['gia_tri_lech']}")
    print(f"  TONG        khop {tot['khop']}/{tot['N']} | ca hai thieu {tot['ca_hai_thieu']} | "
          f"GT thieu nhung co lab {tot['GT_thieu_co_lab']} | lab thieu nhung co GT {tot['lab_thieu_co_GT']} | "
          f"gia tri lech {tot['gia_tri_lech']}")

    print("\n(b) Theo bien va gop, chia theo ground_type (tight). Chi cap co lab moi tinh A/B; "
          "thieu storetime = cap co lab ma thieu storetime cua lab hoac cua note.")
    for var in E.ALL_VARS + ["GOP (8 bien)"]:
        sub = long if var.startswith("GOP") else long[long["var"] == var]
        print(f"\n  -- {var} --")
        print(fmt_bound_table(summarize(sub)))

    print("\n(c) Trung vi [IQR] gio (note_storetime - lab_storetime), gop 8 bien, theo ground_type:")
    gts, hrs = gap_hours(long)
    for g in CATS:
        print(f"  {g:<18} {med_iqr(hrs[gts == g])}")
    print(f"  {'ALL':<18} {med_iqr(hrs)}")
    print("  (so am = lab duoc luu SAU note; chi la dau hieu 'tac gia khong the thay'.)")
    print(CAVEAT)
    return long


if __name__ == "__main__":
    main()
