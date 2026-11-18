#!/usr/bin/env python3
"""Chan doan ca FAITHFUL_MISSING + ground STALE (model tra null, note co so gan keyword nhung khong phai GT).

Cau hoi: note co gia tri DANG XET NGHIEM (vd "Plt Ct-88", "PLT COUNT-278", "Na-134") hay chi la so trong van xuoi
(regex taxonomy bat nham)? Neu phan lon co dang xet nghiem -> model vi pham quy tac B (v5) -> sua prompt.
Chi dev (G6). Stdout chi in so dem. Khong in note_id, note, gia tri.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/diag_faithful_stale_v5.py --models qwen3:4b qwen3:8b qwen3:14b
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (file moi, khong chay code o muc module)

# Dang xet nghiem: keyword (+ count/ct) roi -, :, = hoac khoang trang, roi so. Khong dung cho van xuoi kieu "2 units of platelets".
LAB_FMT = {
    "platelet": r"\b(?:plt|platelets?|plat)(?:\s*(?:count|ct))?\s*[-:=]?\s*\d{1,4}(?:\.\d+)?\b",
    "albumin": r"\b(?:albumin|alb)\s*[-:=]?\s*\d(?:\.\d+)?\b",
    "sodium": r"\b(?:sodium|na)\s*[-:=+]?\s*1[0-6]\d\b",
    "inr": r"\binr(?:\s*\(pt\))?\s*[-:=]?\s*\d(?:\.\d+)?\b",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    a = ap.parse_args()
    if a.split == "test_heldout":
        sys.exit("G6: chan doan chi tren dev.")
    cohort = E.load(a.split, False)
    print(f"split={a.split} N={len(cohort)}; dem ca FAITHFUL+STALE (tight, tol 0.1) co/khong co chuoi dang xet nghiem")
    for m in a.models:
        f = E.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
        df = cohort.merge(pred, on="note_id", suffixes=("", "_run"))
        df = df[df["error"].fillna("") == ""]
        print(f"--- {m} ---")
        for var, pat in LAB_FMT.items():
            n_fs = n_lab = 0
            for _, r in df.iterrows():
                ctxs = E.get_contexts(r["note_text"], var, "tight")
                vals = E.numbers_in(ctxs)
                if (E.classify(r[var], r[f"{var}_pred"], vals, E.PRIMARY_TOL) == "FAITHFUL_MISSING"
                        and E.ground_type(r[var], ctxs, vals, E.PRIMARY_TOL) == "STALE"):
                    n_fs += 1
                    n_lab += bool(re.search(pat, str(r["note_text"]), re.I))
            print(f"  {var:<9} F_stale={n_fs}  co_dang_xet_nghiem={n_lab}  chi_van_xuoi={n_fs - n_lab}")


if __name__ == "__main__":
    main()
