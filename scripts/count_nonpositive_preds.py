#!/usr/bin/env python3
"""G0: DEM du doan model <= 0 theo bien x model (CHI SO DEM; khong in note_id/note/gia tri; khong ghi file).

Ly do (test_edge_cases_scoring.py, 2026-10-18): code KHONG bao loi khi gia tri <= 0 — MELD nang bili/INR/Cr len 1.0,
FIB-4 voi AST <= 0 ra nhom thap, parse_response chap nhan so am. Can biet chuyen nay co xay ra tren held-out khong.

Doc trong thu muc du lieu: v5_<model>_<split>_ctx<N>.csv va c1_<model>_<split>_ctx<N>.csv (cot <bien>_pred).
Dong lap cua cung note: giu dong cuoi (nhu cac script cham). Dong co loi (cot error khac rong) khong co gia tri nen khong anh huong.
In: so gia tri khac null, so < 0, so == 0, cho tung (file, bien); dong TONG; ket luan "khong co" neu tat ca = 0.

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/count_nonpositive_preds.py --split test_heldout --allow-heldout
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]


def count_file(path):
    df = pd.read_csv(path, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    rows = []
    for v in VARS:
        c = f"{v}_pred"
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        rows.append({"var": v, "n": len(x), "neg": int((x < 0).sum()), "zero": int((x == 0).sum())})
    return len(df), rows


def main(argv=None, data_dir=None, out=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout can --allow-heldout (chi dem, mo ta).")
    d = Path(data_dir) if data_dir else DATA_DIR
    pat = re.compile(rf"^(v5|c1)_(.+)_{re.escape(a.split)}_ctx(\d+)\.csv$")
    files = sorted(p for p in d.iterdir() if pat.match(p.name))
    if not files:
        sys.exit(f"Khong tim thay file v5_/c1_ ... _{a.split}_ctx<N>.csv")
    out(f"split={a.split}; so file={len(files)}; dem du doan < 0 va == 0 (tren gia tri khac null, dong cuoi moi note)")
    out(f"{'file':<12}{'model':<16}{'notes':>6}  {'bien':<11}{'n':>5}{'<0':>5}{'==0':>5}")
    tot_n = tot_neg = tot_zero = 0
    for p in files:
        m = pat.match(p.name)
        notes, rows = count_file(p)
        for r in rows:
            tot_n, tot_neg, tot_zero = tot_n + r["n"], tot_neg + r["neg"], tot_zero + r["zero"]
            flag = "  <--" if r["neg"] or r["zero"] else ""
            out(f"{m.group(1):<12}{m.group(2):<16}{notes:>6}  {r['var']:<11}{r['n']:>5}{r['neg']:>5}{r['zero']:>5}{flag}")
    out(f"TONG: gia tri khac null={tot_n}; < 0 = {tot_neg}; == 0 = {tot_zero}")
    out("KET LUAN: khong co du doan <= 0" if tot_neg + tot_zero == 0 else
        "KET LUAN: CO du doan <= 0 (dong danh dau <--); bao agent so dem de danh gia anh huong len MELD/FIB-4")


if __name__ == "__main__":
    main()
