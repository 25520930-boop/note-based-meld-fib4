#!/usr/bin/env python3
"""G0: bang SO TOKEN va THOI GIAN theo model x dieu kien (kieu bang token cua MedCalc-Bench), tu cac CSV ket qua da co.
CHI IN SO TONG HOP (khong in note_id/note_text/gia tri; khong ghi file; khong goi Ollama).

Doc trong thu muc du lieu: v5_<model>_<split>_ctx<N>.csv (v5 chinh), v5think_*.csv (thinking), c1_*.csv (Condition 1).
Moi file: so dong (lan goi), so note duy nhat, tong + trung vi prompt_eval_count (input) va eval_count (output), tong gio (total_ms), so loi.
LUU Y DIEN GIAI: Ollama cache tien to prompt (system + few-shot giong nhau) -> prompt_eval_count cac lan sau KHONG dem phan da cache.
Script in them "lan goi dau" vs "trung vi cac lan sau": chenh lech ~ do dai tien to bi cache. Tong input that ~ tong + (so lan goi - 1) x chenh lech (uoc luong, ghi ro la uoc luong).

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/token_usage_table.py
"""
import os
import re
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
PAT = re.compile(r"^(v5think|v5|c1)_(.+)_(dev_tuning|test_heldout|dev|test)_ctx(\d+)\.csv$")
COND = {"v5": "v5 (main)", "v5think": "v5 thinking", "c1": "Condition 1"}


def fmt(x):
    if x >= 1e6:
        return f"{x / 1e6:.2f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"


def summarize(path):
    m = PAT.match(path.name)
    df = pd.read_csv(path, dtype={"note_id": str}, usecols=lambda c: c in {
        "note_id", "prompt_eval_count", "eval_count", "total_ms", "error"})
    pe = pd.to_numeric(df.get("prompt_eval_count"), errors="coerce")
    ev = pd.to_numeric(df.get("eval_count"), errors="coerce")
    ms = pd.to_numeric(df.get("total_ms"), errors="coerce")
    err = df["error"].fillna("").astype(str).str.strip() if "error" in df else pd.Series([""] * len(df))
    pe_ok = pe.dropna()
    first = int(pe_ok.iloc[0]) if len(pe_ok) else 0
    med_rest = float(pe_ok.iloc[1:].median()) if len(pe_ok) > 1 else float("nan")
    gap = max(first - med_rest, 0) if len(pe_ok) > 1 else 0
    return {
        "condition": COND[m.group(1)], "model": m.group(2), "split": m.group(3), "ctx": m.group(4),
        "calls": len(df), "notes": df["note_id"].nunique(), "errors": int((err != "").sum()),
        "in_sum": float(pe.sum()), "in_med": float(pe.median()) if pe.notna().any() else float("nan"),
        "out_sum": float(ev.sum()), "out_med": float(ev.median()) if ev.notna().any() else float("nan"),
        "first": first, "med_rest": med_rest, "in_est": float(pe.sum()) + max(len(pe_ok) - 1, 0) * gap,
        "hours": float(ms.sum()) / 3.6e6, "lat_med_s": float(ms.median()) / 1000 if ms.notna().any() else float("nan"),
    }


def main(data_dir=None, out=print):
    d = Path(data_dir) if data_dir else DATA_DIR
    files = sorted(p for p in d.iterdir() if PAT.match(p.name))
    if not files:
        out("Khong tim thay file ket qua (v5_/v5think_/c1_ ... _ctx<N>.csv)")
        return
    rows = [summarize(p) for p in files]
    out("Token usage (input = prompt_eval_count, output = eval_count, theo Ollama; chi so tong hop)")
    out(f"{'condition':<13}{'model':<16}{'split':<14}{'calls':>6}{'notes':>6}{'err':>5}"
        f"{'input_sum':>11}{'input_est*':>11}{'output_sum':>11}{'in_med':>8}{'out_med':>8}{'first/med':>13}{'hours':>8}{'lat_med_s':>10}")
    for r in rows:
        out(f"{r['condition']:<13}{r['model']:<16}{r['split']:<14}{r['calls']:>6}{r['notes']:>6}{r['errors']:>5}"
            f"{fmt(r['in_sum']):>11}{fmt(r['in_est']):>11}{fmt(r['out_sum']):>11}{r['in_med']:>8.0f}{r['out_med']:>8.0f}"
            f"{str(r['first']) + '/' + format(r['med_rest'], '.0f'):>13}{r['hours']:>8.1f}{r['lat_med_s']:>10.1f}")
    out("* input_est = input_sum + (calls-1) x max(lan goi dau - trung vi cac lan sau, 0): UOC LUONG phan tien to bi Ollama cache; khong phai so do.")
    out("hours = tong total_ms (gom ca thoi gian may ngu/tam dung neu co; xem DECISIONS 2026-10-14 (4)); lat_med_s = trung vi giay/lan goi.")


if __name__ == "__main__":
    main()
