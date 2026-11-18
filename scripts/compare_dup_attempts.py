#!/usr/bin/env python3
"""So cac lan chay TRUNG cua cung mot note trong MOT file ket qua v5 (vd. hai tien trinh chay song song). File moi 2026-11-15.

Boi canh: tap test moi, dem 3 (gemma3:12b, llama3.1:8b) bi chay hai tien trinh cung luc -> moi note co ~2 dong.
Phan tich dung dong CUOI moi note (run_v5_multimodel.latest_rows). Script nay kiem xem hai lan chay co cho
cung ket qua khong: neu IDENTICAL thi viec chay song song khong doi output.

Voi moi model: lay cac dong "xong" (error rong hoac loi output model ParseError/BadKeys/BadType), nhom theo note;
voi note co >= 2 dong xong, so dong xong DAU voi dong xong CUOI: 8 cot *_pred (giong khi ca hai NaN hoac |a-b| <= 1e-9)
va cot error. Stdout chi in so dem (khong note_id, khong gia tri tung ca, khong note).
Dong cuoi moi model: IDENTICAL / DIFFERENT / KHONG_CO_TRUNG.

Chay: MELD_DATA_DIR=<thu muc> python3 scripts/compare_dup_attempts.py --models gemma3:12b llama3.1:8b [--split test_heldout]
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402  (chi lay danh sach bien)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
MODEL_OUTPUT_ERRORS = {"ParseError", "BadKeys", "BadType"}  # giong run_v5_multimodel.py:38
TOL = 1e-9
PRED = [f"{v}_pred" for v in P.VARIABLES]


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    try:
        return abs(float(a) - float(b)) <= TOL
    except (TypeError, ValueError):
        return str(a) == str(b)


def check(path, model):
    raw = pd.read_csv(path, dtype={"note_id": str})
    err = raw["error"].fillna("").astype(str)
    done = raw[(err == "") | err.isin(MODEL_OUTPUT_ERRORS)].copy()
    done["error"] = done["error"].fillna("").astype(str)
    n_trans = int(((err != "") & ~err.isin(MODEL_OUTPUT_ERRORS)).sum())
    cnt = done.groupby("note_id").size()
    dup_ids = cnt[cnt >= 2].index
    print(f"--- {model} ---")
    print(f"dong={len(raw)} note={raw['note_id'].nunique()} dong_xong={len(done)} dong_loi_tam_thoi={n_trans} "
          f"note_co_>=2_lan_xong={len(dup_ids)} note_co_>=3_lan_xong={int((cnt >= 3).sum())}")
    if not len(dup_ids):
        print("KHONG_CO_TRUNG")
        return True
    d = done[done["note_id"].isin(dup_ids)]
    first = d.groupby("note_id", sort=False).head(1).set_index("note_id")
    last = d.groupby("note_id", sort=False).tail(1).set_index("note_id").loc[first.index]
    diff_note = pd.Series(False, index=first.index)
    per_var = {}
    for c in PRED:
        m = pd.Series([not same(a, b) for a, b in zip(first[c], last[c])], index=first.index)
        per_var[c[:-5]] = int(m.sum())
        diff_note |= m
    err_diff = first["error"] != last["error"]
    diff_note |= err_diff
    meta = {c: int((first[c].astype(str) != last[c].astype(str)).sum())
            for c in ["digest", "ollama_version", "prompt_version", "seed", "num_ctx"] if c in first}
    n_cells = len(first) * len(PRED)
    n_diff_cells = sum(per_var.values())
    print(f"note_giong_het={int((~diff_note).sum())}/{len(first)} note_khac={int(diff_note.sum())} "
          f"o_khac={n_diff_cells}/{n_cells} ({100 * (1 - n_diff_cells / n_cells):.2f}% o giong)")
    print("o_khac theo bien:", per_var)
    print(f"khac cot error: {int(err_diff.sum())}; metadata khac (so note): {meta}")
    ok = not diff_note.any() and not any(meta.values())
    print("IDENTICAL" if ok else "DIFFERENT")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--num-ctx", type=int, default=16384)
    a = ap.parse_args()
    for m in a.models:
        tag = m.replace(":", "_")
        f = DATA_DIR / f"v5_{tag}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m} ---\nTHIEU FILE v5_{tag}_{a.split}_ctx{a.num_ctx}.csv")
            continue
        check(f, m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
