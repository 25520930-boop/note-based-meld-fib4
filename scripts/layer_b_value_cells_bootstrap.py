#!/usr/bin/env python3
"""Layer B, mau ngau nhien: phan tich CHI TREN O NGUOI GAN CO GIA TRI (loai cap 'cung vang mat'), bootstrap THEO NOTE.
Script moi (2026-10-15, theo quyet dinh G3); POST-HOC, MO TA; chi import layer_b_vs_taxonomy.py / layer_b_note_bootstrap.py (khong sua).

Hai phan (mau ngau nhien 50 note, nhan tay vong 1, mode tight, dung sai 0.1, giu o 'uncertain'):
  (A) SO CHINH CUA RQ2: ti le o co gia tri (nguoi gan khong absent, tham chieu cau truc co mat) ma gia tri MOI NHAT nguoi gan ghi
      bang tham chieu cau truc (|x - GT| <= 0.1): k/n (n = 303 trong lan chay dau), CI theo note; gop va tung bien; gop 6 bien thuong co gia tri
      (creatinine, bilirubin, sodium, albumin, alt, ast) la phan tich phu post-hoc.
  (B) THEO MODEL, chi tren cac o do: khop_nhan_tay (du doan model bang gia tri nguoi ghi) vs khop_tham_chieu (nhan tu dong MATCH vs
      tham chieu cau truc) + chenh lech ghep cap, CI theo note. Model loi / khong tra gia tri tren o co gia tri tinh la KHONG khop.
      Tap: tat ca bien co gia tri, va 6 bien (post-hoc). 5 model lon truoc; qwen3:1.7b trinh bay RIENG (khong loai khoi ket qua).
Bootstrap: don vi = NOTE; moi lan lap rut lai N note co hoan lai (default_rng(seed).integers(0, N, size=(B, N)), cung bo lan rut cho moi thong ke);
ti le = tong tu / tong mau tren cac note duoc rut; CI = percentile 2.5/97.5. B=2000, seed co dinh 20261017.
Dau ra chi la so tong hop. G6: can --allow-heldout neu note thuoc test_heldout.

Chay: MELD_DATA_DIR=<dir> python3 scripts/layer_b_value_cells_bootstrap.py --round 1 --models <6 model> --allow-heldout
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only)
import layer_b_vs_taxonomy as LB  # noqa: E402
import layer_b_note_bootstrap as NB  # noqa: E402

B_DEFAULT = 2000
SEED_DEFAULT = 20261017
SMALL = "qwen3:1.7b"


def per_note(df, note_ids, cols):
    """df with 'note_id' -> dict col -> float array aligned to note_ids (0 for notes without rows)."""
    g = df.groupby("note_id")[cols].sum() if len(df) else pd.DataFrame(columns=cols)
    return {c: np.array([float(g.at[n, c]) if n in g.index else 0.0 for n in note_ids]) for c in cols}


def ci_ratio(num, den, idx):
    """Point and percentile CI of sum(num)/sum(den) under note resampling idx. Resamples with den == 0 are dropped."""
    d = den[idx].sum(axis=1)
    ok = d > 0
    vals = num[idx].sum(axis=1)[ok] / d[ok]
    pt = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    if vals.size == 0:
        return pt, float("nan"), float("nan")
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def value_cell_table(P, preds):
    """layer_b_note_bootstrap.model_table rows (note_id, var, absent, human_ok, auto_ok) + gt_present, restricted to human-value cells with a reference."""
    M = NB.model_table(P, preds)
    kept = [r for r in P.to_dict("records") if preds.get(r["note_id"]) is not None]
    M = M.copy()
    M["gt_present"] = [bool(r["gt_present"]) for r in kept]
    return M[(~M["absent"]) & M["gt_present"]]


def cellfmt(k, n, t):
    return f"{k:>4}/{n:<4}{100 * t[0]:6.1f} [{100 * t[1]:5.1f}, {100 * t[2]:5.1f}]"


def diff_row(name, M, vars_, note_ids, idx):
    S = M[M["var"].isin(vars_)].copy()
    S["h"] = S["human_ok"].astype(float)
    S["a"] = S["auto_ok"].astype(float)
    S["n"] = 1.0
    c = per_note(S, note_ids, ["h", "a", "n"])
    H = ci_ratio(c["h"], c["n"], idx)
    A = ci_ratio(c["a"], c["n"], idx)
    D = ci_ratio(c["h"] - c["a"], c["n"], idx)
    n = int(c["n"].sum())
    return (f"{name:<14}{n:>6}  {int(c['h'].sum()):>4}/{n:<4}{100 * H[0]:6.1f} [{100 * H[1]:5.1f}, {100 * H[2]:5.1f}]"
            f"  {int(c['a'].sum()):>4}/{n:<4}{100 * A[0]:6.1f} [{100 * A[1]:5.1f}, {100 * A[2]:5.1f}]"
            f"  {100 * D[0]:6.1f} [{100 * D[1]:5.1f}, {100 * D[2]:5.1f}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Layer B: value-cells-only analysis with note bootstrap (post-hoc, descriptive).")
    ap.add_argument("--layer-b", default=None)
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args(argv)

    D = LB.DATA_DIR
    lb_path = Path(a.layer_b) if a.layer_b else D / LB.LAYER_B_FILE
    if not lb_path.is_absolute():
        lb_path = D / lb_path
    if not lb_path.exists():
        sys.exit(f"Layer B file absent: {lb_path.name}")
    latest, _ = LB.load_latest(lb_path, a.round)
    split = pd.read_csv(D / LB.SPLIT_FILE, dtype=str, usecols=["note_id", "dataset_split"])
    split["note_id"] = split["note_id"].str.strip()
    split_of = dict(zip(split["note_id"], split["dataset_split"]))
    cohort = pd.read_csv(D / LB.COHORT_FILE, dtype={"note_id": str}, usecols=["note_id", "note_text"] + E.ALL_VARS)
    cohort["note_id"] = cohort["note_id"].str.strip()
    cohort = cohort.drop_duplicates("note_id", keep="first")
    P, _ = LB.build_pairs(latest, cohort, split_of)
    if P.empty:
        sys.exit("No usable annotated pairs for this round.")
    note_splits = {split_of[n] for n in set(P["note_id"])}
    if LB.HELDOUT in note_splits and not a.allow_heldout:
        sys.exit("G6: annotated notes include test_heldout. Freeze v5 first, then add --allow-heldout.")

    note_ids = sorted(set(P["note_id"]))
    N = len(note_ids)
    idx = np.random.default_rng(a.seed).integers(0, N, size=(a.B, N))
    print(f"Layer B round={a.round}: VALUE-CELLS-ONLY analysis (post-hoc, descriptive); notes={N}; B={a.B}, seed={a.seed}; "
          f"resample = {N} notes with replacement; CI = percentile 2.5/97.5")

    # (A) RQ2: human latest value == structured reference, on cells where the annotator found a value and a reference exists
    V = P[(~P["absent"]) & P["gt_present"]].copy()
    V["k"] = V["human_reflects"].astype(float)
    V["n"] = 1.0
    print(f"\n(A) human latest value in note == structured reference (|x-GT| <= {LB.TOL}), cells with a human value and a reference: n={len(V)}")
    print(f"{'set':<22}{'k/n':>10}{'%':>7}  {'95% note-bootstrap':>20}")
    rows = [("pooled (all variables)", V)] + [(v, V[V["var"] == v]) for v in E.ALL_VARS if v in set(V["var"])] \
        + [("6 variables (post-hoc)", V[V["var"].isin(NB.SIX_VARS)])]
    for name, S in rows:
        c = per_note(S, note_ids, ["k", "n"])
        t = ci_ratio(c["k"], c["n"], idx)
        n = int(c["n"].sum())
        print(f"{name:<22}{int(c['k'].sum()):>5}/{n:<4}{100 * t[0]:6.1f}  [{100 * t[1]:5.1f}, {100 * t[2]:5.1f}]")

    # (B) per model on the same cells
    tables = {}
    for m in a.models:
        preds = {}
        for s in sorted(note_splits):
            preds.update(LB.load_preds(m, s, a.num_ctx))
        tables[m] = value_cell_table(P, preds)
    big = [m for m in a.models if m != SMALL]
    for title, vars_ in (("all variables", E.ALL_VARS), ("6 variables (creatinine, bilirubin, sodium, albumin, ALT, AST; post-hoc)", NB.SIX_VARS)):
        print(f"\n(B) per model on value cells only, {title}: agree_human (prediction equals the human value) vs match_ref (automatic MATCH vs reference); diff = paired difference")
        print(f"{'model':<14}{'cells':>6}  {'agree_human k/n % [CI]':<30}  {'match_ref k/n % [CI]':<30}  {'diff % [CI]':<22}")
        for m in big:
            print(diff_row(m, tables[m], vars_, note_ids, idx))
        if SMALL in a.models:
            print("-- smallest model, reported separately --")
            print(diff_row(SMALL, tables[SMALL], vars_, note_ids, idx))
    print("\nCells: human value present and structured reference present (cells where the annotator marked the value absent are excluded, "
          "so jointly absent pairs play no role). A model that returned no value or an error on a cell counts as not agreeing.")
    return tables


if __name__ == "__main__":
    main()
