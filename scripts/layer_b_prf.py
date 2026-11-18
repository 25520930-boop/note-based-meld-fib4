#!/usr/bin/env python3
"""Layer B (mau ngau nhien, nhan tay): PRECISION / RECALL / F1 / SPECIFICITY cua trich xuat, theo model va theo bien.
Script moi (2026-10-20); chi import layer_b_vs_taxonomy.py, layer_b_value_cells_bootstrap.py, eval_v5.py (khong sua). MO TA, post-hoc.

Don vi: o (note x bien) co nhan tay vong <round>. Chuan = gia tri MOI NHAT nguoi gan ghi trong note (hoac 'absent').
  P+ (model tra so) = khong loi va du doan khac null.  Dung = P+ va |du doan - gia tri nguoi ghi| <= 0.1 (dung sai chinh).
  TP = o co gia tri, model tra dung.
  FP = model tra so nhung KHONG dung (sai so tren o co gia tri, hoac bia so tren o absent).
  FN = o co gia tri nhung model khong tra dung (null, loi, hoac sai so).  => sai so tinh ca FP va FN (quy uoc trich xuat slot).
  TN = o absent, model null va khong loi.
  precision = TP/(TP+FP); recall = TP/(TP+FN) (= 'khop nhan tay tren o co gia tri'); F1 = 2TP/(2TP+FP+FN);
  specificity = TN/(so o absent) (o absent ma model co loi tinh la khong TN); bia_so = so o absent model van tra so.
Bootstrap theo NOTE (B=2000, seed 20261020, percentile 2.5/97.5), ti le = tong tu / tong mau tren cac note duoc rut.
Uncertain giu nguyen (nhu khoi [all]). Dau ra chi so tong hop; khong in note_id/note/gia tri. G6: can --allow-heldout.

Chay: MELD_DATA_DIR=<dir> python3 scripts/layer_b_prf.py --round 1 --models <6 model> --allow-heldout
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import layer_b_vs_taxonomy as LB  # noqa: E402
from layer_b_value_cells_bootstrap import ci_ratio  # noqa: E402

B_DEFAULT, SEED_DEFAULT = 2000, 20261020
SMALL = "qwen3:1.7b"
METRICS = [("precision", "tp", "pp"), ("recall", "tp", "hp"), ("F1", "tp2", "f1d"), ("specificity", "tn", "hn")]


def cell_table(P, preds):
    """Mot dong / o co du doan: note_id, var, tp, fp, fn, tn, hn (o absent), fab (bia so tren o absent), err."""
    out = []
    for r in P.to_dict("records"):
        p = preds.get(r["note_id"])
        if p is None:
            continue
        err, pv = p
        x = pv.get(r["var"], math.nan)
        pos = (not err) and not math.isnan(x)
        absent = bool(r["absent"])
        correct = (not absent) and pos and E.close(x, r["value"], LB.TOL)
        out.append({"note_id": r["note_id"], "var": r["var"], "tp": int(correct), "fp": int(pos and not correct),
                    "fn": int((not absent) and not correct), "tn": int(absent and not pos and not err),
                    "hn": int(absent), "fab": int(absent and pos), "err": int(bool(err))})
    T = pd.DataFrame(out, columns=["note_id", "var", "tp", "fp", "fn", "tn", "hn", "fab", "err"])
    T["pp"] = T["tp"] + T["fp"]
    T["hp"] = T["tp"] + T["fn"]
    T["tp2"] = 2 * T["tp"]
    T["f1d"] = 2 * T["tp"] + T["fp"] + T["fn"]
    return T


def per_note(T, note_ids, cols):
    g = T.groupby("note_id")[cols].sum().reindex(note_ids, fill_value=0)
    return {c: g[c].to_numpy(float) for c in cols}


def fmt_ci(pt, lo, hi):
    return "     n/a" if math.isnan(pt) else f"{100 * pt:5.1f} [{100 * lo:5.1f}, {100 * hi:5.1f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Layer B: precision/recall/F1/specificity vs human labels (post-hoc, descriptive).")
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
    if LB.HELDOUT in {split_of[n] for n in set(P["note_id"])} and not a.allow_heldout:
        sys.exit("G6: annotated notes include test_heldout. Freeze v5 first, then add --allow-heldout.")

    note_ids = sorted(set(P["note_id"]))
    N = len(note_ids)
    idx = np.random.default_rng(a.seed).integers(0, N, size=(a.B, N))
    print(f"Layer B round={a.round}: EXTRACTION precision/recall/F1/specificity vs human latest-in-note value (post-hoc, descriptive)")
    print(f"notes={N}; cells={len(P)} (value cells={int((~P['absent']).sum())}, absent cells={int(P['absent'].sum())}); "
          f"B={a.B}, seed={a.seed}; resample = {N} notes with replacement; tol={LB.TOL}")
    print("TP = correct value returned; FP = value returned but wrong or fabricated on an absent cell; FN = value cell not returned correctly;")
    print("TN = absent cell left null. A wrong value on a value cell counts as both FP and FN.")

    order = [m for m in a.models if m != SMALL] + [m for m in a.models if m == SMALL]
    tables = {}
    cols = ["tp", "fp", "fn", "tn", "hn", "fab", "err", "pp", "hp", "tp2", "f1d"]
    print(f"\n(1) POOLED over all variables, per model (95% note-bootstrap CI)")
    print(f"{'model':<14}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}{'fab':>5}{'err':>5}  "
          + "  ".join(f"{name:<22}" for name, _, _ in METRICS))
    for m in order:
        if m == SMALL and len(order) > 1:
            print("-- smallest model, reported separately --")
        split_name = {split_of[n] for n in note_ids}
        sp = LB.HELDOUT if LB.HELDOUT in split_name else sorted(split_name)[0]
        preds = LB.load_preds(m, sp, a.num_ctx)
        if not preds:
            continue
        T = cell_table(P, preds)
        tables[m] = T
        arr = per_note(T, note_ids, cols)
        s = {c: int(T[c].sum()) for c in cols}
        cells = "  ".join(f"{fmt_ci(*ci_ratio(arr[n], arr[d], idx)):<22}" for _, n, d in METRICS)
        print(f"{m:<14}{s['tp']:>5}{s['fp']:>5}{s['fn']:>5}{s['tn']:>5}{s['fab']:>5}{s['err']:>5}  {cells}")

    print(f"\n(2) PER VARIABLE, per model (point estimate %, counts; CI omitted: few notes per variable)")
    print(f"{'model':<14}{'var':<11}{'n_val':>6}{'n_abs':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}{'fab':>5}"
          f"{'prec':>7}{'rec':>7}{'F1':>7}{'spec':>7}")

    def pct(n, d):
        return f"{100 * n / d:7.1f}" if d else "    n/a"
    for m, T in tables.items():
        for v in E.ALL_VARS:
            S = T[T["var"] == v]
            if S.empty:
                continue
            t = {c: int(S[c].sum()) for c in cols}
            print(f"{m:<14}{v:<11}{t['hp']:>6}{t['hn']:>6}{t['tp']:>5}{t['fp']:>5}{t['fn']:>5}{t['tn']:>5}{t['fab']:>5}"
                  f"{pct(t['tp'], t['pp'])}{pct(t['tp'], t['hp'])}{pct(t['tp2'], t['f1d'])}{pct(t['tn'], t['hn'])}")
    print("\nnote: recall here equals 'agree with human on value cells' (value_cells_bootstrap.txt, part B) when every value cell has a "
          f"structured reference; precision and specificity are new. Labels from annotator_round={a.round} of the annotation file; uncertain cells kept.")
    return tables


if __name__ == "__main__":
    main()
