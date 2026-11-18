#!/usr/bin/env python3
"""Bootstrap THEO NOTE cho muc (d) cua Layer B (mau ngau nhien): ti le khop nhan tay, ti le khop tham chieu cau truc, chenh lech ghep cap.
Script moi; chi import layer_b_vs_taxonomy.py (khong sua). Mo ta, khong tinh chinh gi.

Dinh nghia (giong layer_b_vs_taxonomy.py muc (d), khoi [all], mode tight, dung sai 0.1):
  khop_nhan_tay   = model khop gia tri nguoi ghi; nguoi ghi ABSENT va model null tinh la dong thuan; model loi tinh bat dong.
  khop_tham_chieu = nhan tu dong MATCH so voi tham chieu cau truc (taxonomy v2 khoa).
  chenh_lech      = khop_nhan_tay - khop_tham_chieu tren CUNG cac cap (ghep cap).
Hai tap bien: 8 bien; 6 bien thuong co gia tri (creatinine, bilirubin, sodium, albumin, alt, ast; bo INR va platelet).
  Tap 6 bien chon SAU khi thay ket qua (INR/platelet phan lon vang mat) => MO TA post-hoc, ghi ro trong bai.
Bootstrap: don vi = NOTE (50 note; 8 bien cua mot note la cum). Moi lan lap rut lai N note co hoan lai
  (numpy default_rng(seed).integers(0, N, size=(B, N)); CUNG mot bo lan rut cho moi model va moi tap bien),
  ti le = tong so cap dung / tong so cap trong cac note duoc rut. CI = percentile 2.5/97.5. B=2000, seed co dinh 20261016.
Con in them so cap "cung vang mat" (nguoi ghi absent va model null = dong thuan) de thay phan chenh lech do hien tuong note thieu.
Dau ra chi la so tong hop; khong in note_id/note/gia tri. G6: can --allow-heldout neu note thuoc test_heldout.

Chay: MELD_DATA_DIR=<dir> python3 scripts/layer_b_note_bootstrap.py --round 1 --models <6 model> --allow-heldout
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only)
import layer_b_vs_taxonomy as LB  # noqa: E402

B_DEFAULT = 2000
SEED_DEFAULT = 20261016
SIX_VARS = ["creatinine", "bilirubin", "sodium", "albumin", "alt", "ast"]
SETS = [("8 variables", E.ALL_VARS), ("6 variables (creatinine, bilirubin, sodium, albumin, ALT, AST)", SIX_VARS)]


def model_table(P, preds):
    """layer_b_vs_taxonomy.eval_model + note_id and human-absent flag aligned to the same rows."""
    M = LB.eval_model(P, preds)
    kept = [r for r in P.to_dict("records") if preds.get(r["note_id"]) is not None]
    assert len(kept) == len(M), "row alignment with eval_model failed"
    M = M.copy()
    M["note_id"] = [r["note_id"] for r in kept]
    M["absent"] = [bool(r["absent"]) for r in kept]
    # agreement on absence = human absent and model produced no value and no error (human_ok is already that)
    M["both_absent"] = M["absent"] & M["human_ok"]
    return M


def note_counts(M, vars_):
    """Per-note counts over the chosen variables -> (note_ids, n, h, a, ba) numpy arrays (sorted by note_id)."""
    S = M[M["var"].isin(vars_)]
    g = S.groupby("note_id").agg(n=("var", "size"), h=("human_ok", "sum"), a=("auto_ok", "sum"), ba=("both_absent", "sum"))
    g = g.sort_index()
    return list(g.index), g["n"].to_numpy(float), g["h"].to_numpy(float), g["a"].to_numpy(float), g["ba"].to_numpy(float)


def bootstrap(n, h, a, B=B_DEFAULT, seed=SEED_DEFAULT, idx=None):
    """Note-cluster bootstrap of H = sum h/sum n, A = sum a/sum n, D = H - A. idx convention:
    default_rng(seed).integers(0, N, size=(B, N)). Returns dict with point/lo/hi for H, A, D."""
    N = len(n)
    if idx is None:
        idx = np.random.default_rng(seed).integers(0, N, size=(B, N))
    out = {"pairs": int(n.sum())}
    den = n[idx].sum(axis=1)
    ok = den > 0
    Hs = h[idx].sum(axis=1)[ok] / den[ok]
    As = a[idx].sum(axis=1)[ok] / den[ok]
    for key, pt, vals in (("H", h.sum() / n.sum(), Hs), ("A", a.sum() / n.sum(), As), ("D", (h.sum() - a.sum()) / n.sum(), Hs - As)):
        out[key] = (float(pt), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    return out


def cell(t):
    return f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f}, {100 * t[2]:5.1f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Note-cluster bootstrap for Layer B section (d).")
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

    tables = {}
    for m in a.models:
        preds = {}
        for s in sorted(note_splits):
            preds.update(LB.load_preds(m, s, a.num_ctx))
        tables[m] = model_table(P, preds)

    note_ids = sorted(set(P["note_id"]))
    N = len(note_ids)
    idx = np.random.default_rng(a.seed).integers(0, N, size=(a.B, N))
    print(f"Layer B round={a.round}: note-cluster bootstrap of section (d); notes={N}, pairs={len(P)}")
    print(f"B={a.B}, seed={a.seed}; resample = draw {N} notes with replacement (same draws for every model and variable set); CI = percentile 2.5/97.5")
    print("agree_human = prediction equals the human value (both absent counts as agreement); match_ref = automatic MATCH vs structured reference")
    print("diff = agree_human - match_ref on the SAME pairs (paired); values in % with 95% note-bootstrap CI")
    print("the 6-variable set was chosen AFTER seeing results (INR and platelet are mostly absent): descriptive, post-hoc")
    for title, vars_ in SETS:
        print(f"\n== {title} ==")
        print(f"{'model':<14}{'pairs':>6}{'both_absent':>12}  {'agree_human':>22}  {'match_ref':>22}  {'diff':>22}")
        for m in a.models:
            M = tables[m]
            ids, n, h, ac, ba = note_counts(M, vars_)
            # align notes to the common note list (notes without rows in this set count as zeros)
            pos = {nid: i for i, nid in enumerate(ids)}
            nn, hh, aa = (np.zeros(N) for _ in range(3))
            for j, nid in enumerate(note_ids):
                if nid in pos:
                    nn[j], hh[j], aa[j] = n[pos[nid]], h[pos[nid]], ac[pos[nid]]
            r = bootstrap(nn, hh, aa, a.B, a.seed, idx)
            print(f"{m:<14}{r['pairs']:>6}{int(ba.sum()):>12}  {cell(r['H']):>22}  {cell(r['A']):>22}  {cell(r['D']):>22}")
    print("\nboth_absent = pairs where the human marked absent and the model returned no value (counted as agreement; it is not an automatic MATCH against the structured reference)")
    return tables


if __name__ == "__main__":
    main()
