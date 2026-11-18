#!/usr/bin/env python3
"""Intra-rater agreement for Layer B annotations (round 1 vs round 2).

Reads only the annotation CSV written by annotate_layer_b.py (no note text,
no ground truth). For each variable, over notes fully annotated in BOTH rounds:
  - exact agreement: both absent, or both present with |v1 - v2| <= tolerance
  - Cohen's kappa on absent-vs-present status
Prints aggregate counts and rates only (no note_id, no values).

Usage:
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/layer_b_agreement.py [--file layer_b_annotations.csv] [--tolerance 0.1]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_layer_b import DEFAULT_OUT, FIELDS, VARIABLES, resolve_data_dir  # noqa: E402


def load_latest(path: Path) -> pd.DataFrame:
    """Latest row per (note_id, variable, annotator_round), in file order (later rows win)."""
    df = pd.read_csv(path, usecols=FIELDS, dtype=str, keep_default_na=False)
    df = df[df["annotator_round"].isin(["1", "2"]) & df["variable"].isin(VARIABLES)]
    df = df.drop_duplicates(subset=["note_id", "variable", "annotator_round"], keep="last").copy()
    df["absent_b"] = df["absent"].isin(["1", "true", "True"])
    df["value_f"] = pd.to_numeric(df["value"].replace("", float("nan")), errors="coerce")
    df["uncertain_b"] = df["uncertain"].isin(["1", "true", "True"])
    return df


def paired_complete(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only notes with all 8 variables present in both rounds; return wide-by-round pairs."""
    full = set(VARIABLES)
    per_round = {"1": {}, "2": {}}
    for nid, rnd, var in zip(df["note_id"], df["annotator_round"], df["variable"]):
        per_round[rnd].setdefault(nid, set()).add(var)
    ok_ids = {nid for nid, vs in per_round["1"].items() if full <= vs}
    ok_ids &= {nid for nid, vs in per_round["2"].items() if full <= vs}
    sub = df[df["note_id"].isin(ok_ids)]
    r1 = sub[sub["annotator_round"] == "1"][["note_id", "variable", "absent_b", "value_f", "uncertain_b"]]
    r2 = sub[sub["annotator_round"] == "2"][["note_id", "variable", "absent_b", "value_f", "uncertain_b"]]
    merged = r1.merge(r2, on=["note_id", "variable"], suffixes=("_1", "_2"))
    return merged


def _kappa(a1: pd.Series, a2: pd.Series) -> float:
    n = len(a1)
    if n == 0:
        return float("nan")
    po = (a1 == a2).mean()
    p1 = a1.mean()
    p2 = a2.mean()
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else float("nan")
    return (po - pe) / (1 - pe)


def summarize(merged: pd.DataFrame, tolerance: float) -> list:
    rows = []
    groups = [(var, merged[merged["variable"] == var]) for var in VARIABLES]
    groups.append(("ALL", merged))
    for var, g in groups:
        n = len(g)
        a1, a2 = g["absent_b_1"], g["absent_b_2"]
        both_absent = int((a1 & a2).sum())
        both_present = int((~a1 & ~a2).sum())
        status_disagree = int((a1 != a2).sum())
        bp = g[~g["absent_b_1"] & ~g["absent_b_2"]]
        within = int(((bp["value_f_1"] - bp["value_f_2"]).abs() <= tolerance + 1e-9).sum())
        value_disagree = int(len(bp) - within)
        agree = both_absent + within
        rows.append({
            "variable": var,
            "n_notes": n,
            "both_absent": both_absent,
            "both_present": both_present,
            "absent_status_disagree": status_disagree,
            "value_within_tol": within,
            "value_outside_tol": value_disagree,
            "exact_agreement_n": agree,
            "exact_agreement_pct": (100.0 * agree / n) if n else float("nan"),
            "kappa_absent_vs_present": _kappa(a1.astype(int), a2.astype(int)) if n else float("nan"),
            "uncertain_r1": int(g["uncertain_b_1"].sum()),
            "uncertain_r2": int(g["uncertain_b_2"].sum()),
        })
    return rows


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{nd}f}"


def main(argv=None, data_dir=None) -> int:
    ap = argparse.ArgumentParser(description="Layer B round 1 vs round 2 agreement (aggregate only).")
    ap.add_argument("--file", default=DEFAULT_OUT, help="annotation CSV (relative paths go in the data dir)")
    ap.add_argument("--tolerance", type=float, default=0.1)
    args = ap.parse_args(argv)

    ddir = resolve_data_dir(data_dir)
    path = Path(args.file)
    if not path.is_absolute():
        path = ddir / path
    if not path.exists():
        print("Annotation file not found.")
        return 1

    df = load_latest(path)
    merged = paired_complete(df)
    n_notes = merged["note_id"].nunique() if len(merged) else 0
    print(f"Notes annotated in both rounds (all 8 variables): {n_notes}")
    print(f"Tolerance for value agreement: {args.tolerance}")
    if n_notes == 0:
        return 0
    header = (
        f"{'variable':<10} {'n':>5} {'agree':>6} {'agree%':>7} {'kappa':>7} "
        f"{'both_abs':>8} {'both_pres':>9} {'status_dis':>10} {'val_out_tol':>11} {'unc_r1':>6} {'unc_r2':>6}"
    )
    print(header)
    for r in summarize(merged, args.tolerance):
        print(
            f"{r['variable']:<10} {r['n_notes']:>5} {r['exact_agreement_n']:>6} "
            f"{_fmt(r['exact_agreement_pct'], 1):>7} {_fmt(r['kappa_absent_vs_present']):>7} "
            f"{r['both_absent']:>8} {r['both_present']:>9} {r['absent_status_disagree']:>10} "
            f"{r['value_outside_tol']:>11} {r['uncertain_r1']:>6} {r['uncertain_r2']:>6}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
