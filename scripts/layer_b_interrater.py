#!/usr/bin/env python3
"""Inter-rater agreement for Layer B (annotator 1 vs annotator 2), random 50-note sample.

Reads ONLY the two annotation CSVs written by annotate_layer_b.py (columns note_id, variable, value,
absent, uncertain, annotator_round, ...). No note text, no structured reference, no model output.
Prints aggregate counts and rates only (no note_id, no values).

Pre-specified metrics (DECISIONS 2026-11-07, defined before annotator 2's file was read by the agents):
  unit = note x variable pair, over notes fully annotated (8 variables) by BOTH annotators.
  primary   : exact agreement = both absent, or both present with |v1 - v2| <= tolerance (0.1);
              pooled over variables, note-level bootstrap 95% CI (B = 2000, seed 2026);
              Cohen's kappa on absent-vs-present status, pooled, same bootstrap.
  secondary : per variable (agreement, kappa); among pairs both present: agreement on the value;
              discordance types (absent/present, value differs); agreement excluding pairs either
              annotator flagged uncertain; counts of uncertain flags per annotator.
Descriptive; no multiplicity adjustment.

Usage (file names relative to the data dir unless absolute):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/layer_b_interrater.py \
        --file1 layer_b_annotations.csv --round1 1 --file2 layer_b_annotations_annotator2.csv --round2 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_layer_b import FIELDS, VARIABLES, resolve_data_dir  # noqa: E402


def load(path: Path, round_no: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=FIELDS, dtype=str, keep_default_na=False)
    df = df[(df["annotator_round"] == round_no) & df["variable"].isin(VARIABLES)]
    df = df.drop_duplicates(subset=["note_id", "variable"], keep="last").copy()
    df["absent_b"] = df["absent"].isin(["1", "true", "True"])
    df["value_f"] = pd.to_numeric(df["value"].replace("", float("nan")), errors="coerce")
    df["unc_b"] = df["uncertain"].isin(["1", "true", "True"])
    return df[["note_id", "variable", "absent_b", "value_f", "unc_b"]]


def full_notes(df: pd.DataFrame) -> set:
    g = df.groupby("note_id")["variable"].nunique()
    return set(g[g == len(VARIABLES)].index)


def pair_table(d1: pd.DataFrame, d2: pd.DataFrame, tol: float) -> pd.DataFrame:
    ids = full_notes(d1) & full_notes(d2)
    m = d1[d1["note_id"].isin(ids)].merge(d2[d2["note_id"].isin(ids)], on=["note_id", "variable"], suffixes=("_1", "_2"))
    both_abs = m["absent_b_1"] & m["absent_b_2"]
    both_pres = (~m["absent_b_1"]) & (~m["absent_b_2"])
    close = (m["value_f_1"] - m["value_f_2"]).abs() <= tol
    m["agree"] = both_abs | (both_pres & close)
    m["both_pres"] = both_pres
    m["val_agree"] = both_pres & close
    m["unc_any"] = m["unc_b_1"] | m["unc_b_2"]
    return m


def kappa(a1: np.ndarray, a2: np.ndarray) -> float:
    if len(a1) == 0:
        return float("nan")
    po = float((a1 == a2).mean())
    p1, p2 = float(a1.mean()), float(a2.mean())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return float("nan") if pe >= 1.0 else (po - pe) / (1 - pe)


def stats(m: pd.DataFrame):
    if len(m) == 0:
        return float("nan"), float("nan")
    pres1 = (~m["absent_b_1"]).to_numpy()
    pres2 = (~m["absent_b_2"]).to_numpy()
    return float(m["agree"].mean()), kappa(pres1, pres2)


def boot(m: pd.DataFrame, b: int, seed: int):
    rng = np.random.default_rng(seed)
    ids = m["note_id"].unique()
    by = {k: g for k, g in m.groupby("note_id")}
    ag, kp = [], []
    for _ in range(b):
        pick = rng.choice(ids, size=len(ids), replace=True)
        s = pd.concat([by[i] for i in pick])
        a, k = stats(s)
        ag.append(a)
        kp.append(k)
    q = lambda x: tuple(np.nanpercentile(x, [2.5, 97.5])) if np.isfinite(x).any() else (float("nan"),) * 2
    return q(np.array(ag)), q(np.array(kp))


def fmt(x):
    return "NA" if x != x else f"{x:.3f}"


def main(argv=None, data_dir=None) -> int:
    ap = argparse.ArgumentParser(description="Layer B inter-rater agreement (aggregate output only).")
    ap.add_argument("--file1", default="layer_b_annotations.csv")
    ap.add_argument("--round1", default="1")
    ap.add_argument("--file2", default="layer_b_annotations_annotator2.csv")
    ap.add_argument("--round2", default="1")
    ap.add_argument("--tolerance", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)

    ddir = resolve_data_dir(data_dir)
    p1, p2 = Path(a.file1), Path(a.file2)
    p1 = p1 if p1.is_absolute() else ddir / p1
    p2 = p2 if p2.is_absolute() else ddir / p2
    d1, d2 = load(p1, a.round1), load(p2, a.round2)
    m = pair_table(d1, d2, a.tolerance)
    n_notes = m["note_id"].nunique()
    print(f"Layer B inter-rater (annotator 1 round {a.round1} vs annotator 2 round {a.round2}); tolerance {a.tolerance}")
    print(f"notes fully annotated by annotator 1: {len(full_notes(d1))}; by annotator 2: {len(full_notes(d2))}; by both: {n_notes}; pairs: {len(m)}")
    if len(m) == 0:
        print("No pairs; nothing to report.")
        return 1

    ag, kp = stats(m)
    (alo, ahi), (klo, khi) = boot(m, a.boot, a.seed)
    print(f"\nPRIMARY pooled: exact agreement {m['agree'].sum()}/{len(m)} = {fmt(ag)} (note-bootstrap 95% CI {fmt(alo)}-{fmt(ahi)}); "
          f"kappa (absent vs present) {fmt(kp)} (95% CI {fmt(klo)}-{fmt(khi)})")
    bp = m[m["both_pres"]]
    print(f"SECONDARY both present: {len(bp)} pairs; value agreement {int(bp['val_agree'].sum())}/{len(bp)}"
          + (f" = {fmt(float(bp['val_agree'].mean()))}" if len(bp) else ""))
    ba = int((m["absent_b_1"] & m["absent_b_2"]).sum())
    d_ap = int((m["absent_b_1"] ^ m["absent_b_2"]).sum())
    d_val = int((m["both_pres"] & ~m["val_agree"]).sum())
    print(f"discordance: both absent {ba}; absent/present mismatch {d_ap}; both present but values differ {d_val}")
    mu = m[~m["unc_any"]]
    agu, kpu = stats(mu)
    print(f"excluding pairs flagged uncertain by either: {int(mu['agree'].sum())}/{len(mu)} = {fmt(agu)}; kappa {fmt(kpu)}")
    print(f"uncertain flags: annotator 1 {int(m['unc_b_1'].sum())}, annotator 2 {int(m['unc_b_2'].sum())}, either {int(m['unc_any'].sum())} (of {len(m)} pairs)")

    print("\nPer variable (descriptive):")
    print(f"{'variable':<12}{'pairs':>6}{'agree':>8}{'rate':>8}{'kappa':>8}{'a1 abs':>8}{'a2 abs':>8}{'both pres':>10}{'val agree':>10}{'a1 only':>9}{'a2 only':>9}")
    print("(a1 only = annotator 1 recorded a value, annotator 2 marked absent; a2 only = the reverse)")
    for v in VARIABLES:
        s = m[m["variable"] == v]
        if len(s) == 0:
            continue
        r, k = stats(s)
        a1_only = int(((~s["absent_b_1"]) & s["absent_b_2"]).sum())
        a2_only = int((s["absent_b_1"] & (~s["absent_b_2"])).sum())
        print(f"{v:<12}{len(s):>6}{int(s['agree'].sum()):>8}{fmt(r):>8}{fmt(k):>8}{int(s['absent_b_1'].sum()):>8}{int(s['absent_b_2'].sum()):>8}"
              f"{int(s['both_pres'].sum()):>10}{int(s['val_agree'].sum()):>10}{a1_only:>9}{a2_only:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
