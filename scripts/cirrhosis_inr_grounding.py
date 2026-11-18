#!/usr/bin/env python3
"""POST HOC (DECISIONS 2026-11-18; definition and outcomes fixed before any computation): automatic INR grounding by
cirrhosis status, reported SEPARATELY for the original test set and the replication set (never pooled).

Outcomes (only these): primary = proportion of notes whose INR ground_type is GROUNDED; secondary = ABSENT.
ground_type is the existing model-free keyword-window label, recomputed with the frozen functions
(note_structured_discrepancy_v5.grounded_types -> eval_v5.ground_type, mode tight, tolerance 0.1). No LLM is run.
A self-check prints whether the overall INR GROUNDED/ABSENT counts equal the previously reported ones.

Cirrhosis flag: <data folder>/cirrhosis_flags.csv (hadm_id, cirrhosis), from the SQL written by make_cirrhosis_sql.py.

Per set: n with / without cirrhosis; GROUNDED and ABSENT count, % and Wilson 95% CI in each group; difference in
GROUNDED (cirrhosis minus no cirrhosis) with the Newcombe (hybrid Wilson score) 95% CI. If the cirrhosis group has
fewer than 20 notes, only counts are printed (no CIs for the difference) with a note that the group is too small.
Stdout prints aggregates only: no note_id, hadm_id or per-note rows.

Run (user, gate G0):
  python3 scripts/cirrhosis_inr_grounding.py --set original=<original data folder> --set replication=<fresh data folder>
      [--expect original=61,343 --expect replication=81,322]
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402
import note_structured_discrepancy_v5 as N  # noqa: E402

FLAGS = "cirrhosis_flags.csv"
SPLIT = "test_heldout"
MIN_GROUP = 20


def newcombe(k1, n1, k2, n2):
    """Newcombe (1998) method 10: CI for p1 - p2 from Wilson limits of each proportion."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = N.wilson(k1, n1)
    l2, u2 = N.wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def pct(k, n):
    lo, hi = N.wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f})" if n else f"{k}/0"


def one_set(name, folder, expect):
    E.DATA_DIR = folder
    cohort = E.load(SPLIT, True)
    sp = pd.read_csv(folder / "mimic_cohort_split_500.csv", dtype=str, usecols=["note_id", "hadm_id"])
    # the real cohort file may already carry hadm_id: use the split file's column only (same source as the SQL)
    cohort = cohort.drop(columns=[c for c in cohort.columns if c == "hadm_id"]).merge(sp, on="note_id", how="left")
    gt = N.grounded_types(cohort, "inr")["tight"]
    flags = pd.read_csv(folder / FLAGS, dtype={"hadm_id": str})
    flags["hadm_id"] = flags["hadm_id"].map(lambda h: str(int(float(h))))
    cohort["hadm_key"] = cohort["hadm_id"].map(lambda h: str(int(float(h))) if pd.notna(h) else None)
    cohort = cohort.merge(flags.rename(columns={"hadm_id": "hadm_key"}), on="hadm_key", how="left")

    print(f"\n=== {name} test set (N = {len(cohort)} notes) ===")
    n_g, n_a = int((gt == "GROUNDED").sum()), int((gt == "ABSENT").sum())
    line = f"self-check: overall INR GROUNDED {n_g}, ABSENT {n_a}"
    if expect:
        line += " -> MATCHES previous report" if (n_g, n_a) == expect else f" -> DIFFERS from previous report {expect}"
    print(line)
    missing = int(cohort["cirrhosis"].isna().sum())
    print(f"notes without a cirrhosis flag (hadm_id not in {FLAGS}): {missing}")
    c = cohort["cirrhosis"].fillna(-1).astype(int)
    rows = {}
    for label, mask in (("cirrhosis", c == 1), ("no cirrhosis", c == 0)):
        g = gt[mask.values]
        rows[label] = (int(mask.sum()), int((g == "GROUNDED").sum()), int((g == "ABSENT").sum()))
    n1, g1, a1 = rows["cirrhosis"]
    n0, g0, a0 = rows["no cirrhosis"]
    small = n1 < MIN_GROUP
    for label, (n, g, a) in rows.items():
        print(f"  {label:13s} n = {n}")
        if small:
            print(f"    INR GROUNDED {g}/{n}; INR ABSENT {a}/{n}")
        else:
            print(f"    INR GROUNDED {pct(g, n)}")
            print(f"    INR ABSENT   {pct(a, n)}")
    if small:
        print(f"  cirrhosis group < {MIN_GROUP} notes: counts only; no CI for the difference; too few to draw conclusions")
    elif n0:
        d, lo, hi = newcombe(g1, n1, g0, n0)
        print(f"  difference in INR GROUNDED (cirrhosis - no cirrhosis): {100 * d:+.1f} points "
              f"(Newcombe 95% CI {100 * lo:+.1f} to {100 * hi:+.1f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="POST HOC: INR grounding by cirrhosis status, per test set.")
    ap.add_argument("--set", action="append", required=True, help="name=data folder (repeat; sets are never pooled)")
    ap.add_argument("--expect", action="append", default=[], help="name=GROUNDED,ABSENT previously reported")
    a = ap.parse_args(argv)
    expect = {k: tuple(int(x) for x in v.split(",")) for k, v in (e.split("=", 1) for e in a.expect)}
    print("POST HOC, descriptive. Cirrhosis = >=1 approved ICD code for the admission (DECISIONS 2026-11-18); "
          "ICD codes are an imperfect proxy. INR label: keyword window, tight mode, tolerance 0.1.")
    for spec in a.set:
        name, folder = spec.split("=", 1)
        one_set(name, Path(folder).expanduser(), expect.get(name))


if __name__ == "__main__":
    main()
