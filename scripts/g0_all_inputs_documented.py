#!/usr/bin/env python3
"""G0 (AGGREGATE ONLY), post hoc (requested 2026-12-31 after the pre-submission review, item B1):
in how many notes are ALL inputs of a score documented, without using any model output?

This is NOT an upper bound on what a model can score: an older value can give the same severity tier, and keyword
matching can miss values. (The files in results/2026-12-31/ were printed before a label was corrected and still
carry the word "ceiling"; the counts are unaffected.)

Reuses the locked logic through scripts/eval_v5.py (verbatim copy of taxonomy_v2_locked.py).
taxonomy_v2_locked.py is not imported or modified. No model prediction file is read.

Definitions, per note and input (windows = E.get_contexts; numbers = E.numbers_in; tolerance E.PRIMARY_TOL = 0.1):
  latest   = E.ground_type(...) == 'GROUNDED'          (latest structured value found; the Table 3 measure)
  anynum   = the windows hold at least one number       (GROUNDED or STALE: some value, perhaps an older one)
Per note:
  MELD 3.0 = creatinine, bilirubin, sodium, INR, albumin;  FIB-4 = AST, ALT, platelet count
  all_latest / all_anynum = the property holds for every input of the score
  all_but_INR (MELD) and all_but_platelet (FIB-4) = the property holds for every other input
Sex and age come from structured data in every condition and are not checked in the note.
Primary: tight window. Sensitivity: legacy window (+/-100 characters).

Limits: 'latest' is an automatic label. It over-counted against the first annotator and can miss values in some
table layouts, and platelet counts written in prose are captured unreliably, so the counts are approximate.
A model can still compute a score from older values, so its number of computable notes can exceed all_latest.

Run (real data is run by the user, gate G0):
  MELD_DATA_DIR=/Volumes/meld_data python3 scripts/g0_all_inputs_documented.py --allow-heldout --label original
  MELD_DATA_DIR=/Volumes/meld_data/fresh python3 scripts/g0_all_inputs_documented.py --allow-heldout --label fresh
Stdout: counts and proportions only. No note_id, note text, snippet or per-note value. Nothing is written to disk.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402  (locked logic copy, import only)

WORKSPACE = HERE.parent
E.DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

SCORES = {"MELD 3.0": (E.MELD_VARS, "inr"), "FIB-4": (E.FIB4_VARS, "platelet")}
# Table 3 of the manuscript (tight window): if these differ, stop and report before using any number.
EXPECTED = {
    "original": {"creatinine": 404, "bilirubin": 385, "sodium": 364, "inr": 61, "albumin": 341,
                 "alt": 354, "ast": 351, "platelet": 145},
    "fresh": {"inr": 81},
}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def flags(df, mode):
    """Two boolean frames (notes x variables): latest value found; any number near the keyword."""
    latest, anynum = {}, {}
    for var in E.ALL_VARS:
        lat, num = [], []
        for text, ref in zip(df["note_text"], df[var]):
            ctx = E.get_contexts(str(text), var, mode)
            vals = E.numbers_in(ctx)
            lat.append(E.ground_type(ref, ctx, vals, E.PRIMARY_TOL) == "GROUNDED")
            num.append(bool(vals))
        latest[var], anynum[var] = lat, num
    return pd.DataFrame(latest, dtype=bool), pd.DataFrame(anynum, dtype=bool)


def tally(df, mode):
    latest, anynum = flags(df, mode)
    out = {"N": len(df), "per_var": {v: int(latest[v].sum()) for v in E.ALL_VARS}}
    for score, (inputs, weak) in SCORES.items():
        rest = [v for v in inputs if v != weak]
        n_latest = latest[inputs].sum(axis=1)
        out[score] = {
            "all_latest": int(latest[inputs].all(axis=1).sum()),
            "all_but_weak_latest": int(latest[rest].all(axis=1).sum()),
            "all_anynum": int(anynum[inputs].all(axis=1).sum()),
            "all_but_weak_anynum": int(anynum[rest].all(axis=1).sum()),
            "dist_latest": [int((n_latest == k).sum()) for k in range(len(inputs) + 1)],
        }
    return out


def line(desc, k, n):
    lo, hi = wilson(k, n)
    pct = f"{100 * k / n:5.1f}% [{lo:.1f}, {hi:.1f}]" if n else "n/a"
    return f"  {desc:<58}{k:>4}/{n:<4} {pct}"


def main(argv=None, data_dir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--label", default="run")
    a = ap.parse_args(argv)
    if data_dir is not None:
        E.DATA_DIR = Path(data_dir)
    cohort = E.load(a.split, a.allow_heldout)  # G6 guard lives here
    missing = int(cohort[E.ALL_VARS].isna().any(axis=1).sum())
    print(f"label={a.label} split={a.split} N={len(cohort)} (expected 480) tol={E.PRIMARY_TOL} "
          f"notes_missing_a_reference_value={missing} (expected 0)")
    res = {}
    for mode in ("tight", "legacy"):
        c = res[mode] = tally(cohort, mode)
        print(f"\n== window={mode} ({'primary' if mode == 'tight' else 'sensitivity'}) ==")
        for score, (inputs, weak) in SCORES.items():
            s = c[score]
            print(f"{score} ({len(inputs)} laboratory inputs)")
            print(line("ALL inputs: latest value found", s["all_latest"], c["N"]))
            print(line(f"all except {weak}: latest value found", s["all_but_weak_latest"], c["N"]))
            print(line("ALL inputs: some number near the keyword", s["all_anynum"], c["N"]))
            print(line(f"all except {weak}: some number near the keyword", s["all_but_weak_anynum"], c["N"]))
            print("  notes by number of inputs with the latest value found: "
                  + ", ".join(f"{k}:{n}" for k, n in enumerate(s["dist_latest"])))
    got, exp = res["tight"]["per_var"], EXPECTED.get(a.label, {})
    print("\nCheck against the manuscript (tight, latest value found): "
          + ", ".join(f"{v}={got[v]}" for v in E.ALL_VARS))
    if exp:
        bad = [v for v, n in exp.items() if got[v] != n]
        print("CHECK: OK" if not bad else f"CHECK: MISMATCH in {', '.join(bad)} -> STOP, report before using any number")
    return res


if __name__ == "__main__":
    main()
