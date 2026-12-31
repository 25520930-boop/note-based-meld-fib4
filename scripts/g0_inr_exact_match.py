#!/usr/bin/env python3
"""G0 (AGGREGATE ONLY), post hoc (user decision 2026-12-10, R3 of reports/verify_grok_review_2026-12-10.md):
among notes whose latest INR was automatically found in the note (tight window, tol 0.1, locked logic),
how many contain the reference value exactly, and how many hold more than one INR number in the windows?

Reuses the locked logic through scripts/eval_v5.py (verbatim copy of taxonomy_v2_locked.py, as in
g0_inr_goal_window.py). taxonomy_v2_locked.py is not imported or modified.

Definitions (tight windows = E.get_contexts(note, 'inr', 'tight'); numbers = E.numbers_in(windows)):
  grounded      = E.ground_type(ref, windows, numbers, E.PRIMARY_TOL) == 'GROUNDED'  (the Table 1 measure)
  exact         = some number equals the reference INR (|v - ref| <= 1e-6)
  within_only   = grounded but not exact (a number within 0.1, none equal)
  multi_value   = the windows hold >= 2 distinct numbers
  other_value   = the windows hold a number more than 0.1 away from the reference (a different INR value,
                  for example an earlier one, or another number caught by the window)

Run (real data is run by the user, gate G0):
  MELD_DATA_DIR=/Volumes/meld_data python3 scripts/g0_inr_exact_match.py --split test_heldout --allow-heldout --label original
  MELD_DATA_DIR=/Volumes/meld_data/fresh python3 scripts/g0_inr_exact_match.py --split test_heldout --allow-heldout --label fresh
Stdout: one header line and an aggregate table (counts). No note_id, note text, snippet or per-note value.
Nothing is written to disk.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402  (locked logic copy, import only)

WORKSPACE = HERE.parent
E.DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
EXACT_EPS = 1e-6


def analyse_note(text, ref):
    res = {"grounded": False, "exact": False, "within_only": False, "multi_value": False, "other_value": False}
    if pd.isna(ref):
        return res
    windows = E.get_contexts(str(text), "inr", "tight")
    vals = E.numbers_in(windows)
    res["grounded"] = E.ground_type(ref, windows, vals, E.PRIMARY_TOL) == "GROUNDED"
    if not res["grounded"]:
        return res
    res["exact"] = any(abs(float(v) - float(ref)) <= EXACT_EPS for v in vals)
    res["within_only"] = not res["exact"]
    res["multi_value"] = len({round(float(v), 6) for v in vals}) >= 2
    res["other_value"] = any(not E.close(ref, v, E.PRIMARY_TOL) for v in vals)
    return res


def tally(df):
    r = pd.DataFrame([analyse_note(t, g) for t, g in zip(df["note_text"], df["inr"])])
    return {"N": len(df), "gt": int(df["inr"].notna().sum()),
            **{k: int(r[k].sum()) for k in ["grounded", "exact", "within_only", "multi_value", "other_value"]}}


def table(c):
    g = c["grounded"]
    rows = [("0", "notes in split", c["N"], c["N"]),
            ("1", "INR-grounded (tight window, tol 0.1, locked logic; Table 1)", g, c["N"]),
            ("2a", "grounded: reference INR written exactly", c["exact"], g),
            ("2b", "grounded: only within 0.1 (no exact value)", c["within_only"], g),
            ("3", "grounded: >= 2 distinct numbers in the INR windows", c["multi_value"], g),
            ("3b", "grounded: a number > 0.1 from the reference also in the windows", c["other_value"], g)]
    return [f"{code:<4}{desc:<66}{k:>5} / {d:<5} {(f'{100.0 * k / d:.1f}%' if d else 'n/a'):>7}"
            for code, desc, k, d in rows]


def main(argv=None, data_dir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--label", default="run")
    a = ap.parse_args(argv)
    if data_dir is not None:
        E.DATA_DIR = Path(data_dir)
    cohort = E.load(a.split, a.allow_heldout)  # G6 guard lives here
    c = tally(cohort)
    print(f"label={a.label} split={a.split} N={c['N']} (expected 480) tol={E.PRIMARY_TOL} window=tight exact_eps={EXACT_EPS}")
    for line in table(c):
        print(line)
    return c


if __name__ == "__main__":
    main()
