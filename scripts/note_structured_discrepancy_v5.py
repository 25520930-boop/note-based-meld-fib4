#!/usr/bin/env python3
"""Model-INDEPENDENT: how often does the discharge note contain the latest structured (Layer A) lab value?

New file. Reuses scripts/eval_v5.py by import (get_contexts, numbers_in, ground_type, PRIMARY_TOL,
ALL_VARS, load). eval_v5.py and taxonomy_v2_locked.py are NOT modified.

Per variable and per mode (tight, legacy): distribution of ground_type
  GROUNDED / STALE / MENTION_NO_VALUE / ABSENT / NO_GT
plus Wilson 95% CI of P(GROUNDED | GT present).

Gap section (only if <DATA_DIR>/mimic_cohort_500_with_gap.csv exists; columns gap_<var>):
  - unit: if max over all gap columns <= 1.0001 -> days (x24 to hours), else hours
    (same rule as scripts/omission_and_gap_strata.py)
  - GROUNDED proportion by gap bin (0-6h, 6-12h, 12-24h, 24-48h, >48h, missing)
  - per-variable logistic regression grounded ~ gap_hours, reported as OR per 24h (CI, p)

Run (real data is run by the user, gate G0):
  MELD_DATA_DIR=<dir> python3 scripts/note_structured_discrepancy_v5.py [--split dev_tuning]
G6: --split test_heldout is blocked unless --allow-heldout (enforced inside eval_v5.load).
Stdout prints aggregates only: counts, %, CIs, ORs. No note_id, note_text, or per-case value.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402

try:
    import statsmodels.api as sm
except ImportError:  # pragma: no cover
    sm = None

DATA_DIR = E.DATA_DIR  # test overrides this module attribute with a temp dir
GAP_FILE = "mimic_cohort_500_with_gap.csv"
MODES = ["tight", "legacy"]
CATS = ["GROUNDED", "STALE", "MENTION_NO_VALUE", "ABSENT", "NO_GT"]
BIN_ORDER = ["0-6h", "6-12h", "12-24h", "24-48h", ">48h", "missing"]
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes out of n. (nan, nan) if n == 0."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def grounded_types(cohort, var):
    """DataFrame with columns tight, legacy: ground_type per row (aligned to cohort index)."""
    rec = {m: [] for m in MODES}
    for gt, text in zip(cohort[var], cohort["note_text"]):
        for m in MODES:
            ctxs = E.get_contexts(text, var, m)
            vals = E.numbers_in(ctxs)
            rec[m].append(E.ground_type(gt, ctxs, vals, E.PRIMARY_TOL))
    return pd.DataFrame(rec, index=cohort.index)


def _cat_row(name, s):
    c = s.value_counts()
    n = len(s)
    counts = {k: int(c.get(k, 0)) for k in CATS}
    assert sum(counts.values()) == n, "category counts do not sum to N"
    n_gt = n - counts["NO_GT"]
    lo, hi = wilson(counts["GROUNDED"], n_gt)
    pct = 100.0 * counts["GROUNDED"] / n_gt if n_gt else math.nan
    return {"var": name, "N": n, **counts, "GT_rows": n_gt, "GROUNDED%": round(pct, 1),
            "CI95_low%": round(100 * lo, 1), "CI95_high%": round(100 * hi, 1)}


def category_table(types, mode):
    rows = [_cat_row(v, types[v][mode]) for v in E.ALL_VARS]
    rows.append(_cat_row("ALL", pd.concat([types[v][mode] for v in E.ALL_VARS], ignore_index=True)))
    return pd.DataFrame(rows)


def gap_unit(gap):
    """(unit, multiplier to hours, max). Mirrors omission_and_gap_strata.py."""
    gcols = [c for c in gap.columns if c.startswith("gap_")]
    mx = gap[gcols].max().max()
    unit = "days" if mx <= 1.0001 else "hours"
    return unit, (24.0 if unit == "days" else 1.0), float(mx)


def assign_bin(g):
    if pd.isna(g):
        return "missing"
    if g < 0:
        return "<0"
    if g <= 6:
        return "0-6h"
    if g <= 12:
        return "6-12h"
    if g <= 24:
        return "12-24h"
    if g <= 48:
        return "24-48h"
    return ">48h"


def logit_or(gap_h, y, min_n=10):
    """grounded ~ gap in days (so OR is per 24h). Returns dict or a 'skip (...)' string."""
    gap_h = np.asarray(gap_h, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~np.isnan(gap_h)
    x = gap_h[ok] / 24.0
    yy = y[ok]
    n = int(len(yy))
    if n < min_n:
        return f"skip (n={n} < {min_n})"
    if yy.min() == yy.max():
        return f"skip (no outcome variation, n={n})"
    if x.std() == 0:
        return f"skip (no gap variation, n={n})"
    if sm is None:
        return "skip (statsmodels not installed)"
    try:
        res = sm.Logit(yy, sm.add_constant(x, has_constant="add")).fit(disp=0, maxiter=200)
    except Exception as e:  # convergence / separation: report type only
        return f"skip (fit error: {type(e).__name__})"
    lo, hi = np.asarray(res.conf_int())[1]
    return {"N": n, "OR_per24h": math.exp(float(res.params[1])), "CI_low": math.exp(float(lo)),
            "CI_high": math.exp(float(hi)), "p": float(res.pvalues[1])}


def gap_section(cohort, types):
    path = DATA_DIR / GAP_FILE
    if not path.exists():
        print(f"\n(2) GAP: {GAP_FILE} absent in data dir -> gap analysis SKIPPED.")
        return
    gap = pd.read_csv(path, dtype={"note_id": str})
    gap["note_id"] = gap["note_id"].astype(str).str.strip()
    gap = gap.drop_duplicates("note_id", keep="last")
    gcols = [c for c in gap.columns if c.startswith("gap_")]
    unit, mult, mx = gap_unit(gap)
    print(f"\n(2) GAP: max gap={mx:.3f} -> unit={unit}, converted to hours (x{mult:g})")
    base = cohort[["note_id"]].reset_index(drop=True)
    m = base.merge(gap[["note_id"] + gcols], on="note_id", how="left")
    assert len(m) == len(base)

    bin_rows, logit_rows = [], []
    for mode in MODES:
        for v in E.ALL_VARS:
            col = f"gap_{v}"
            if col not in m.columns:
                logit_rows.append({"mode": mode, "var": v, "res": "skip (no gap column)"})
                continue
            g = m[col].astype(float).to_numpy() * mult
            t = types[v][mode].to_numpy()
            has_gt = t != "NO_GT"
            grd = (t == "GROUNDED")
            bins = np.array([assign_bin(x) for x in g], dtype=object)
            for b in BIN_ORDER + ["<0"]:
                sel = has_gt & (bins == b)
                n = int(sel.sum())
                if b == "<0" and n == 0:
                    continue
                k = int((sel & grd).sum())
                lo, hi = wilson(k, n)
                bin_rows.append({"mode": mode, "var": v, "bin": b, "N_GT": n, "GROUNDED": k,
                                 "GROUNDED%": round(100.0 * k / n, 1) if n else math.nan,
                                 "CI95_low%": round(100 * lo, 1) if n else math.nan,
                                 "CI95_high%": round(100 * hi, 1) if n else math.nan})
            logit_rows.append({"mode": mode, "var": v,
                               "res": logit_or(g[has_gt], grd[has_gt].astype(float))})

    bins_df = pd.DataFrame(bin_rows)
    for mode in MODES:
        print(f"\n(2a) GROUNDED by gap bin, mode={mode} (denominator = rows with GT)")
        sub = bins_df[bins_df["mode"] == mode].drop(columns="mode")
        print(sub.to_string(index=False))

    print("\n(2b) Logistic regression grounded ~ gap (OR per 24h)")
    for r in logit_rows:
        res = r["res"]
        if isinstance(res, str):
            print(f"  {r['mode']:<7} {r['var']:<10} {res}")
        else:
            print(f"  {r['mode']:<7} {r['var']:<10} N={res['N']} OR/24h={res['OR_per24h']:.3f} "
                  f"[{res['CI_low']:.3f}, {res['CI_high']:.3f}] p={res['p']:.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)

    E.DATA_DIR = DATA_DIR  # eval_v5.load reads its module-level DATA_DIR
    cohort = E.load(a.split, a.allow_heldout)  # G6 guard lives here
    if len(cohort) == 0:
        sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", usecols=["dataset_split"])
        labels = sp["dataset_split"].value_counts().to_dict()
        sys.exit(f"split={a.split}: 0 rows. Split labels in file (label: count): {labels}")

    print(f"split={a.split} N={len(cohort)} tol={E.PRIMARY_TOL} (taxonomy v2 locked; modes tight & legacy)")
    types = {v: grounded_types(cohort, v) for v in E.ALL_VARS}
    for mode in MODES:
        print(f"\n(1) ground_type distribution, mode={mode}")
        print(category_table(types, mode).to_string(index=False))
    gap_section(cohort, types)


if __name__ == "__main__":
    main()
