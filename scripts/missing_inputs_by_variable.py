#!/usr/bin/env python3
"""Which input made a score non-computable? Counts by variable (EXPLORATORY, post hoc; external review 2026-11-07, A5).
Only imports frozen files (eval_v5, eval_v5_1, run_v5_multimodel, score_impact_v5); prints counts only (no note_id, no values).

For every note with an oracle score whose note-only (pure) or hybrid score could not be computed, and for each input variable
of that score (hybrid: the oracle-substituted variable - INR for MELD, platelet for FIB-4 - is not an input), count notes in
which the model returned no usable value for the variable, split by the locked taxonomy label (tight, primary tolerance):
  null       : no value (FAITHFUL_MISSING, OMISSION, or a model-output error for the note)
  faithful   : FAITHFUL_MISSING (keyword window does not contain the reference value; an upper bound for 'not in note')
  omission   : OMISSION (reference value in the keyword window but not returned)
  sole       : the variable was the only missing input of that note
Notes can count under several variables. 'other' = non-computable although every input had a value (e.g. a zero ALT).
Run: MELD_DATA_DIR=<data dir> python3 scripts/missing_inputs_by_variable.py --split test_heldout --allow-heldout
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (frozen, import only)
import eval_v5_1 as E1  # noqa: E402  (frozen, import only)
import run_v5_multimodel as R  # noqa: E402  (frozen, import only)
import score_impact_v5 as S  # noqa: E402  (frozen, import only)

MODELS = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b"]
NULL_LABELS = {"FAITHFUL_MISSING", "OMISSION"}
MODEL_ERRORS = set(R.MODEL_OUTPUT_ERRORS) | {"LengthLimit"}
SCORES = (("MELD", E.MELD_VARS, S.meld_tier, "inr"), ("FIB4", E.FIB4_VARS, S.fib4_tier, "platelet"))


def count_missing(oracle_tier, cond_tier, labels, model_err, note_ids, considered):
    """-> (n non-computable among notes with an oracle score, {var: {null, faithful, omission, sole}}, n other)."""
    out = {v: {"null": 0, "faithful": 0, "omission": 0, "sole": 0} for v in considered}
    n_nc, other = 0, 0
    for nid, o, t in zip(note_ids, oracle_tier, cond_tier):
        if pd.isna(o) or not pd.isna(t):
            continue
        n_nc += 1
        missing = []
        for v in considered:
            lab = labels[v].get(nid)
            if model_err.get(nid) or lab in NULL_LABELS:
                missing.append(v)
                out[v]["null"] += 1
                if not model_err.get(nid):
                    out[v]["faithful" if lab == "FAITHFUL_MISSING" else "omission"] += 1
        if len(missing) == 1:
            out[missing[0]]["sole"] += 1
        if not missing:
            other += 1
    return n_nc, out, other


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    S.DATA_DIR = R.DATA_DIR
    cohort = S.load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} (MISSING INPUTS BY VARIABLE among non-computable scores; EXPLORATORY post hoc; "
          f"tight, tol {E.PRIMARY_TOL}; counts only)")
    for m in a.models:
        f = R.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: no file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        ids = cohort.loc[cohort["note_id"].isin(pred["note_id"]), "note_id"].tolist()
        labels = {}
        for var in E.ALL_VARS:
            lr = E1.label_rows(cohort, pred, var, "tight", E.PRIMARY_TOL)
            labels[var] = {nid: lab for nid, (lab, _) in zip(ids, lr)}
        model_err = {nid: (str(e) in MODEL_ERRORS) for nid, e in zip(pred["note_id"], pred["error"].fillna(""))}
        df = S.scores(cohort[cohort["note_id"].isin(ids)].merge(pred, on="note_id", how="left", suffixes=("", "_run")))
        nid = df["note_id"].tolist()
        print(f"--- {m} | notes={len(ids)} ---")
        for name, vars_, tierf, hyb_var in SCORES:
            O = df[f"{name.lower()}_oracle"].map(tierf)
            for cond in ("pure", "hybrid"):
                considered = vars_ if cond == "pure" else [v for v in vars_ if v != hyb_var]
                T = df[f"{name.lower()}_{cond}"].map(tierf)
                n_nc, out, other = count_missing(O, T, labels, model_err, nid, considered)
                print(f"  {name} {cond}: non-computable={n_nc}; other (all inputs present)={other}")
                for v in considered:
                    c = out[v]
                    print(f"    {v:<11} null={c['null']:>4}  faithful={c['faithful']:>4}  omission={c['omission']:>4}  sole={c['sole']:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
