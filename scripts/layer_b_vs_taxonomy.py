#!/usr/bin/env python3
"""Validate the automatic taxonomy (v2 locked) against human Layer B annotations. New file.

Reuses scripts/eval_v5.py by import (get_contexts, numbers_in, classify, ground_type, close,
PRIMARY_TOL, ALL_VARS). Does NOT modify eval_v5.py, taxonomy_v2_locked.py, run_v5_multimodel.py.

Input: <data dir>/layer_b_annotations.csv (written by scripts/annotate_layer_b.py), columns
  note_id, variable, value, absent, uncertain, annotator_round, timestamp
  Latest row per (note_id, variable) within --round wins (file order, same as AnswerStore).

Outputs (aggregate only), for subsets "all" and "no_uncertain" (uncertain==1 rows dropped):
  (a) human absent vs automatic "no number in V" (V = numbers_in(get_contexts(...)), tight & legacy):
      2x2, agreement %, Cohen's kappa. Per variable and pooled.
  (b) recall: human latest value x (non-absent rows) is contained in V (|v - x| <= 0.1).
  (c) human latest value equals structured GT (|x - gt| <= 0.1) vs automatic ground_type == GROUNDED:
      2x2, agreement %, kappa.
  (d) optional --models: for each model, prediction == human value (tol 0.1; human absent and model
      null counts as agreement; model error counts as disagreement) vs automatic MATCH
      (classify(gt, pred) == MATCH) on the same pairs.

G6: if --models is given and any annotated note is in test_heldout, --allow-heldout is required.
Layer B itself may use held-out notes (not used for tuning).

Run (real data, gate G1/G0 by user):
  MELD_DATA_DIR=<dir> python3 scripts/layer_b_vs_taxonomy.py [--round 1] [--models qwen3:14b ...]
Predictions are read from v5_<model>_<split>_ctx<num_ctx>.csv (same naming as run_v5_multimodel.py).
Stdout prints counts, %, kappa only. No note_id, note_text, or per-case value is printed.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402

DATA_DIR = E.DATA_DIR  # test overrides this module attribute with a temp dir
LAYER_B_FILE = "layer_b_annotations.csv"
COHORT_FILE = "mimic_cohort_500.csv"
SPLIT_FILE = "mimic_cohort_split_500.csv"
HELDOUT = "test_heldout"
MODES = ["tight", "legacy"]
TOL = E.PRIMARY_TOL


def load_latest(path, round_no):
    """Latest row per (note_id, variable) for the given round; later file rows override earlier ones."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df["annotator_round"].str.strip() == str(round_no)]
    latest = {}
    for rec in df.to_dict("records"):
        latest[(rec["note_id"].strip(), rec["variable"].strip())] = rec
    out, stats = [], {"invalid_value": 0, "unknown_variable": 0}
    for (nid, var), rec in latest.items():
        if var not in E.ALL_VARS:
            stats["unknown_variable"] += 1
            continue
        absent = rec["absent"].strip() == "1"
        unc = rec["uncertain"].strip() == "1"
        val = math.nan
        if not absent:
            try:
                val = float(rec["value"].strip())
            except ValueError:
                val = math.nan
            if not math.isfinite(val) or val < 0:
                stats["invalid_value"] += 1
                continue
        out.append({"note_id": nid, "variable": var, "absent": absent, "unc": unc, "value": val})
    return out, stats


def build_pairs(latest, cohort, split_of):
    """One record per annotated (note, variable). Automatic fields computed for tight and legacy."""
    text_of = dict(zip(cohort["note_id"], cohort["note_text"]))
    idx = cohort.set_index("note_id")
    recs, skipped = [], {"not_in_cohort": 0, "not_in_split_file": 0}
    for r in latest:
        nid, var = r["note_id"], r["variable"]
        if nid not in text_of:
            skipped["not_in_cohort"] += 1
            continue
        if nid not in split_of:
            skipped["not_in_split_file"] += 1
            continue
        text = text_of[nid]
        gt = idx.at[nid, var]
        absent, x = r["absent"], r["value"]
        gt_present = not pd.isna(gt)
        rec = {"note_id": nid, "var": var, "split": split_of[nid], "absent": absent,
               "unc": r["unc"], "value": x, "gt": gt, "gt_present": gt_present}
        for mode in MODES:
            ctxs = E.get_contexts(text, var, mode)
            vals = E.numbers_in(ctxs)
            rec[f"noNum_{mode}"] = len(vals) == 0
            rec[f"inV_{mode}"] = (not absent) and any(E.close(v, x, TOL) for v in vals)
            rec[f"grd_{mode}"] = E.ground_type(gt, ctxs, vals, TOL) == "GROUNDED"
            rec[f"V_{mode}"] = vals
        rec["human_reflects"] = (not absent) and gt_present and E.close(x, gt, TOL)
        recs.append(rec)
    P = pd.DataFrame(recs)
    if len(P):
        P["absent"] = P["absent"].astype(bool)
        P["unc"] = P["unc"].astype(bool)
        P["gt_present"] = P["gt_present"].astype(bool)
    return P, skipped


def agree(x, y):
    """2x2 (x = human, y = automatic), agreement % and Cohen's kappa (raw floats)."""
    x = np.asarray(x, dtype=bool)
    y = np.asarray(y, dtype=bool)
    n = len(x)
    tt = int((x & y).sum())
    tf = int((x & ~y).sum())
    ft = int((~x & y).sum())
    ff = int((~x & ~y).sum())
    if n == 0:
        return {"n": 0, "TT": 0, "TF": 0, "FT": 0, "FF": 0, "agree%": math.nan, "kappa": math.nan}
    po = (tt + ff) / n
    pe = ((tt + tf) * (tt + ft) + (ft + ff) * (tf + ff)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else math.nan
    return {"n": n, "TT": tt, "TF": tf, "FT": ft, "FF": ff, "agree%": 100.0 * po, "kappa": kappa}


def pct(num, den):
    return 100.0 * num / den if den else math.nan


def per_var_pooled(P, fn):
    rows = []
    for v in [v for v in E.ALL_VARS if v in set(P["var"])]:
        rows.append({"var": v, **fn(P[P["var"] == v])})
    rows.append({"var": "POOLED", **fn(P)})
    return pd.DataFrame(rows)


def sec_a(P, mode):
    return per_var_pooled(P, lambda s: agree(s["absent"], s[f"noNum_{mode}"]))


def sec_b(P, mode):
    def f(s):
        s = s[~s["absent"]]
        hits = int(s[f"inV_{mode}"].sum())
        return {"value_rows": len(s), "in_V": hits, "recall%": pct(hits, len(s))}
    return per_var_pooled(P, f)


def sec_c(P, mode):
    def f(s):
        s = s[(~s["absent"]) & s["gt_present"]]
        return agree(s["human_reflects"], s[f"grd_{mode}"])
    return per_var_pooled(P, f)


def eval_model(P, preds):
    """preds: {note_id: (error_bool, {var: float or nan})}. Pairs without a prediction row are dropped."""
    out = []
    for rec in P.to_dict("records"):
        p = preds.get(rec["note_id"])
        if p is None:
            continue
        err, pv = p
        x = pv.get(rec["var"], math.nan)
        if rec["absent"]:
            hum = (not err) and math.isnan(x)
        else:
            hum = (not err) and (not math.isnan(x)) and E.close(x, rec["value"], TOL)
        auto = (not err) and E.classify(rec["gt"], x, rec["V_tight"] if "V_tight" in rec else [], TOL) == "MATCH"
        out.append({"var": rec["var"], "unc": rec["unc"], "err": bool(err),
                    "human_ok": bool(hum), "auto_ok": bool(auto)})
    M = pd.DataFrame(out, columns=["var", "unc", "err", "human_ok", "auto_ok"])
    for c in ("unc", "err", "human_ok", "auto_ok"):
        M[c] = M[c].astype(bool)
    return M


def sec_d(M):
    def f(s):
        return {"pairs": len(s), "model_err": int(s["err"].sum()),
                "human_ref_agree%": pct(int(s["human_ok"].sum()), len(s)),
                "auto_MATCH%": pct(int(s["auto_ok"].sum()), len(s))}
    return per_var_pooled(M, f)


def model_file(model, split, num_ctx):
    return DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def load_preds(model, split, num_ctx):
    f = model_file(model, split, num_ctx)
    if not f.exists():
        print(f"--- {model} split={split}: no result file (skipped) ---")
        return {}
    df = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    preds = {}
    for rec in df.to_dict("records"):
        err = not (pd.isna(rec.get("error")) or str(rec.get("error")) == "")
        pv = {}
        for v in E.ALL_VARS:
            raw = rec.get(f"{v}_pred")
            pv[v] = math.nan if (raw is None or pd.isna(raw) or str(raw) == "") else float(raw)
        preds[str(rec["note_id"])] = (err, pv)
    return preds


def fmt(df):
    return df.round({"agree%": 1, "kappa": 3, "recall%": 1, "human_ref_agree%": 1,
                     "auto_MATCH%": 1}).to_string(index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer-b", default=None, help=f"default <data dir>/{LAYER_B_FILE}")
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)

    lb_path = Path(a.layer_b) if a.layer_b else DATA_DIR / LAYER_B_FILE
    if not lb_path.is_absolute():
        lb_path = DATA_DIR / lb_path
    if not lb_path.exists():
        sys.exit(f"Layer B file absent: {lb_path.name} (expected in data dir; see scripts/annotate_layer_b.py)")

    latest, lb_stats = load_latest(lb_path, a.round)
    split = pd.read_csv(DATA_DIR / SPLIT_FILE, dtype=str, usecols=["note_id", "dataset_split"])
    split["note_id"] = split["note_id"].str.strip()
    split_of = dict(zip(split["note_id"], split["dataset_split"]))
    cohort = pd.read_csv(DATA_DIR / COHORT_FILE, dtype={"note_id": str},
                         usecols=["note_id", "note_text"] + E.ALL_VARS)
    cohort["note_id"] = cohort["note_id"].str.strip()
    cohort = cohort.drop_duplicates("note_id", keep="first")

    P, skipped = build_pairs(latest, cohort, split_of)
    if P.empty:
        sys.exit("No usable annotated pairs for this round.")

    annotated_notes = set(P["note_id"])
    note_splits = {split_of[n] for n in annotated_notes}
    print(f"Layer B round={a.round}: pairs={len(P)} notes={len(annotated_notes)} "
          f"uncertain_pairs={int(P['unc'].sum())} absent_pairs={int(P['absent'].sum())} "
          f"value_pairs={int((~P['absent']).sum())}")
    print(f"skipped: {lb_stats} {skipped}")
    print(f"annotated notes by split label (count of notes): "
          f"{ {s: sum(1 for n in annotated_notes if split_of[n] == s) for s in sorted(note_splits)} }")
    if a.models:
        if HELDOUT in note_splits and not a.allow_heldout:
            sys.exit("G6: annotated notes include test_heldout and --models is set. "
                     "Freeze v5 first, then add --allow-heldout.")

    subsets = [("all", P), ("no_uncertain", P[~P["unc"]])]
    results = {"stats": {"pairs": len(P), "notes": len(annotated_notes), **lb_stats, **skipped}}

    print("\n(a) human absent vs automatic 'no number in V' (x = human absent, y = auto no-number)")
    for name, S in subsets:
        for mode in MODES:
            df = sec_a(S, mode)
            results[("a", name, mode)] = df
            print(f"\n[{name}] mode={mode}")
            print(fmt(df))

    print("\n(b) recall: human latest value contained in V (|v - x| <= 0.1)")
    for name, S in subsets:
        for mode in MODES:
            df = sec_b(S, mode)
            results[("b", name, mode)] = df
            print(f"\n[{name}] mode={mode}")
            print(fmt(df))

    print("\n(c) human 'latest value == structured GT' (x) vs automatic GROUNDED (y); value rows with GT")
    for name, S in subsets:
        for mode in MODES:
            df = sec_c(S, mode)
            results[("c", name, mode)] = df
            print(f"\n[{name}] mode={mode}")
            print(fmt(df))

    if a.models:
        print("\n(d) model vs human (x) and model MATCH vs structured GT (automatic), same pairs")
        for model in a.models:
            preds = {}
            for s in sorted(note_splits):
                preds.update(load_preds(model, s, a.num_ctx))
            M = eval_model(P, preds)
            results[("d_pairs", model)] = (len(M), len(P))
            print(f"\n--- {model} | pairs with prediction={len(M)}/{len(P)} "
                  f"(no prediction row: {len(P) - len(M)}) ---")
            for name, S in [("all", M), ("no_uncertain", M[~M["unc"]])]:
                df = sec_d(S)
                results[("d", model, name)] = df
                print(f"[{name}]")
                print(fmt(df))
    else:
        print("\n(d) skipped: no --models given")
    return results


if __name__ == "__main__":
    main()
