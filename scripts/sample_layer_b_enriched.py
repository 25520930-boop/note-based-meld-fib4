#!/usr/bin/env python3
"""Layer B enriched post-evaluation sample (stage 1 of the enriched design). New file.

Run AFTER the held-out evaluation (v5 frozen). Imports eval_v5 (frozen, import only).

Labels every note x variable x model with eval_v5 functions (mode tight, PRIMARY_TOL).
Order of checks: NO_GT first (GT missing -> NO_GT), then rows with a model error are
excluded (label None), then eval_v5.classify.

Two target pools of note x variable pairs (pooled over models):
  T: GT present and AT LEAST ONE model labelled TEMPORAL_ERROR.
  S: ground_type STALE (GT absent from the note's numeric contexts, but other values exist)
     and AT LEAST ONE valid (non-error, non-null) prediction.
Both pools require >= 1 valid prediction. The strata are disjoint by construction
(TEMPORAL_ERROR needs GT among the numbers, i.e. ground_type GROUNDED; STALE is the opposite).

Simple random sampling within each stratum, one random.Random(seed) generator, stratum T
drawn first, pools sorted by (note_id, variable) so the draw is reproducible.
Notes whose note_id is listed in --exclude-ids (the simple-random Layer B ids file) are
removed from both pools before counting and drawing.

Output: <DATA_DIR>/layer_b_enriched_<split>.csv with columns
  note_id, variable, stratum, stratum_size, inclusion_prob   (inclusion_prob = n_drawn / stratum_size)
Refuses to overwrite an existing file.
Stdout: stratum sizes and number drawn (plus the count of excluded note_ids in the split). No note_id,
no note text, no values.

G6: --split test_heldout requires --allow-heldout (eval_v5.load enforces the same).

Launch (replace the placeholders; <DATA_DIR> holds mimic_cohort_500.csv and the v5 result files):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/sample_layer_b_enriched.py --models <MODEL_1> <MODEL_2> \
        --split <SPLIT> [--allow-heldout] [--exclude-ids <IDS_FILE>] [--n-temporal 20] [--n-stale 10] [--seed 20261012]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only, not modified)

WORKSPACE = SCRIPTS.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
NUM_CTX = 16384
HELDOUT = "test_heldout"
DEFAULT_SEED = 20261012
DEFAULT_N_TEMPORAL = 20
DEFAULT_N_STALE = 10
STRATUM_T = "T"
STRATUM_S = "S"
FIELDS = ["note_id", "variable", "stratum", "stratum_size", "inclusion_prob"]


def bind(data_dir=None):
    """Set the data dir for this module and for eval_v5 (its load() reads its own module attribute)."""
    global DATA_DIR
    if data_dir is not None:
        DATA_DIR = Path(data_dir)
    E.DATA_DIR = DATA_DIR


def result_path(model, split, num_ctx=NUM_CTX):
    return DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def enriched_path(split):
    return DATA_DIR / f"layer_b_enriched_{split}.csv"


def row_error(row):
    """True if the run row recorded an error (any kind): such rows are excluded from labels."""
    v = row.get("error")
    return not (v is None or pd.isna(v) or str(v).strip() == "")


def pred_of(row, var):
    """Numeric prediction for var, or None (null / missing)."""
    v = row.get(f"{var}_pred")
    if v is None or pd.isna(v) or str(v).strip() == "":
        return None
    return float(v)


def load_model_rows(model, split, num_ctx=NUM_CTX):
    """Latest row per note_id (run_v5_multimodel keeps every attempt). Returns {note_id: row dict}."""
    f = result_path(model, split, num_ctx)
    if not f.exists():
        raise SystemExit(f"Missing v5 result file for model {model} (split {split}). Run the v5 inference first.")
    df = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    return {str(r["note_id"]): r for r in df.to_dict("records")}


def predicted_values(models_rows, nid, var):
    """Sorted distinct valid predictions for (note, variable) across models (error rows and nulls skipped)."""
    vals = set()
    for rows in models_rows.values():
        row = rows.get(nid)
        if row is None or row_error(row):
            continue
        p = pred_of(row, var)
        if p is not None:
            vals.add(p)
    return sorted(vals)


def label_pairs(cohort, models_rows):
    """One record per (note_id, variable) of the cohort split.

    Labels: eval_v5.classify / ground_type with mode tight and PRIMARY_TOL.
      - GT missing -> "NO_GT" for every model (checked first, before error handling).
      - Missing row or error row -> label None, prediction None (excluded from labels).
    Returns list of dict: note_id, variable, gt, gt_present, ground_type, labels {model: str|None},
    preds {model: float|None}.
    """
    tol = E.PRIMARY_TOL
    recs = []
    for r in cohort.to_dict("records"):
        nid = str(r["note_id"])
        text = r["note_text"]
        for var in E.ALL_VARS:
            gt = r[var]
            gt_present = not pd.isna(gt)
            ctxs = E.get_contexts(text, var, "tight")
            vals = E.numbers_in(ctxs)
            gtype = E.ground_type(gt, ctxs, vals, tol)
            labels, preds = {}, {}
            for model, rows in models_rows.items():
                if not gt_present:
                    labels[model] = "NO_GT"
                    preds[model] = None
                    continue
                row = rows.get(nid)
                if row is None or row_error(row):
                    labels[model] = None
                    preds[model] = None
                    continue
                p = pred_of(row, var)
                preds[model] = p
                labels[model] = E.classify(gt, p, vals, tol)
            recs.append({"note_id": nid, "variable": var, "gt": gt, "gt_present": gt_present,
                         "ground_type": gtype, "labels": labels, "preds": preds})
    return recs


def build_pools(recs, exclude=frozenset()):
    """-> (sorted pool T keys, sorted pool S keys); keys are (note_id, variable)."""
    pool_t, pool_s = [], []
    for rec in recs:
        if rec["note_id"] in exclude:
            continue
        key = (rec["note_id"], rec["variable"])
        has_pred = any(p is not None for p in rec["preds"].values())
        if rec["gt_present"] and any(lab == "TEMPORAL_ERROR" for lab in rec["labels"].values()):
            pool_t.append(key)
        if rec["ground_type"] == "STALE" and has_pred:
            pool_s.append(key)
    return sorted(pool_t), sorted(pool_s)


def draw(pool_t, pool_s, n_t, n_s, seed=DEFAULT_SEED):
    """Simple random sample within each stratum (one generator, T first). Returns output rows."""
    for name, pool, n in ((STRATUM_T, pool_t, n_t), (STRATUM_S, pool_s, n_s)):
        if n < 1 or n > len(pool):
            raise ValueError(f"stratum {name}: need 1 <= n <= pool size ({len(pool)}), got n={n}")
    rng = random.Random(seed)
    drawn_t = sorted(rng.sample(pool_t, n_t))
    drawn_s = sorted(rng.sample(pool_s, n_s))
    rows = []
    for stratum, pool, drawn in ((STRATUM_T, pool_t, drawn_t), (STRATUM_S, pool_s, drawn_s)):
        size = len(pool)
        for nid, var in drawn:
            rows.append({"note_id": nid, "variable": var, "stratum": stratum, "stratum_size": size,
                         "inclusion_prob": len(drawn) / size})
    return rows


def read_ids(path: Path):
    ids = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                ids.append(s)
    return ids


def write_rows(path: Path, rows):
    if path.exists():
        raise SystemExit(f"{path.name} already exists; not overwritten.")
    try:
        with open(path, "x", newline="", encoding="utf-8") as fh:
            pd.DataFrame(rows, columns=FIELDS).to_csv(fh, index=False)
    except FileExistsError:
        raise SystemExit(f"{path.name} already exists; not overwritten.")


def main(argv=None, data_dir=None):
    ap = argparse.ArgumentParser(description="Layer B enriched post-evaluation sample (stratified SRS, seed fixed).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--exclude-ids", default=None, help="text file, one note_id per line (relative: data dir)")
    ap.add_argument("--n-temporal", type=int, default=DEFAULT_N_TEMPORAL)
    ap.add_argument("--n-stale", type=int, default=DEFAULT_N_STALE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args(argv)
    bind(data_dir)

    if a.split == HELDOUT and not a.allow_heldout:
        sys.exit("G6: test_heldout is blocked. Freeze v5 first, then add --allow-heldout.")
    out = enriched_path(a.split)
    if out.exists():
        sys.exit(f"{out.name} already exists; not overwritten.")

    exclude = set()
    if a.exclude_ids:
        p = Path(a.exclude_ids).expanduser()
        if not p.is_absolute():
            p = DATA_DIR / p
        exclude = set(read_ids(p))

    cohort = E.load(a.split, a.allow_heldout)
    models_rows = {m: load_model_rows(m, a.split, a.num_ctx) for m in a.models}
    recs = label_pairs(cohort, models_rows)
    n_excl = len(exclude & set(cohort["note_id"].astype(str)))
    pool_t, pool_s = build_pools(recs, frozenset(exclude))

    print(f"split={a.split} notes={len(cohort)} models={len(a.models)} "
          f"excluded note_ids in split (from --exclude-ids)={n_excl}")
    print(f"stratum T (TEMPORAL_ERROR): size={len(pool_t)}")
    print(f"stratum S (STALE): size={len(pool_s)}")
    try:
        rows = draw(pool_t, pool_s, a.n_temporal, a.n_stale, a.seed)
    except ValueError as e:
        sys.exit(str(e))
    print(f"drawn: T={a.n_temporal} S={a.n_stale} (seed {a.seed})")
    write_rows(out, rows)
    print(f"written: {out.name} ({len(rows)} rows)")
    return rows


if __name__ == "__main__":
    main()
