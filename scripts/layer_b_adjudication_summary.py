#!/usr/bin/env python3
"""PPV of the automatic TEMPORAL_ERROR label from the Layer B stage-2 adjudication. New file.

Target: among model TEMPORAL_ERROR labels in stratum T of the enriched sample, the share whose predicted
value was adjudicated as "earlier value in note (different time point)" (source code: earlier).

Population and estimator (stated, not tuned):
  - Pool N_T = note x variable pairs (GT present) with >= 1 TEMPORAL_ERROR label (see sample_layer_b_enriched.py).
    Simple random sample of n_T pairs; inclusion probability pi = n_T / N_T (column inclusion_prob).
  - Unit = (pair, model) TEMPORAL_ERROR label of a drawn pair. y = 1 if the adjudicated source is "earlier".
    Distinct predicted values are adjudicated once per pair, so models that predict the same value share y.
  - Weight w = 1 / pi per label. Estimate: PPV_hat = sum(w*y) / sum(w)  (ratio form of the
    Horvitz-Thompson estimator). Within stratum T, pi is constant, so this equals the simple proportion of
    labels among drawn pairs; the weights are kept so the estimator stays correct if pi ever varies.
  - CI: Wilson 95% with n_eff = (sum w)^2 / sum(w^2). Labels from the same pair are NOT independent
    (shared value across models), so this CI is optimistic; the number of distinct pairs is printed.
  - Only pairs with BOTH steps saved for every distinct predicted value are used. Pending pairs are
    counted and reported, not imputed.
  - Stratum S (STALE) is not used for PPV: its population (stale-GT pairs) is disjoint from T.

Per variable and pooled. Aggregate output only (counts, %, CI); no note_id, note text or values.
G6: --split test_heldout requires --allow-heldout.

Launch (replace the placeholders; <DATA_DIR> holds the cohort, v5 results, enriched and adjudication files):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/layer_b_adjudication_summary.py --models <MODEL_1> <MODEL_2> --split <SPLIT> [--allow-heldout]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only)
import sample_layer_b_enriched as SE  # noqa: E402  (new file: label_pairs, result loading)
import adjudicate_layer_b as ADJ  # noqa: E402  (new file: AdjStore)

WORKSPACE = SCRIPTS.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
HELDOUT = "test_heldout"
Z = 1.96
EARLIER = "earlier"
EXCL_MODEL = "qwen3:1.7b"


def bind(data_dir=None):
    global DATA_DIR
    if data_dir is not None:
        DATA_DIR = Path(data_dir)
    E.DATA_DIR = DATA_DIR
    SE.bind(DATA_DIR)
    ADJ.bind(DATA_DIR)


def wilson(p, n, z=Z):
    """Wilson score interval for proportion p with (possibly fractional) sample size n."""
    if n is None or n <= 0 or p is None or (isinstance(p, float) and math.isnan(p)):
        return math.nan, math.nan
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


def ht_ratio(items):
    """items: list of (w, y). Returns dict with PPV = sum(w*y)/sum(w), n_eff, Wilson CI, counts."""
    sw = sum(w for w, _ in items)
    swy = sum(w * y for w, y in items)
    sw2 = sum(w * w for w, _ in items)
    n = len(items)
    if sw == 0:
        return {"labels": n, "earlier": 0, "ppv": math.nan, "lo": math.nan, "hi": math.nan, "n_eff": 0.0}
    p = swy / sw
    n_eff = sw * sw / sw2
    lo, hi = wilson(p, n_eff)
    return {"labels": n, "earlier": int(sum(y for _, y in items)), "ppv": p, "lo": lo, "hi": hi, "n_eff": n_eff}


def pct(x):
    return "   -   " if (x is None or math.isnan(x)) else f"{100 * x:5.1f}%"


def compute(split, models, num_ctx=SE.NUM_CTX, allow_heldout=False, enriched=None, adj_file=None, corrections=True):
    """Returns dict: {"per_var": {var: ht}, "pooled": ht, "pending_pairs", "completed_pairs", "sources": Counter,
    "distinct_pairs": int}."""
    if split == HELDOUT and not allow_heldout:
        sys.exit("G6: test_heldout is blocked. Freeze v5 first, then add --allow-heldout.")
    enr_path = Path(enriched) if enriched else SE.enriched_path(split)
    if not enr_path.is_absolute():
        enr_path = DATA_DIR / enr_path
    if not enr_path.exists():
        sys.exit(f"Missing enriched file {enr_path.name}.")
    adj_path = Path(adj_file) if adj_file else DATA_DIR / ADJ.ADJ_FILE
    if not adj_path.is_absolute():
        adj_path = DATA_DIR / adj_path
    if not adj_path.exists():
        sys.exit(f"Missing adjudication file {adj_path.name}; run scripts/adjudicate_layer_b.py first.")

    cohort = E.load(split, allow_heldout)
    models_rows = {m: SE.load_model_rows(m, split, num_ctx) for m in models}
    recs = SE.label_pairs(cohort, models_rows)
    rec_of = {(r["note_id"], r["variable"]): r for r in recs}

    enr = pd.read_csv(enr_path, dtype={"note_id": str, "variable": str, "stratum": str})
    t_rows = enr[enr["stratum"] == SE.STRATUM_T]
    corr_path = DATA_DIR / ADJ.CORR_FILE
    store = ADJ.AdjStore(adj_path, corrections=corr_path if corrections else None)

    per_var = defaultdict(list)
    per_model = defaultdict(list)
    pooled = []
    sources = Counter()
    pending = completed = missing_rec = 0
    distinct = set()
    for nid, var, prob in zip(t_rows["note_id"], t_rows["variable"], t_rows["inclusion_prob"]):
        rec = rec_of.get((str(nid), str(var)))
        if rec is None:
            missing_rec += 1
            continue
        pvals = sorted({v for v in rec["preds"].values() if v is not None})
        keys = [repr(v) for v in pvals]
        if not pvals or not store.stage2_saved(str(nid), str(var), keys):
            pending += 1
            continue
        completed += 1
        w = 1.0 / float(prob)
        for model, lab in rec["labels"].items():
            if lab != "TEMPORAL_ERROR":
                continue
            src = store.record(str(nid), str(var))[repr(rec["preds"][model])]["source"]
            sources[src] += 1
            y = 1 if src == EARLIER else 0
            per_var[str(var)].append((w, y))
            per_model[model].append((w, y))
            pooled.append((w, y))
            distinct.add((str(nid), str(var)))

    res = {"per_var": {}, "pooled": ht_ratio(pooled), "pending_pairs": pending,
           "completed_pairs": completed, "sources": sources, "distinct_pairs": len(distinct),
           "missing_record": missing_rec,
           # corrections (separate append-only file); None when not applied
           "corrections": ({"rows_applied": store.n_corrections, "rows_skipped": store.n_corrections_skipped,
                            "pairs_corrected": len(store.corrected_pairs)} if corrections else None),
           # PPV theo tung model (don vi = (cap, model); model khac nhau co the dung chung mot gia tri -> chung y)
           "per_model": {m: ht_ratio(per_model[m]) for m in models},
           # gop bo qwen3:1.7b (chi tinh nhan cua cac model con lai tren cung cac cap da rut)
           "pooled_excl_1_7b": ht_ratio([x for m, items in per_model.items() if m != EXCL_MODEL for x in items])
           if EXCL_MODEL in models else None}
    for var in E.ALL_VARS:
        if var in per_var:
            res["per_var"][var] = ht_ratio(per_var[var])
    return res


def main(argv=None, data_dir=None):
    ap = argparse.ArgumentParser(description="PPV of TEMPORAL_ERROR from Layer B stage-2 adjudication.")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=SE.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--enriched", default=None)
    ap.add_argument("--adjudication", default=None)
    ap.add_argument("--no-corrections", action="store_true",
                    help="use the ORIGINAL adjudication only (default: apply layer_b_adjudication_corrections.csv)")
    a = ap.parse_args(argv)
    bind(data_dir)
    res = compute(a.split, a.models, a.num_ctx, a.allow_heldout, a.enriched, a.adjudication,
                  corrections=not a.no_corrections)

    print(f"Stratum T (TEMPORAL_ERROR) of the enriched sample, split={a.split}")
    print(f"pairs with both steps saved: {res['completed_pairs']}; pending (not used): {res['pending_pairs']}; "
          f"pairs not found in cohort/results: {res['missing_record']}")
    c = res["corrections"]
    if c is None:
        print("corrections: NOT applied (--no-corrections); original adjudication only")
    else:
        print(f"corrections applied (primary analysis uses corrected values): rows={c['rows_applied']}, "
              f"pairs corrected={c['pairs_corrected']}, rows skipped (old value mismatch)={c['rows_skipped']}")
        if c["rows_applied"]:
            o = compute(a.split, a.models, a.num_ctx, a.allow_heldout, a.enriched, a.adjudication, corrections=False)
            print(f"  for transparency, ORIGINAL (uncorrected) pooled: labels={o['pooled']['labels']}, "
                  f"earlier={o['pooled']['earlier']}, PPV={pct(o['pooled']['ppv']).strip()}; corrected pooled: "
                  f"labels={res['pooled']['labels']}, earlier={res['pooled']['earlier']}, PPV={pct(res['pooled']['ppv']).strip()}")
    print("PPV = adjudicated 'earlier value in note' / TEMPORAL_ERROR labels (Horvitz-Thompson ratio, Wilson 95%)")
    print(f"{'var':<11}{'labels':>7}{'earlier':>9}  {'PPV':>7}  {'95% Wilson':>18}  {'n_eff':>6}")
    def row_text(name, r):
        ci = f"[{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]" if r["labels"] else "-"
        return f"{name:<11}{r['labels']:>7}{r['earlier']:>9}  {pct(r['ppv']):>7}  {ci:>18}  {r['n_eff']:>6.1f}"

    for var, r in res["per_var"].items():
        print(row_text(var, r))
    P = res["pooled"]
    if P["labels"]:
        print(row_text("POOLED", P))
    else:
        print("POOLED: no adjudicated TEMPORAL_ERROR labels yet")
    print("PPV by model (unit = (pair, model) TEMPORAL_ERROR label; models can share a predicted value, hence share y; "
          "the sample was drawn from pairs flagged by >=1 of the sampling models, so this is a subpopulation SRS with smaller n)")
    print(f"{'model':<14}{'labels':>7}{'earlier':>9}  {'PPV':>7}  {'95% Wilson':>18}  {'n_eff':>6}")
    for m, r in res["per_model"].items():
        print(row_text(m, r))
    if res["pooled_excl_1_7b"] is not None:
        print(row_text(f"excl {EXCL_MODEL}", res["pooled_excl_1_7b"]))
    print(f"distinct pairs with adjudicated TEMPORAL_ERROR labels: {res['distinct_pairs']}")
    print("source codes among these labels: " + ", ".join(f"{k}={v}" for k, v in sorted(res["sources"].items())))
    return res


if __name__ == "__main__":
    main()
