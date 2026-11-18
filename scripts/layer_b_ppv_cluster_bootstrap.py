#!/usr/bin/env python3
"""Bootstrap THEO CAP (cluster) cho PPV cua nhan TEMPORAL_ERROR (Layer B phan xu). Script moi, khong sua file nao khac.

Van de: layer_b_adjudication_summary.py tinh Wilson CI voi n_eff = so NHAN (87), nhung cac nhan den tu it cap hon (40) va
nhieu model chia chung mot gia tri => nhan khong doc lap => CI lac quan. Script nay lay mau lai CAP (don vi doc lap).

Phuong phap (neu ro, khong tinh chinh):
  - Don vi lay mau = cap note x bien cua tang T da phan xu (ca hai buoc da luu), sau khi ap dung file sua co vet
    (cung quy tac voi layer_b_adjudication_summary.py: ban da sua la phan tich chinh).
  - Moi cap co danh sach (model, y) cac nhan TEMPORAL_ERROR cua cap do; y = 1 neu nguon da phan xu = "earlier".
  - Moi lan lap b = 1..B: rut n cap CO HOAN LAI (numpy default_rng(seed).integers(0, n, size=(B, n)));
    thong ke = sum(w*y)/sum(w) tren cac nhan cua cac cap duoc rut (w = 1/pi cua cap; trong tang T pi hang so nen w deu).
  - Thong ke: (i) GOP 6 model; (ii) GOP bo qwen3:1.7b; (iii) tung model. Khi lan lap khong co nhan nao cho thong ke
    do (vd model chi co vai nhan) thi lan lap do bi BO va dem lai (bao cao so lan bi bo).
  - CI = phan vi 2,5% va 97,5% (percentile) cua B gia tri. B=2000, seed co dinh 20261015 (co the doi bang tham so, nhung khong tinh chinh).
Dau ra chi la so tong hop. Khong in note_id, note, gia tri. G6: --split test_heldout can --allow-heldout.

Chay:  MELD_DATA_DIR=<dir> python3 scripts/layer_b_ppv_cluster_bootstrap.py --models <6 model> --split test_heldout --allow-heldout
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only)
import sample_layer_b_enriched as SE  # noqa: E402
import adjudicate_layer_b as ADJ  # noqa: E402
import layer_b_adjudication_summary as SUM  # noqa: E402

B_DEFAULT = 2000
SEED_DEFAULT = 20261015
EXCL_MODEL = "qwen3:1.7b"
LATEST = "latest"  # source code: predicted value is the latest value in the note (secondary statistic, added 2026-10-15)


def pair_records(split, models, num_ctx=SE.NUM_CTX, allow_heldout=False, enriched=None, adj_file=None):
    """-> (records, n_pending). records: list of {"w": float, "items": [(model, y), ...]} for completed stratum-T pairs
    with >= 1 TEMPORAL_ERROR label. Same selection as layer_b_adjudication_summary.compute (corrections applied)."""
    if split == SUM.HELDOUT and not allow_heldout:
        sys.exit("G6: test_heldout is blocked. Freeze v5 first, then add --allow-heldout.")
    D = SUM.DATA_DIR
    enr_path = Path(enriched) if enriched else SE.enriched_path(split)
    if not enr_path.is_absolute():
        enr_path = D / enr_path
    adj_path = Path(adj_file) if adj_file else D / ADJ.ADJ_FILE
    if not adj_path.is_absolute():
        adj_path = D / adj_path
    cohort = E.load(split, allow_heldout)
    models_rows = {m: SE.load_model_rows(m, split, num_ctx) for m in models}
    rec_of = {(r["note_id"], r["variable"]): r for r in SE.label_pairs(cohort, models_rows)}
    enr = pd.read_csv(enr_path, dtype={"note_id": str, "variable": str, "stratum": str})
    t_rows = enr[enr["stratum"] == SE.STRATUM_T]
    store = ADJ.AdjStore(adj_path, corrections=D / ADJ.CORR_FILE)
    records, pending = [], 0
    for nid, var, prob in zip(t_rows["note_id"], t_rows["variable"], t_rows["inclusion_prob"]):
        rec = rec_of.get((str(nid), str(var)))
        if rec is None:
            continue
        pvals = sorted({v for v in rec["preds"].values() if v is not None})
        keys = [repr(v) for v in pvals]
        if not pvals or not store.stage2_saved(str(nid), str(var), keys):
            pending += 1
            continue
        items, items_latest = [], []
        for model, lab in rec["labels"].items():
            if lab != "TEMPORAL_ERROR":
                continue
            src = store.record(str(nid), str(var))[repr(rec["preds"][model])]["source"]
            items.append((model, 1 if src == SUM.EARLIER else 0))
            items_latest.append((model, 1 if src == LATEST else 0))
        if items:
            records.append({"w": 1.0 / float(prob), "items": items, "items_latest": items_latest})
    return records, pending


def _stat_arrays(records, keep, field="items"):
    """Per-pair weighted sums for the statistic restricted by keep(model): arrays (sw, swy) of length n_pairs."""
    sw = np.zeros(len(records))
    swy = np.zeros(len(records))
    for i, r in enumerate(records):
        for m, y in r[field]:
            if keep(m):
                sw[i] += r["w"]
                swy[i] += r["w"] * y
    return sw, swy


def cluster_bootstrap(records, keep, B=B_DEFAULT, seed=SEED_DEFAULT, field="items"):
    """Cluster (pair) bootstrap of sum(w*y)/sum(w). Convention: idx = default_rng(seed).integers(0, n, size=(B, n)).
    Returns dict(point, lo, hi, labels, pairs_with_labels, dropped)."""
    n = len(records)
    sw, swy = _stat_arrays(records, keep, field)
    labels = sum(1 for r in records for m, _ in r[field] if keep(m))
    out = {"labels": labels, "pairs_with_labels": int((sw > 0).sum()), "dropped": 0,
           "point": math.nan, "lo": math.nan, "hi": math.nan}
    if sw.sum() == 0:
        out["dropped"] = B
        return out
    out["point"] = float(swy.sum() / sw.sum())
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    den = sw[idx].sum(axis=1)
    num = swy[idx].sum(axis=1)
    ok = den > 0
    out["dropped"] = int((~ok).sum())
    vals = num[ok] / den[ok]
    out["lo"], out["hi"] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals.size else (math.nan, math.nan)
    return out


def fmt(name, r, wil=None):
    pt = "   -  " if math.isnan(r["point"]) else f"{100 * r['point']:5.1f}%"
    ci = "-" if math.isnan(r["lo"]) else f"[{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]"
    return f"{name:<16}{r['labels']:>7}{r['pairs_with_labels']:>7}  {pt:>7}  {ci:>16}  {r['dropped']:>7}"


def main(argv=None, data_dir=None):
    ap = argparse.ArgumentParser(description="Cluster (pair) bootstrap for PPV of TEMPORAL_ERROR (Layer B).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=SE.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--enriched", default=None)
    ap.add_argument("--adjudication", default=None)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args(argv)
    SUM.bind(data_dir)
    records, pending = pair_records(a.split, a.models, a.num_ctx, a.allow_heldout, a.enriched, a.adjudication)
    print(f"Cluster bootstrap by PAIR of PPV(TEMPORAL_ERROR), split={a.split}")
    print(f"pairs with >=1 adjudicated TEMPORAL_ERROR label (resampled units): {len(records)}; pending (not used): {pending}")
    print(f"B={a.B}, seed={a.seed}; CI = percentile 2.5/97.5; resample = draw {len(records)} pairs with replacement")
    print("PPV = adjudicated 'earlier value in note' / TEMPORAL_ERROR labels (ratio of weighted sums; corrections applied)")
    print(f"{'statistic':<16}{'labels':>7}{'pairs':>7}  {'PPV':>7}  {'95% pair-boot':>16}  {'dropped':>7}")
    print(fmt("pooled (all)", cluster_bootstrap(records, lambda m: True, a.B, a.seed)))
    if EXCL_MODEL in a.models:
        print(fmt(f"excl {EXCL_MODEL}", cluster_bootstrap(records, lambda m: m != EXCL_MODEL, a.B, a.seed)))
    for m in a.models:
        print(fmt(m, cluster_bootstrap(records, lambda x, m=m: x == m, a.B, a.seed)))
    print("\nSECONDARY: share of TEMPORAL_ERROR labels whose predicted value the adjudicator judged to be the LATEST value in the note "
          "(source code 'latest'); same resamples")
    print(f"{'statistic':<16}{'labels':>7}{'pairs':>7}  {'share':>7}  {'95% pair-boot':>16}  {'dropped':>7}")
    print(fmt("pooled (all)", cluster_bootstrap(records, lambda m: True, a.B, a.seed, "items_latest")))
    if EXCL_MODEL in a.models:
        print(fmt(f"excl {EXCL_MODEL}", cluster_bootstrap(records, lambda m: m != EXCL_MODEL, a.B, a.seed, "items_latest")))
    for m in a.models:
        print(fmt(m, cluster_bootstrap(records, lambda x, m=m: x == m, a.B, a.seed, "items_latest")))
    print("pairs = pairs contributing >=1 label to the statistic; dropped = resamples with no label for the statistic (not used)")
    return records


if __name__ == "__main__":
    main()
