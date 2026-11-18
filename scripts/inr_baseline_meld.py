#!/usr/bin/env python3
"""Baseline KHONG dung oracle cho MELD 3.0 (phan bien ngoai M1, 2026-10-23). KHAM PHA, POST HOC; chua dang ky truoc.

Cau hoi: neu pipeline khong co INR cau truc, gan INR 'binh thuong' thi giu tier MELD duoc bao nhieu?
Dieu kien (cung model, cung 480 note, intention-to-score: mau so = moi note co diem oracle; khong tinh duoc = khong giu tier):
  pure        : 5 lab tu LLM (nhu score_impact_v5, PRIMARY)
  inr_impute1 : INR tu LLM neu co, neu null thi gan 1.0 (cac lab khac tu LLM)
  inr_fixed1  : INR luon = 1.0 (bo qua INR cua LLM)
  hybrid      : INR oracle (ablation da co, de doi chieu)
In: so note tinh duoc, giu tier ITS n/N + Wilson CI, recall tier >=25, over/under (mo ta). Chi so tong hop; khong in note_id/gia tri.
Chi import file dong bang (score_impact_v5, meld_calculator) va score_impact_v5_1 (merge an toan); khong sua chung.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/inr_baseline_meld.py --split test_heldout --allow-heldout
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)
import score_impact_v5_1 as S1  # noqa: E402  (dong bang, chi import)
from meld_calculator import calculate_meld_3_0  # noqa: E402  (dong bang)

MODELS = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b"]
CONDS = ("pure", "inr_impute1", "inr_fixed1", "hybrid")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


def inr_value(r, cond):
    if cond == "hybrid":
        return r["inr"]
    if cond == "inr_fixed1":
        return 1.0
    v = r["inr_pred"]
    if cond == "inr_impute1" and (v is None or (isinstance(v, float) and math.isnan(v))):
        return 1.0
    return v


def meld_cond(df, cond):
    out = []
    for _, r in df.iterrows():
        vals = {v: (inr_value(r, cond) if v == "inr" else r[f"{v}_pred"]) for v in S.MELD_VARS}
        out.append(calculate_meld_3_0(*(vals[v] for v in S.MELD_VARS), is_female=r["is_female"]))
    return np.array(out, dtype=float)


def summarise(oracle, pred):
    to = np.array([S.meld_tier(x) for x in oracle], dtype=float)
    tp = np.array([S.meld_tier(x) for x in pred], dtype=float)
    has_o = ~np.isnan(oracle)
    n_o = int(has_o.sum())
    comp = has_o & ~np.isnan(pred)
    kept = comp & (tp == to)
    hi = has_o & (to == 2)
    d = (tp - to)[comp]
    return {"n_o": n_o, "comp": int(comp.sum()), "kept": int(kept.sum()), "n_hi": int(hi.sum()),
            "hi_kept": int((hi & kept).sum()), "over": int((d > 0).sum()), "under": int((d < 0).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan; them --allow-heldout.")
    cohort = S.load(a.split, a.allow_heldout)
    S1.guard_cohort(cohort)
    print(f"split={a.split} N={len(cohort)} (BASELINE INR KHONG ORACLE; KHAM PHA, POST HOC; MELD 3.0 tier <=14/15-24/>=25; ITS)")
    for m in a.models:
        f = S.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        df = S1.merge_pred(cohort, f)
        oracle = np.array(S.scores(df)["meld_oracle"], dtype=float)
        print(f"--- {m} ---")
        for cond in CONDS:
            r = summarise(oracle, meld_cond(df, cond))
            lo, hi = wilson(r["kept"], r["n_o"])
            print(f"  {cond:<12} tinh_duoc={r['comp']}/{r['n_o']}  giu_tier_ITS={r['kept']}/{r['n_o']} "
                  f"({100 * r['kept'] / r['n_o']:.1f}% [{lo:.1f}, {hi:.1f}])  recall_>=25={r['hi_kept']}/{r['n_hi']}  "
                  f"over/under={r['over']}/{r['under']}")


if __name__ == "__main__":
    main()
