#!/usr/bin/env python3
"""Kiem dinh XAC NHAN muc diem (analysis_plan.md §11 Q5) - chot truoc khi xem held-out.

Moi diem (MELD 3.0, FIB-4) dung MOT kiem dinh: model lon nhat (--model, mac dinh qwen3:14b), dieu kien pure
(note-only), sign test nhi thuc hai phia tren so ca over vs under tier. Holm m = 2. Moi sign test khac la mo ta.
Dung ham cua score_impact_v5.py (dong bang). Chi so tong hop.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/confirm_scores_v5.py --split test_heldout --allow-heldout
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    cohort = S.load(a.split, a.allow_heldout)
    f = S.DATA_DIR / f"v5_{a.model.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
    if not f.exists():
        sys.exit(f"Thieu file ket qua cho {a.model}")
    pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    df = S.scores(cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run")))
    if any(c.endswith("_run") for c in df.columns):
        sys.exit("Ghep bang tao cot trung ten (_run).")
    res = []
    for score, tierf in (("MELD", S.meld_tier), ("FIB4", S.fib4_tier)):
        gt, pr = df[f"{score.lower()}_oracle"], df[f"{score.lower()}_pure"]
        r = S.compare(gt, pr, gt.map(tierf), pr.map(tierf))
        res.append((score, r))
    ps = [r["p_sign"] if r["N"] and r["over"] + r["under"] else 1.0 for _, r in res]
    adj = multipletests(ps, method="holm")[1]
    print(f"Kiem dinh xac nhan muc diem: model={a.model}, dieu kien pure, split={a.split}, Holm m=2")
    for (score, r), p, pa in zip(res, ps, adj):
        if not r["N"]:
            print(f"  {score}: khong co ca tinh duoc")
            continue
        verdict = ("LECH LEN (over)" if r["over"] > r["under"] else "LECH XUONG (under)") if pa < 0.05 else "KHONG CO BANG CHUNG LECH"
        print(f"  {score}: N={r['N']}/{r['N_gt']}  over/under={r['over']}/{r['under']}  p={p:.3g}  p_holm={pa:.3g}  => {verdict}")


if __name__ == "__main__":
    main()
