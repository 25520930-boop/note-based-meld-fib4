#!/usr/bin/env python3
"""MA TRAN NHAM LAN theo tier (MELD 3.0, FIB-4), RECALL tung tier (dac biet nhom NANG), balanced accuracy, Cohen's kappa.
Script moi (2026-10-20), MO TA post-hoc; chi import score_impact_v5 / score_impact_v5_1 (dong bang, khong sua).

Nhom: MELD <=14 / 15-24 / >=25; FIB-4 <1.30 / 1.30-2.67 / >2.67 (nguong chinh). Nhom 2 = NANG.
Mau so = moi note co diem oracle (GT tinh duoc). Hai cach doc:
  ITS (intention-to-score): note model KHONG tinh duoc diem = cot 'NC' (khong tinh duoc) = KHONG dung tier.
      recall_ITS(tier k) = so note GT tier k ma model ra dung tier k / so note GT tier k.
  CHI TREN NOTE TINH DUOC: recall tung tier, balanced accuracy (trung binh recall 3 tier), Cohen's kappa (3 lop, khong trong so).
In phan bo tier cua GT (de thay lech lop). CI 95% = bootstrap theo note (B=2000, seed 20261020) cho recall_ITS nhom nang va kappa.
Dieu kien: pure (chinh) va hybrid (INR / tieu cau tu GT; ablation). Dau ra chi so dem / ti le; khong in note_id.

Chay: MELD_DATA_DIR=<dir> python3 scripts/tier_confusion.py --split test_heldout --allow-heldout --models <6 model>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)
import score_impact_v5_1 as V1  # noqa: E402  (dong bang, chi import)

NAMES = {"meld": ("MELD 3.0", ["<=14", "15-24", ">=25"]), "fib4": ("FIB-4", ["<1.30", "1.30-2.67", ">2.67"])}
SMALL = "qwen3:1.7b"


def confusion(to, tp, oracle_ok, ok):
    """3x4: hang = GT tier 0/1/2 (note co oracle), cot = pred tier 0/1/2 + NC (khong tinh duoc)."""
    M = np.zeros((3, 4), dtype=int)
    for g, p, oo, k in zip(to, tp, oracle_ok, ok):
        if not oo:
            continue
        M[int(g), int(p) if k else 3] += 1
    return M


def kappa(M3):
    """Cohen's kappa (khong trong so) tu ma tran 3x3 (chi note tinh duoc)."""
    n = M3.sum()
    if n == 0:
        return math.nan
    po = np.trace(M3) / n
    pe = float((M3.sum(1) * M3.sum(0)).sum()) / n ** 2
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def metrics(M):
    rows = M.sum(1)
    M3 = M[:, :3]
    comp = M3.sum(1)
    rec_its = [M[k, k] / rows[k] if rows[k] else math.nan for k in range(3)]
    rec_c = [M3[k, k] / comp[k] if comp[k] else math.nan for k in range(3)]
    vals = [r for r in rec_c if not math.isnan(r)]
    return {"n_gt": int(rows.sum()), "gt_dist": rows.tolist(), "n_comp": int(M3.sum()),
            "its_acc": float(np.trace(M3) / rows.sum()) if rows.sum() else math.nan,
            "rec_its": rec_its, "rec_comp": rec_c, "bal_acc": float(np.mean(vals)) if vals else math.nan,
            "kappa": kappa(M3)}


def boot(f, idx):
    """CI cho recall_ITS nhom nang va kappa (tren note tinh duoc), resample note."""
    sev, kap = [], []
    for row in idx:
        M = confusion(f["to"][row], f["tp"][row], f["oracle_ok"][row], f["ok"][row])
        m = metrics(M)
        if not math.isnan(m["rec_its"][2]):
            sev.append(m["rec_its"][2])
        if not math.isnan(m["kappa"]):
            kap.append(m["kappa"])
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (math.nan, math.nan)  # noqa: E731
    return q(sev), q(kap)


def p(x):
    return "  n/a" if math.isnan(x) else f"{100 * x:5.1f}"


def report(frames, B, seed, out=print):
    models = [m for m in frames if m != SMALL] + [m for m in frames if m == SMALL]
    first = next(iter(frames.values()))
    n_notes = len(first["meld"]["pure"]["to"])
    idx = np.random.default_rng(seed).integers(0, n_notes, size=(B, n_notes))
    for score in ("meld", "fib4"):
        title, labs = NAMES[score]
        to0 = first[score]["pure"]["to"]
        oo0 = first[score]["pure"]["oracle_ok"]
        dist = [int(((to0 == k) & oo0).sum()) for k in range(3)]
        out(f"\n===== {title} =====  GT tier distribution (notes with oracle score): "
            + ", ".join(f"{labs[k]}: {dist[k]}" for k in range(3)) + f"  (N={sum(dist)}; tier 2 = SEVERE)")
        for cond in ("pure", "hybrid"):
            out(f"\n-- condition={cond}{' (PRIMARY)' if cond == 'pure' else ' (ablation: INR/platelet from structured data)'} --")
            out(f"{'model':<14}{'N_gt':>5}{'N_comp':>7}{'ITS_acc':>8}  {'recall_ITS t0/t1/t2 (t2 95% CI)':<36}"
                f"{'recall_comp t0/t1/t2':<22}{'bal_acc':>8}  {'kappa (95% CI)':<20}")
            for m in models:
                if m == SMALL and len(models) > 1:
                    out("-- smallest model, reported separately --")
                f = frames[m][score][cond]
                M = confusion(f["to"], f["tp"], f["oracle_ok"], f["ok"])
                r = metrics(M)
                (s_lo, s_hi), (k_lo, k_hi) = boot(f, idx)
                its = "/".join(p(x) for x in r["rec_its"]) + f" [{p(s_lo)},{p(s_hi)}]"
                comp = "/".join(p(x) for x in r["rec_comp"])
                kap = "  n/a" if math.isnan(r["kappa"]) else f"{r['kappa']:.3f} [{k_lo:.3f}, {k_hi:.3f}]"
                out(f"{m:<14}{r['n_gt']:>5}{r['n_comp']:>7}{p(r['its_acc']):>8}  {its:<36}{comp:<22}{p(r['bal_acc']):>8}  {kap:<20}")
            out("   confusion (rows = GT tier 0/1/2, cols = pred tier 0/1/2/NC=not computable), per model:")
            for m in models:
                f = frames[m][score][cond]
                M = confusion(f["to"], f["tp"], f["oracle_ok"], f["ok"])
                out(f"   {m:<14} " + " | ".join(" ".join(f"{v:>3d}" for v in M[k]) for k in range(3)))
    out("\nITS_acc = share of all oracle-computable notes whose tier the model reproduced (not computable = wrong).")
    out("recall_ITS t2 = sensitivity for the SEVERE tier counting not-computable as a miss. bal_acc and kappa use computable notes only.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tier confusion matrices, per-tier recall (severe), balanced accuracy, kappa (descriptive).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Them --allow-heldout (chi mo ta).")
    cohort = S.load(a.split, a.allow_heldout)
    V1.guard_cohort(cohort)
    with contextlib.redirect_stdout(io.StringIO()):
        frames, _ = V1.collect(cohort, a.split, a.num_ctx, a.models)
    if not frames:
        sys.exit("Khong co file du doan nao cho cac model da cho.")
    print(f"split={a.split} N={len(cohort)} models={len(frames)} B={a.B} seed={a.seed} (descriptive, post-hoc)")
    report(frames, a.B, a.seed)
    return frames


if __name__ == "__main__":
    main()
