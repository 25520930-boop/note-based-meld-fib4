#!/usr/bin/env python3
"""Hieu (fresh - goc) cho R1-R4 theo outputs/PREREG_fresh_test.md §4-5 (script MOI 2026-11-16, viet SAU khi
PREREG dong bang va SAU khi da thay so diem; chi tinh dung quy tac §5, khong doi bien/quy tac).

  R1 grounding gop 8 bien (tight)      : bootstrap theo note, B=2000, seed 20261020; ty le = tong GROUNDED / tong dong co GT
  R2 INR grounding (tight)             : Newcombe (Wilson) cho hieu 2 ty le doc lap (CHINH theo §5) + bootstrap (tham khao)
  R3 MELD 3.0 note-only ITS, 5 model   : bootstrap theo note (ITS_acc nhu tier_confusion.py)
  R4 nhu R3, dieu kien hybrid          : bootstrap theo note
  Bien: R1-R3 +-5 diem, R4 +-8 diem; DAT neu CI 95% cua hieu nam TRON trong bien. R3/R4: DAT neu >= 4/5 model.
  Cau tong (§5): R2, R3, R4 deu DAT -> "replicated"; 1-2 DAT -> "partly replicated"; 0 -> "not replicated".

Tinh theo note bang CHINH cac ham dong bang (chi import, khong sua): note_structured_discrepancy_v5.grounded_types
(qua eval_v5), score_impact_v5.load, score_impact_v5_1.collect. Moi thu muc du lieu tinh trong MOT tien trinh con
(DATA_DIR doc tu bien moi truong luc import); tien trinh con tra mang 0/1 theo note (KHONG co note_id) qua pipe,
khong in ra man hinh. Dau ra chi so tong hop.

Chay (nguoi dung, cong G0):
  python3 scripts/replication_diff_fresh.py --orig <thu muc goc> --fresh <thu muc moi>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS5 = ["qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b"]
SPLIT = "test_heldout"
Z95 = 1.959963984540054


# ---------------- tien trinh con: mot thu muc du lieu ----------------
def worker(num_ctx: int) -> dict:
    sys.path.insert(0, str(HERE))
    with contextlib.redirect_stdout(io.StringIO()):
        import eval_v5 as E  # noqa: E402
        import note_structured_discrepancy_v5 as N  # noqa: E402
        import score_impact_v5 as S  # noqa: E402
        import score_impact_v5_1 as V1  # noqa: E402
        cohort_e = E.load(SPLIT, True)
        types = {v: N.grounded_types(cohort_e, v) for v in E.ALL_VARS}
        cohort_s = S.load(SPLIT, True)
        V1.guard_cohort(cohort_s)
        frames, _ = V1.collect(cohort_s, SPLIT, num_ctx, MODELS5)
    tight = np.array([types[v]["tight"].to_numpy() for v in E.ALL_VARS])  # (bien, note)
    out = {"n_notes": int(tight.shape[1]),
           "g": (tight == "GROUNDED").sum(0).tolist(),          # so bien GROUNDED moi note
           "n": (tight != "NO_GT").sum(0).tolist(),             # so bien co GT moi note
           "inr_g": (types["inr"]["tight"].to_numpy() == "GROUNDED").astype(int).tolist(),
           "inr_n": (types["inr"]["tight"].to_numpy() != "NO_GT").astype(int).tolist(),
           "models": {}}
    for m in MODELS5:
        if m not in frames:
            out["models"][m] = None
            continue
        out["models"][m] = {}
        for cond in ("pure", "hybrid"):
            f = frames[m]["meld"][cond]
            oo = np.asarray(f["oracle_ok"], dtype=bool)
            same = np.asarray(f["same"], dtype=bool) & oo
            out["models"][m][cond] = {"hit": same.astype(int).tolist(), "den": oo.astype(int).tolist()}
    return out


def collect_dir(data_dir: str, num_ctx: int) -> dict:
    env = dict(os.environ)
    env["MELD_" + "DATA_DIR"] = str(Path(data_dir).expanduser())
    p = subprocess.run([sys.executable, "-W", "ignore", __file__, "--_worker", "--num-ctx", str(num_ctx)],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit(f"DUNG: tinh theo note loi o thu muc {Path(data_dir).name} (ma {p.returncode}). "
                 f"Dong loi cuoi: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else '(trong)'}")
    return json.loads(p.stdout)


# ---------------- thong ke ----------------
def wilson(k, n, z=Z95):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k0, n0):
    """Hieu p1 - p0 (doc lap), CI Newcombe hybrid score (method 10)."""
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = wilson(k1, n1)
    l0, u0 = wilson(k0, n0)
    d = p1 - p0
    return d, d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


def boot_ratio_diff(num1, den1, num0, den0, idx1, idx0):
    """Hieu ty le gop (sum num / sum den), resample note doc lap trong moi tap. Tra (diem, lo, hi)."""
    num1, den1, num0, den0 = map(np.asarray, (num1, den1, num0, den0))
    pt = num1.sum() / den1.sum() - num0.sum() / den0.sum()
    b = num1[idx1].sum(1) / den1[idx1].sum(1) - num0[idx0].sum(1) / den0[idx0].sum(1)
    return float(pt), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def within(lo, hi, margin):
    return (-margin <= 100 * lo) and (100 * hi <= margin)


def fmt(lab, p0, p1, d, lo, hi, ok, margin):
    return (f"  {lab:<13} goc {100 * p0:5.1f}  moi {100 * p1:5.1f}  hieu {100 * d:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
            f"  {'DAT' if ok else 'KHONG DAT'} (+-{margin})")


def report(o: dict, f: dict, B: int, seed: int, out=print) -> dict:
    rng = np.random.default_rng(seed)
    idx0 = rng.integers(0, o["n_notes"], size=(B, o["n_notes"]))
    idx1 = rng.integers(0, f["n_notes"], size=(B, f["n_notes"]))
    res = {}
    out(f"N goc={o['n_notes']} N moi={f['n_notes']} B={B} seed={seed} (bootstrap theo note, doc lap trong moi tap; CI phan vi)")

    out("\nR1 grounding gop 8 bien (tight), bien +-5")
    p0 = sum(o["g"]) / sum(o["n"])
    p1 = sum(f["g"]) / sum(f["n"])
    d, lo, hi = boot_ratio_diff(f["g"], f["n"], o["g"], o["n"], idx1, idx0)
    res["R1"] = within(lo, hi, 5)
    out(fmt("pooled", p0, p1, d, lo, hi, res["R1"], 5) + f"   (dem goc {sum(o['g'])}/{sum(o['n'])}, moi {sum(f['g'])}/{sum(f['n'])})")

    out("\nR2 INR grounding (tight), bien +-5")
    k0, n0, k1, n1 = sum(o["inr_g"]), sum(o["inr_n"]), sum(f["inr_g"]), sum(f["inr_n"])
    d, lo, hi = newcombe(k1, n1, k0, n0)
    res["R2"] = within(lo, hi, 5)
    out(fmt("INR Newcombe", k0 / n0, k1 / n1, d, lo, hi, res["R2"], 5) + f"   (dem goc {k0}/{n0}, moi {k1}/{n1}) [CHINH]")
    db, lob, hib = boot_ratio_diff(f["inr_g"], f["inr_n"], o["inr_g"], o["inr_n"], idx1, idx0)
    out(fmt("INR bootstrap", k0 / n0, k1 / n1, db, lob, hib, within(lob, hib, 5), 5) + "   [tham khao]")

    for key, cond, margin in (("R3", "pure", 5), ("R4", "hybrid", 8)):
        out(f"\n{key} MELD 3.0 ITS tier agreement, dieu kien {cond}, bien +-{margin} (DAT neu >= 4/5 model)")
        n_ok, n_have = 0, 0
        for m in MODELS5:
            if o["models"].get(m) is None or f["models"].get(m) is None:
                out(f"  {m:<13} THIEU FILE du doan o {'goc' if o['models'].get(m) is None else 'moi'}")
                continue
            a, b = o["models"][m][cond], f["models"][m][cond]
            q0 = sum(a["hit"]) / sum(a["den"])
            q1 = sum(b["hit"]) / sum(b["den"])
            d, lo, hi = boot_ratio_diff(b["hit"], b["den"], a["hit"], a["den"], idx1, idx0)
            ok = within(lo, hi, margin)
            n_ok += ok
            n_have += 1
            out(fmt(m, q0, q1, d, lo, hi, ok, margin) + f"   (dem goc {sum(a['hit'])}/{sum(a['den'])}, moi {sum(b['hit'])}/{sum(b['den'])})")
        res[key] = n_have == 5 and n_ok >= 4
        out(f"  => {key}: {n_ok}/{n_have} model DAT -> {'DAT' if res[key] else 'KHONG DAT'}")

    k = sum(res[r] for r in ("R2", "R3", "R4"))
    overall = "replicated" if k == 3 else ("partly replicated" if k >= 1 else "not replicated")
    out(f"\nCau tong (§5, dua tren R2, R3, R4): {k}/3 DAT -> \"{overall}\"")
    out(f"R1 (bao rieng): {'DAT' if res['R1'] else 'KHONG DAT'}. R5, R6 khong tinh o day (xem 05_trend_confirm, eval_c1).")
    res["overall"] = overall
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hieu fresh - goc cho R1-R4 (PREREG_fresh_test §5).")
    ap.add_argument("--orig")
    ap.add_argument("--fresh")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a._worker:
        json.dump(worker(a.num_ctx), sys.stdout)
        return None
    if not a.orig or not a.fresh:
        sys.exit("Can --orig va --fresh.")
    if Path(a.orig).expanduser().resolve() == Path(a.fresh).expanduser().resolve():
        sys.exit("DUNG: --orig va --fresh la cung mot thu muc.")
    o = collect_dir(a.orig, a.num_ctx)
    f = collect_dir(a.fresh, a.num_ctx)
    print(f"split={SPLIT} num_ctx={a.num_ctx} models={MODELS5}")
    return report(o, f, a.B, a.seed)


if __name__ == "__main__":
    main()
