#!/usr/bin/env python3
"""Tac dong lam sang v5.1 (MELD 3.0, FIB-4). FILE MOI; khong sua score_impact_v5.py va calculator dong bang.

Import tu score_impact_v5 (S): load, scores, meld_tier, fib4_tier, MELD_VARS. Dung S.DATA_DIR (lay tu MELD_DATA_DIR).
Them so voi v5:
  - an toan cot: cot cohort khong duoc ket thuc bang _pred, khong ten error/model; sau merge khong co cot _run.
  - PURE (PRIMARY, note-only) va HYBRID (oracle-assisted ablation: INR / platelet from structured data) in cung bao cao.
  - (a) theo tung model; (b) TAP CHUNG (oracle + moi model deu tinh duoc); (c) INTENTION-TO-SCORE
    (mau so = moi note co diem oracle; model khong tinh duoc = khong giu tier).
  - FIB-4: chi so loi CHINH = mean |log(pred/oracle)| va MedAE; MAE chi la phu.
  - Bootstrap theo note (co hoan lai), B lan, seed co dinh: CI 95% percentile cho MAE, MedAE, ti le giu tier,
    logMAE (FIB-4), va ti le giu tier ITS.
  - Do nhay lam tron MELD: PRIMARY = calculator dong bang (1 buoc); 2 buoc = raw -> 0,1 half-up -> so nguyen half-up.
    Cong thuc raw copy tu check_meld3_formula.raw_meld3 (cai dat doc lap).
Sign test: MO TA (DESCRIPTIVE), khong phai kiem dinh suy luan.
Stdout chi in so tong hop. Khong in note_id, note, gia tri tung ca. Khong ghi file.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/score_impact_v5_1.py --models qwen3:1.7b qwen3:4b
"""
import argparse
import math
import sys
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402  (chi import, khong sua; S.DATA_DIR lay tu MELD_DATA_DIR)

SCORES = ("meld", "fib4")
CONDS = ("pure", "hybrid")
COND_TAG = {
    "pure": "PRIMARY | pure | note-only",
    "hybrid": "ABLATION | hybrid | oracle-assisted ablation: INR / platelet from structured data",
}
HYBRID_DETAIL = {"meld": "hybrid MELD = LLM + INR oracle", "fib4": "hybrid FIB-4 = LLM AST/ALT + platelet oracle"}
NAN = float("nan")


# ---------- an toan cot ----------
def guard_cohort(cohort):
    """Cot cohort khong duoc trung ten voi cot du doan/loi (merge se sai ngam)."""
    bad = [c for c in cohort.columns if str(c).endswith("_pred") or c in ("error", "model")]
    if bad:
        sys.exit(f"DUNG: cot cohort trung ten cot du doan/loi: {bad}. Doi ten cot cohort roi chay lai.")


def merge_pred(cohort, pred_file):
    pred = pd.read_csv(pred_file, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    df = cohort.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
    bad = [c for c in df.columns if str(c).endswith("_run")]
    if bad:
        sys.exit(f"DUNG: sau merge co cot _run {bad} (cot cohort trung cot du doan). Doi ten cot cohort.")
    return df


# ---------- cong thuc / tien ich ----------
def log_abs(p, o):
    """|log(pred/oracle)| khi ca hai > 0; nguoc lai NaN (khong tinh duoc)."""
    p = np.asarray(p, float)
    o = np.asarray(o, float)
    valid = (p > 0) & (o > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.abs(np.log(np.where(valid, p / np.where(valid, o, 1.0), 1.0)))
    return np.where(valid, v, NAN)


def make_frame(sdf, score, cond):
    """Mang theo note cho 1 (diem, dieu kien, model). ok = oracle va model deu tinh duoc."""
    tf = S.meld_tier if score == "meld" else S.fib4_tier
    o = sdf[f"{score}_oracle"].astype(float).to_numpy()
    p = sdf[f"{score}_{cond}"].astype(float).to_numpy()
    to = np.array([tf(x) for x in o], dtype=float)
    tp = np.array([tf(x) for x in p], dtype=float)
    ok = ~np.isnan(o) & ~np.isnan(p)
    return {"oracle": o, "pred": p, "to": to, "tp": tp, "oracle_ok": ~np.isnan(o), "ok": ok,
            "err": p - o, "same": ok & (tp == to), "loga": log_abs(p, o)}


def common_mask(F):
    """Note ma oracle va TAT CA model deu tinh duoc (cung 1 tap cho moi model)."""
    models = list(F)
    m = F[models[0]]["oracle_ok"].copy()
    for k in models:
        m &= F[k]["ok"]
    return m


def point(f, sel, score):
    n = int(sel.sum())
    r = {"N": n}
    if n == 0:
        return r
    err = f["err"][sel]
    ae = np.abs(err)
    tp, to = f["tp"][sel], f["to"][sel]
    over, under = int(np.sum(tp > to)), int(np.sum(tp < to))
    r.update(MAE=float(ae.mean()), MedAE=float(np.median(ae)), bias=float(err.mean()),
             tier=float(f["same"][sel].mean()), over=over, under=under,
             p_sign=float(binomtest(over, over + under, 0.5).pvalue) if over + under else NAN)
    if score == "fib4":
        lg = f["loga"][sel]
        lg = lg[~np.isnan(lg)]
        r.update(logMAE=float(lg.mean()) if len(lg) else NAN, n_log=int(len(lg)))
    return r


# ---------- bootstrap theo note ----------
def draw(n, B, rng):
    """Chi so resample (B x n), co hoan lai. n = 0 -> None."""
    return rng.integers(0, n, size=(B, n)) if n else None


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return (NAN, NAN)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def boot_err(f, rows, idx, score):
    keys = ["MAE", "MedAE", "tier"] + (["logMAE"] if score == "fib4" else [])
    if idx is None:
        return {k: (NAN, NAN) for k in keys}
    ae = np.abs(f["err"][rows])[idx]
    out = {"MAE": ci(ae.mean(axis=1)), "MedAE": ci(np.median(ae, axis=1)),
           "tier": ci(f["same"][rows].astype(float)[idx].mean(axis=1))}
    if score == "fib4":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["logMAE"] = ci(np.nanmean(f["loga"][rows][idx], axis=1))
    return out


def boot_its(f, rows_o, idx):
    if idx is None:
        return (NAN, NAN)
    return ci(f["same"][rows_o].astype(float)[idx].mean(axis=1))


# ---------- dinh dang ----------
def f2(x, pct=False, d=2):
    if x is None or np.isnan(x):
        return "NA"
    return f"{100 * x:.1f}%" if pct else f"{x:.{d}f}"


def fc(c, pct=False, d=2):
    lo, hi = c
    if np.isnan(lo):
        return "[NA]"
    if pct:
        return f"[{100 * lo:.1f}, {100 * hi:.1f}]%"
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def err_line(name, pt, cis, score, head):
    if pt["N"] == 0:
        return f"  {name:<18} {head} N=0 (khong tinh duoc)"
    if score == "fib4":
        mets = [f"logMAE={f2(pt['logMAE'])} {fc(cis['logMAE'])} n={pt['n_log']}",
                f"MedAE={f2(pt['MedAE'])} {fc(cis['MedAE'])}",
                f"MAE(phu)={f2(pt['MAE'])} {fc(cis['MAE'])}"]
    else:
        mets = [f"MAE={f2(pt['MAE'])} {fc(cis['MAE'])}", f"MedAE={f2(pt['MedAE'])} {fc(cis['MedAE'])}"]
    mets += [f"bias={pt['bias']:+.2f}", f"tier_giu={f2(pt['tier'], pct=True)} {fc(cis['tier'], pct=True)}",
             f"over/under={pt['over']}/{pt['under']}", f"p_sign(DESC)={f2(pt['p_sign'], d=3)}"]
    return f"  {name:<18} {head} | " + " | ".join(mets)


def its_line(name, k, ngt, c):
    if ngt == 0:
        return f"  {name:<18} N_gt=0"
    return f"  {name:<18} giu tier = {k}/{ngt} = {100 * k / ngt:.1f}% {fc(c, pct=True)}"


def shift_table(f, sel):
    M = np.zeros((3, 3), dtype=int)
    np.add.at(M, (f["to"][sel].astype(int), f["tp"][sel].astype(int)), 1)
    rows = ["      (hang=GT tier 0/1/2, cot=pred tier 0/1/2)"]
    rows += [f"      GT {i}: " + " ".join(f"{v:>4d}" for v in M[i]) for i in range(3)]
    return "\n".join(rows)


def analyse(score, cond, frames, rng, B, show_shift):
    models = list(frames)
    F = {m: frames[m][score][cond] for m in models}
    base = F[models[0]]
    ngt = int(base["oracle_ok"].sum())
    print(f"\n[{COND_TAG[cond]}] N_gt (oracle tinh duoc) = {ngt}")
    if cond == "hybrid":
        print(f"  {HYBRID_DETAIL[score]}")
    if score == "fib4":
        print("  CHI SO LOI CHINH FIB-4: mean|log(pred/oracle)| va MedAE; MAE chi la phu.")

    print("  (a) Theo tung model (cov = N/N_gt):")
    for m in models:
        f = F[m]
        rows = np.flatnonzero(f["ok"])
        pt = point(f, f["ok"], score)
        cis = boot_err(f, rows, draw(len(rows), B, rng), score)
        head = f"cov={100 * pt['N'] / ngt:.1f}% ({pt['N']}/{ngt})" if ngt else "cov=NA"
        print(err_line(m, pt, cis, score, head))

    common = common_mask(F)
    rows_c = np.flatnonzero(common)
    idx_c = draw(len(rows_c), B, rng)
    print(f"  (b) TAP CHUNG: oracle + tat ca {len(models)} model deu tinh duoc: N={len(rows_c)} (tren N_gt={ngt})")
    for m in models:
        pt = point(F[m], common, score)
        cis = boot_err(F[m], rows_c, idx_c, score)
        print(err_line(m, pt, cis, score, "tap chung"))

    rows_o = np.flatnonzero(base["oracle_ok"])
    idx_o = draw(len(rows_o), B, rng)
    print("  (c) INTENTION-TO-SCORE: mau so = moi note co diem oracle; model khong tinh duoc = KHONG giu tier")
    for m in models:
        k = int(F[m]["same"].sum())
        print(its_line(m, k, ngt, boot_its(F[m], rows_o, idx_o)))

    if show_shift:
        print("  Bang chuyen tier (so dem, chi tren note model tinh duoc):")
        for m in models:
            print(f"    {m}:\n" + shift_table(F[m], F[m]["ok"]))


# ---------- MELD: do nhay lam tron ----------
def meld_raw(bili, inr, cr, na, alb, female, dialysis=False):
    """Copy cong thuc tu scripts/check_meld3_formula.py (raw_meld3). Khong dung calculator dong bang."""
    cr = 3.0 if dialysis else cr
    b, i = max(bili, 1.0), max(inr, 1.0)
    c = min(max(cr, 1.0), 3.0)
    n = min(max(na, 125.0), 137.0)
    a = min(max(alb, 1.5), 3.5)
    lb, lc = math.log(b), math.log(c)
    return (1.33 * female + 4.56 * lb + 0.82 * (137 - n) - 0.24 * (137 - n) * lb
            + 9.09 * math.log(i) + 11.14 * lc + 1.85 * (3.5 - a) - 1.83 * (3.5 - a) * lc + 6)


def _half_up(x, q):
    return Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP)


def _clamp(s):
    return min(max(int(s), 6), 40)


def meld_one_step_indep(raw):
    """Giong calculator dong bang: np.round (half-even) mot buoc, kep 6-40."""
    return _clamp(int(np.round(raw)))


def meld_one_step_halfup(raw):
    """Chi de tach hieu ung cua quy tac lam tron (half-up mot buoc)."""
    return _clamp(int(_half_up(raw, "1")))


def meld_two_step(raw):
    """0,1 half-up roi so nguyen half-up, kep 6-40."""
    return _clamp(int(_half_up(float(_half_up(raw, "0.1")), "1")))


def meld_raw_frame(sdf, suffix, oracle_inr):
    """Diem tho cho tung note. suffix '' = oracle; '_pred' = model. oracle_inr: INR lay tu cau truc."""
    out = np.full(len(sdf), NAN)
    cols = {v: (v if (suffix == "" or (oracle_inr and v == "inr")) else v + suffix) for v in S.MELD_VARS}
    vals = {v: sdf[c].astype(float).to_numpy() for v, c in cols.items()}
    fem = sdf["is_female"].astype(float).to_numpy()
    for k in range(len(sdf)):
        x = [vals[v][k] for v in S.MELD_VARS]
        if any(np.isnan(x)):
            continue
        out[k] = meld_raw(x[0], x[1], x[2], x[3], x[4], fem[k])
    return out


def two_step_arr(raw):
    return np.array([meld_two_step(r) if not np.isnan(r) else NAN for r in raw], float)


def one_step_indep_arr(raw):
    return np.array([meld_one_step_indep(r) if not np.isnan(r) else NAN for r in raw], float)


def tier_arr(x):
    return np.array([S.meld_tier(v) for v in x], float)


def n_diff(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return int(np.sum(~((np.isnan(a) & np.isnan(b)) | (a == b))))


def rounding_counts(raw, frozen):
    """raw: diem tho; frozen: diem calculator dong bang (1 buoc). Dem so note doi (tren note co diem)."""
    raw = np.asarray(raw, float)
    frozen = np.asarray(frozen, float)
    two = two_step_arr(raw)
    hu1 = np.array([meld_one_step_halfup(r) if not np.isnan(r) else NAN for r in raw], float)
    return {"N": int((~np.isnan(frozen)).sum()),
            "score_changed": n_diff(two, frozen),
            "tier_changed": n_diff(tier_arr(two), tier_arr(frozen)),
            "tiebreak_changed": n_diff(hu1, frozen),
            "indep_mismatch": n_diff(one_step_indep_arr(raw), frozen)}


def rounding_section(scored, frames):
    models = list(scored)
    base = scored[models[0]]
    frozen_or = base["meld_oracle"].astype(float).to_numpy()
    raw_or = meld_raw_frame(base, "", False)
    print("\n===== MELD: DO NHAY LAM TRON (PRIMARY = calculator dong bang, 1 buoc) =====")
    print("  2 buoc = raw lam tron half-up 0,1 roi half-up ve so nguyen, kep [6,40].")
    print("  'half-up 1 buoc' chi de tach tac dong rieng cua quy tac lam tron (calculator dung half-even).")

    lech = n_diff(one_step_indep_arr(raw_or), frozen_or)
    tot = int((~np.isnan(frozen_or)).sum())
    for cond in CONDS:
        for m in models:
            raw_m = meld_raw_frame(scored[m], "_pred", cond == "hybrid")
            fz = scored[m][f"meld_{cond}"].astype(float).to_numpy()
            lech += n_diff(one_step_indep_arr(raw_m), fz)
            tot += int((~np.isnan(fz)).sum())
    print(f"  Kiem tra cai dat doc lap (raw + np.round) vs calculator dong bang: lech = {lech} tren {tot} diem "
          f"(oracle + moi model x 2 dieu kien; ky vong 0)")

    rc = rounding_counts(raw_or, frozen_or)
    print(f"  ORACLE (N={rc['N']}): diem doi khi 2 buoc = {rc['score_changed']} "
          f"({100 * rc['score_changed'] / max(rc['N'], 1):.1f}%); tier doi = {rc['tier_changed']} "
          f"({100 * rc['tier_changed'] / max(rc['N'], 1):.1f}%); "
          f"rieng quy tac half-up 1 buoc doi diem = {rc['tiebreak_changed']}")

    two_or = two_step_arr(raw_or)
    t_or = tier_arr(two_or)
    print("  Tier agreement theo model (cung quy tac ca hai ben; cot 1 buoc = PRIMARY):")
    for cond in CONDS:
        for m in models:
            fm = frames[m]["meld"][cond]
            ok = fm["ok"]
            n = int(ok.sum())
            if n == 0:
                print(f"    {cond:<7} {m:<18} N=0")
                continue
            two_m = two_step_arr(meld_raw_frame(scored[m], "_pred", cond == "hybrid"))
            agree2 = float(np.mean(tier_arr(two_m)[ok] == t_or[ok]))
            agree1 = float(fm["same"][ok].mean())
            print(f"    {cond:<7} {m:<18} N={n}: 1 buoc (PRIMARY)={100 * agree1:.1f}%  2 buoc={100 * agree2:.1f}%")


# ---------- main ----------
def collect(cohort, split, num_ctx, models):
    frames, scored = {}, {}
    for m in models:
        f = S.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        df = merge_pred(cohort, f)
        n_err = int(df["error"].fillna("").astype(str).ne("").sum())
        n_missing = int(df["model"].isna().sum())
        print(f"--- {m} | dong loi={n_err} | chua chay={n_missing} ---")
        sdf = S.scores(df)
        scored[m] = sdf
        frames[m] = {sc: {c: make_frame(sdf, sc, c) for c in CONDS} for sc in SCORES}
    return frames, scored


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--show-shift", action="store_true", help="in ma tran chuyen tier 3x3 (chi so dem)")
    ap.add_argument("--B", type=int, default=2000, help="so lan bootstrap (theo note)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Chi chay sau khi dong bang v5, them --allow-heldout.")
    cohort = S.load(a.split, a.allow_heldout)
    guard_cohort(cohort)
    print(f"split={a.split} N={len(cohort)} num_ctx={a.num_ctx} B={a.B} seed={a.seed}")
    print("MELD 3.0 tier <=14/15-24/>=25; FIB-4 tier <1,30/1,30-2,67/>2,67.")
    print("LUU Y: p_sign = sign test over/under, chi MO TA (DESCRIPTIVE), khong phai kiem dinh suy luan.")
    print("CI 95% = bootstrap percentile theo note (co hoan lai), seed co dinh.")
    frames, scored = collect(cohort, a.split, a.num_ctx, a.models)
    if not frames:
        sys.exit("Khong co file du doan nao cho cac model da cho.")
    rng = np.random.default_rng(a.seed)
    for score in SCORES:
        print(f"\n===== {'MELD 3.0' if score == 'meld' else 'FIB-4'} =====")
        for cond in CONDS:
            analyse(score, cond, frames, rng, a.B, a.show_shift)
    rounding_section(scored, frames)


if __name__ == "__main__":
    main()
