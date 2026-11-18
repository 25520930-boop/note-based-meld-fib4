#!/usr/bin/env python3
"""So sanh PAIRED thinking off vs on tren cung mau con (thi nghiem phu, DANG KY: DECISIONS 2026-10-11). File moi.

Dinh nghia (dung ham dong bang eval_v5: get_contexts/numbers_in/ground_type/classify, tight, PRIMARY_TOL):
  - Thu tu nhan: NO_GT truoc; dong loi model (error thuoc MODEL_OUTPUT_ERRORS) = MODEL_ERROR, GIU trong mau so.
  - Loi tam thoi (error khac) -> dung (QC): chay lai lenh suy luan truoc khi so sanh.
  - Match rate (GROUNDED) = MATCH / GROUNDED (dong co GT nam trong note; MODEL_ERROR trong mau so).
  - TEMPORAL A (CHINH) = TEMPORAL / (MATCH + TEMPORAL), tren dong co GT.
  - TEMPORAL B (phu)   = TEMPORAL / GROUNDED.
  - Gop 7 bien khong platelet = "pooled-7" (CHI TIEU CHINH: hieu temporal A pooled-7 on - off).
    Platelet bao cao rieng, mo ta.
  - Khoang tin cay: bootstrap paired theo NOTE (co hoan lai), B=2000, seed 2026, percentile 95%.
    Cung chi so bootstrap cho ca off va on trong moi lan lap.
  - Discordant Match: gained = off khong MATCH va on MATCH; lost = nguoc lai (tren dong GROUNDED).
  - Latency va eval_count: trung vi off vs on.

Stdout chi in so tong hop. Khong in note_id, note_text, gia tri tung ca.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/compare_think_v5.py --models qwen3:8b --split dev --subset think_subset_dev_n100.txt
G6: --split test_heldout bi chan tru khi --allow-heldout (chi sau khi dong bang v5).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

THINK_MODEL_ERRORS = set(R.MODEL_OUTPUT_ERRORS) | {"LengthLimit"}  # cham gioi han token = that bai
import run_v5_think as T  # noqa: E402  (file moi cua thi nghiem nay)

VARS = E.ALL_VARS  # creatinine, bilirubin, sodium, inr, albumin, alt, ast, platelet
POOL = [v for v in VARS if v != "platelet"]  # pooled-7
B_DEFAULT = 2000
SEED_DEFAULT = 2026
ALPHA = 0.05
TEMPLATE_HEADER = (
    "PRE-REGISTERED SECONDARY EXPERIMENT (DECISIONS 2026-10-11): thinking on vs off, prompt v5.0.\n"
    "Outcome CHINH: hieu TEMPORAL A (T/(M+T)) pooled-7 (7 bien khong platelet), on - off.\n"
    "Ket qua theo tung bien: MO TA (descriptive, khong phai ket luan xac nhan). Platelet: bao cao rieng."
)


def _sync_dirs():
    E.DATA_DIR = DATA_DIR
    T.DATA_DIR = DATA_DIR


def off_file(model, split, num_ctx):
    return DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def on_file(model, split, num_ctx):
    return DATA_DIR / f"v5think_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def label_arm(df, var):
    """df: cohort merge pred (mot hang moi note). -> (labs, gtypes) mang numpy theo thu tu df."""
    labs, gtypes = [], []
    for _, r in df.iterrows():
        gt = r[var]
        ctxs = E.get_contexts(r["note_text"], var, "tight")
        vals = E.numbers_in(ctxs)
        gtype = E.ground_type(gt, ctxs, vals, E.PRIMARY_TOL)
        err = "" if pd.isna(r["error"]) else str(r["error"])
        if pd.isna(gt):
            lab = "NO_GT"
        elif err and err not in THINK_MODEL_ERRORS:
            lab = "TRANSIENT"  # khong nen xay ra: QC da dung truoc
        elif err:
            lab = "MODEL_ERROR"
        else:
            lab = E.classify(gt, r[f"{var}_pred"], vals, E.PRIMARY_TOL)
        labs.append(lab)
        gtypes.append(gtype)
    return np.array(labs, dtype=object), np.array(gtypes, dtype=object)


def indicators(labs, gtypes):
    """Chi bao 0/1 theo note cho mot bien (mang float)."""
    nogt = labs == "NO_GT"
    g = (~nogt) & (gtypes == "GROUNDED")
    m = (~nogt) & (labs == "MATCH")
    t = (~nogt) & (labs == "TEMPORAL_ERROR")
    return {"g": g.astype(float), "m": m.astype(float), "t": t.astype(float),
            "mg": (m & g).astype(float), "nogt": nogt.astype(float),
            "err": (labs == "MODEL_ERROR").astype(float)}


def metric_pairs(ind, cols):
    """Tu chi bao tung bien -> {metric: (tu so, mau so)} theo note, cong cac bien trong cols."""
    def s(k):
        return sum(ind[v][k] for v in cols)
    return {
        "match_G": (s("mg"), s("g")),          # MATCH / GROUNDED
        "temp_A": (s("t"), s("m") + s("t")),   # TEMPORAL / (MATCH + TEMPORAL)  [CHINH]
        "temp_B": (s("t"), s("g")),            # TEMPORAL / GROUNDED
    }


def safe_ratio(num, den):
    """num/den cho vo huong (scalar hoac mang); den<=0 -> NaN."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(all="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out


def make_weights(n, nboot, seed):
    """Giong bootstrap_compare_v5.make_weights: W[b, i] = so lan note i co trong mau bootstrap b."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    W = np.zeros((nboot, n))
    np.add.at(W, (np.repeat(np.arange(nboot), n), idx.ravel()), 1.0)
    return W


def paired_metric(W, off, on):
    """off/on = (tu so, mau so) theo note. -> dict est_off, est_on, diff, lo, hi, n_off, n_on."""
    n_off, d_off = off
    n_on, d_on = on
    e_off = float(safe_ratio(n_off.sum(), d_off.sum()))
    e_on = float(safe_ratio(n_on.sum(), d_on.sum()))
    r_off = safe_ratio(W @ n_off, W @ d_off)  # (B,) tai lap bootstrap
    r_on = safe_ratio(W @ n_on, W @ d_on)
    bd = r_on - r_off
    if np.isnan(bd).all():
        lo = hi = np.nan
    else:
        lo, hi = np.nanpercentile(bd, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    diff = np.nan if np.isnan(e_on) or np.isnan(e_off) else e_on - e_off
    return {"est_off": e_off, "est_on": e_on, "diff": float(diff), "lo": float(lo), "hi": float(hi),
            "num_off": float(n_off.sum()), "den_off": float(d_off.sum()),
            "num_on": float(n_on.sum()), "den_on": float(d_on.sum())}


def discordant(ind_off, ind_on, cols):
    """Match tren dong GROUNDED: (gained = off khong MATCH -> on MATCH, lost = nguoc lai)."""
    gained = lost = 0
    for v in cols:
        g = ind_off[v]["g"] > 0
        mo = ind_off[v]["mg"] > 0
        mn = ind_on[v]["mg"] > 0
        gained += int((g & ~mo & mn).sum())
        lost += int((g & mo & ~mn).sum())
    return gained, lost


def fmt_rate(x):
    return "   NA " if x is None or np.isnan(x) else f"{x:6.3f}"


def fmt_diff(d, lo, hi):
    if np.isnan(d):
        return "diff=   NA"
    return f"diff={d:+.3f} CI95=[{lo:+.3f},{hi:+.3f}]"


def compare(off_df, on_df, cohort_df, W):
    """off_df/on_df/cohort_df da khop note (cung thu tu). -> dict ket qua de in."""
    ind_off = {v: indicators(*label_arm(off_df, v)) for v in VARS}
    ind_on = {v: indicators(*label_arm(on_df, v)) for v in VARS}
    res = {"vars": {}, "pooled": {}}
    for v in VARS:
        mp_off = metric_pairs(ind_off, [v])
        mp_on = metric_pairs(ind_on, [v])
        res["vars"][v] = {k: paired_metric(W, mp_off[k], mp_on[k]) for k in mp_off}
        res["vars"][v]["nonogt"] = int(len(ind_off[v]["nogt"]) - ind_off[v]["nogt"].sum())
        res["vars"][v]["gained_lost"] = discordant(ind_off, ind_on, [v])
        res["vars"][v]["err_off"] = int(ind_off[v]["err"].sum())
        res["vars"][v]["err_on"] = int(ind_on[v]["err"].sum())
    mp_off = metric_pairs(ind_off, POOL)
    mp_on = metric_pairs(ind_on, POOL)
    res["pooled"] = {k: paired_metric(W, mp_off[k], mp_on[k]) for k in mp_off}
    res["pooled"]["gained_lost"] = discordant(ind_off, ind_on, POOL)
    res["pooled"]["err_off"] = int(sum(ind_off[v]["err"].sum() for v in POOL))
    res["pooled"]["err_on"] = int(sum(ind_on[v]["err"].sum() for v in POOL))
    return res


def med(s):
    x = pd.to_numeric(s, errors="coerce").dropna()
    return float(x.median()) if len(x) else np.nan


def render(model, split, n, B, seed, res, lat):
    print(f"\n=== {model} | split={split} | notes trong mau con={n} | B={B} seed={seed} ===")
    print(TEMPLATE_HEADER)

    def block(title, r, cols_label):
        print(f"\n[{title}] ({cols_label})")
        print(f"  Match|GROUNDED  off={fmt_rate(r['match_G']['est_off'])} on={fmt_rate(r['match_G']['est_on'])} "
              f"{fmt_diff(r['match_G']['diff'], r['match_G']['lo'], r['match_G']['hi'])}  "
              f"[G off/on={int(r['match_G']['den_off'])}/{int(r['match_G']['den_on'])}]")
        print(f"  Temp A T/(M+T)  off={fmt_rate(r['temp_A']['est_off'])} on={fmt_rate(r['temp_A']['est_on'])} "
              f"{fmt_diff(r['temp_A']['diff'], r['temp_A']['lo'], r['temp_A']['hi'])}  "
              f"[T/(M+T) off={int(r['temp_A']['num_off'])}/{int(r['temp_A']['den_off'])} "
              f"on={int(r['temp_A']['num_on'])}/{int(r['temp_A']['den_on'])}]")
        print(f"  Temp B T/G      off={fmt_rate(r['temp_B']['est_off'])} on={fmt_rate(r['temp_B']['est_on'])} "
              f"{fmt_diff(r['temp_B']['diff'], r['temp_B']['lo'], r['temp_B']['hi'])}")

    p = res["pooled"]
    block("CHINH: pooled-7 (khong platelet)", p, "gop 7 bien")
    g, l = p["gained_lost"]
    print(f"  Match discordant (GROUNDED): gained={g} lost={l}; loi model off/on={p['err_off']}/{p['err_on']}")
    print("\n--- Theo tung bien (MO TA) ---")
    for v in VARS:
        r = res["vars"][v]
        tag = " (ngoai pooled-7, mo ta rieng)" if v == "platelet" else ""
        block(f"{v}{tag}", r, f"khong-NO_GT={r['nonogt']}")
        g, l = r["gained_lost"]
        print(f"  Match discordant: gained={g} lost={l}; loi off/on={r['err_off']}/{r['err_on']}")
    print("\n--- Latency va eval_count (trung vi, off vs on) ---")
    print(f"  latency_s median off={lat['ms_off'] / 1000:.1f} on={lat['ms_on'] / 1000:.1f}")
    print(f"  eval_count median off={lat['ev_off']:.0f} on={lat['ev_on']:.0f}")
    print(f"  thinking_chars median (on)={lat['th_on']:.0f}; so note thinking_chars=0: {lat['th0_on']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="So sanh paired thinking off/on (thi nghiem phu, pre-registered).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--subset", required=True)
    ap.add_argument("--num-ctx", type=int, default=R.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--exclude-length-limit", action="store_true",
                    help="SENSITIVITY (dang ky truoc): bo cac note ma nhanh thinking cham gioi han token, o CA HAI nhanh")
    a = ap.parse_args(argv)
    _sync_dirs()
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    subset = T.load_subset(a.subset, a.split)
    cohort = E.load(a.split, a.allow_heldout)
    cohort = cohort[cohort["note_id"].isin(set(subset))].sort_values("note_id").reset_index(drop=True)
    if len(cohort) != len(set(subset)):
        sys.exit(f"Tu choi: chi {len(cohort)}/{len(set(subset))} note cua --subset nam trong split.")
    n = len(cohort)
    print(f"split={a.split} subset_notes={n} num_ctx={a.num_ctx} B={a.B} seed={a.seed}")
    W = make_weights(n, a.B, a.seed)
    for m in a.models:
        fo, fn = off_file(m, a.split, a.num_ctx), on_file(m, a.split, a.num_ctx)
        if not fo.exists() or not fn.exists():
            sys.exit(f"{m}: thieu file ket qua (off={fo.exists()}, on={fn.exists()}).")
        off_raw = pd.read_csv(fo, dtype={"note_id": str})
        on_raw = pd.read_csv(fn, dtype={"note_id": str})
        off = R.latest_rows(off_raw)
        on = R.latest_rows(on_raw)
        off = off[off["note_id"].isin(set(subset))]
        on = on[on["note_id"].isin(set(subset))]
        for name, df in (("off", off), ("on", on)):
            if len(df) != n:
                sys.exit(f"{m} {name}: thieu {n - len(df)} note (chay lai lenh suy luan truoc).")
            transient = df["error"].fillna("").astype(str)
            transient = transient[(transient != "") & (~transient.isin(THINK_MODEL_ERRORS))]
            if len(transient):
                sys.exit(f"QC {m} {name}: {len(transient)} dong loi tam thoi -> chay lai roi so sanh.")
        off = off.sort_values("note_id").reset_index(drop=True)
        on = on.sort_values("note_id").reset_index(drop=True)
        if not (off["note_id"].values == on["note_id"].values).all():
            sys.exit("Khong khop note_id giua off va on.")
        n_len = int((on["error"].fillna("") == "LengthLimit").sum())
        print(f"{m}: LengthLimit (thinking cham gioi han token) = {n_len}/{len(on)}")
        coh, Wm = cohort, W
        if a.exclude_length_limit:
            keep = (on["error"].fillna("") != "LengthLimit").values
            off, on = off[keep].reset_index(drop=True), on[keep].reset_index(drop=True)
            coh = cohort[cohort["note_id"].isin(set(on["note_id"]))].reset_index(drop=True)
            Wm = make_weights(len(coh), a.B, a.seed)
            print(f"{m}: SENSITIVITY bo {n_len} note cham gioi han o ca hai nhanh -> con {len(coh)} note")
        df_off = coh.merge(off, on="note_id", how="inner", suffixes=("", "_run"))
        df_on = coh.merge(on, on="note_id", how="inner", suffixes=("", "_run"))
        res = compare(df_off, df_on, coh, Wm)
        lat = {"ms_off": med(off["total_ms"]), "ms_on": med(on["total_ms"]),
               "ev_off": med(off["eval_count"]), "ev_on": med(on["eval_count"]),
               "th_on": med(on["thinking_chars"]),
               "th0_on": int((pd.to_numeric(on["thinking_chars"], errors="coerce") == 0).sum())}
        render(m, a.split, n, a.B, a.seed, res, lat)


if __name__ == "__main__":
    main()
