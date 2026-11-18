#!/usr/bin/env python3
"""POST HOC (mo ta, khong dang ky truoc). So CI bootstrap theo NOTE va theo BENH NHAN (cluster bootstrap).

File moi. Chi import eval_v5 (E: ALL_VARS), note_structured_discrepancy_v5 (D: grounded_types), score_impact_v5 (S: load, co G6 guard) va
score_impact_v5_1 (V1: collect/make_frame, ITS). Khong sua file dong bang.

Ly do: mot benh nhan co the co >1 note (cung subject_id). Bootstrap theo note coi cac note doc lap -> CI co the qua hep.
Bootstrap theo benh nhan: lay mau co hoan lai BENH NHAN, mang theo TAT CA note cua benh nhan do.
Dinh nghia cluster = subject_id, doc tu DATA_DIR/mimic_cohort_split_500.csv (cot subject_id; file that co cot nay,
xem g0_cohort_description.py). Neu cohort da co subject_id thi dung cot cohort.

Chi so:
  (i)  ti le GROUNDED (ground_type tight, note_structured_discrepancy_v5.grounded_types) gop 8 bien (tu so: so cap GROUNDED;
       mau so: so cap CO GT). Dong thoi bao cao mau so = tat ca cap (3,840 = 480 x 8 khi khong co NO_GT).
       Theo tung bien: cung dinh nghia.
  (ii) voi moi model trong --models: ti le note GIU DUNG TIER MELD 3.0 duoi intention-to-score
       (tu so: note co oracle tinh duoc VA tier pure == tier oracle; mau so: note co oracle tinh duoc;
       note model KHONG tinh duoc = sai). Dinh nghia lay tu score_impact_v5_1 / tier_confusion (ITS, dieu kien PURE).
       Du doan model: DATA_DIR/v5_<model>_<split>_ctx<num_ctx>.csv (cung quy uoc score_impact_v5_1).

Bootstrap: B lan (mac dinh 2000), seed mac dinh 20261107, khoang percentile 95%. Moi chi so, bootstrap 2 lan:
  - theo note: K = so note, resample note;
  - theo benh nhan: K = so benh nhan, resample benh nhan (ca cum note).
Ti so ra: estimate = sum(tu so)/sum(mau so) (ratio, khong phai trung binh cua ti le cua tung cum).

In: uoc luong, CI theo note, CI theo benh nhan, do rong (cao - thap) hai CI, ti so rong BN/note;
so note, so benh nhan, so benh nhan >1 note.
Stdout chi in so tong hop. Khong in note_id, subject_id, hadm_id, note_text, gia tri tung ca. Khong ghi file.

G6: --split test_heldout bi chan tru khi --allow-heldout (S.load -> E.load).
Chay (KHONG chay trong workspace voi du lieu that):
  MELD_DATA_DIR=<thu muc du lieu> python3 scripts/patient_cluster_bootstrap.py --allow-heldout --models <model...>
Neu khong co --models: chi chay phan (i).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402  (chi import; ALL_VARS)
import note_structured_discrepancy_v5 as D  # noqa: E402  (chi import; grounded_types tight)
import score_impact_v5 as S  # noqa: E402  (chi import)
import score_impact_v5_1 as V1  # noqa: E402  (chi import; collect, guard_cohort)

WORKSPACE = HERE.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_SPLIT = "mimic_cohort_split_500.csv"
DEFAULT_SEED = 20261107
DEFAULT_B = 2000
NAN = float("nan")
CAVEAT = ("POST HOC, mo ta. Cluster = subject_id. CI la percentile bootstrap (khong hieu chinh, khong dieu chinh da thu nghiem).")


def attach_subject(cohort, data_dir, split):
    """Them cot subject_id (neu cohort chua co) tu file split. Khong doc note_text."""
    if "subject_id" in cohort.columns:
        return cohort
    sp = pd.read_csv(data_dir / FILE_SPLIT, dtype={"note_id": str, "subject_id": str}, usecols=["note_id", "subject_id"])
    sp["note_id"] = sp["note_id"].str.strip()
    m = cohort[["note_id"]].merge(sp.drop_duplicates("note_id"), on="note_id", how="left")
    if m["subject_id"].isna().any():
        sys.exit(f"split={split}: {int(m['subject_id'].isna().sum())} note khong co subject_id trong {FILE_SPLIT}.")
    return cohort.assign(subject_id=m["subject_id"].to_numpy())


def cluster_codes(subject_ids):
    """Ma so nguyen cho tung dong (cung thu tu dong). Tra ve (codes, K)."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(subject_ids, dtype=object)), sort=False)
    return codes.astype(int), len(uniq)


def ratio_ci(num, den, codes, K, B, seed, alpha=0.05):
    """Percentile CI cho ti so sum(num)/sum(den) khi resample K cum co hoan lai. codes: cum cua tung dong."""
    cn = np.bincount(codes, weights=np.asarray(num, float), minlength=K)
    cd = np.bincount(codes, weights=np.asarray(den, float), minlength=K)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(B, K))
    n_sum, d_sum = cn[idx].sum(axis=1), cd[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(d_sum > 0, n_sum / d_sum, np.nan)
    stat = stat[~np.isnan(stat)]
    if len(stat) == 0:
        return (NAN, NAN)
    return (float(np.percentile(stat, 100 * alpha / 2)), float(np.percentile(stat, 100 * (1 - alpha / 2))))


def dual_summary(name, num, den, subj_codes, K_pat, B, seed):
    """Uoc luong + CI theo note + CI theo benh nhan + do rong. num/den theo DONG = note."""
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    n = len(num)
    est = float(num.sum() / den.sum()) if den.sum() > 0 else NAN
    ci_note = ratio_ci(num, den, np.arange(n), n, B, seed)
    ci_pat = ratio_ci(num, den, subj_codes, K_pat, B, seed)
    w_note = ci_note[1] - ci_note[0]
    w_pat = ci_pat[1] - ci_pat[0]
    ratio = w_pat / w_note if w_note and not np.isnan(w_note) else NAN
    return {"name": name, "est": est, "den": float(den.sum()), "ci_note": ci_note, "ci_pat": ci_pat,
            "w_note": w_note, "w_pat": w_pat, "ratio": ratio}


def fmt_ci(c):
    return "[NA]" if np.isnan(c[0]) else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]%"


def fmt_row(r):
    if np.isnan(r["est"]):
        return f"  {r['name']:<22} khong co mau so"
    return (f"  {r['name']:<22} uoc luong={100 * r['est']:.1f}% (mau so {int(r['den'])}) | "
            f"CI theo note {fmt_ci(r['ci_note'])} | CI theo BN {fmt_ci(r['ci_pat'])} | "
            f"do rong note={100 * r['w_note']:.1f} BN={100 * r['w_pat']:.1f} (diem %) | "
            f"BN/note={r['ratio']:.2f}")


def grounded_pairs(cohort):
    """Tra ve (num_note, den_note, per_var) cho GROUNDED tight. Mau so chi tinh cap co GT."""
    per_var = {}
    num_all = np.zeros(len(cohort))
    den_all = np.zeros(len(cohort))
    den_all_pairs = np.zeros(len(cohort))
    for var in E.ALL_VARS:
        gt = D.grounded_types(cohort, var)["tight"].to_numpy()
        has = gt != "NO_GT"
        grd = gt == "GROUNDED"
        per_var[var] = (grd.astype(float), has.astype(float))
        num_all += grd
        den_all += has
        den_all_pairs += 1.0
    return num_all, den_all, den_all_pairs, per_var


def model_its(frames, models, subj_codes, K, B, seed):
    """(ii) ITS tier MELD pure cho tung model. Tra ve list dict (ket qua) va danh sach model thieu file."""
    out, missing = [], []
    for m in models:
        if m not in frames:
            missing.append(m)
            continue
        f = frames[m]["meld"]["pure"]
        oo = f["oracle_ok"].astype(float)
        same = (f["same"] & f["oracle_ok"]).astype(float)
        out.append(dual_summary(f"ITS MELD pure {m}", same, oo, subj_codes, K, B, seed))
    return out, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="CI bootstrap theo note va theo benh nhan (POST HOC, mo ta).")
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--B", type=int, default=DEFAULT_B)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args(argv)

    S.DATA_DIR = DATA_DIR  # S.load / V1.collect doc S.DATA_DIR
    cohort = S.load(a.split, a.allow_heldout)  # G6 guard; them is_female (can cho MELD 3.0)
    if len(cohort) == 0:
        sys.exit(f"split={a.split}: 0 dong.")
    cohort = attach_subject(cohort, DATA_DIR, a.split)
    codes, K = cluster_codes(cohort["subject_id"])
    counts = pd.Series(codes).value_counts()
    n_notes = len(cohort)
    print(f"split={a.split} N_note={n_notes} | so benh nhan={K} | benh nhan >1 note={int((counts > 1).sum())} "
          f"| B={a.B} seed={a.seed}")
    print(CAVEAT)

    print("\n(i) Ti le GROUNDED (tight), gop 8 bien; mau so = cap co GT")
    num, den, den_pairs, per_var = grounded_pairs(cohort)
    res = [dual_summary("GROUNDED gop (co GT)", num, den, codes, K, a.B, a.seed)]
    print(fmt_row(res[0]))
    print(f"  mau so tat ca cap = {int(den_pairs.sum())} (note x 8); cap co GT = {int(den.sum())}")
    for var, (g, h) in per_var.items():
        r = dual_summary(f"GROUNDED {var}", g, h, codes, K, a.B, a.seed)
        print(fmt_row(r))

    if a.models:
        print("\n(ii) ITS tier MELD 3.0 (pure, PRIMARY): tu so = note co oracle VA giu dung tier; mau so = note co oracle")
        V1.guard_cohort(cohort)
        frames, _ = V1.collect(cohort, a.split, a.num_ctx, a.models)  # in dong loi/chua chay (tong hop)
        rows, missing = model_its(frames, a.models, codes, K, a.B, a.seed)
        for r in rows:
            print(fmt_row(r))
        if missing:
            print(f"  BO QUA (khong co file du doan, khong tinh duoc ITS): {len(missing)} model.")
    return {"K": K, "N": n_notes}


if __name__ == "__main__":
    main()
