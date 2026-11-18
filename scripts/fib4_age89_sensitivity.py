#!/usr/bin/env python3
"""POST HOC (sensitivity, mo ta; khong dang ky truoc): FIB-4 khi LOAI benh nhan tuoi > 89.

Ly do: tuoi nam trong cong thuc FIB-4 (tuoi x AST / (PLT x sqrt(ALT))); nhom > 89 tuoi co the lam lech diem.
So sanh hai nhom tren CUNG model: TAT CA note co diem oracle vs NHOM age_at_admission <= 89 (loai > 89).

Dinh nghia giu nguyen tu score_impact_v5_1 / tier_confusion (khong sua file dong bang):
  - dieu kien: pure (note-only, PRIMARY) va hybrid (AST/ALT tu LLM + PLT tu cau truc; ablation);
  - tier FIB-4 <1,30 / 1,30-2,67 / >2,67 (S.fib4_tier, khong dieu chinh tuoi);
  - ITS (intention-to-score): mau so = note co diem oracle; model khong tinh duoc = KHONG giu tier;
  - coverage = note model tinh duoc / note co diem oracle;
  - MAE, MedAE va logMAE (chi so chinh FIB-4 theo score_impact_v5_1; MAE la phu), CI 95% bootstrap theo note.
Tai su dung (khong sao chep): score_impact_v5 (S.load, S.fib4_tier), score_impact_v5_1 (V1.collect, V1.point,
V1.boot_err, V1.boot_its, V1.draw, V1.f2, V1.fc, V1.CONDS). Tap con = cat cac mang cua frame theo mask tuoi.
Stdout chi in so tong hop. Khong in note_id, subject_id, note, gia tri tung ca.

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/fib4_age89_sensitivity.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b gemma3:12b llama3.1:8b
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402  (chi import)
import score_impact_v5_1 as V1  # noqa: E402  (chi import)

AGE_CUT = 89
SCORE = "fib4"
CONDS = V1.CONDS


def take(f, keep):
    """Cat moi mang trong frame theo mask keep (cung do dai voi cohort)."""
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in f.items()}


def group_rows(frames, models, keep, B, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for c in CONDS:
        for m in models:
            f = take(frames[m][SCORE][c], keep)
            n_gt = int(f["oracle_ok"].sum())
            ok = f["ok"]
            rows_o = np.flatnonzero(f["oracle_ok"])
            its_ci = V1.boot_its(f, rows_o, V1.draw(len(rows_o), B, rng))
            rows_ok = np.flatnonzero(ok)
            cis = V1.boot_err(f, rows_ok, V1.draw(len(rows_ok), B, rng), SCORE)
            rows.append({"cond": c, "model": m, "N_gt": n_gt, "N_ok": int(ok.sum()),
                         "k_its": int(f["same"].sum()), "its_ci": its_ci,
                         "pt": V1.point(f, ok, SCORE), "cis": cis})
    return rows


def _line(r):
    n = r["N_gt"]
    rate = r["k_its"] / n if n else float("nan")
    cov = f"{r['N_ok']}/{n} ({V1.f2(r['N_ok'] / n if n else float('nan'), pct=True)})"
    its = f"{r['k_its']}/{n} = {V1.f2(rate, pct=True)} {V1.fc(r['its_ci'], pct=True)}"
    pt, cis = r["pt"], r["cis"]
    if pt["N"] == 0:
        err = "N=0 (khong tinh duoc)"
    else:
        err = (f"logMAE={V1.f2(pt['logMAE'])} {V1.fc(cis['logMAE'])} | MedAE={V1.f2(pt['MedAE'])} "
               f"{V1.fc(cis['MedAE'])} | MAE(phu)={V1.f2(pt['MAE'])} {V1.fc(cis['MAE'])}")
    return f"    {r['model']:<14} cov={cov} | ITS={its} | {err}"


def main(argv=None, out=print):
    ap = argparse.ArgumentParser(description="POST HOC: FIB-4 tru nhom tuoi > 89 (ITS, coverage, MAE/MedAE).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261107)
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Them --allow-heldout (chi mo ta, POST HOC).")
    cohort = S.load(a.split, a.allow_heldout)
    if "age_at_admission" not in cohort.columns:
        sys.exit("Thieu cot age_at_admission trong cohort.")
    V1.guard_cohort(cohort)
    frames, _ = V1.collect(cohort, a.split, a.num_ctx, a.models)
    if not frames:
        sys.exit("Khong co file du doan nao cho cac model da cho.")
    models = list(frames)
    n = len(cohort)
    if any(len(frames[m][SCORE][c]["oracle"]) != n for m in models for c in CONDS):
        sys.exit("Do dai frame khac cohort (merge khong dong nhat).")

    age = cohort["age_at_admission"].astype(float).to_numpy()
    old = age > AGE_CUT
    n_old = int(old.sum())
    subj = int(cohort.loc[old, "subject_id"].nunique()) if ("subject_id" in cohort.columns and n_old) else (
        0 if n_old == 0 else None)
    keep_all = np.ones(n, dtype=bool)
    keep_young = ~old

    rows_all = group_rows(frames, models, keep_all, a.B, a.seed)
    rows_young = group_rows(frames, models, keep_young, a.B, a.seed)

    out(f"split={a.split} N={n} num_ctx={a.num_ctx} B={a.B} seed={a.seed} (POST HOC sensitivity, FIB-4 tier 1,30/2,67)")
    subj_txt = f"{subj} benh nhan (subject_id duy nhat)" if subj is not None else "khong co cot subject_id"
    out(f"Loai age_at_admission > {AGE_CUT}: {n_old} note, {subj_txt}; con lai {n - n_old} note")
    for title, rows, nn in ((f"TAT CA (N={n})", rows_all, n),
                            (f"SAU KHI LOAI > {AGE_CUT} (N={n - n_old})", rows_young, n - n_old)):
        out(f"\n== {title} ==")
        for c in CONDS:
            tag = "PRIMARY pure" if c == "pure" else "ablation hybrid"
            out(f"  [{tag}]")
            for r in rows:
                if r["cond"] == c:
                    out(_line(r))
    out("\nLUU Y: ITS = giu tier tren mau so = note co diem oracle (note khong tinh duoc tinh la sai).")
    out("CI 95% = bootstrap percentile theo note, seed co dinh. Day la phan tich mo ta, khong phai kiem dinh.")
    return {"N": n, "excluded_notes": n_old, "excluded_subjects": subj,
            "all": rows_all, "younger": rows_young}


if __name__ == "__main__":
    main()
