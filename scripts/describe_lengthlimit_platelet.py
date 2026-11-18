#!/usr/bin/env python3
"""MO TA them, post-hoc, chi so dem (DECISIONS 2026-10-13 muc 5). Chi import file dong bang; khong sua.
Chi in so tong hop; khong in note_id/note/gia tri tung ca; khong ghi file.

(A) LengthLimit cua thinking theo do dai note: file v5think_<model>_<split>_ctx<N>.csv (mac dinh qwen3:8b). Do dai note = prompt_eval_count
    (token; neu dong thinking thieu thi lay tu file v5 tat thinking cung model/note). Chia 4 phan tu (theo phan bo pooled), dem
    so ca va so LengthLimit moi phan tu; trung vi prompt_eval_count cua nhom LengthLimit vs nhom con lai.
(B) Platelet FABRICATION (nhan taxonomy v2 tight, tol chinh) theo model: bao nhieu gia tri DU DOAN xuat hien dang SO o dau do trong
    note (|pred - so| <= tol chinh, quet toan van), tuc la khong nam trong cua so ngu canh "platelet" (neu nam trong do thi nhan khong
    phai FABRICATION). Mac dinh 6 model; qwen3:8b la model duoc hoi.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/describe_lengthlimit_platelet.py --split test_heldout --allow-heldout
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import eval_v5_1 as E1  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

MODELS = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b"]


def fname(prefix, m, split, ctx):
    return R.DATA_DIR / f"{prefix}_{m.replace(':', '_').replace('/', '_')}_{split}_ctx{ctx}.csv"


def quartile_table(length, flag):
    """length: Series so; flag: Series bool (LengthLimit). -> list dong in."""
    ok = length.notna()
    length, flag = length[ok], flag[ok]
    if len(length) < 4 or length.nunique() < 4:
        return [f"    khong chia duoc 4 phan tu (n co do dai={len(length)})"]
    bins = pd.qcut(length, 4, duplicates="drop")
    rows = []
    for b in bins.cat.categories:
        m = bins == b
        rows.append(f"    {str(b):<24} n={int(m.sum()):>3}  LengthLimit={int(flag[m].sum()):>3} ({100 * flag[m].mean():.0f}%)")
    return rows


def part_a(models, split, ctx):
    print("(A) LengthLimit cua thinking theo do dai note (prompt_eval_count, token)")
    for m in models:
        f = fname("v5think", m, split, ctx)
        if not f.exists():
            print(f"  --- {m}: chua co file thinking ---")
            continue
        t = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        length = pd.to_numeric(t["prompt_eval_count"], errors="coerce")
        n_fallback = 0
        f0 = fname("v5", m, split, ctx)
        if length.isna().any() and f0.exists():
            off = R.latest_rows(pd.read_csv(f0, dtype={"note_id": str})).set_index("note_id")["prompt_eval_count"]
            fill = t["note_id"].map(off)
            n_fallback = int((length.isna() & fill.notna()).sum())
            length = length.fillna(pd.to_numeric(fill, errors="coerce"))
        err = t["error"].fillna("").astype(str)
        ll = err.eq("LengthLimit")
        print(f"  --- {m} | dong thinking={len(t)} | LengthLimit={int(ll.sum())} | loi khac={int((err.ne('') & ~ll).sum())} | "
              f"do dai lay tu file tat thinking: {n_fallback} ca ---")
        for r in quartile_table(length, ll):
            print(r)
        if ll.any() and (~ll).any():
            print(f"    trung vi prompt_eval_count: LengthLimit={length[ll].median():.0f}  con lai={length[~ll].median():.0f}")


def part_b(models, split, allow_heldout, ctx):
    print("(B) Platelet FABRICATION: gia tri du doan co xuat hien dang so trong note (quet toan van)?")
    cohort = E.load(split, allow_heldout)
    for m in models:
        f = fname("v5", m, split, ctx)
        if not f.exists():
            print(f"  --- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        lr = E1.label_rows(cohort, pred, "platelet", "tight", E.PRIMARY_TOL)
        df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
        n_gt = sum(l != "NO_GT" for l, _ in lr)
        fab = [(r["platelet_pred"], r["note_text"]) for (l, _), (_, r) in zip(lr, df.iterrows()) if l == "FABRICATION"]
        in_note = 0
        for p, text in fab:
            nums = [float(x) for x in E.NUM_RE.findall(str(text))]
            in_note += any(E.close(p, v, E.PRIMARY_TOL) for v in nums)
        print(f"  {m:<14} Fab={len(fab)} / co_GT={n_gt}; trong do gia tri du doan xuat hien dang so trong note={in_note}, "
              f"KHONG xuat hien o dau={len(fab) - in_note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, help="model cho phan (B)")
    ap.add_argument("--think-models", nargs="+", default=["qwen3:8b"], help="model co file thinking cho phan (A)")
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    E.DATA_DIR = R.DATA_DIR
    print(f"split={a.split} (MO TA post-hoc, chi so dem; tight, tol chinh {E.PRIMARY_TOL})")
    part_a(a.think_models, a.split, a.num_ctx)
    part_b(a.models, a.split, a.allow_heldout, a.num_ctx)


if __name__ == "__main__":
    main()
