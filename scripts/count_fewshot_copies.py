#!/usr/bin/env python3
"""G0: DEM du doan model TRUNG gia tri trong 3 vi du few-shot cua prompt v5 (CHI SO DEM; khong in note_id/note/gia tri that;
khong ghi file). MO TA, post-hoc (BOARD 2026-10-22: xem 20 note dev thay gia tri bia trung few-shot).

Few-shot (scripts/prompt_v5.py, TU CHE, khong phai MIMIC) cho 2 tap gia tri:
  FS_SAME[bien] = gia tri cua bien do ghi trong 3 note few-shot + 3 dap an (FEWSHOT_NOTE_VALUES, liet ke tay, test kiem)
  FS_ANY        = hop FS_SAME cua moi bien -> bat chep cheo bien (vd 2.1 cua bilirubin tra cho INR)
"Trung" = bang dung (|pred - fs| <= 1e-6), KHONG dung dung sai 0.1 (tranh dem nham gia tri lan can).

O duoc xet: dong khong loi, GT khac null, du doan khac null. Dung cua so tu khoa V cua eval_v5 (mode tight, tol 0.1) de chia:
  - GT KHONG co trong note (V khong chua GT): nhom chinh; tach theo pred CO trong V (GT_STALE) / KHONG trong V (FABRICATION)
  - MATCH (pred khop GT): nen so sanh = ti le trung few-shot do gia tri that tinh co bang vi du (vd sodium 134-141)
Doc file v5_<model>_<split>_ctx<N>.csv va c1_<model>_<split>_ctx<N>.csv (C1 dung lai 3 few-shot cua v5). Dong lap: giu dong cuoi.

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/count_fewshot_copies.py --split test_heldout --allow-heldout
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402
import prompt_v5 as P  # noqa: E402

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
VARS = E.ALL_VARS
EXACT = 1e-6


# Gia tri cua tung xet nghiem GHI TRONG 3 note few-shot (prompt_v5.py dong 27-34, 44, 53-60), liet ke tay vi cua so tu khoa
# tren note few-shot bat ca so cua bien ben canh (vd K 3.8 vao sodium). test_count_fewshot_copies.py kiem moi gia tri
# co trong FEWSHOT that va moi dap an few-shot nam trong tap nay (chong lech khi prompt doi).
FEWSHOT_NOTE_VALUES = {
    "creatinine": [1.9, 1.2, 0.8, 1.0, 1.3, 1.6],
    "bilirubin": [3.4, 2.1, 0.9, 1.4, 2.0],
    "sodium": [129, 134, 139, 141, 137, 135],
    "inr": [1.7, 1.5, 1.1, 1.2, 1.4],
    "albumin": [2.6, 3.9, 3.5, 3.1],
    "alt": [52, 41, 29, 40, 44],
    "ast": [96, 70, 33, 48, 61],
    "platelet": [88, 101, 245, 310, 280, 190],
}


def fewshot_sets():
    """FS_SAME[bien] = gia tri bien do trong note + dap an few-shot; FS_ANY = hop cua moi bien (bat chep cheo bien)."""
    same = {v: {float(x) for x in FEWSHOT_NOTE_VALUES[v]} for v in VARS}
    for _, out in P.FEWSHOT:
        for v in VARS:
            if out.get(v) is not None:
                same[v].add(float(out[v]))
    anyv = set().union(*same.values())
    return same, anyv


def hit(x, s):
    return any(abs(x - y) <= EXACT for y in s)


def load_cohort(d, split):
    co = pd.read_csv(d / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(d / "mimic_cohort_split_500.csv", dtype={"note_id": str}, usecols=["note_id", "dataset_split"])
    df = co.merge(sp, on="note_id")
    return df[df["dataset_split"] == split].reset_index(drop=True)


def count_file(path, cohort, fs_same, fs_any):
    pred = pd.read_csv(path, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
    err = df["error"].fillna("").astype(str) if "error" in df.columns else pd.Series([""] * len(df))
    rows = []
    for v in VARS:
        c = f"{v}_pred"
        if c not in df.columns:
            continue
        k = dict.fromkeys(["notin", "stale", "stale_fs", "fab", "fab_fs", "fab_any", "match", "match_fs"], 0)
        for gt, text, x, e in zip(df[v], df["note_text"], pd.to_numeric(df[c], errors="coerce"), err):
            if e or pd.isna(gt) or pd.isna(x):
                continue
            vals = E.numbers_in(E.get_contexts(text, v, "tight"))
            lab = E.classify(gt, x, vals, E.PRIMARY_TOL)
            if lab == "MATCH":
                k["match"] += 1
                k["match_fs"] += hit(x, fs_same[v])
            if any(E.close(gt, u, E.PRIMARY_TOL) for u in vals):
                continue
            k["notin"] += 1
            if lab == "GT_STALE":
                k["stale"] += 1
                k["stale_fs"] += hit(x, fs_same[v])
            elif lab == "FABRICATION":
                k["fab"] += 1
                k["fab_fs"] += hit(x, fs_same[v])
                k["fab_any"] += hit(x, fs_any)
        rows.append({"var": v, **k})
    return len(df), rows


def pct(a, b):
    return f"{100.0 * a / b:5.1f}" if b else "    -"


def main(argv=None, data_dir=None, out=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout can --allow-heldout (chi dem, mo ta).")
    d = Path(data_dir) if data_dir else DATA_DIR
    pat = re.compile(rf"^(v5|c1)_(.+)_{re.escape(a.split)}_ctx(\d+)\.csv$")
    files = sorted(p for p in d.iterdir() if pat.match(p.name))
    if not files:
        sys.exit(f"Khong tim thay file v5_/c1_ ... _{a.split}_ctx<N>.csv")
    cohort = load_cohort(d, a.split)
    fs_same, fs_any = fewshot_sets()
    out(f"split={a.split}; N note={len(cohort)}; so file={len(files)}; MO TA post-hoc; trung = bang dung (1e-6)")
    out("Gia tri few-shot (TU CHE, prompt_v5.py) theo bien: "
        + "; ".join(f"{v}={sorted(fs_same[v])}" for v in VARS))
    out(f"FS_ANY: {len(fs_any)} so khac nhau trong 3 note + dap an few-shot")
    out("Cot: notin = o co du doan, GT KHONG co trong note (theo V); stale/fab = nhan GT_STALE/FABRICATION trong notin;")
    out("     *_fs = trung few-shot CUNG bien; fab_any = trung bat ky so few-shot; match_fs% = nen (gia tri dung tinh co bang few-shot)")
    hdr = (f"{'file':<5}{'model':<16}{'notes':>6} {'bien':<11}{'notin':>6}{'stale':>6}{'st_fs':>6}"
           f"{'fab':>5}{'fab_fs':>7}{'fab_any':>8}{'fab_fs%':>8}{'match':>6}{'m_fs%':>7}")
    out(hdr)
    T = dict.fromkeys(["notin", "stale", "stale_fs", "fab", "fab_fs", "fab_any", "match", "match_fs"], 0)
    for p in files:
        m = pat.match(p.name)
        notes, rows = count_file(p, cohort, fs_same, fs_any)
        for r in rows:
            for key in T:
                T[key] += r[key]
            out(f"{m.group(1):<5}{m.group(2):<16}{notes:>6} {r['var']:<11}{r['notin']:>6}{r['stale']:>6}{r['stale_fs']:>6}"
                f"{r['fab']:>5}{r['fab_fs']:>7}{r['fab_any']:>8}{pct(r['fab_fs'], r['fab']):>8}"
                f"{r['match']:>6}{pct(r['match_fs'], r['match']):>7}")
    out(f"TONG (moi file x bien): notin={T['notin']}; GT_STALE={T['stale']} (trung few-shot {T['stale_fs']}); "
        f"FABRICATION={T['fab']} (trung few-shot cung bien {T['fab_fs']} = {pct(T['fab_fs'], T['fab']).strip()}%; "
        f"bat ky so few-shot {T['fab_any']}); MATCH={T['match']} (trung few-shot {T['match_fs']} = "
        f"{pct(T['match_fs'], T['match']).strip()}%)")
    out("Doc: fab_fs% cao hon han m_fs% (nen) -> model chep vi du few-shot khi note khong co gia tri. Chi so dem, mo ta.")


if __name__ == "__main__":
    main()
