#!/usr/bin/env python3
"""Rut mau con ngau nhien (don gian, khong hoan lai) cho thi nghiem phu "thinking on vs off". File moi.

Seed co dinh 20261013. Kich thuoc --n chi nhan 100 hoac 160. Ghi <DATA_DIR>/think_subset_<split>_n<N>.txt
(mot note_id moi dong, sap xep tang dan). Khong ghi de file co san.

Quan trong: viec chon mau KHONG dung ket qua (outcome), nen duoc phep voi test_heldout. Tuy nhien mau con
PHAI duoc rut TRUOC moi danh gia held-out cua thi nghiem nay.

An toan: thu muc du lieu lay tu bien moi truong MELD_DATA_DIR (mac dinh data_synth/).
Stdout chi in so tong hop (dem). Khong in note_id, note_text.

Chay (synthetic):
  python3 scripts/sample_think_subset.py --split dev --n 100
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
SEED = 20261013
ALLOWED_N = (100, 160)


def pool_ids(split, data_dir=None):
    """note_id cua split (co trong ca cohort va bang split), da sap xep."""
    d = DATA_DIR if data_dir is None else Path(data_dir)
    cohort = pd.read_csv(d / "mimic_cohort_500.csv", dtype={"note_id": str}, usecols=["note_id"])
    sp = pd.read_csv(d / "mimic_cohort_split_500.csv", dtype={"note_id": str},
                     usecols=["note_id", "dataset_split"])
    ids = set(sp.loc[sp["dataset_split"] == split, "note_id"]) & set(cohort["note_id"])
    return sorted(ids)


def draw_subset(pool, n, seed=SEED):
    """Mau con don gian khong hoan lai, co dinh seed. Tra ve list da sap xep."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=n, replace=False)
    return sorted(pool[i] for i in idx)


def write_subset(split, n, data_dir=None):
    d = DATA_DIR if data_dir is None else Path(data_dir)
    out = d / f"think_subset_{split}_n{n}.txt"
    if out.exists():
        sys.exit(f"Tu choi: {out.name} da ton tai. Khong ghi de; xoa tay neu that su muon rut lai.")
    pool = pool_ids(split, d)
    if len(pool) < n:
        sys.exit(f"Tu choi: split '{split}' chi co {len(pool)} note (can {n}).")
    chosen = draw_subset(pool, n)
    with open(out, "x", encoding="utf-8") as fh:
        fh.write("\n".join(chosen) + "\n")
    return out, len(pool), len(chosen)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rut mau con think_subset (seed 20261013).")
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--n", type=int, required=True, choices=list(ALLOWED_N))
    a = ap.parse_args(argv)
    out, pool_n, n = write_subset(a.split, a.n)
    print(f"split={a.split} pool={pool_n} subset_n={n} seed={SEED} file={out.name}")
    print("NHAC NHO: mau con phai duoc rut TRUOC moi danh gia held-out cua thi nghiem thinking.")


if __name__ == "__main__":
    main()
