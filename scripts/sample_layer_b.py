#!/usr/bin/env python3
"""Chon mau Layer B: ngau nhien don gian tu mot split, seed co dinh. File moi.

Khong dung GT hay output model (mau doc lap voi ket qua) -> uoc luong khong thien lech.
Ghi danh sach note_id ra <data dir>/layer_b_ids_<split>_n<N>.txt (khong in note_id ra stdout).
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/sample_layer_b.py --split test_heldout --n 50
Luu y: doc note held-out co the anh huong thiet ke prompt sau nay -> chi bat dau gan nhan SAU KHI moi prompt
(v5, C1) da dong bang (xem outputs/analysis_plan.md).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
SEED = 20261011


def sample(split, n, seed=SEED):
    sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str}, usecols=["note_id", "dataset_split"])
    ids = sorted(sp.loc[sp["dataset_split"] == split, "note_id"])
    if n > len(ids):
        raise SystemExit(f"Chi co {len(ids)} ca trong split {split}, khong du {n}.")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=n, replace=False).tolist()), len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--c1-frozen", action="store_true",
                    help="xac nhan prompt C1 da dong bang (bat buoc voi test_heldout; DECISIONS 2026-10-11 Q6)")
    a = ap.parse_args()
    if a.split == "test_heldout" and not a.c1_frozen:
        raise SystemExit("Q6: chi chon/doc note held-out cho Layer B SAU KHI prompt C1 dong bang. Them --c1-frozen khi da dong bang.")
    chosen, total = sample(a.split, a.n)
    out = DATA_DIR / f"layer_b_ids_{a.split}_n{a.n}.txt"
    if out.exists():
        raise SystemExit(f"Da co {out.name}; khong ghi de (mau phai co dinh). Xoa tay neu that su muon chon lai.")
    out.write_text("\n".join(chosen) + "\n")
    print(f"Da chon {len(chosen)}/{total} ca tu split={a.split} (seed {SEED}) -> {out.name}")


if __name__ == "__main__":
    main()
