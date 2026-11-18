"""Test synthetic cho fib4_age89_sensitivity.py (POST HOC). Du lieu tam, dap an tinh tay, khong doc du lieu that.

6 note (dev_tuning), FIB-4 oracle = tuoi*AST/(PLT*sqrt(ALT)); tier 0/1/2 theo 1,30 / 2,67.
  n1 60t  ast40 alt40 plt200 -> 1,90 (tier1)     n2 70t ast30 alt20 plt300 -> 1,57 (tier1)
  n3 75t  ast90 alt30 plt100 -> 12,3 (tier2)     n4 91t ast60 alt20 plt100 -> 12,2 (tier2)  [>89]
  n5 95t  ast20 alt50 plt300 -> 0,90 (tier0)     n6 92t ast50 alt25 plt200 -> 4,6 (tier2)   [>89]
Model qwen3:4b (pure): n2 plt=150 (tier2, sai); n3 ast thieu; n5 plt thieu. Hybrid: PLT lay tu cau truc.
Model qwen3:1.7b: dung 100%.
Ky vong: loai 3 note / 3 benh nhan. TAT CA: pure 4b N_ok 4/6, ITS 3/6; hybrid 4b N_ok 5/6, ITS 5/6;
 1.7b pure ITS 6/6. SAU LOAI: pure 4b N_ok 2/3, ITS 1/3; hybrid 4b ITS 2/3.
 MAE pure 4b TAT CA = 1,565/4 = 0,391; MAE pure 4b SAU LOAI = 1,565/2 = 0,783; MedAE pure 4b TAT CA = 0; hybrid MAE = 0.
"""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="fib4_age_test_")
os.environ["MELD_DATA_DIR"] = TMP  # truoc khi import (score_impact_v5 doc bien luc import)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fib4_age89_sensitivity as F  # noqa: E402

NOTES = [
    # id, subject, age, ast, alt, plt (oracle)
    ("90000001-DS-1", 1, 60, 40, 40, 200),
    ("90000002-DS-1", 2, 70, 30, 20, 300),
    ("90000003-DS-1", 3, 75, 90, 30, 100),
    ("90000004-DS-1", 4, 91, 60, 20, 100),
    ("90000005-DS-1", 5, 95, 20, 50, 300),
    ("90000006-DS-1", 6, 92, 50, 25, 200),
]
# pred 4b: (ast, alt, plt) ; None = thieu
PRED_4B = [(40, 40, 200), (30, 20, 150), (None, 30, 100), (60, 20, 100), (20, 50, None), (50, 25, 200)]
PRED_17B = [(a, l, p) for (_, _, _, a, l, p) in NOTES]
MELD_OK = {"creatinine": 1.0, "bilirubin": 1.0, "sodium": 137.0, "inr": 1.0, "albumin": 4.0}


def make():
    rows = []
    for (nid, sub, age, ast, alt, plt) in NOTES:
        r = {"note_id": nid, "subject_id": sub, "age_at_admission": age, "gender": "F" if sub % 2 else "M",
             "ast": ast, "alt": alt, "platelet": plt, "note_text": "synthetic"}
        r.update(MELD_OK)
        rows.append(r)
    pd.DataFrame(rows).to_csv(Path(TMP) / "mimic_cohort_500.csv", index=False)
    pd.DataFrame({"note_id": [n[0] for n in NOTES], "dataset_split": ["dev_tuning"] * len(NOTES)}).to_csv(
        Path(TMP) / "mimic_cohort_split_500.csv", index=False)

    def pred_file(name, preds):
        p = []
        for (nid, *_), (a, l, pl) in zip(NOTES, preds):
            r = {"note_id": nid, "error": "", "model": name}
            r.update({f"{k}_pred": v for k, v in MELD_OK.items()})
            r.update({"ast_pred": a, "alt_pred": l, "platelet_pred": pl})
            p.append(r)
        fn = Path(TMP) / f"v5_{name.replace(':', '_')}_dev_tuning_ctx16384.csv"
        pd.DataFrame(p).to_csv(fn, index=False)

    pred_file("qwen3:4b", PRED_4B)
    pred_file("qwen3:1.7b", PRED_17B)


def find(rows, cond, model):
    return next(r for r in rows if r["cond"] == cond and r["model"] == model)


def main():
    try:
        make()
        buf = io.StringIO()
        lines = []
        with contextlib.redirect_stdout(buf):
            res = F.main(["--models", "qwen3:4b", "qwen3:1.7b", "--split", "dev_tuning", "--B", "50"], out=lines.append)
        o = buf.getvalue() + "\n".join(lines)

        assert res["excluded_notes"] == 3, res["excluded_notes"]
        assert res["excluded_subjects"] == 3, res["excluded_subjects"]
        assert res["N"] == 6

        a = res["all"]
        p4 = find(a, "pure", "qwen3:4b")
        assert (p4["N_gt"], p4["N_ok"], p4["k_its"]) == (6, 4, 3), (p4["N_gt"], p4["N_ok"], p4["k_its"])
        assert abs(p4["pt"]["MAE"] - 1.565 / 4) < 0.002, p4["pt"]["MAE"]
        assert abs(p4["pt"]["MedAE"]) < 1e-9, p4["pt"]["MedAE"]
        h4 = find(a, "hybrid", "qwen3:4b")
        assert (h4["N_ok"], h4["k_its"]) == (5, 5), (h4["N_ok"], h4["k_its"])
        assert abs(h4["pt"]["MAE"]) < 1e-9, h4["pt"]["MAE"]
        q17 = find(a, "pure", "qwen3:1.7b")
        assert (q17["N_ok"], q17["k_its"]) == (6, 6)

        y = res["younger"]
        py = find(y, "pure", "qwen3:4b")
        assert (py["N_gt"], py["N_ok"], py["k_its"]) == (3, 2, 1), (py["N_gt"], py["N_ok"], py["k_its"])
        assert abs(py["pt"]["MAE"] - 1.565 / 2) < 0.002, py["pt"]["MAE"]
        hy = find(y, "hybrid", "qwen3:4b")
        assert (hy["N_gt"], hy["N_ok"], hy["k_its"]) == (3, 2, 2), (hy["N_gt"], hy["N_ok"], hy["k_its"])

        # Stdout: khong note_id / subject / id synthetic
        assert not re.search(r"[0-9]{8}-DS-", o), "stdout co note_id"
        assert "90000" not in o, "stdout co id"
        assert "Loai age_at_admission > 89: 3 note, 3 benh nhan" in o

        # G6: test_heldout bi chan khi thieu --allow-heldout
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                F.main(["--models", "qwen3:4b", "--split", "test_heldout"], out=lambda *_: None)
            raise AssertionError("phai chan test_heldout")
        except SystemExit:
            pass
        print("ALL PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
