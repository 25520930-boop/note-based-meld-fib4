"""Test layer_b_prf.py tren du lieu synthetic (dap an tinh tay). Chay: python3 scripts/test_layer_b_prf.py"""
import contextlib
import csv
import io
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402
import layer_b_vs_taxonomy as LB  # noqa: E402
import layer_b_prf as PRF  # noqa: E402
from layer_b_value_cells_bootstrap import ci_ratio  # noqa: E402

tmp = Path(tempfile.mkdtemp())
LB.DATA_DIR = tmp
NOTES = {
    "93000001": ("Creatinine 1.2 mg/dL today. Sodium 140. Platelet count 250.", {"creatinine": 1.2, "sodium": 140.0, "platelet": 250.0}),
    "93000002": ("Creatinine 2.5 on admission, 1.1 at discharge. Sodium 131.", {"creatinine": 1.4, "sodium": 131.0, "inr": 1.3}),
    "93000003": ("Patient discharged in stable condition.", {"creatinine": 1.0, "inr": 1.1, "platelet": 180.0}),
    "93000004": ("Albumin 3.1 at discharge. ALT 45 AST 50.", {"albumin": 3.1, "alt": 40.0, "ast": 50.0}),
}
rows = [{"note_id": nid, "note_text": text, **{v: gt.get(v, math.nan) for v in E.ALL_VARS}} for nid, (text, gt) in NOTES.items()]
pd.DataFrame(rows).to_csv(tmp / LB.COHORT_FILE, index=False)
pd.DataFrame([{"note_id": k, "dataset_split": "dev_tuning"} for k in NOTES]).to_csv(tmp / LB.SPLIT_FILE, index=False)
ann = [
    ("93000001", "creatinine", "1.2", 0), ("93000001", "sodium", "140", 0), ("93000001", "platelet", "250", 0),
    ("93000002", "creatinine", "1.1", 0), ("93000002", "sodium", "131", 0), ("93000002", "inr", "", 1),
    ("93000003", "creatinine", "", 1), ("93000003", "inr", "", 1), ("93000003", "platelet", "", 1),
    ("93000004", "albumin", "3.1", 0), ("93000004", "alt", "45", 0), ("93000004", "ast", "50", 0),
]
with open(tmp / LB.LAYER_B_FILE, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["note_id", "variable", "value", "absent", "uncertain", "annotator_round", "timestamp"])
    for nid, var, val, ab in ann:
        w.writerow([nid, var, val, ab, 0, 1, "2026-10-14T00:00:00Z"])
PRED = {
    "m1": {"93000001": {"creatinine": 1.2, "sodium": 140, "platelet": 250}, "93000002": {"creatinine": 1.1, "sodium": 131},
           "93000003": {}, "93000004": {"albumin": 3.1, "alt": 45, "ast": 50}},
    "qwen3:1.7b": {"93000001": {"creatinine": 1.2, "sodium": 139, "platelet": 100}, "93000002": {"creatinine": 2.5, "sodium": 131},
                   "93000003": {"creatinine": 1.0}, "93000004": {"albumin": 3.1, "alt": 40, "ast": 50}},
}
for m, d in PRED.items():
    out = []
    for nid in NOTES:
        rec = {"note_id": nid, "error": ""}
        for v in E.ALL_VARS:
            rec[f"{v}_pred"] = d[nid].get(v, "")
        out.append(rec)
    pd.DataFrame(out).to_csv(tmp / f"v5_{m.replace(':', '_')}_dev_tuning_ctx16384.csv", index=False)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    T = PRF.main(["--models", "m1", "qwen3:1.7b", "--B", "200", "--seed", "3"])
text = buf.getvalue()

# m1: dung het. TP 8, FP 0, FN 0, TN 4
s = T["m1"][["tp", "fp", "fn", "tn", "fab"]].sum()
assert tuple(int(x) for x in s) == (8, 0, 0, 4, 0), s
# 1.7b (tinh tay): TP 4 (creat n1, Na n2, alb, ast); FP 5 (Na139, plt100, creat2.5, bia creat n3, alt40); FN 4; TN 3; fab 1
s = T["qwen3:1.7b"][["tp", "fp", "fn", "tn", "fab", "hn"]].sum()
assert tuple(int(x) for x in s) == (4, 5, 4, 3, 1, 4), s
t = T["qwen3:1.7b"]
assert abs(t["tp"].sum() / (t["tp"].sum() + t["fp"].sum()) - 4 / 9) < 1e-12          # precision
assert abs(t["tp"].sum() / (t["tp"].sum() + t["fn"].sum()) - 0.5) < 1e-12            # recall
assert abs(2 * t["tp"].sum() / (2 * t["tp"].sum() + t["fp"].sum() + t["fn"].sum()) - 8 / 17) < 1e-12  # F1
assert abs(t["tn"].sum() / t["hn"].sum() - 0.75) < 1e-12                              # specificity
# recall = 'khop nhan tay tren o co gia tri' cua eval_model (doi chieu doc lap)
latest, _ = LB.load_latest(tmp / LB.LAYER_B_FILE, 1)
cohort = pd.read_csv(tmp / LB.COHORT_FILE, dtype={"note_id": str})
P, _ = LB.build_pairs(latest, cohort, {k: "dev_tuning" for k in NOTES})
ref = LB.eval_model(P, LB.load_preds("qwen3:1.7b", "dev_tuning", 16384))
assert int(ref["human_ok"][~P["absent"].to_numpy()].sum()) == 4
# dong pooled cua 1.7b in diem uoc luong dung (44.4 / 50.0 / 47.1 / 75.0)
line = next(l for l in text.splitlines() if l.startswith("qwen3:1.7b") and "[" in l)
for v in ("44.4", "50.0", "47.1", "75.0"):
    assert v in line, line
assert "smallest model, reported separately" in text and "PER VARIABLE" in text
for nid in NOTES:
    assert nid not in text
# CI dung ham bootstrap theo note
arr = PRF.per_note(T["m1"], sorted(NOTES), ["tp", "pp"])
assert ci_ratio(arr["tp"], arr["pp"], np.zeros((5, 4), dtype=int))[0] == 1.0
# G6
pd.DataFrame([{"note_id": k, "dataset_split": "test_heldout"} for k in NOTES]).to_csv(tmp / LB.SPLIT_FILE, index=False)
try:
    PRF.main(["--models", "m1"])
    raise AssertionError("G6 not enforced")
except SystemExit as e:
    assert "G6" in str(e)
print("PASS layer_b_prf")
