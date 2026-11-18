"""Test layer_b_value_cells_bootstrap.py tren du lieu synthetic. Chay: python3 scripts/test_layer_b_value_cells_bootstrap.py"""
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
import layer_b_note_bootstrap as NB  # noqa: E402
import layer_b_value_cells_bootstrap as VC  # noqa: E402

# ---- 1. ci_ratio khop tinh toan doc lap -------------------------------------------------------------------------
num = np.array([3., 1., 2., 0.]); den = np.array([3., 2., 3., 1.])
idx = np.random.default_rng(11).integers(0, 4, size=(300, 4))
pt, lo, hi = VC.ci_ratio(num, den, idx)
assert abs(pt - 6 / 9) < 1e-12
vals = [sum(num[i] for i in row) / sum(den[i] for i in row) for row in idx]
assert abs(lo - np.percentile(vals, 2.5)) < 1e-12 and abs(hi - np.percentile(vals, 97.5)) < 1e-12
# resample voi mau = 0 bi bo
z = VC.ci_ratio(np.array([1., 0.]), np.array([1., 0.]), np.array([[1, 1], [0, 1], [0, 0]]))
assert z[0] == 1.0 and z[1] == 1.0 and z[2] == 1.0

# ---- 2. tich hop ---------------------------------------------------------------------------------------------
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
    tables = VC.main(["--models", "m1", "qwen3:1.7b", "--B", "200", "--seed", "4"])
text = buf.getvalue()
# (A): 8 o co gia tri, 6 bang tham chieu (hand): note1 3/3, note2 1/2, note4 2/3
assert "pooled (all variables)" in text and "   6/8   " in text.replace("    6/8", "   6/8   "), text
latest, _ = LB.load_latest(tmp / LB.LAYER_B_FILE, 1)
cohort = pd.read_csv(tmp / LB.COHORT_FILE, dtype={"note_id": str})
P, _ = LB.build_pairs(latest, cohort, {k: "dev_tuning" for k in NOTES})
V = P[(~P["absent"]) & P["gt_present"]]
assert len(V) == 8 and int(V["human_reflects"].sum()) == 6
# (B): m1 khop nhan tay 8/8; doi chieu voi eval_model doc lap
for m in ("m1", "qwen3:1.7b"):
    preds = LB.load_preds(m, "dev_tuning", 16384)
    ref = LB.eval_model(P, preds)
    kept_abs = [r["absent"] for r in P.to_dict("records") if preds.get(r["note_id"]) is not None]
    ref = ref[~pd.Series(kept_abs, index=ref.index)]
    T = tables[m]
    assert len(T) == len(ref) == 8
    assert int(T["human_ok"].sum()) == int(ref["human_ok"].sum()) and int(T["auto_ok"].sum()) == int(ref["auto_ok"].sum())
assert int(tables["m1"]["human_ok"].sum()) == 8
# cac cap cung vang mat khong nam trong bang (note3 + inr note2 bi loai)
assert ("93000003" not in set(tables["m1"]["note_id"]))
assert "smallest model, reported separately" in text and "6 variables" in text and "post-hoc" in text
for nid in NOTES:
    assert nid not in text
# G6
pd.DataFrame([{"note_id": k, "dataset_split": "test_heldout"} for k in NOTES]).to_csv(tmp / LB.SPLIT_FILE, index=False)
try:
    VC.main(["--models", "m1"])
    raise AssertionError("G6 not enforced")
except SystemExit as e:
    assert "G6" in str(e)
print("PASS layer_b_value_cells_bootstrap")
