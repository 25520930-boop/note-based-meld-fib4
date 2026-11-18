"""Test layer_b_note_bootstrap.py tren du lieu synthetic (thu muc tam). Chay: python3 scripts/test_layer_b_note_bootstrap.py"""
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

# ---- 1. thong ke thuan (bootstrap) khop tinh toan doc lap, cung quy uoc RNG -----------------------------------
n = np.array([8., 8., 6., 8.]); h = np.array([8., 6., 2., 7.]); a = np.array([5., 4., 1., 6.])
r = NB.bootstrap(n, h, a, B=300, seed=3)
assert abs(r["H"][0] - 23 / 30) < 1e-12 and abs(r["A"][0] - 16 / 30) < 1e-12 and abs(r["D"][0] - 7 / 30) < 1e-12, r
idx = np.random.default_rng(3).integers(0, 4, size=(300, 4))
Hs, As = [], []
for row in idx:
    Hs.append(sum(h[i] for i in row) / sum(n[i] for i in row))
    As.append(sum(a[i] for i in row) / sum(n[i] for i in row))
assert abs(r["H"][1] - np.percentile(Hs, 2.5)) < 1e-12 and abs(r["H"][2] - np.percentile(Hs, 97.5)) < 1e-12
D = np.array(Hs) - np.array(As)
assert abs(r["D"][1] - np.percentile(D, 2.5)) < 1e-12 and abs(r["D"][2] - np.percentile(D, 97.5)) < 1e-12
assert NB.bootstrap(n, h, a, B=300, seed=3) == r            # xac dinh
r2 = NB.bootstrap(n, np.minimum(n, 8), a, B=100, seed=1)     # moi cap dung -> CI suy bien
assert r2["H"] == (1.0, 1.0, 1.0)

# ---- 2. tich hop: du lieu synthetic, khop voi layer_b_vs_taxonomy.sec_d ---------------------------------------
tmp = Path(tempfile.mkdtemp())
LB.DATA_DIR = tmp
NOTES = {
    "92000001": ("Creatinine 1.2 mg/dL today. Sodium 140. Platelet count 250.", {"creatinine": 1.2, "sodium": 140.0, "platelet": 250.0}),
    "92000002": ("Creatinine 2.5 on admission, 1.1 at discharge. Sodium 131.", {"creatinine": 1.4, "sodium": 131.0, "inr": 1.3}),
    "92000003": ("Patient discharged in stable condition.", {"creatinine": 1.0, "inr": 1.1, "platelet": 180.0}),
    "92000004": ("Albumin 3.1 at discharge. ALT 45 AST 50.", {"albumin": 3.1, "alt": 40.0, "ast": 50.0}),
}
rows = []
for nid, (text, gt) in NOTES.items():
    rows.append({"note_id": nid, "note_text": text, **{v: gt.get(v, math.nan) for v in E.ALL_VARS}})
pd.DataFrame(rows).to_csv(tmp / LB.COHORT_FILE, index=False)
pd.DataFrame([{"note_id": k, "dataset_split": "dev_tuning"} for k in NOTES]).to_csv(tmp / LB.SPLIT_FILE, index=False)
ann = [  # note, var, value, absent
    ("92000001", "creatinine", "1.2", 0), ("92000001", "sodium", "140", 0), ("92000001", "platelet", "250", 0),
    ("92000002", "creatinine", "1.1", 0), ("92000002", "sodium", "131", 0), ("92000002", "inr", "", 1),
    ("92000003", "creatinine", "", 1), ("92000003", "inr", "", 1), ("92000003", "platelet", "", 1),
    ("92000004", "albumin", "3.1", 0), ("92000004", "alt", "45", 0), ("92000004", "ast", "50", 0),
]
with open(tmp / LB.LAYER_B_FILE, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["note_id", "variable", "value", "absent", "uncertain", "annotator_round", "timestamp"])
    for nid, var, val, ab in ann:
        w.writerow([nid, var, val, ab, 0, 1, "2026-10-14T00:00:00Z"])
PRED = {  # model -> note -> {var: value}
    "m1": {"92000001": {"creatinine": 1.2, "sodium": 140, "platelet": 250}, "92000002": {"creatinine": 1.1, "sodium": 131},
           "92000003": {}, "92000004": {"albumin": 3.1, "alt": 45, "ast": 50}},
    "m2": {"92000001": {"creatinine": 1.2, "sodium": 139, "platelet": 100}, "92000002": {"creatinine": 2.5, "sodium": 131},
           "92000003": {"creatinine": 1.0}, "92000004": {"albumin": 3.1, "alt": 40, "ast": 50}},
}
for m, d in PRED.items():
    out = []
    for nid in NOTES:
        rec = {"note_id": nid, "error": ""}
        for v in E.ALL_VARS:
            rec[f"{v}_pred"] = d[nid].get(v, "")
        out.append(rec)
    pd.DataFrame(out).to_csv(tmp / f"v5_{m}_dev_tuning_ctx16384.csv", index=False)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    tables = NB.main(["--models", "m1", "m2", "--B", "200", "--seed", "5"])
text = buf.getvalue()
latest, _ = LB.load_latest(tmp / LB.LAYER_B_FILE, 1)
cohort = pd.read_csv(tmp / LB.COHORT_FILE, dtype={"note_id": str})
split_of = {k: "dev_tuning" for k in NOTES}
P, _ = LB.build_pairs(latest, cohort, split_of)
for m in ("m1", "m2"):
    preds = LB.load_preds(m, "dev_tuning", 16384)
    ref = LB.sec_d(LB.eval_model(P, preds)).set_index("var")
    M = tables[m]
    assert abs(100 * M["human_ok"].mean() - ref.loc["POOLED", "human_ref_agree%"]) < 1e-9
    assert abs(100 * M["auto_ok"].mean() - ref.loc["POOLED", "auto_MATCH%"]) < 1e-9
    ids, n_, h_, a_, ba_ = NB.note_counts(M, NB.SIX_VARS)
    S = M[M["var"].isin(NB.SIX_VARS)]
    assert n_.sum() == len(S) and h_.sum() == S["human_ok"].sum() and a_.sum() == S["auto_ok"].sum()
# m1 dong thuan tuyet doi voi nhan tay; 'cung vang mat' dem dung (inr, creatinine, platelet cua note 3 = 3 o)
M1 = tables["m1"]
assert M1["human_ok"].all() and int(M1["both_absent"].sum()) == 4  # note2 inr + note3 x3
assert "8 variables" in text and "6 variables" in text and "both_absent" in text and "post-hoc" in text
for nid in NOTES:
    assert nid not in text
# G6: note thuoc test_heldout can --allow-heldout
pd.DataFrame([{"note_id": k, "dataset_split": "test_heldout"} for k in NOTES]).to_csv(tmp / LB.SPLIT_FILE, index=False)
try:
    NB.main(["--models", "m1"])
    raise AssertionError("G6 not enforced")
except SystemExit as e:
    assert "G6" in str(e)
print("PASS layer_b_note_bootstrap")
