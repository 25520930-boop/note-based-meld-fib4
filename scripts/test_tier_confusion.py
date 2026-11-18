"""Test tier_confusion.py: (1) ham ma tran/recall/kappa tren so tinh tay; (2) tich hop tren ban sao synthetic tam (khong du lieu that)."""
import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_impact_v5 as S  # noqa: E402
import tier_confusion as TC  # noqa: E402

# ---- 1. tinh tay ----------------------------------------------------------------------------------------------
# 10 note: GT tier 0 x5, 1 x3, 2 x2 (lech lop, giong vi du 8/2). Model: dung 4/5 t0, 1 t0 -> NC; t1: 2 dung, 1 -> 0; t2: 1 dung, 1 NC
to = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2], float)
tp = np.array([0, 0, 0, 0, np.nan, 1, 1, 0, 2, np.nan], float)
oo = np.ones(10, bool)
ok = ~np.isnan(tp)
M = TC.confusion(to, np.nan_to_num(tp), oo, ok)
assert M.tolist() == [[4, 0, 0, 1], [1, 2, 0, 0], [0, 0, 1, 1]], M
r = TC.metrics(M)
assert r["n_gt"] == 10 and r["n_comp"] == 8 and abs(r["its_acc"] - 0.7) < 1e-12
assert [round(x, 4) for x in r["rec_its"]] == [0.8, round(2 / 3, 4), 0.5]
assert [round(x, 4) for x in r["rec_comp"]] == [1.0, round(2 / 3, 4), 1.0]
# kappa tren 3x3 [[4,0,0],[1,2,0],[0,0,1]]: po = 7/8; pe = (4*5 + 3*2 + 1*1)/64 = 27/64
assert abs(r["kappa"] - ((7 / 8 - 27 / 64) / (1 - 27 / 64))) < 1e-12
# note khong co oracle bi bo khoi mau so
M2 = TC.confusion(np.array([0, 2.]), np.array([0, 2.]), np.array([True, False]), np.array([True, True]))
assert M2.sum() == 1
assert math.isnan(TC.kappa(np.zeros((3, 3), int)))

# ---- 2. tich hop (ban sao synthetic tam) -----------------------------------------------------------------------
tmp = Path(tempfile.mkdtemp())
S.DATA_DIR = tmp
labs = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
rng = np.random.default_rng(1)
n = 30
ids = [f"9400{i:04d}" for i in range(n)]
bili = rng.choice([0.8, 2.0, 6.0, 25.0], n)
co = pd.DataFrame({"note_id": ids, "note_text": ["synthetic"] * n, "age_at_admission": 60,
                   "creatinine": 1.2, "bilirubin": bili, "sodium": 135, "inr": 1.5, "albumin": 3.0,
                   "ast": 40, "alt": 35, "platelet": rng.choice([60, 150, 300], n)})
co.to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame({"note_id": ids, "dataset_split": "dev_tuning", "gender": "F"}).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
pred = co[["note_id"] + labs].copy()
pred.columns = ["note_id"] + [f"{v}_pred" for v in labs]
pred.loc[::3, "inr_pred"] = np.nan          # 1/3 note thieu INR -> pure MELD khong tinh duoc
pred["error"], pred["model"] = "", "m"
pred.to_csv(tmp / "v5_m_dev_tuning_ctx16384.csv", index=False)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    frames = TC.main(["--models", "m", "--B", "50"])
text = buf.getvalue()
f = frames["m"]["meld"]["pure"]
assert int(f["ok"].sum()) == n - len(range(0, n, 3))
assert "GT tier distribution" in text and "SEVERE" in text and "NC=not computable" in text
mp = TC.metrics(TC.confusion(f["to"], f["tp"], f["oracle_ok"], f["ok"]))
assert abs(mp["its_acc"] - (n - 10) / n) < 1e-12           # moi note tinh duoc deu dung tier
assert mp["rec_comp"][0] in (1.0,) or math.isnan(mp["rec_comp"][0])
hy = TC.metrics(TC.confusion(*(frames["m"]["meld"]["hybrid"][k] for k in ("to", "tp", "oracle_ok", "ok"))))
assert hy["its_acc"] == 1.0                                   # hybrid lay INR tu GT
for i in ids:
    assert i not in text
try:
    TC.main(["--models", "m", "--split", "test_heldout"])
    raise AssertionError("G6")
except SystemExit as e:
    assert "G6" in str(e)
print("PASS tier_confusion")
