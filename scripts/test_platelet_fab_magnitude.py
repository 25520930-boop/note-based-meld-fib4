"""Test platelet_fab_magnitude.py (cohort mini synthetic, khong Ollama, khong du lieu that)."""
import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import platelet_fab_magnitude as D
import run_v5_multimodel as R

# ham thuan
assert D.bin_of(777000, 777) == "~x1000" and D.bin_of(0.777, 777) == "~x0.001"
assert D.bin_of(7770, 777) == "~x10" and D.bin_of(77.7, 777) == "~x0.1" and D.bin_of(700, 777) == "~x1 (0.8-1.26)"
assert D.bin_of(300, 777) == "x0.3-0.8" and D.bin_of(2000, 777) == "x1.3-3" and D.bin_of(77700, 777) == "~x100"
assert D.bin_of(7.77, 777) == "~x0.01" and D.bin_of(0, 777) == "pred<=0"
assert D.unit_factor(777000, 777) and D.unit_factor(0.777, 777) and not D.unit_factor(5000, 777)
s = D.summarize([(777000.0, 777.0, False), (0.777, 777.0, True), (5.0, 777.0, False)])
assert s["n"] == 3 and s["unit_factor"] == 2 and s["integer"] == 2 and s["cnt_in"]["~x0.001"] == 1

# bo do 'xuat hien dang so trong note' tren dinh dang lab MIMIC (nguoi dung yeu cau kiem)
import eval_v5 as E
A = D.appears
assert E.NUM_RE.findall("PLT-123*") == ["123"]                       # PLT-123 doc la 123, khong phai -123
assert A("PLT-123*", 123) == "literal" and A("PLT-123*", -123) is None and A("PLT-123*", 0) is None
assert A("PLT COUNT-123", 123) == "literal" and A("Plt Ct-123", 123) == "literal"
assert A("PLT SMR-LOW", 123) is None and A("PLT SMR-LOW", 0) is None
assert A("plt 45", 45) == "literal" and A("plt 45", 450) is None
assert A("platelets 150K", 150) == "literal" and A("platelets 150K", 150000) == "alt"
assert A("platelets 150,000", 150) == "literal" and A("platelets 150,000", 150000) == "alt" and A("platelets 150,000", 0) == "literal"
assert A("platelets 1.5 x10^5", 1.5) == "literal"                    # so thuan
assert A("platelets 1.5 x10^5", 150) == "alt" and A("platelets 1.5 x10^5", 150000) == "alt"
assert A("platelets 1.5 x 10^5/uL", 150) == "alt" and A("platelets 1.5 \u00d7 10\u2075", 150) == "alt"
assert A("platelets 1.5 x10^5", 99) is None and A("platelets 150K", 15) is None
assert set(D.alt_values("no numbers here")) == set()

tmp = Path(tempfile.mkdtemp())
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
rows, sp = [], []
for i in range(7):
    nid = f"99000{i:03d}-DS-01"
    extra = "platelets 1.5 x10^5 on admission. " if i == 6 else ""
    r = {"note_id": nid, "note_text": "Also 4242 mentioned. " + extra + " ".join(f"{v} 1.0 early, {v} 2.0 later." for v in VARS), "age_at_admission": 60}
    for v in VARS:
        r[v] = 777.0
    rows.append(r)
    sp.append({"note_id": nid, "dataset_split": "test_heldout", "gender": "F"})
pd.DataFrame(rows).to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame(sp).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
preds = [777000.0, 0.777, 7770.0, 77.7, 4242.0, 5.0, 150.0]   # x1000, x0.001, ~x10, ~x0.1, ~x5.5 (co trong note), ~x0.0064
v5 = pd.DataFrame({"note_id": [r["note_id"] for r in rows], "error": ""})
for v in VARS:
    v5[f"{v}_pred"] = 777.0
v5["platelet_pred"] = preds
v5.to_csv(tmp / "v5_qwen3_8b_test_heldout_ctx16384.csv", index=False)
R.DATA_DIR = tmp
sys.argv = ["x", "--models", "qwen3:8b", "qwen3:1.7b", "--split", "test_heldout", "--allow-heldout"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main()
out = buf.getvalue()
print(out)
assert "qwen3:8b | Platelet Fab=7" in out and "lech don vi x1000 (pred*1000 hoac /1000 trong +-25% GT)=2" in out and "chi xuat hien o dang quy doi (K, dau phay nghin, x10^n)=1" in out
lines = {l.split(" n=")[0].strip(): l for l in out.splitlines() if " n=" in l}
assert "n=  1  (gia tri du doan xuat hien dang so trong note: 0; chi dang quy doi: 0)" in lines["~x1000"]
assert "n=  1  (gia tri du doan xuat hien dang so trong note: 0; chi dang quy doi: 0)" in lines["~x0.001"]
assert "n=  2  (gia tri du doan xuat hien dang so trong note: 1; chi dang quy doi: 0)" in lines["~x10"]      # 7770 (khong co) va 4242 (co trong note)
assert "n=  2  (gia tri du doan xuat hien dang so trong note: 0; chi dang quy doi: 1)" in lines["~x0.1"]   # 77.7 va 150 (= 1.5 x10^5 quy doi)
assert "n=  1" in lines["~x0.01"]
assert "qwen3:1.7b: chua co file" in out
assert "99000" not in out
shutil.rmtree(tmp)
print("PASS platelet_fab_magnitude")
