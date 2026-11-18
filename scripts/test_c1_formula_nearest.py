"""Test c1_formula_nearest.py tren ban sao synthetic (model gia, khong goi Ollama)."""
import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_c1 as C
import run_c1 as RC
import run_v5_multimodel as R
import c1_formula_nearest as N

# ham thuan
lab, e = N.nearest(50 * 40 / (200 * math.sqrt(25)), 50, 40, 25, 200)
assert lab == "chuan" and e < 1e-9
lab, e = N.nearest(50 * 40 / (200 * 25), 50, 40, 25, 200)
assert lab == "bo_can_ALT" and e < 1e-9
lab, e = N.nearest(50 * 25 / (200 * math.sqrt(40)), 50, 40, 25, 200)
assert lab == "dao_AST_ALT" and e < 1e-9
assert N.nearest(50 * 25 / (200 * 5), 50, 25, 25, 200)[0] == "khong_xac_dinh"  # AST=ALT: chuan == dao -> hoa
assert N.nearest(1.0, 50, 0, 25, 200) is None  # AST=0 -> khong tinh duoc

tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = "F"
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
co = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
dev_ids = sp.loc[sp["dataset_split"] == "dev", "note_id"].astype(str).tolist()
co.loc[co["note_id"] == sorted(dev_ids)[0], "age_at_admission"] = 95   # 1 ca tuoi >89 trong dev
co.to_csv(tmp / "mimic_cohort_500.csv", index=False)
gt = co.set_index("note_id")
k = {"n": 0}


def fake(model, msgs, num_ctx):
    k["n"] += 1
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"].astype(str) == note].iloc[0]
    labs = {v: float(r[v]) for v in C.VARIABLES}
    age = int(r["age_at_admission"])
    std = age * labs["ast"] / (labs["platelet"] * math.sqrt(labs["alt"]))
    fib = [std, age * labs["ast"] / (labs["platelet"] * labs["alt"]),
           age * labs["alt"] / (labs["platelet"] * math.sqrt(labs["ast"])), std * 10][k["n"] % 4]
    return {"message": {"content": json.dumps({**labs, "meld_3_0": None, "fib4": fib})}}


RC.run_model("qwen3:n", RC.load_cohort("dev", 0, False), "dev", 16384, fake, lambda m: ("", "", ""))
sys.argv = ["x", "--models", "qwen3:n", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    N.main()
out = buf.getvalue()
print(out)
line = [l for l in out.splitlines() if "GAN NHAT" in l][0]
assert "n=8" in line and "CO sai so nho nhat >25%: 2" in line, line   # 2 ca nhan x10 -> co
counts = {x.split("=")[0].strip(): int(x.split("=")[1]) for x in line.split(": ", 1)[1].split(" | ")[0].split(", ")}
assert sum(counts.values()) == 8, counts
assert "ca tuoi >89: 1" in out
assert "FIB4 e2e tat ca" in out and "FIB4 e2e bo>89" in out
nt = int([l for l in out.splitlines() if "e2e tat ca" in l][0].split("N=")[1].split("/")[0])
nb = int([l for l in out.splitlines() if "e2e bo>89" in l][0].split("N=")[1].split("/")[0])
assert nb == nt - 1, (nt, nb)
assert "99000001" not in out
shutil.rmtree(tmp)
print("PASS c1_formula_nearest")
