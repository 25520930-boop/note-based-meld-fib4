"""Test Condition 1 tren data_synth voi model GIA (khong goi Ollama)."""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_c1 as C
import prompt_v5 as V
import run_c1 as RC
import run_v5_multimodel as R
from meld_calculator import calculate_meld_3_0

# 1. Prompt: phan cong thuc da duoc chen; few-shot tai dung nguyen van note tu che cua v5
assert "MELD 3.0 = 1.33" in C.SYSTEM_PROMPT and "meld_3_0, fib4" in C.SYSTEM_PROMPT
assert C.SYSTEM_PROMPT.startswith(V.SYSTEM_PROMPT.split("Return a JSON")[0])
m = C.build_messages("NOTE X", "female", 60)
assert len(m) == 8 and "Patient sex: female. Age: 60" in m[-1]["content"] and m[-1]["content"].endswith("NOTE X")
for i, (note, labs) in enumerate(V.FEWSHOT):
    assert note in m[1 + 2 * i]["content"]

# 2. Diem few-shot dung voi calculator dong bang
for (note, labs), (sex, age), sc in zip(V.FEWSHOT, C._DEMOGRAPHICS, C._SCORES):
    meld_in = [labs[k] for k in ("bilirubin", "inr", "creatinine", "sodium", "albumin")]
    exp_meld = None if any(v is None for v in meld_in) else calculate_meld_3_0(*meld_in, is_female=int(sex == "female"))
    assert sc["meld_3_0"] == exp_meld, (sc, exp_meld)
    fib_in = [labs[k] for k in ("ast", "alt", "platelet")]
    exp_fib = None if any(v is None for v in fib_in) else round(age * labs["ast"] / (labs["platelet"] * math.sqrt(labs["alt"])), 2)
    assert sc["fib4"] == exp_fib, (sc, exp_fib)

# 3. Chay voi model gia tren ban sao synthetic (them gender)
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = ["F", "M"] * (len(sp) // 2) + ["F"] * (len(sp) % 2)
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
calls = []


def fake(model, msgs, num_ctx):
    calls.append(1)
    assert num_ctx == 16384 and "Patient sex:" in msgs[-1]["content"]
    if len(calls) == 2:
        raise TimeoutError("secret")
    out = {v: 1.0 for v in C.VARIABLES}
    out.update(meld_3_0=7, fib4=None)
    return {"message": {"content": json.dumps(out)}, "prompt_eval_count": 1000, "eval_count": 50}


cohort = RC.load_cohort("dev", 0, False)
f = RC.run_model("qwen3:t", cohort, "dev", 16384, fake, lambda m: ("v", "d", "q"))
df = pd.read_csv(f, dtype={"note_id": str})
assert len(df) == len(cohort) and df["error"].fillna("").tolist()[1] == "TimeoutError"
assert df.loc[0, "meld_3_0_pred"] == 7 and pd.isna(df.loc[0, "fib4_pred"])
assert "secret" not in f.read_text()
n = len(calls)
RC.run_model("qwen3:t", cohort, "dev", 16384, fake, lambda m: ("v", "d", "q"))
assert len(calls) == n + 1, "chi ca loi tam thoi duoc chay lai"
RC.summarize("qwen3:t", f)
try:
    RC.load_cohort("test_heldout", 0, False)
    raise AssertionError("heldout khong bi chan")
except SystemExit as e:
    assert "G6" in str(e)
assert RC.parse_response({"message": {"content": json.dumps({k: True for k in C.VARIABLES + C.SCORES})}})[1] == "BadType"
shutil.rmtree(tmp)
print("PASS")

# 4. eval_c1: model gia bao MELD dung = calculator(gia tri cua no) o 1 nua so ca, sai +2 o nua con lai
import io, contextlib
import eval_c1 as EC
import score_impact_v5 as S
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv"); sp["gender"] = "F"; sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
gt = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str}).set_index("note_id")
k = {"n": 0}
def fake2(model, msgs, num_ctx):
    k["n"] += 1
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"].astype(str) == note].iloc[0]
    labs = {v: float(r[v]) for v in C.VARIABLES}
    meld = calculate_meld_3_0(labs["bilirubin"], labs["inr"], labs["creatinine"], labs["sodium"], labs["albumin"], is_female=1)
    age = int(r["age_at_admission"])
    std = age * labs["ast"] / (labs["platelet"] * math.sqrt(labs["alt"]))
    fib = [round(std, 2), round(age * labs["ast"] / (labs["platelet"] * labs["alt"]), 2),
           round(age * labs["alt"] / (labs["platelet"] * math.sqrt(labs["ast"])), 2), round(std * 1.03, 2)][k["n"] % 4]
    return {"message": {"content": json.dumps({**labs, "meld_3_0": int(meld) + (2 if k["n"] % 2 == 0 else 0), "fib4": fib})}}
RC.run_model("qwen3:e", RC.load_cohort("dev", 0, False), "dev", 16384, fake2, lambda m: ("", "", ""))
sys.argv = ["x", "--models", "qwen3:e", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    EC.main()
out = buf.getvalue(); print(out)
assert "MELD so hoc: dung 4/8 (CHINH)  phu 4/8" in out, out
import re
m4 = re.search(r"FIB4 so hoc: dung (\d+)/(\d+) \(CHINH\)  phu (\d+)/", out)
assert m4 and m4.group(2) == "8" and int(m4.group(1)) <= 2 + 0 and int(m4.group(3)) >= int(m4.group(1)), out
assert "khop=" in out and "MELD cong thuc" in out and "bo diem du du dau vao=0" in out
# 'khac' co the xuat hien o ca bao 1.03x neu khong cung 2 chu so; tong cac nhan = so ca co du 3 lab
fl = [l for l in out.splitlines() if "FIB4 cong thuc" in l][0]
assert sum(int(x.split("=")[1]) for x in fl.split(": ", 1)[1].split(", ")) == 8, fl
ml = [l for l in out.splitlines() if "MELD cong thuc" in l][0]
assert sum(int(x.split("=")[1]) for x in ml.split(": ", 1)[1].split(", ")) == 8, ml
shutil.rmtree(tmp)
print("PASS eval_c1")
