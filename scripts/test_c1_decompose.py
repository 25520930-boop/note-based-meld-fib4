"""Test c1_decompose.py tren ban sao synthetic (model gia, khong goi Ollama)."""
import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_c1 as C
import run_c1 as RC
import run_v5_multimodel as R
import c1_decompose as D
from meld_calculator import calculate_meld_3_0

nan = np.nan
# 1. ham attribute: moi nhanh
assert D.attribute(1, 1, 1) == "giu"
assert D.attribute(1, 1, 2) == "so_hoc"
assert D.attribute(1, 0, 0) == "trich_xuat"
assert D.attribute(1, 0, 2) == "ca_hai"
assert D.attribute(1, 1, nan) == "khong_bao_diem_du_dau_vao"
assert D.attribute(1, nan, nan) == "khong_bao_diem_thieu_dau_vao"
assert D.attribute(1, nan, 2) == "bao_diem_thieu_dau_vao"
assert D.attribute(1, nan, 1) == "giu"
assert set(D.NOT_COMPUTABLE) == {"khong_bao_diem_du_dau_vao", "khong_bao_diem_thieu_dau_vao", "bao_diem_thieu_dau_vao"}

# 2. tich hop
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = "F"
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
gt = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str}).set_index("note_id")
k = {"n": 0}


def fake(model, msgs, num_ctx):
    k["n"] += 1
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"].astype(str) == note].iloc[0]
    labs = {v: float(r[v]) for v in C.VARIABLES}
    meld = calculate_meld_3_0(labs["bilirubin"], labs["inr"], labs["creatinine"], labs["sodium"], labs["albumin"], is_female=1)
    rep = None if k["n"] == 3 else int(meld) + (25 if k["n"] % 2 == 0 else 0)   # 1 ca khong bao diem, nua so lech lon
    return {"message": {"content": json.dumps({**labs, "meld_3_0": rep, "fib4": None})}}


RC.run_model("qwen3:d", RC.load_cohort("dev", 0, False), "dev", 16384, fake, lambda m: ("", "", ""))
dev = sp.loc[sp["dataset_split"] == "dev", "note_id"].astype(str).tolist()
v5 = pd.DataFrame({"note_id": dev, "error": ""})
for v in C.VARIABLES:
    v5[f"{v}_pred"] = [gt.loc[n, v] for n in dev]      # v5 = GT -> v5 pure = oracle
v5.to_csv(tmp / "v5_qwen3_d_dev_ctx16384.csv", index=False)

sys.argv = ["x", "--models", "qwen3:d", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main()
out = buf.getvalue()
print(out)
assert "[1]" in out and "Match" in out and "creatinine" in out
assert "HAI QUY TRINH" in out and "KHONG phai tac dong rieng" in out
ml = [l for l in out.splitlines() if "nguyen nhan (tren" in l][0]
cnt = {x.split("=")[0].strip(): int(x.split("=")[1]) for x in ml.split("): ", 1)[1].split(", ")}
n_o = int(re.search(r"n=(\d+)\)", ml).group(1))
assert sum(cnt.values()) == n_o, (cnt, n_o)
assert cnt["trich_xuat"] == 0 and cnt["ca_hai"] == 0, "lab C1 = GT nen P=O: khong co loi trich xuat"
assert cnt["khong_bao_diem_du_dau_vao"] == 1, cnt            # ca k==3 bo diem du du dau vao
assert "99000001" not in out and "Chief Complaint" not in out
shutil.rmtree(tmp)
print("PASS c1_decompose")
