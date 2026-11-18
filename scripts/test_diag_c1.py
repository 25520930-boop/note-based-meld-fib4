"""Test diag_c1.py tren ban sao synthetic (model gia, khong goi Ollama)."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_c1 as C
import run_c1 as RC
import run_v5_multimodel as R
import diag_c1 as D
from meld_calculator import calculate_meld_3_0

tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = "F"
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
gt = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str}).set_index("note_id")
gt.loc[gt.index[0], "age_at_admission"] = 17   # mot ca <18
gt.loc[gt.index[1], "age_at_admission"] = 95   # mot ca >89
gt.reset_index().to_csv(tmp / "mimic_cohort_500.csv", index=False)


def fake(model, msgs, num_ctx):
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"].astype(str) == note].iloc[0]
    labs = {v: float(r[v]) for v in C.VARIABLES}
    labs["platelet"] *= 1000   # gia lap sai don vi
    meld = calculate_meld_3_0(labs["bilirubin"], labs["inr"], labs["creatinine"], labs["sodium"], labs["albumin"], is_female=1)
    return {"message": {"content": json.dumps({**labs, "meld_3_0": int(meld), "fib4": None})}}


RC.run_model("qwen3:d", RC.load_cohort("dev", 0, False), "dev", 16384, fake, lambda m: ("", "", ""))
sys.argv = ["x", "--models", "qwen3:d", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main()
out = buf.getvalue()
print(out)
assert "toan cohort:" in out and "<18=1 >89=1" in out
assert "platelet=1e+03" in out or "platelet=1000" in out, "sai don vi phai lo ra o ty so trung vi"
assert "ty so MELD" in out and "==1: 8" in out
assert "gioi cohort: 8/8" in out
# khong ro ri note_id/note
assert "99000001" not in out and "Chief Complaint" not in out
shutil.rmtree(tmp)
print("PASS diag_c1")
