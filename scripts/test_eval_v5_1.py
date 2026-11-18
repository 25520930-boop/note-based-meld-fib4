"""Test eval_v5_1 tren data_synth voi model GIA."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import eval_v5 as E
import eval_v5_1 as E1
import prompt_v5 as P
import run_v5_multimodel as R

tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
c = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
dev_ids = sorted(sp.loc[sp["dataset_split"] == "dev", "note_id"])
c.loc[c["note_id"] == dev_ids[0], "creatinine"] = float("nan")   # NO_GT o note dau
c.to_csv(tmp / "mimic_cohort_500.csv", index=False)
R.DATA_DIR = E.DATA_DIR = tmp
gt = c.set_index("note_id")
k = {"n": 0}


def fake(model, msgs):
    k["n"] += 1
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    nid = gt.index[gt["note_text"].astype(str) == note][0]
    if nid == dev_ids[0]:
        return {"message": {"content": "not json"}}            # ParseError + GT creat trong -> NO_GT cho creat
    if nid == dev_ids[1]:
        raise TimeoutError("x")                                # tam thoi -> TRANSIENT
    return {"message": {"content": json.dumps({v: (None if pd.isna(gt.loc[nid, v]) else float(gt.loc[nid, v]))
                                               for v in P.VARIABLES})}}


cohort = R.load_cohort("dev", 0, False)
R.run_model("qwen3:t", cohort, "dev", fake, lambda m: ("", "", ""))
sys.argv = ["x", "--models", "qwen3:t", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    E1.main()
out = buf.getvalue()
print(out)
n = len(cohort)
line = [l for l in out.splitlines() if l.strip().startswith("creatinine") and "Match" not in l][0].split()
# creatinine: 1 NoGT (dong loi + GT trong), 1 Trans, 0 Err, Match = n-2
cols = ["var"] + list(E1.SHORT.values())
row = dict(zip(cols, line[:len(cols)]))
assert row["NoGT"] == "1" and row["Trans"] == "1" and row["Err"] == "0" and row["Match"] == str(n - 2), row
bil = dict(zip(cols, [l for l in out.splitlines() if l.strip().startswith("bilirubin")][0].split()[:len(cols)]))
assert bil["Err"] == "1" and bil["Trans"] == "1" and bil["NoGT"] == "0", bil
assert "QC: 1 note co loi tam thoi" in out
assert dev_ids[0] not in out and dev_ids[1] not in out
# cot trung -> dung
c2 = c.copy(); c2["bilirubin_pred"] = 1.0; c2.to_csv(tmp / "mimic_cohort_500.csv", index=False)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        E1.main()
    raise AssertionError("khong bat cot trung")
except SystemExit as e:
    assert "trung" in str(e)
lo, hi = E1.E_wilson(50, 100)
assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
shutil.rmtree(tmp)
print("PASS")
