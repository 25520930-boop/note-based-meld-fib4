"""Test decompose_tier_loss.py tren ban sao synthetic (khong Ollama, khong du lieu that)."""
import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import decompose_tier_loss as D
import run_v5_multimodel as R

nan = np.nan
# 1. thu bac nguyen nhan (ham thuan)
cp, tc = D.causes_present, D.top_cause
assert tc(cp(["MATCH", "MATCH"], "")) == "khong_nhan_loi" and cp(["MATCH"], "") == set()
assert tc(cp(["OMISSION", "FAITHFUL_MISSING"], "")) == "faithful"            # faithful > omission
assert cp(["OMISSION", "FAITHFUL_MISSING"], "") == {"omission", "faithful"}  # co mat bat ky: ca hai
assert tc(cp(["OMISSION", "GT_STALE", "TEMPORAL_ERROR"], "")) == "omission"
assert tc(cp(["GT_STALE", "TEMPORAL_ERROR"], "")) == "stale"
assert tc(cp(["TEMPORAL_ERROR", "FABRICATION"], "")) == "temporal"
assert tc(cp(["EXTRACTION_ERROR"], "")) == "khac" and tc(cp(["FABRICATION"], "")) == "khac"
assert cp(["FAITHFUL_MISSING"], "model") == {"loi_model"} and tc(cp(["TEMPORAL_ERROR"], "model")) == "loi_model"
assert tc(cp(["TRANSIENT"], "other")) == "khac"                               # loi tam thoi -> khac
assert D.err_kind("") == "" and D.err_kind(nan) == "" and D.err_kind("LengthLimit") == "model"
assert D.err_kind("ParseError") == "model" and D.err_kind("ReadTimeout") == "other"

# 2. decompose: dem dung
labels = {"v": {"a": "MATCH", "b": "OMISSION", "c": "TEMPORAL_ERROR", "d": "MATCH", "e": "MATCH"}}
res = D.decompose([1, 1, 1, 1, nan], [1, nan, 0, 1, 1], labels, {k: "" for k in "abcde"}, list("abcde"), ["v"])
assert res["n_oracle"] == 4 and res["lost"] == 2 and res["undefined"] == 1
assert res["hier"]["omission"] == 1 and res["hier"]["temporal"] == 1 and sum(res["hier"].values()) == 2
res = D.decompose([1], [0], {"v": {"a": "MATCH"}}, {"a": ""}, ["a"], ["v"])
assert res["hier"]["khong_nhan_loi"] == 1

# 3. tich hop tren synthetic: 3 "model"
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = ["F", "M"] * (len(sp) // 2) + ["F"] * (len(sp) % 2)
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
co = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
ids = sp.loc[sp["dataset_split"] == "test_heldout", "note_id"].astype(str)
g = co[co["note_id"].isin(ids)].reset_index(drop=True)
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]


def write(tag, mode):
    d = pd.DataFrame({"note_id": g["note_id"], "error": ""})
    for v in VARS:
        d[f"{v}_pred"] = g[v] if mode == "gt" else (g[v] * 3 if mode == "x3" else nan)
    if mode == "err":
        d["error"] = "ParseError"
    d.to_csv(tmp / f"v5_{tag}_test_heldout_ctx16384.csv", index=False)


write("qwen3_a", "gt")
write("qwen3_b", "null")
write("qwen3_c", "err")
write("qwen3_d", "x3")
sys.argv = ["x", "--models", "qwen3:a", "qwen3:b", "qwen3:c", "qwen3:d", "--split", "test_heldout", "--allow-heldout"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main()
out = buf.getvalue()
print(out)
blocks = re.split(r"--- (qwen3:\w) \|", out)[1:]
res = {}
for name, body in zip(blocks[::2], blocks[1::2]):
    lines = body.splitlines()
    for i, l in enumerate(lines):
        mm = re.match(r"\s+(MELD|FIB4) (pure|hybrid) .*?ca co oracle=(\d+); mat tier=(\d+) .*?khong tinh duoc=(\d+)", l)
        if mm:
            hier = dict(x.split("=") for x in lines[i + 1].split(":", 1)[1].strip().split(", "))
            res[(name, mm.group(1), mm.group(2))] = (int(mm.group(3)), int(mm.group(4)), int(mm.group(5)), {k: int(v) for k, v in hier.items()})
assert len(res) == 16, res.keys()
for (name, sc, cond), (n_o, lost, undef, hier) in res.items():
    assert sum(hier.values()) == lost, (name, sc, cond)
    if name == "qwen3:a":
        assert lost == 0, (sc, cond, lost)            # pred = GT -> giu tier
    elif name == "qwen3:b":
        assert lost == n_o and undef == lost and hier["loi_model"] == 0 and hier["khong_nhan_loi"] == 0
    elif name == "qwen3:c":
        assert lost == n_o and hier["loi_model"] == lost
    else:  # x3: tinh duoc diem nhung sai tier; khong loi model, khong null
        assert undef == 0 and hier["loi_model"] == 0 and hier["faithful"] == 0 and hier["omission"] == 0
        if cond == "pure":
            assert lost > 0 and hier["khong_nhan_loi"] < lost
assert "99000001" not in out and "Chief Complaint" not in out
shutil.rmtree(tmp)
print("PASS decompose_tier_loss")
