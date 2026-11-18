"""Synthetic test for missing_inputs_by_variable.py (no Ollama, no real data)."""
import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import missing_inputs_by_variable as M  # noqa: E402
import run_v5_multimodel as R  # noqa: E402

nan = np.nan
# 1. pure counting function
labels = {"inr": {"a": "FAITHFUL_MISSING", "b": "MATCH", "c": "OMISSION", "d": "MATCH"},
          "albumin": {"a": "FAITHFUL_MISSING", "b": "FAITHFUL_MISSING", "c": "MATCH", "d": "MATCH"}}
n_nc, out, other = M.count_missing([1, 1, 1, 1], [nan, nan, nan, 1], labels, {}, list("abcd"), ["inr", "albumin"])
assert n_nc == 3 and other == 0
assert out["inr"] == {"null": 2, "faithful": 1, "omission": 1, "sole": 1}
assert out["albumin"] == {"null": 2, "faithful": 2, "omission": 0, "sole": 1}
n_nc, out, other = M.count_missing([1], [nan], {"inr": {"a": "MATCH"}}, {}, ["a"], ["inr"])
assert n_nc == 1 and other == 1                                      # non-computable with every input present
n_nc, out, _ = M.count_missing([1], [nan], {"inr": {"a": "MATCH"}}, {"a": True}, ["a"], ["inr"])
assert out["inr"]["null"] == 1 and out["inr"]["faithful"] == 0      # model error counts as null, not as a label
n_nc, _, _ = M.count_missing([nan], [nan], labels, {}, ["a"], ["inr"])
assert n_nc == 0                                                     # no oracle score -> not counted

# 2. integration on a synthetic copy: INR always missing -> pure MELD non-computable for every note, hybrid computable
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
d = pd.DataFrame({"note_id": g["note_id"], "error": ""})
for v in ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]:
    d[f"{v}_pred"] = nan if v == "inr" else g[v]
d.to_csv(tmp / "v5_fake_test_heldout_ctx16384.csv", index=False)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    M.main(["--models", "fake", "--split", "test_heldout", "--allow-heldout"])
out = buf.getvalue()
m_pure = re.search(r"MELD pure: non-computable=(\d+)", out)
m_hyb = re.search(r"MELD hybrid: non-computable=(\d+)", out)
inr_line = re.search(r"MELD pure[^\n]*\n(?:.*\n)*?\s+inr\s+null=\s*(\d+)", out)
assert m_pure and int(m_pure.group(1)) > 0, out
assert m_hyb and int(m_hyb.group(1)) == 0, out
assert inr_line and int(inr_line.group(1)) == int(m_pure.group(1)), out
assert "-DS-" not in out
shutil.rmtree(tmp)
print("ALL PASS")
