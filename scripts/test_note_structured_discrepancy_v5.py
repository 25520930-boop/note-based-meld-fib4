"""Test note_structured_discrepancy_v5 on a temp copy of data_synth.

Adds a synthetic gap file (hours) and perturbs some GT values to 999.9 (never in any note), so
STALE / ABSENT / MENTION_NO_VALUE rows exist. Checks: category counts sum to N, NO_GT count matches,
perturbed rows never GROUNDED, G6 block, stdout has no note_id / note text, logistic helper behaviour.
Only data_synth and temp copies are used. Run: nice -n 19 python3 scripts/test_note_structured_discrepancy_v5.py
"""
import contextlib
import io
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import note_structured_discrepancy_v5 as D  # noqa: E402
import eval_v5 as E  # noqa: E402

SRC = HERE.parent / "data_synth"
PERTURB = 999.9

tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(SRC / f, tmp / f)

cohort = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
split_of = dict(zip(split["note_id"], split["dataset_split"]))
row_split = cohort["note_id"].map(split_of).to_numpy()

# Perturb: first 30 rows (mixed splits) get GT=999.9 for creatinine and sodium (never in a note),
# so STALE / ABSENT / MENTION_NO_VALUE rows exist. 5 dev rows get NaN for alt (NO_GT).
pert = np.zeros(len(cohort), dtype=bool)
pert[:30] = True
cohort.loc[pert, "creatinine"] = PERTURB
cohort.loc[pert, "sodium"] = PERTURB
dev_idx = np.flatnonzero(row_split == "dev")
cohort.loc[dev_idx[:5], "alt"] = np.nan
cohort.to_csv(tmp / "mimic_cohort_500.csv", index=False)
cohort = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})

# Synthetic gap file in hours (0-72, ~10% missing per variable).
rng = np.random.default_rng(1)
gap = pd.DataFrame({"note_id": cohort["note_id"]})
for v in E.ALL_VARS:
    vals = rng.uniform(0, 72, len(cohort))
    vals[rng.random(len(cohort)) < 0.10] = np.nan
    gap[f"gap_{v}"] = vals
gap.to_csv(tmp / D.GAP_FILE, index=False)

D.DATA_DIR = tmp

# 1. helpers
u, mult, _ = D.gap_unit(pd.DataFrame({"gap_a": [0.2, 0.9]}))
assert u == "days" and mult == 24.0, (u, mult)
u, mult, _ = D.gap_unit(pd.DataFrame({"gap_a": [0.2, 3.0]}))
assert u == "hours" and mult == 1.0, (u, mult)
lo, hi = D.wilson(50, 100)
assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3, (lo, hi)
assert all(math.isnan(x) for x in D.wilson(0, 0))
assert D.assign_bin(0) == "0-6h" and D.assign_bin(6) == "0-6h" and D.assign_bin(6.5) == "6-12h"
assert D.assign_bin(48) == "24-48h" and D.assign_bin(49) == ">48h" and D.assign_bin(np.nan) == "missing"

# logistic helper: true OR per 24h = 2 -> estimate near 2; skip messages for degenerate input
rg = np.random.default_rng(7)
x_h = rg.uniform(0, 72, 4000)
p = 1 / (1 + np.exp(-(-0.5 + math.log(2) * x_h / 24)))
y = (rg.random(4000) < p).astype(float)
res = D.logit_or(x_h, y)
assert isinstance(res, dict) and 1.6 < res["OR_per24h"] < 2.5, res
assert res["CI_low"] < res["OR_per24h"] < res["CI_high"]
assert D.logit_or(np.full(20, np.nan), np.zeros(20)).startswith("skip")
assert D.logit_or([1.0, 2.0, 3.0], [0, 1, 0]).startswith("skip")
assert D.logit_or(np.full(20, 5.0), (np.arange(20) % 2).astype(float)).startswith("skip")
assert D.logit_or(np.arange(20.0), np.zeros(20)).startswith("skip")

# 2. G6 block (test_heldout without --allow-heldout)
try:
    D.main(["--split", "test_heldout"])
    raise AssertionError("test_heldout was not blocked")
except SystemExit as e:
    assert "G6" in str(e), str(e)

# 3. default split label (dev_tuning) is absent in synthetic split file -> exit message, not G6
try:
    D.main([])
    raise AssertionError("expected exit for missing split label")
except SystemExit as e:
    assert "G6" not in str(e) and "0 rows" in str(e), str(e)

# 4. full run on dev split: stdout privacy and counts
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main(["--split", "dev"])
out = buf.getvalue()
tokens = set(re.findall(r"\S+", out))
note_ids = set(cohort["note_id"].astype(str))
assert not (tokens & note_ids), "stdout contains a note_id"
for txt in cohort["note_text"].astype(str):
    assert txt[:60] not in out, "stdout contains note text"
assert "(1) ground_type distribution, mode=tight" in out and "mode=legacy" in out
assert "(2a)" in out and "(2b)" in out and "unit=hours" in out
assert "OR/24h" in out or "skip" in out

seen_cats = set()
for label in ("dev", "test_heldout"):
    m = row_split == label
    sub = cohort[m].reset_index(drop=True)
    sub_pert = pert[m]
    N = len(sub)
    assert N > 0, label
    for v in E.ALL_VARS:
        types = D.grounded_types(sub, v)
        for mode in D.MODES:
            s = types[mode]
            counts = s.value_counts()
            assert sum(int(counts.get(k, 0)) for k in D.CATS) == N, (label, v, mode)
            assert int(counts.get("NO_GT", 0)) == int(sub[v].isna().sum()), (label, v, mode)
            seen_cats |= set(s.unique())
            if v in ("creatinine", "sodium"):
                assert (s[sub_pert] == "GROUNDED").sum() == 0, (label, v, mode)
                assert (s[sub_pert] != "NO_GT").all(), (label, v, mode)
    cats_tight = D.category_table({x: D.grounded_types(sub, x) for x in E.ALL_VARS}, "tight")
    assert int(cats_tight.loc[cats_tight["var"] == "ALL", "N"].iloc[0]) == N * len(E.ALL_VARS)
    print(f"checked split={label} N={N}: counts sum to N, NO_GT matches, perturbed rows never GROUNDED")
assert {"STALE", "ABSENT", "NO_GT", "GROUNDED"} <= seen_cats, seen_cats

# 5. --allow-heldout runs on the 22 test_heldout rows of synthetic data
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main(["--split", "test_heldout", "--allow-heldout"])
assert "split=test_heldout N=" in buf.getvalue()
tokens_h = set(re.findall(r"\S+", buf.getvalue()))
assert not (tokens_h & note_ids)

# 6. gap file absent -> skipped with message, no crash
tmp2 = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(tmp / f, tmp2 / f)
D.DATA_DIR = tmp2
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main(["--split", "dev"])
assert "SKIPPED" in buf.getvalue() and "(2a)" not in buf.getvalue()

shutil.rmtree(tmp)
shutil.rmtree(tmp2)
print("PASS")
