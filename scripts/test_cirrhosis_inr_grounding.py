"""Tests for make_cirrhosis_sql.py and cirrhosis_inr_grounding.py on SYNTHETIC data only (data_synth/)."""
import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cirrhosis_inr_grounding as C  # noqa: E402
import make_cirrhosis_sql as M  # noqa: E402

SYN = HERE.parent / "data_synth"
fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def make_set(tmp, n_cirr):
    """Synthetic folder: cohort copied; split rewritten as all test_heldout with fake hadm_id; flags file."""
    tmp.mkdir()
    shutil.copy2(SYN / "mimic_cohort_500.csv", tmp / "mimic_cohort_500.csv")
    co = pd.read_csv(SYN / "mimic_cohort_500.csv", dtype={"note_id": str}, usecols=["note_id"])
    sp = pd.DataFrame({"note_id": co["note_id"], "dataset_split": "test_heldout",
                       "hadm_id": [29000000 + i for i in range(len(co))]})
    sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    flags = pd.DataFrame({"hadm_id": sp["hadm_id"], "cirrhosis": [1 if i < n_cirr else 0 for i in range(len(sp))]})
    flags.to_csv(tmp / "cirrhosis_flags.csv", index=False)
    return sp


# 1. Newcombe CI: Newcombe (1998) Table II example (56/70 vs 48/80) -> 0.2000 (0.0524, 0.3339)
d, lo, hi = C.newcombe(56, 70, 48, 80)
check("newcombe example 56/70 vs 48/80", abs(d - 0.2) < 1e-9 and abs(lo - 0.0524) < 5e-4 and abs(hi - 0.3339) < 5e-4)

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    sp = make_set(t / "big", n_cirr=25)
    # 2. SQL generator: one row per distinct hadm_id, all approved codes, no other codes
    M.DATA_DIR = t / "big"
    with contextlib.redirect_stdout(io.StringIO()):
        M.main(["--allow-heldout"])
    sql = (t / "big" / "cirrhosis_flags.sql").read_text()
    check("sql lists every hadm_id", all(str(h) in sql for h in sp["hadm_id"]))
    check("sql has the 10 approved codes", all(f"'{c}'" in sql for c in M.ICD9 + M.ICD10))
    check("sql has no other codes", len(re.findall(r"'[0-9A-Z]{3,6}'", sql)) == 10)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            M.main([])
        check("sql generator blocked without --allow-heldout", False)
    except SystemExit:
        check("sql generator blocked without --allow-heldout", True)

    # 3. aggregate script: >= 20 cirrhosis notes -> CIs and Newcombe line; no ids printed
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        C.main(["--set", f"original={t / 'big'}"])
    out = buf.getvalue()
    check("prints Newcombe difference when group >= 20", "Newcombe 95% CI" in out)
    check("prints Wilson CIs", "95% CI" in out)
    check("no hadm_id printed", not re.search(r"\b290000\d\d\b", out))
    check("no note_id printed", not any(n in out for n in sp["note_id"]))
    check("all notes flagged", "notes without a cirrhosis flag (hadm_id not in cirrhosis_flags.csv): 0" in out)

    # 4. small cirrhosis group -> counts only
    make_set(t / "small", n_cirr=5)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        C.main(["--set", f"replication={t / 'small'}"])
    out = buf.getvalue()
    check("small group: no CI for the difference", "Newcombe" not in out and "counts only" in out)
    check("small group: no Wilson CI", "95% CI" not in out)

    # 5. self-check line reports a mismatch when the expected counts differ
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        C.main(["--set", f"original={t / 'big'}", "--expect", "original=99999,0"])
    check("self-check reports a mismatch", "DIFFERS from previous report" in buf.getvalue())

    # 6. real cohort files may already contain hadm_id (bug found at G0 on 2026-11-18): must still work
    make_set(t / "withhadm", n_cirr=25)
    co = pd.read_csv(t / "withhadm" / "mimic_cohort_500.csv", dtype={"note_id": str})
    co["hadm_id"] = pd.read_csv(t / "withhadm" / "mimic_cohort_split_500.csv")["hadm_id"].values
    co.to_csv(t / "withhadm" / "mimic_cohort_500.csv", index=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        C.main(["--set", f"original={t / 'withhadm'}"])
    out = buf.getvalue()
    check("cohort file with its own hadm_id column", "Newcombe 95% CI" in out
          and "notes without a cirrhosis flag (hadm_id not in cirrhosis_flags.csv): 0" in out)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
