#!/usr/bin/env python3
"""Test g0_all_inputs_documented.py on synthetic notes in a temporary directory (never touches real data).

Checks: (1) hand-computed counts; (2) independent recount through the locked logic; (3) G6 guard;
(4) stdout holds no note id, note text or per-note value; (5) mismatch warning; (6) Wilson interval.
Run: python3 scripts/test_g0_all_inputs_documented.py
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402
import g0_all_inputs_documented as G  # noqa: E402

REF = {"creatinine": 1.4, "bilirubin": 2.6, "sodium": 133.0, "inr": 1.7, "albumin": 2.9,
       "alt": 41.0, "ast": 58.0, "platelet": 97.0}
FULL = "Creatinine 1.4\nBilirubin 2.6\nSodium 133\nINR 1.7\nAlbumin 2.9\nALT 41\nAST 58\nPlt 97\n"
PAD = "x" * 150  # keeps lines apart for the legacy window
NOTES = [
    ("SYN-Q01", "test_heldout", FULL),                                                   # everything latest
    ("SYN-Q02", "test_heldout", FULL.replace("INR 1.7\n", "")),                          # INR absent
    ("SYN-Q03", "test_heldout", FULL.replace("INR 1.7", "INR 2.5")),                     # INR older value only
    ("SYN-Q04", "test_heldout", FULL.replace("INR 1.7", "INR 1.8")),                     # within tolerance
    ("SYN-Q05", "test_heldout", FULL.replace("Plt 97", "Plt 150")),                      # platelet older only
    ("SYN-Q06", "test_heldout", "No laboratory results were listed.\n"),                 # nothing
    ("SYN-Q07", "test_heldout", FULL.replace("Albumin 2.9\n", "").replace("ALT 41\n", "")),
    ("SYN-Q08", "test_heldout", FULL.replace("INR 1.7", "INR " + PAD + " pending")),     # keyword, no number
    ("SYN-D01", "dev_tuning", FULL),                                                     # must be excluded
]
# Tight window, 8 test notes, by hand.
# MELD all latest: Q01 Q04 Q05 = 3. All but INR latest: Q01-Q05, Q08 = 6. Some number for all: Q01 Q03 Q04 Q05 = 4.
#   Some number, all but INR: 6. Distribution 0..5: Q06=0 ; Q07=4 ; Q02 Q03 Q08=4 ; Q01 Q04 Q05=5.
# FIB-4 all latest: Q01 Q02 Q03 Q04 Q08 = 5. All but platelet: + Q05 = 6. Some number for all: 6; all but platelet: 6.
#   Distribution 0..3: Q06=0 ; Q05=2, Q07=2 ; five notes=3.
EXPECT = {
    "MELD 3.0": {"all_latest": 3, "all_but_weak_latest": 6, "all_anynum": 4, "all_but_weak_anynum": 6,
                 "dist_latest": [1, 0, 0, 0, 4, 3]},
    "FIB-4": {"all_latest": 5, "all_but_weak_latest": 6, "all_anynum": 6, "all_but_weak_anynum": 6,
              "dist_latest": [1, 0, 2, 5]},
}


def write(d):
    df = pd.DataFrame([{"note_id": i, "dataset_split": s, "note_text": t, **REF} for i, s, t in NOTES])
    df[["note_id", "note_text"] + list(REF)].to_csv(d / "mimic_cohort_500.csv", index=False)
    df[["note_id", "dataset_split"]].to_csv(d / "mimic_cohort_split_500.csv", index=False)


def run(d, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = G.main(["--allow-heldout", *extra], data_dir=d)
    return res, buf.getvalue()


def main():
    os.environ.pop("MELD_DATA_DIR", None)
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        write(d)
        res, out = run(d, "--label", "synthetic")
        assert res["tight"]["N"] == 8
        for score, exp in EXPECT.items():
            assert res["tight"][score] == exp, (score, res["tight"][score], exp)
        # independent recount, note by note
        E.DATA_DIR = d
        df = E.load("test_heldout", True)
        for mode in ("tight", "legacy"):
            for score, (inputs, _) in G.SCORES.items():
                n = 0
                for _, r in df.iterrows():
                    n += all(any(E.close(r[v], x, E.PRIMARY_TOL)
                                 for x in E.numbers_in(E.get_contexts(r["note_text"], v, mode))) for v in inputs)
                assert n == res[mode][score]["all_latest"], (mode, score, n)
                assert sum(res[mode][score]["dist_latest"]) == len(df)
                assert res[mode][score]["all_latest"] <= min(res[mode]["per_var"][v] for v in inputs)
        for nid, _, _ in NOTES:
            assert nid not in out, "note id in stdout"
        for frag in ("No laboratory", "Creatinine 1.4", "pending", "133"):
            assert frag not in out, f"note content in stdout: {frag}"
        assert "CHECK:" not in out
        assert "CHECK: MISMATCH" in run(d, "--label", "original")[1]
        lo, hi = G.wilson(61, 480)
        assert (round(lo, 1), round(hi, 1)) == (10.0, 16.0), (lo, hi)  # Table 3, INR
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                G.main([], data_dir=d)
            raise AssertionError("G6 guard did not stop test_heldout without --allow-heldout")
        except SystemExit:
            pass
    print("ALL PASS")
    print(out)


if __name__ == "__main__":
    main()
