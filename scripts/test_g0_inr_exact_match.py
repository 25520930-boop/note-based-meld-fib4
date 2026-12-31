#!/usr/bin/env python3
"""Test g0_inr_exact_match.py on synthetic notes written to a temporary directory (never touches real data).

Checks: (1) hand-computed counts on 8 synthetic test notes (dev notes excluded); (2) grounded count equals a
direct call to the locked logic; (3) G6 guard; (4) stdout aggregate only (no note id or text).
Run: python3 scripts/test_g0_inr_exact_match.py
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
import g0_inr_exact_match as G  # noqa: E402

# (note_id, split, reference INR or '', text) -- synthetic, MIMIC-like layout
SYNTH = [
    ("SYN-X01", "test_heldout", "1.2", "DISCHARGE SUMMARY\nLabs at discharge: INR 1.2.\nFollow up with PCP."),
    ("SYN-X02", "test_heldout", "1.2", "DISCHARGE SUMMARY\nLabs at discharge: INR 1.3.\nFollow up with PCP."),
    ("SYN-X03", "test_heldout", "1.2", "DISCHARGE SUMMARY\nINR 2.4 on admission, INR 1.2 at discharge.\nFollow up."),
    ("SYN-X04", "test_heldout", "1.2", "DISCHARGE SUMMARY\nNo coagulation labs were reported. Creatinine 1.0.\nFollow up."),
    ("SYN-X05", "test_heldout", "", "DISCHARGE SUMMARY\nINR 1.1 at discharge.\nFollow up."),
    ("SYN-X06", "test_heldout", "2.0", "DISCHARGE SUMMARY\nINR 2.5, warfarin held.\nFollow up."),
    ("SYN-X07", "test_heldout", "1.0", "DISCHARGE SUMMARY\nINR 1.0. Repeat INR 1.0 stable.\nFollow up."),
    ("SYN-X08", "test_heldout", "1.15", "DISCHARGE SUMMARY\nINR 1.1 then INR 1.6.\nFollow up."),
    ("SYN-D01", "dev_tuning", "1.2", "DISCHARGE SUMMARY\nINR 1.2.\nFollow up."),
]
# Hand-computed: grounded X01 X02 X03 X07 X08 (X08: 1.1 within 0.1 of 1.15) = 5;
# exact X01 X03 X07 = 3; within_only X02 X08 = 2; multi_value X03 X08 = 2 (X07 has one distinct value);
# other_value X03 (2.4) X08 (1.6) = 2.
EXPECTED = {"N": 8, "gt": 7, "grounded": 5, "exact": 3, "within_only": 2, "multi_value": 2, "other_value": 2}


def write(d):
    df = pd.DataFrame(SYNTH, columns=["note_id", "dataset_split", "inr", "note_text"])
    df["inr"] = pd.to_numeric(df["inr"].replace("", None))
    df[["note_id", "note_text", "inr"]].to_csv(d / "mimic_cohort_500.csv", index=False)
    df[["note_id", "dataset_split"]].to_csv(d / "mimic_cohort_split_500.csv", index=False)


def main():
    os.environ.pop("MELD_DATA_DIR", None)
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        write(d)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c = G.main(["--split", "test_heldout", "--allow-heldout", "--label", "synthetic"], data_dir=d)
        out = buf.getvalue()
        assert c == EXPECTED, (c, EXPECTED)
        # direct locked-logic grounding count
        E.DATA_DIR = d
        df = E.load("test_heldout", True)
        direct = sum(1 for txt, g in zip(df["note_text"], df["inr"]) if not pd.isna(g) and
                     E.ground_type(g, E.get_contexts(txt, "inr", "tight"),
                                   E.numbers_in(E.get_contexts(txt, "inr", "tight")), E.PRIMARY_TOL) == "GROUNDED")
        assert direct == c["grounded"], (direct, c["grounded"])
        for nid, _, _, txt in SYNTH:
            assert nid not in out, "note id in stdout"
            assert txt.splitlines()[1][:15] not in out, "note text in stdout"
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                G.main(["--split", "test_heldout"], data_dir=d)
            raise AssertionError("G6 guard did not stop test_heldout without --allow-heldout")
        except SystemExit:
            pass
    print("ALL PASS")
    print(out)


if __name__ == "__main__":
    main()
