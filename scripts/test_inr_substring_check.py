"""Test synthetic cho inr_substring_check.py (POST HOC). Du lieu tam, dap an biet truoc. Khong doc du lieu that.

Dap an (tight): 2 GROUNDED, 1 STALE, 1 MENTION_NO_VALUE, 5 ABSENT, 1 NO_GT (tong 10).
"""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="inr_sub_test_")
os.environ["MELD_DATA_DIR"] = TMP  # phai dat TRUOC khi import (eval_v5 doc bien luc import)

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inr_substring_check as I  # noqa: E402

VARS = ["creatinine", "bilirubin", "sodium", "albumin", "ast", "alt", "platelet"]
# (note_id, note_text, inr GT, nhom ky vong)
NOTES = [
    ("90000001-DS-1", "Labs: INR 1.3 on admission.", 1.3, "GROUNDED"),
    ("90000002-DS-1", "Labs: INR 2.1 at admission. Later INR 1.5 before discharge.", 1.3, "STALE"),
    ("90000003-DS-1", "INR was ordered and followed.", 1.3, "MENTION_NO_VALUE"),
    ("90000004-DS-1", "Coagulation: prothrombin time 13.2 seconds, international normalized ratio 1.2.", 1.2, "ABSENT"),
    ("90000005-DS-1", "Patient stable, discharged home.", 1.0, "ABSENT"),
    ("90000006-DS-1", "Notes: vinrow reviewed by team.", 1.0, "ABSENT"),
    ("90000007-DS-1", "PT/INR 1.4 stable.", 1.4, "GROUNDED"),
    ("90000008-DS-1", "Coag panel normal. Protime was not repeated.", 1.0, "ABSENT"),
    ("90000009-DS-1", "International normalised ratio 1.1 recorded.", 1.1, "ABSENT"),
    ("90000010-DS-1", "INR not reported.", float("nan"), "NO_GT"),
]


def make(d):
    rows = []
    for nid, text, inr, _ in NOTES:
        r = {"note_id": nid, "note_text": text, "inr": inr, "age_at_admission": 60}
        r.update({v: 1.0 for v in VARS})
        rows.append(r)
    pd.DataFrame(rows).to_csv(Path(d) / "mimic_cohort_500.csv", index=False)
    pd.DataFrame({"note_id": [n[0] for n in NOTES], "dataset_split": ["test_heldout"] * len(NOTES)}).to_csv(
        Path(d) / "mimic_cohort_split_500.csv", index=False)


def main():
    try:
        make(TMP)
        lines = []
        r = I.main(["--split", "test_heldout", "--allow-heldout"], out=lines.append)
        o = "\n".join(lines)

        # Dem ground_type (dap an biet truoc)
        assert r["N"] == 10, r["N"]
        assert r["n_by_type"] == {"GROUNDED": 2, "STALE": 1, "MENTION_NO_VALUE": 1, "ABSENT": 5, "NO_GT": 1}, r["n_by_type"]

        c = r["counts"]
        # GROUNDED: n1 'inr', n7 'inr' + 'pt/inr'
        assert c["GROUNDED"]["inr"] == 2 and c["GROUNDED"]["pt/inr"] == 1
        assert sum(c["GROUNDED"][s] for s in ("pt-inr", "protime", "prothrombin", "coag")) == 0
        # STALE / MENTION: chi 'inr'
        assert c["STALE"]["inr"] == 1 and c["MENTION_NO_VALUE"]["inr"] == 1
        # ABSENT: n6 'inr' (vinrow); n4 'international normalized' + 'prothrombin' + 'coag'; n9 'international normalised';
        #         n8 'protime' + 'coag'
        a = c["ABSENT"]
        assert a["inr"] == 1, a
        assert a["international normalized"] == 1 and a["international normalised"] == 1
        assert a["protime"] == 1 and a["prothrombin"] == 1 and a["coag"] == 2
        assert a["pt/inr"] == 0 and a["pt-inr"] == 0
        # NO_GT: 'inr' co trong note NO_GT
        assert c["NO_GT"]["inr"] == 1
        # Nhom ABSENT: 'international normali' / protime / prothrombin -> n4, n8, n9 = 3
        assert r["absent_alt"] == 3, r["absent_alt"]
        # 'inr' substring trong ABSENT: n6 (vinrow), khong phai tu -> 1 ; tu nguyen ven 0
        assert r["absent_inr_sub"] == 1 and r["absent_inr_nonword"] == 1, (r["absent_inr_sub"], r["absent_inr_nonword"])

        # Stdout: chi so dem, khong note_id / id synthetic
        assert not re.search(r"[0-9]{8}-DS-", o), "stdout co note_id"
        assert "90000" not in o and "vinrow" not in o.lower(), "stdout co id/doan note"
        assert "N=10" in o

        # G6: test_heldout bi chan neu thieu --allow-heldout
        try:
            I.main(["--split", "test_heldout"], out=lambda *_: None)
            raise AssertionError("phai chan test_heldout khi thieu --allow-heldout")
        except SystemExit:
            pass
        print("ALL PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
