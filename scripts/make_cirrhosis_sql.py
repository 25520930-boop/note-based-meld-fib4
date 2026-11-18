#!/usr/bin/env python3
"""POST HOC (DECISIONS 2026-11-18: definition fixed and approved before any computation). Writes ONE SQL file that
returns a cirrhosis flag (0/1) per hadm_id for the test notes of one data folder (original set or replication set).

Cirrhosis = the admission (same hadm_id as the note) has >= 1 of these ICD codes in hosp.diagnoses_icd
(codes stored without the dot; approved 18/11 after the dictionary check):
  ICD-9-CM : 5712, 5715, 5716
  ICD-10-CM: K7030, K7031, K743, K744, K745, K7460, K7469
No complication codes, no alternative definition.

Reads only note_id, hadm_id and dataset_split from mimic_cohort_split_500.csv (no note text, no reference values).
Writes <data folder>/cirrhosis_flags.sql. Connects to no service: the user runs the SQL in the console (gate G0) and
saves the result as <data folder>/cirrhosis_flags.csv (columns hadm_id, cirrhosis).
Stdout prints counts only.

Run (user, gate G0):  MELD_DATA_DIR=<data folder> python3 scripts/make_cirrhosis_sql.py --allow-heldout
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_SPLIT = "mimic_cohort_split_500.csv"
OUT_NAME = "cirrhosis_flags.sql"
SPLIT_TARGET = "test_heldout"
ICD9 = ("5712", "5715", "5716")
ICD10 = ("K7030", "K7031", "K743", "K744", "K745", "K7460", "K7469")

SQL = """-- POST HOC: cirrhosis flag per admission (definition fixed in DECISIONS 2026-11-18). Gate G0: run in the console,
-- then save the result as cirrhosis_flags.csv in the same data folder as this file. Expected rows: {n}.
DECLARE ids ARRAY<INT64> DEFAULT [{id_list}];
SELECT h AS hadm_id,
       IF(COUNTIF((d.icd_version = 9 AND TRIM(d.icd_code) IN ({icd9}))
               OR (d.icd_version = 10 AND TRIM(d.icd_code) IN ({icd10}))) > 0, 1, 0) AS cirrhosis
FROM UNNEST(ids) AS h
LEFT JOIN `{hosp}.diagnoses_icd` d ON d.hadm_id = h
GROUP BY h
ORDER BY h;
"""


def build(hadm_ids, hosp):
    quote = lambda codes: ", ".join(f"'{c}'" for c in codes)  # noqa: E731
    return SQL.format(n=len(hadm_ids), id_list=", ".join(str(int(h)) for h in hadm_ids), hosp=hosp,
                      icd9=quote(ICD9), icd10=quote(ICD10))


def load_hadm_ids(data_dir):
    sp = pd.read_csv(data_dir / FILE_SPLIT, dtype=str)
    if "hadm_id" not in sp.columns:
        sys.exit(f"{FILE_SPLIT} has no hadm_id column (columns: {list(sp.columns)})")
    sp = sp[sp["dataset_split"].str.strip() == SPLIT_TARGET]
    return sorted({int(float(h)) for h in sp["hadm_id"].dropna()}), len(sp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="SQL: cirrhosis flag per hadm_id of the test notes (POST HOC).")
    ap.add_argument("--hosp", default="physionet-data.mimiciv_3_1_hosp", help="hosp dataset")
    ap.add_argument("--allow-heldout", action="store_true", help="required: confirms use of the test notes (G6)")
    a = ap.parse_args(argv)
    if not a.allow_heldout:
        sys.exit("G6: this script lists the hadm_id of test notes. Add --allow-heldout to continue.")
    ids, n_notes = load_hadm_ids(DATA_DIR)
    if not ids:
        sys.exit(f"No note with dataset_split == {SPLIT_TARGET}.")
    (DATA_DIR / OUT_NAME).write_text(build(ids, a.hosp))
    print(f"wrote {OUT_NAME}: test notes {n_notes}; distinct hadm_id {len(ids)}; expected result rows {len(ids)}")


if __name__ == "__main__":
    main()
