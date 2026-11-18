#!/usr/bin/env python3
"""POST HOC (mo ta, khong dang ky truoc). Sinh cau SQL BigQuery lay lab Layer A GAN NHAT + storetime cho note held-out.

File moi. Mau theo scripts/make_layer_a_sql.py (tai su dung ITEMS, cach nhung danh sach note_id bang DECLARE ARRAY).
Quy tac (dung dung quy tac Layer A, moc = admissions.dischtime, cua so 24 h):
  - lab cung subject_id + hadm_id, valuenum khong NULL, charttime <= dischtime, dischtime - charttime <= 24 h;
  - gia tri GAN NHAT theo charttime (tie-break: storetime moi hon). Khong co lab trong cua so -> cot lab_* = NULL.
  - moi (note_id, var) co 1 dong (LEFT JOIN tu luoi note x 8 bien), tong 8 dong moi note.
Cot xuat: note_id, var, valuenum, lab_charttime, lab_storetime, note_charttime, note_storetime, dischtime.

Gioi han (bien doi nghia "storetime"): note_storetime la thoi diem NOTE DUOC LUU, khong phai thoi diem tac gia viet.
Do do chi la CAN TREN thoi diem tac gia co the thay (bound), can ghi ro trong bai.

Chi doc note_id va dataset_split tu mimic_cohort_split_500.csv (KHONG doc note_text, KHONG doc GT).
Pham vi: chi note co dataset_split == test_heldout; bi chan neu thieu --allow-heldout (G6).
KHONG ket noi toi bat ky dich vu nao. Chi ghi 1 file .sql vao thu muc du lieu; nguoi dung tu chay tren console va tai CSV ve
DATA_DIR/storetime_labs.csv.

Chay (vi du, KHONG chay trong workspace): MELD_DATA_DIR=<thu muc du lieu> python3 scripts/make_storetime_sql.py --allow-heldout
Stdout chi in so dem/ten file.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_layer_a_sql import ITEMS  # noqa: E402  (tai su dung; khong sua make_layer_a_sql.py)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
FILE_SPLIT = "mimic_cohort_split_500.csv"
OUT_NAME = "storetime_labs.sql"
WINDOW_H = 24
SPLIT_TARGET = "test_heldout"

STORETIME_SQL = """-- POST HOC: lab Layer A gan nhat (cua so {win} h truoc admissions.dischtime) + storetime cua lab va cua note.
-- Chay tren console (cong G0), roi tai ket qua CSV ve DATA_DIR/storetime_labs.csv.
-- Kiem schema truoc (chay rieng, neu nghi ngo ten cot): SELECT column_name FROM `{hosp}.INFORMATION_SCHEMA.COLUMNS`
--   WHERE table_name = 'labevents'; va `{note}.INFORMATION_SCHEMA.COLUMNS` WHERE table_name = 'discharge'.
DECLARE ids ARRAY<STRING> DEFAULT [{id_list}];
WITH notes AS (
  SELECT d.note_id, d.subject_id, d.hadm_id,
         d.charttime AS note_charttime, d.storetime AS note_storetime, a.dischtime
  FROM `{note}.discharge` d
  LEFT JOIN `{hosp}.admissions` a ON a.hadm_id = d.hadm_id
  WHERE d.note_id IN UNNEST(ids)
),
items AS (
  SELECT * FROM UNNEST([{items}])
),
grid AS (
  SELECT n.note_id, n.subject_id, n.hadm_id, n.note_charttime, n.note_storetime, n.dischtime,
         it.var, it.itemid
  FROM notes n CROSS JOIN items it
),
latest AS (
  SELECT g.note_id, g.var,
    ARRAY_AGG(STRUCT(l.valuenum AS valuenum, l.charttime AS lab_charttime, l.storetime AS lab_storetime)
      ORDER BY l.charttime DESC, l.storetime DESC LIMIT 1)[SAFE_OFFSET(0)] AS best
  FROM grid g
  JOIN `{hosp}.labevents` l
    ON l.subject_id = g.subject_id AND l.hadm_id = g.hadm_id AND l.itemid = g.itemid
  WHERE l.valuenum IS NOT NULL AND g.dischtime IS NOT NULL
    AND l.charttime <= g.dischtime
    AND DATETIME_DIFF(g.dischtime, l.charttime, MINUTE) <= {win_min}
  GROUP BY g.note_id, g.var
)
SELECT g.note_id, g.var,
       lt.best.valuenum, lt.best.lab_charttime, lt.best.lab_storetime,
       g.note_charttime, g.note_storetime, g.dischtime
FROM grid g
LEFT JOIN latest lt ON lt.note_id = g.note_id AND lt.var = g.var
ORDER BY g.note_id, g.var;
"""


def build(ids, hosp, note):
    """Tra ve chuoi SQL (1 file). ids: danh sach note_id (chuoi)."""
    id_list = ", ".join(f"'{i}'" for i in ids)
    items = ", ".join(f"STRUCT('{v}' AS var, {i} AS itemid)" for v, i in ITEMS.items())
    return STORETIME_SQL.format(id_list=id_list, hosp=hosp, note=note, items=items,
                                win=WINDOW_H, win_min=WINDOW_H * 60)


def load_target_ids(data_dir):
    sp = pd.read_csv(data_dir / FILE_SPLIT, dtype=str, usecols=["note_id", "dataset_split"])
    sp["note_id"] = sp["note_id"].str.strip()
    return sorted(sp.loc[sp["dataset_split"].str.strip() == SPLIT_TARGET, "note_id"].unique())


def main(argv=None):
    ap = argparse.ArgumentParser(description="SQL storetime cho note test_heldout (POST HOC).")
    ap.add_argument("--hosp", default="physionet-data.mimiciv_3_1_hosp", help="dataset hosp tren BigQuery")
    ap.add_argument("--note", default="physionet-data.mimiciv_note", help="dataset note tren BigQuery")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="bat buoc: xac nhan chay tren test_heldout (G6). Khong co co nay -> dung.")
    a = ap.parse_args(argv)
    if not a.allow_heldout:
        sys.exit("G6: script nay tao danh sach note_id test_heldout. Them --allow-heldout de tiep tuc.")
    ids = load_target_ids(DATA_DIR)
    if not ids:
        sys.exit(f"Khong co note nao co dataset_split == {SPLIT_TARGET} trong file split.")
    (DATA_DIR / OUT_NAME).write_text(build(ids, a.hosp, a.note))
    print(f"Da ghi {OUT_NAME}")
    print(f"note: {len(ids)} (split={SPLIT_TARGET}); bien: {len(ITEMS)}; cua so: {WINDOW_H} h truoc dischtime; "
          f"dong ket qua ky vong: {len(ids) * len(ITEMS)}")


if __name__ == "__main__":
    main()
