#!/usr/bin/env python3
"""Sinh cau SQL BigQuery de DUNG LAI Layer A (lab cau truc can thoi gian) cho dung 500 note trong cohort.

Code cohort/Layer A goc bi mat -> viet lai theo giao thuc de tai: cung subject_id + hadm_id, chi lab TRUOC moc,
chon gia tri gan nhat theo tung bien, cua so 6/12/24/48 h va "bat ky truoc moc trong cung lan nhap vien".
Moc (anchor) chua biet ban goc dung gi -> tinh song song 3 moc: note charttime, note storetime, admissions.dischtime.
compare_layer_a.py se cho biet moc/cua so nao trung voi GT hien co.

Script chi doc note_id tu file split (khong doc note_text, khong doc GT) va ghi 2 file .sql vao thu muc du lieu
(vi chua danh sach note_id). Nguoi dung tu dan vao BigQuery console (cong G0), tai ket qua CSV ve thu muc du lieu.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/make_layer_a_sql.py [--hosp physionet-data.mimiciv_3_1_hosp]
"""
import argparse
import os
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

# itemid MIMIC-IV (hosp.d_labitems) - KIEM LAI bang LABITEMS_CHECK truoc khi tin
ITEMS = {"creatinine": 50912, "bilirubin": 50885, "sodium": 50983, "inr": 51237,
         "albumin": 50862, "alt": 50861, "ast": 50878, "platelet": 51265}
WINDOWS_H = [6, 12, 24, 48]

LABITEMS_CHECK = """-- (0) Kiem itemid: chay rieng, doi chieu label/fluid/category voi ky vong (Creatinine, Bilirubin Total, Sodium,
--     INR(PT), Albumin, ALT, AST, Platelet Count; fluid Blood). Ket qua chi la tu dien, khong co du lieu benh nhan.
SELECT itemid, label, fluid, category FROM `{hosp}.d_labitems` WHERE itemid IN ({ids}) ORDER BY itemid;
"""

ANCHORS_SQL = """-- (1) Moc thoi gian cua tung note (de doi chieu note_anchor_time trong cohort). Luu ket qua: layer_a_anchors.csv
DECLARE ids ARRAY<STRING> DEFAULT [{id_list}];
SELECT d.note_id, d.subject_id, d.hadm_id, d.charttime, d.storetime, a.admittime, a.dischtime
FROM `{note}.discharge` d
LEFT JOIN `{hosp}.admissions` a ON a.hadm_id = d.hadm_id
WHERE d.note_id IN UNNEST(ids);
"""

LABS_SQL = """-- (2) Layer A dung lai: gia tri gan nhat TRUOC moc, theo bien, moc va cua so. Luu ket qua: layer_a_rebuild.csv
--     Moi dong = (note_id, anchor_type, var). Cot v_<w>h = gia tri gan nhat trong [moc - w gio, moc]; v_any = bat ky
--     truoc moc trong cung hadm; gap_any_h = so gio tu lan do do toi moc.
DECLARE ids ARRAY<STRING> DEFAULT [{id_list}];
WITH notes AS (
  SELECT d.note_id, d.subject_id, d.hadm_id, d.charttime, d.storetime, a.dischtime
  FROM `{note}.discharge` d
  LEFT JOIN `{hosp}.admissions` a ON a.hadm_id = d.hadm_id
  WHERE d.note_id IN UNNEST(ids)
),
anchors AS (
  SELECT note_id, subject_id, hadm_id, 'charttime' AS anchor_type, charttime AS anchor FROM notes
  UNION ALL SELECT note_id, subject_id, hadm_id, 'storetime', storetime FROM notes
  UNION ALL SELECT note_id, subject_id, hadm_id, 'dischtime', dischtime FROM notes
),
items AS (
  SELECT * FROM UNNEST([{items}])
),
labs AS (
  SELECT an.note_id, an.anchor_type, it.var, l.charttime, l.valuenum,
         DATETIME_DIFF(an.anchor, l.charttime, MINUTE) / 60.0 AS hours_before
  FROM anchors an
  JOIN `{hosp}.labevents` l ON l.subject_id = an.subject_id AND l.hadm_id = an.hadm_id
  JOIN items it ON l.itemid = it.itemid
  WHERE an.anchor IS NOT NULL AND l.valuenum IS NOT NULL AND l.charttime <= an.anchor
)
SELECT note_id, anchor_type, var,
  ARRAY_AGG(valuenum ORDER BY charttime DESC LIMIT 1)[OFFSET(0)] AS v_any,
  MIN(hours_before) AS gap_any_h,
{window_cols}
FROM labs
GROUP BY note_id, anchor_type, var
ORDER BY note_id, anchor_type, var;
"""


def build(ids, hosp, note):
    id_list = ", ".join(f"'{i}'" for i in ids)
    items = ", ".join(f"STRUCT('{v}' AS var, {i} AS itemid)" for v, i in ITEMS.items())
    window_cols = ",\n".join(
        f"  ARRAY_AGG(IF(hours_before <= {w}, valuenum, NULL) IGNORE NULLS ORDER BY charttime DESC LIMIT 1)"
        f"[SAFE_OFFSET(0)] AS v_{w}h" for w in WINDOWS_H)
    check = LABITEMS_CHECK.format(hosp=hosp, ids=", ".join(str(i) for i in ITEMS.values()))
    anchors = ANCHORS_SQL.format(id_list=id_list, hosp=hosp, note=note)
    labs = LABS_SQL.format(id_list=id_list, hosp=hosp, note=note, items=items, window_cols=window_cols)
    return check, anchors, labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosp", default="physionet-data.mimiciv_3_1_hosp", help="dataset hosp tren BigQuery")
    ap.add_argument("--note", default="physionet-data.mimiciv_note", help="dataset note tren BigQuery")
    a = ap.parse_args()
    ids = sorted(pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str},
                             usecols=["note_id"])["note_id"].str.strip().unique())
    for name, sql in zip(("layer_a_0_labitems_check.sql", "layer_a_1_anchors.sql", "layer_a_2_labs.sql"),
                         build(ids, a.hosp, a.note)):
        (DATA_DIR / name).write_text(sql)
        print(f"Da ghi {name}")
    print(f"note: {len(ids)}; bien: {len(ITEMS)}; cua so: {WINDOWS_H} h + bat ky truoc moc; moc: charttime/storetime/dischtime")


if __name__ == "__main__":
    main()
