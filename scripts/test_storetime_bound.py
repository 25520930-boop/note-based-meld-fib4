"""Test make_storetime_sql.py + storetime_bound.py tren BAN SAO synthetic tam (khong dong vao data_synth).

Dat MELD_DATA_DIR = thu muc tam TRUOC khi import (cac module doc env luc import).
Kiem:
  1. make_storetime_sql: chan neu thieu --allow-heldout; SQL chua dung 22 note held-out (synth), khong chua note dev,
     cua so 1440 phut, lab_storetime/note_storetime, 8 itemid; stdout khong co note_id.
  2. storetime_bound: kich ban biet truoc: 3 lab co storetime SAU note -> A = 3; 2 lab thieu storetime -> thieu = 2;
     2 gia tri lech GT -> lech = 2; tong cap = 22 x 8; ground_type cong lai bang tong.
  3. Ham dem tay tren 4 dong: A, B, thieu storetime, mau so.
  4. G6: storetime_bound bi chan khi khong co --allow-heldout. Stdout khong co note_id / id synth.
Chay: python3 scripts/test_storetime_bound.py
"""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "data_synth"
TMP = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(SRC / f, TMP / f)
os.environ["MELD_DATA_DIR"] = str(TMP)  # phai dat TRUOC khi import
sys.path.insert(0, str(HERE))

import make_storetime_sql as MS  # noqa: E402
import storetime_bound as SB  # noqa: E402
from make_layer_a_sql import ITEMS  # noqa: E402

ID_RE = re.compile(r"[0-9]{8}-DS-")
cohort = pd.read_csv(TMP / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(TMP / "mimic_cohort_split_500.csv", dtype={"note_id": str})
held = split.loc[split["dataset_split"] == "test_heldout", "note_id"].tolist()
dev = split.loc[split["dataset_split"] == "dev", "note_id"].tolist()
assert len(held) == 22 and len(dev) == 8, (len(held), len(dev))
held_set = set(held)
ch = cohort[cohort["note_id"].isin(held_set)].reset_index(drop=True)
assert len(ch) == 22
synth_ids = held + dev


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args)
    return out, buf.getvalue()


# ---- 1. make_storetime_sql ---------------------------------------------------------------------------------------
blocked = False
try:
    quiet(MS.main, [])
except SystemExit:
    blocked = True
assert blocked, "MS.main phai chan khi thieu --allow-heldout"

_, out_sql = quiet(MS.main, ["--allow-heldout"])
sql = (TMP / "storetime_labs.sql").read_text()
assert "DECLARE ids ARRAY<STRING> DEFAULT [" in sql
assert len(re.findall(r"'[0-9]+-DS-[0-9]+'", sql)) == 22, "SQL phai chua dung 22 note held-out"
assert not any(f"'{d}'" in sql for d in dev), "SQL khong duoc chua note dev"
assert "<= 1440" in sql
assert "d.storetime AS note_storetime" in sql and "l.storetime AS lab_storetime" in sql
assert "DATETIME_DIFF(g.dischtime, l.charttime, MINUTE)" in sql  # moc dischtime, nhu Layer A
for v, i in ITEMS.items():
    assert f"STRUCT('{v}' AS var, {i} AS itemid)" in sql, v
assert "ORDER BY l.charttime DESC, l.storetime DESC LIMIT 1" in sql
assert not ID_RE.search(out_sql) and not any(i in out_sql for i in synth_ids), "stdout SQL co note_id"
print("1. make_storetime_sql: OK (chan G6, 22 note, cua so 1440 phut, 8 itemid)")

# ---- 2. storetime_bound: kich ban biet truoc ----------------------------------------------------------------------
base_dis = pd.Timestamp("2150-01-10 12:00:00")
rows = []
for i, nid in enumerate(held):
    dis = base_dis + pd.Timedelta(days=i)
    ns = dis + pd.Timedelta(days=1)  # storetime note sau xuat vien 1 ngay
    gtrow = ch.iloc[i]
    for v in SB.E.ALL_VARS:
        gt = pd.to_numeric(gtrow[v], errors="coerce")
        has_lab = pd.notna(gt)
        rows.append({"note_id": nid, "var": v, "valuenum": float(gt) if has_lab else np.nan,
                     "lab_charttime": (dis - pd.Timedelta(hours=2)) if has_lab else pd.NaT,
                     "lab_storetime": (ns - pd.Timedelta(days=2)) if has_lab else pd.NaT,
                     "note_charttime": dis, "note_storetime": ns, "dischtime": dis})
df = pd.DataFrame(rows)
# chon cac dong co GT (de co lab) theo thu tu
lab_idx = df.index[df["valuenum"].notna()].tolist()
assert len(lab_idx) >= 12, "can du dong co lab de cau hinh kich ban"
a_idx, miss_idx, mis_idx = lab_idx[:3], lab_idx[3:5], lab_idx[5:7]
for k in a_idx:  # 3 lab co storetime SAU note
    df.loc[k, "lab_storetime"] = df.loc[k, "note_storetime"] + pd.Timedelta(days=1)
for k in miss_idx:  # 2 lab thieu storetime
    df.loc[k, "lab_storetime"] = pd.NaT
for k in mis_idx:  # 2 gia tri lech GT
    df.loc[k, "valuenum"] = df.loc[k, "valuenum"] + 5.0
path = TMP / "storetime_labs.csv"
df.to_csv(path, index=False)

long, out = quiet(SB.main, ["--allow-heldout"])
assert "CAN (bound)" in out, "thieu canh bao cap tren"

n_cap = 22 * 8
n_gt = int(ch[SB.E.ALL_VARS].apply(pd.to_numeric, errors="coerce").notna().sum().sum())
n_lab = int(df["valuenum"].notna().sum())
mb = SB.match_breakdown(long)
assert mb["N"] == n_cap, mb
assert mb["khop"] == n_gt - 2, (mb, n_gt)  # 2 gia tri lech
assert mb["gia_tri_lech"] == 2 and mb["GT_thieu_co_lab"] == 0 and mb["lab_thieu_co_GT"] == 0, mb
assert mb["ca_hai_thieu"] == n_cap - n_gt, mb
allrow = SB.summarize(long).set_index("gtype").loc["ALL"]
assert allrow["A_lab_store>note_store"] == 3, allrow.to_dict()  # DUNG 3
assert allrow["N_so_sanh_A"] == n_lab - 2, allrow.to_dict()  # 2 lab thieu storetime khong so sanh duoc
assert allrow["thieu_storetime"] == 2, allrow.to_dict()
tab = SB.summarize(long)
cats = tab[tab["gtype"] != "ALL"]
assert int(cats["N_cap"].sum()) == n_cap and int(cats["A_lab_store>note_store"].sum()) == 3
assert int(cats["N_co_lab"].sum()) == n_lab
assert not ID_RE.search(out) and not any(i in out for i in synth_ids), "stdout co note_id"
print(f"2. storetime_bound kich ban: A=3 OK, thieu=2 OK, lech=2 OK, cap={n_cap} OK (in stdout khong co id)")

# ---- 3. dem tay tren 4 dong ----------------------------------------------------------------------------------------
ns = pd.Timestamp("2150-01-20")
hand = pd.DataFrame({
    "gtype": ["GROUNDED", "GROUNDED", "STALE", "GROUNDED"],
    "valuenum": [1.0, 2.0, 3.0, 4.0],
    "lab_charttime": [ns - pd.Timedelta(days=1), ns + pd.Timedelta(hours=1), ns - pd.Timedelta(days=1),
                      ns - pd.Timedelta(days=1)],
    "lab_storetime": [ns + pd.Timedelta(days=1), ns - pd.Timedelta(days=1), pd.NaT, ns - pd.Timedelta(days=1)],
    "note_storetime": [ns, ns, ns, ns],
    "note_charttime": [ns] * 4, "dischtime": [ns] * 4, "var": ["sodium"] * 4, "gt": [1.0, 2.0, 3.0, 4.0],
    "note_id": ["x"] * 4,
})
t = SB.summarize(hand).set_index("gtype")
assert t.loc["ALL", "A_lab_store>note_store"] == 1 and t.loc["ALL", "N_so_sanh_A"] == 3
assert t.loc["ALL", "B_lab_charttime>note_store"] == 1 and t.loc["ALL", "N_so_sanh_B"] == 4
assert t.loc["ALL", "thieu_storetime"] == 1
assert t.loc["GROUNDED", "A_lab_store>note_store"] == 1 and t.loc["STALE", "thieu_storetime"] == 1
s, h = SB.gap_hours(hand)
# note - lab: hang 1 = -24 h (lab sau note), hang 2 va 4 = +24 h; hang 3 thieu storetime -> loai
assert len(h) == 3 and np.allclose(sorted(h), [-24.0, 24.0, 24.0]), h
print("3. dem tay A/B/thieu/so sanh, gap gio: OK")

# ---- 4. G6 ---------------------------------------------------------------------------------------------------------
blocked = False
try:
    quiet(SB.main, [])
except SystemExit:
    blocked = True
assert blocked, "storetime_bound phai chan test_heldout khi thieu --allow-heldout"
print("4. G6 chan held-out khi thieu co: OK")
print("ALL PASS test_storetime_bound")
