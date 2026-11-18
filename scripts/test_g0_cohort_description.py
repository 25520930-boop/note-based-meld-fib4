#!/usr/bin/env python3
"""Test g0_cohort_description.py tren du lieu synthetic tu tao (so mong doi biet truoc)."""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent.parent
S = WS / "scripts" / "g0_cohort_description.py"

# (dev = ca 0,1,2,10,20)
# 30 ca: subject s = i // 2 cho i < 10 (5 benh nhan x 2 hadm, ca hai hadm cung split), con lai moi ca 1 benh nhan
rows = []
for i in range(30):
    sub = 1000 + (i // 2 if i < 10 else i)
    rows.append({"note_id": f"S{i:04d}-DS-01", "subject_id": sub, "hadm_id": 5000 + i,
                 "dataset_split": "dev_tuning" if i % 10 == 0 or i == 1 else "test_heldout",
                 "gender": "F" if i % 3 == 0 else "M"})
sp = pd.DataFrame(rows)
# benh nhan 1000 = ca 0 (dev) va ca 1 (dev); them 1 benh nhan chia 2 split: ca 2 dev, ca 3 held-out
sp.loc[2, "dataset_split"] = "dev_tuning"
coh = pd.DataFrame({"note_id": sp["note_id"], "note_text": "SECRET TEXT", "age_at_admission": [40 + i for i in range(30)]})
pt = pd.DataFrame({"subject_id": sp["subject_id"].unique()})
pt["anchor_year_group"] = ["2008 - 2010" if k % 2 else "2017 - 2019" for k in range(len(pt))]

tmp = Path(tempfile.mkdtemp())
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
coh.to_csv(tmp / "mimic_cohort_500.csv", index=False)
pt.to_csv(tmp / "g0_patients.csv", index=False)


def run(*args, env_dir=tmp):
    import os
    return subprocess.run([sys.executable, str(S), *args], capture_output=True, text=True,
                          env={**os.environ, "MELD_DATA_DIR": str(env_dir)})


o = run("--patients-file", "g0_patients.csv")
print(o.stdout, o.stderr)
assert o.returncode == 0
t = o.stdout
n_sub = sp["subject_id"].nunique()
assert f"30 dong, 30 duy nhat" in t
assert f"subject_id duy nhat={n_sub}; hadm_id duy nhat=30" in t
assert "so benh nhan co >1 hadm_id: 5/%d" % n_sub in t
assert "{1: %d, 2: 5}" % (n_sub - 5) in t
assert "benh nhan xuat hien o >1 split (ro ri dev/held-out theo benh nhan): 1" in t   # benh nhan 1001 (ca 2 dev, ca 3 held-out)
assert "dataset_split: {'test_heldout': 25, 'dev_tuning': 5}" in t, t
assert "age_at_admission: lay tu mimic_cohort_500.csv" in t and "anchor_year_group: lay tu g0_patients.csv" in t
assert "TOAN COHORT: n=30 trung vi=54.5 IQR=[47.25, 61.75]" in t   # 40..69
assert "<18=0 >89=0 thieu=0" in t
assert "F=10/30 (33.3%)" in t
assert "SECRET" not in t and "S0000" not in t and "5000" not in t  # khong in id/note
print("full branch OK")

# thieu anchor_year_group va subject_id: bao KHONG CO CONG, khong doan
sp2 = sp.drop(columns=["subject_id", "hadm_id", "gender"])
tmp2 = Path(tempfile.mkdtemp())
sp2.to_csv(tmp2 / "mimic_cohort_split_500.csv", index=False)
coh.to_csv(tmp2 / "mimic_cohort_500.csv", index=False)
o = run(env_dir=tmp2)
print(o.stdout, o.stderr)
assert o.returncode == 0
assert "KHONG CO CONG -> khong tra loi duoc 1 ca = 1 hadm" in o.stdout
assert o.stdout.count("KHONG CO CONG") >= 6
# thieu cot dataset_split: chi in ten cot
sp3 = sp.rename(columns={"dataset_split": "foo"})
tmp3 = Path(tempfile.mkdtemp())
sp3.to_csv(tmp3 / "mimic_cohort_split_500.csv", index=False)
coh.to_csv(tmp3 / "mimic_cohort_500.csv", index=False)
o = run(env_dir=tmp3)
assert o.returncode != 0 and "foo" in (o.stdout + o.stderr) and "test_heldout" not in (o.stdout + o.stderr)
print("ALL PASS")
