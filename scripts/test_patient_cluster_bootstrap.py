"""Test patient_cluster_bootstrap.py tren BAN SAO synthetic tam (khong dong vao data_synth).

Dat MELD_DATA_DIR = thu muc tam TRUOC khi import. Split synthetic duoc them cot subject_id trong thu muc tam
(data_synth goc khong co cot nay). Kich ban biet truoc:
  - 22 note held-out: 6 benh nhan x 3 note (18 note) + 4 benh nhan x 1 note (4 note)
    -> 10 benh nhan, 6 benh nhan > 1 note.
  - model mA: du doan = GT (ITS = 100%).
  - model mB: 18 note cua 6 benh nhan co nhieu hon bi thieu INR -> khong tinh duoc MELD -> sai. Ky vong ITS tinh tay.
  - model mC: khong co file -> bo qua.
Kiem:
  1. ham dem/bootstrap: uoc luong = sum(tu so)/sum(mau so); tai lap duoc voi cung seed;
     1 note/benh nhan -> CI theo note == CI theo benh nhan (chinh xac); gom 3 note/benh nhan co tuong quan
     -> CI theo benh nhan RONG HON.
  2. integration: so benh nhan = 10, >1 note = 6, N_note = 22; ITS mA = 100%; ITS mB khop ky vong tinh tay;
     BO QUA mC; stdout khong co note_id / subject_id synth.
  3. G6: chan held-out khi thieu --allow-heldout.
Chay: python3 scripts/test_patient_cluster_bootstrap.py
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

import patient_cluster_bootstrap as PB  # noqa: E402
import eval_v5 as E  # noqa: E402
import score_impact_v5 as S  # noqa: E402

ID_RE = re.compile(r"[0-9]{8}-DS-")
B, SEED = 300, 20261107

# ---- 1. ham thuan tuy ----------------------------------------------------------------------------------------------
codes, K = PB.cluster_codes(["a", "a", "b", "c", "b"])
assert list(codes) == [0, 0, 1, 2, 1] and K == 3, (codes, K)

num = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], float)
den = np.ones(10)
d1 = PB.dual_summary("t", num, den, np.arange(10), 10, B, SEED)
assert abs(d1["est"] - 0.6) < 1e-12
d1b = PB.dual_summary("t", num, den, np.arange(10), 10, B, SEED)
assert d1["ci_note"] == d1b["ci_note"], "phai tai lap duoc voi cung seed"

# 1 note / benh nhan: CI theo benh nhan phai TRUNG KHOP CI theo note (cung thu tu cum)
rng = np.random.default_rng(7)
n = 40
numr = rng.integers(0, 2, n).astype(float)
denr = np.ones(n)
dd = PB.dual_summary("one-note-per-patient", numr, denr, np.arange(n), n, B, SEED)
assert dd["ci_note"] == dd["ci_pat"] and abs(dd["ratio"] - 1.0) < 1e-12, dd

# 20 benh nhan x 3 note, ket qua dong nhat trong tung benh nhan (tuong quan cao) -> CI theo BN rong hon
nb, per = 20, 3
subj = np.repeat(np.arange(nb), per)
outcome = np.repeat((np.arange(nb) < 10).astype(float), per)  # 10 BN =1, 10 BN =0
num_c = outcome * 3.0
den_c = np.full(nb * per, 3.0)
cc, Kc = PB.cluster_codes(subj)
clus = PB.dual_summary("clustered", num_c, den_c, cc, Kc, 2000, SEED)
# ly thuyet: sd_BN/sd_note = sqrt(60/20) ~ 1.73; nguong 1.3 chua nhieu bootstrap (20 cum)
assert clus["w_pat"] > clus["w_note"] * 1.3, (clus["w_pat"], clus["w_note"])
assert abs(clus["est"] - 0.5) < 1e-12
print(f"1. ham bootstrap: uoc luong/tai lap OK; 1 note/BN CI trung khop; "
      f"CI BN/note khi tuong quan cao = {clus['ratio']:.2f} (> 1.3) OK")

# ---- 2. integration -------------------------------------------------------------------------------------------------
cohort = pd.read_csv(TMP / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(TMP / "mimic_cohort_split_500.csv", dtype={"note_id": str})
held = split.loc[split["dataset_split"] == "test_heldout", "note_id"].tolist()
dev = split.loc[split["dataset_split"] == "dev", "note_id"].tolist()
assert len(held) == 22 and len(dev) == 8
subj_of = {}
for i, nid in enumerate(held):
    subj_of[nid] = f"P{i // 3:02d}" if i < 18 else f"Q{i:02d}"  # 6 BN x 3 note, 4 BN x 1 note
for j, nid in enumerate(dev):
    subj_of[nid] = f"D{j:02d}"
split["subject_id"] = split["note_id"].map(subj_of)
split["gender"] = "F"  # S.load can cot gender (file that co san)
split.to_csv(TMP / "mimic_cohort_split_500.csv", index=False)  # chi them cot subject_id trong thu muc tam
synth_subjects = sorted(set(subj_of.values()))
n_pat_heldout = len({subj_of[x] for x in held})
n_multi = int(pd.Series([subj_of[x] for x in held]).value_counts().gt(1).sum())
assert n_pat_heldout == 10 and n_multi == 6, (n_pat_heldout, n_multi)

ch = cohort[cohort["note_id"].isin(set(held))].reset_index(drop=True)
vars8 = E.ALL_VARS
gt = ch[vars8].apply(pd.to_numeric, errors="coerce")
pred_cols = {f"{v}_pred": gt[v].to_numpy() for v in vars8}
base = pd.DataFrame({"note_id": ch["note_id"], **pred_cols, "error": "", "model": "x"})
mA = base.copy()
mA["model"] = "mA"
mA.to_csv(TMP / "v5_mA_test_heldout_ctx16384.csv", index=False)
mB = base.copy()
mB["model"] = "mB"
grp = ch["note_id"].map(subj_of).str.match(r"^P\d\d$").to_numpy()  # 18 note cua 6 BN nhieu note
mB.loc[grp, "inr_pred"] = np.nan  # thieu INR -> MELD khong tinh duoc -> sai
mB.to_csv(TMP / "v5_mB_test_heldout_ctx16384.csv", index=False)

# ky vong ITS tinh tay: tap oracle tinh duoc (GT lam du doan) va nhom bi thieu INR
ref = S.load("test_heldout", True).copy()  # cung cach nap nhu script that (co is_female)
assert list(ref["note_id"]) == list(ch["note_id"])
for v in vars8:
    ref[f"{v}_pred"] = pd.to_numeric(ref[v], errors="coerce").to_numpy()
ref["error"], ref["model"] = "", "ref"
sc = S.scores(ref)
oracle_ok = sc["meld_oracle"].notna().to_numpy()
assert int(oracle_ok.sum()) == 22, "ky vong: 22 note co oracle (mau du lon de doc 4/22)"
exp_mA = 1.0
exp_mB = float((oracle_ok & ~grp).sum() / oracle_ok.sum())


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args)
    return out, buf.getvalue()


out_r, text = quiet(PB.main, ["--allow-heldout", "--models", "mA", "mB", "mC", "--B", "300"])
assert f"so benh nhan={n_pat_heldout}" in text and "benh nhan >1 note=6" in text and "N_note=22" in text, text
assert "ITS MELD pure mA" in text and f"{100 * exp_mA:.1f}%" in text, text
line_b = [ln for ln in text.splitlines() if "ITS MELD pure mB" in ln][0]
assert f"uoc luong={100 * exp_mB:.1f}%" in line_b, (line_b, exp_mB)
assert "BO QUA" in text and "1 model" in text
assert "GROUNDED gop" in text and "CI theo BN" in text
assert not ID_RE.search(text), "stdout co note_id"
assert not any(re.search(rf"\b{re.escape(s)}\b", text) for s in synth_subjects), "stdout co subject_id"
assert not any(x in text for x in held + dev), "stdout co note_id synth"
print(f"2. integration: BN={n_pat_heldout}, BN>1 note={n_multi}, ITS mA=100%, ITS mB={100 * exp_mB:.1f}% (khop tay), "
      "mC bo qua; stdout khong co id OK")

# ---- 3. G6 ----------------------------------------------------------------------------------------------------------
blocked = False
try:
    quiet(PB.main, [])
except SystemExit:
    blocked = True
assert blocked, "patient_cluster_bootstrap phai chan test_heldout khi thieu --allow-heldout"
print("3. G6 chan held-out khi thieu co: OK")
print("ALL PASS test_patient_cluster_bootstrap")
