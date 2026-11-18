#!/usr/bin/env python3
"""Test replication_diff_fresh.py tren DU LIEU GIA (data_synth/ chep vao thu muc tam). Chay: python3 scripts/test_replication_diff_fresh.py
Kiem: (1) so dem theo note khop dung script dong bang (note_structured_discrepancy_v5 ALL tight, tier_confusion ITS_acc);
(2) hai thu muc giong het -> hieu diem = 0; R3/R4 DAT, R2 KHONG DAT vi n=22 (CI rong hon bien); (3) bo INR o 'moi' -> R3 giam, R4 khong doi;
(4) cung thu muc -> DUNG; (5) stdout khong co id; (6) ham newcombe khop gia tri tinh tay.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parent.parent
S = WS / "scripts"
sys.path.insert(0, str(S))
import replication_diff_fresh as R  # noqa: E402

VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
ENV_KEY = "MELD_" + "DATA_DIR"


def make_dir(root: Path, name: str, drop_inr=False) -> Path:
    d = root / name
    d.mkdir()
    shutil.copy(WS / "data_synth/mimic_cohort_500.csv", d)
    sp = pd.read_csv(WS / "data_synth/mimic_cohort_split_500.csv")
    sp["gender"] = ["F", "M"] * (len(sp) // 2) + ["F"] * (len(sp) % 2)
    sp.to_csv(d / "mimic_cohort_split_500.csv", index=False)
    co = pd.read_csv(d / "mimic_cohort_500.csv", dtype={"note_id": str})
    ids = sp.loc[sp["dataset_split"] == "test_heldout", "note_id"].astype(str)
    g = co[co["note_id"].isin(ids)].reset_index(drop=True)
    v5 = pd.DataFrame({"note_id": g["note_id"], "model": "m", "error": ""})
    for v in VARS:
        v5[f"{v}_pred"] = g[v]
    if drop_inr:
        v5["inr_pred"] = np.nan
    for m in R.MODELS5:
        v5.to_csv(d / f"v5_{m.replace(':', '_')}_test_heldout_ctx16384.csv", index=False)
    return d


def run(args, env=None):
    p = subprocess.run([sys.executable, "-W", "ignore", *args], capture_output=True, text=True,
                       env=env or dict(os.environ), cwd=WS)
    return p


def main():
    fails = []

    def chk(name, cond):
        print(("PASS  " if cond else "FAIL  ") + name)
        if not cond:
            fails.append(name)

    d, lo, hi = R.newcombe(81, 480, 61, 480)
    chk("newcombe 81/480 vs 61/480 = +4.2 [-0.3, +8.7]", (round(100 * d, 1), round(100 * lo, 1), round(100 * hi, 1)) == (4.2, -0.3, 8.7))

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        a = make_dir(t, "goc")
        b = make_dir(t, "moi_giong")
        c = make_dir(t, "moi_bo_inr", drop_inr=True)

        # (1) khop script dong bang tren thu muc a
        env = dict(os.environ, **{ENV_KEY: str(a)})
        ns = run([str(S / "note_structured_discrepancy_v5.py"), "--split", "test_heldout", "--allow-heldout"], env).stdout
        m_all = re.search(r"^\s+ALL\s+(\d+)\s+(\d+)\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)", ns, re.M)
        tc = run([str(S / "tier_confusion.py"), "--split", "test_heldout", "--allow-heldout", "--models", *R.MODELS5], env).stdout
        its = re.findall(r"^(qwen3:4b)\s+(\d+)\s+(\d+)\s+([\d.]+)", tc, re.M)
        out = run([str(S / "replication_diff_fresh.py"), "--orig", str(a), "--fresh", str(b), "--B", "300"])
        so = out.stdout
        chk("chay ok (giong het)", out.returncode == 0)
        if m_all:
            chk("R1 dem khop note_structured ALL tight", f"dem goc {m_all.group(2)}/{m_all.group(3)}" in so)
        else:
            chk("doc duoc dong ALL tu note_structured", False)
        if its:
            n_gt, its_acc = int(its[0][1]), float(its[0][3])
            mm = re.search(r"qwen3:4b\s+goc\s+([\d.]+)", so.split("R3 ")[1])
            chk("R3 qwen3:4b goc khop tier_confusion ITS_acc", mm is not None and abs(float(mm.group(1)) - its_acc) < 0.05)
        else:
            chk("doc duoc ITS tu tier_confusion", False)
        # (2) giong het -> hieu 0
        hs = re.findall(r"hieu\s+([+-]\d+\.\d)", so)
        chk("giong het: moi hieu = +0.0 (13 dong)", len(hs) == 13 and all(x == "+0.0" for x in hs))
        chk("giong het: R3, R4 DAT; R2 KHONG DAT vi n=22 (CI rong) -> partly", "R3: 5/5" in so and "R4: 5/5" in so
            and re.search(r"INR Newcombe.*KHONG DAT", so) is not None and '2/3 DAT -> "partly replicated"' in so)

        # (3) bo INR o 'moi' -> R3 0/5 (ITS = 0 vi MELD can INR), R4 van giong (hybrid lay INR tu GT)
        so3 = run([str(S / "replication_diff_fresh.py"), "--orig", str(a), "--fresh", str(c), "--B", "300"]).stdout
        r3 = so3.split("R3 ")[1].split("R4 ")[0]
        r4 = so3.split("R4 ")[1].split("Cau tong")[0]
        chk("bo INR: R3 moi = 0.0 ca 5 model", len(re.findall(r"moi\s+0\.0", r3)) == 5)
        chk("bo INR: R4 hieu = +0.0 ca 5 model", len(re.findall(r"hieu\s+\+0\.0", r4)) == 5 and "R3: 0/5" in so3)
        chk("bo INR: R1, R2 khong doi (grounding khong phu thuoc model)",
            re.search(r"pooled.*hieu\s+\+0\.0", so3) is not None and re.search(r"INR Newcombe.*hieu\s+\+0\.0", so3) is not None)

        # (4) cung thu muc -> DUNG
        p4 = run([str(S / "replication_diff_fresh.py"), "--orig", str(a), "--fresh", str(a)])
        chk("cung thu muc -> DUNG", p4.returncode != 0 and "cung mot thu muc" in (p4.stderr + p4.stdout))

        # (5) khong lo id (id synthetic dang 8 so-DS-so)
        ids = set(pd.read_csv(a / "mimic_cohort_500.csv", dtype={"note_id": str})["note_id"])
        allout = so + so3
        chk("stdout khong co note_id", not any(i in allout for i in ids) and not re.search(r"\d{8}-DS-\d+", allout))

    print("ALL PASS" if not fails else f"{len(fails)} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
