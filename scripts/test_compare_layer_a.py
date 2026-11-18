#!/usr/bin/env python3
"""Test compare_layer_a.py tren du lieu synthetic (data_synth/ + thu muc tam). Khong dong toi du lieu that.

Chay: nice -n 19 python3 scripts/test_compare_layer_a.py
"""
import contextlib
import importlib.util
import io
import os
import re
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parent.parent
S = WS / "scripts"
os.environ.pop("MELD_DATA_DIR", None)

spec = importlib.util.spec_from_file_location("compare_layer_a", S / "compare_layer_a.py")
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)
VARS = cmp.VARS
REAL_READ = pd.read_csv
BEST = ("dischtime", "24h")


BLANK_I, BLANK_V = 3, "albumin"  # data_synth khong co o trong; planted tao 1 o GT trong (chi trong ban copy tam)


def make_fixture(tmp: Path, planted: bool):
    """Tao 4 file trong tmp. planted=True: (dischtime, 24h) co 3 lech + 2 rb thieu + 1 gt thieu; cac to hop khac lech het."""
    src = WS / "data_synth" / "mimic_cohort_500.csv"
    if planted:
        # ban copy tam: chi giu note_id + 8 bien (+ placeholder note_text), blank 1 o GT
        g0 = REAL_READ(src, usecols=["note_id"] + VARS, dtype={"note_id": str})
        g0.loc[BLANK_I, BLANK_V] = np.nan
        g0["note_text"] = [f"SYNTH_CASE_{i}" for i in range(len(g0))]
        g0.to_csv(tmp / "mimic_cohort_500.csv", index=False)
    else:
        shutil.copy(src, tmp / "mimic_cohort_500.csv")
    gt = REAL_READ(tmp / "mimic_cohort_500.csv", usecols=["note_id"] + VARS, dtype={"note_id": str})
    ids = gt["note_id"].tolist()
    n = len(ids)
    assert n >= 12, n
    gtm = {v: gt[v].to_numpy(dtype=float) for v in VARS}

    base = datetime(2180, 3, 1)
    dts = [base + timedelta(days=i, hours=8 + i % 6, minutes=(7 * i) % 60) for i in range(n)]
    anchor_s = [d.strftime("%Y-%m-%d %H:%M:%S") for d in dts]
    subj = [10000000 + i for i in range(n)]
    hadm = [20000000 + i for i in range(n)]

    # split: co note_text (placeholder, khong copy text that) de kiem tra usecols
    pd.DataFrame({
        "note_id": ids, "subject_id": subj, "hadm_id": hadm, "note_anchor_time": anchor_s,
        "gender": ["F" if i % 2 else "M" for i in range(n)], "dataset_split": "test",
        "note_text": [f"SYNTH_TEXT_{i}" for i in range(n)],
    }).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)

    # anchors: dischtime = note_anchor_time (nua co 'T'); charttime date-only; storetime = +3h (cung ngay)
    # planted: 1 lech subject_id (note 5), 2 lech hadm_id (note 7, 8)
    sub_a, hadm_a = list(subj), list(hadm)
    sub_a[5] += 1
    hadm_a[7] += 1
    hadm_a[8] += 1
    pd.DataFrame({
        "note_id": ids, "subject_id": sub_a, "hadm_id": hadm_a,
        "charttime": [d.strftime("%Y-%m-%d") for d in dts],
        "storetime": [(d + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S") for d in dts],
        "admittime": [(d - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S") for d in dts],
        "dischtime": [s.replace(" ", "T") if i % 2 else s for i, s in enumerate(anchor_s)],
    }).to_csv(tmp / "layer_a_anchors.csv", index=False)

    # ke hoach lech cho (dischtime, 24h)
    present = [(i, v) for i in range(n) for v in VARS if not np.isnan(gtm[v][i])]
    missing = [(i, v) for i in range(n) for v in VARS if np.isnan(gtm[v][i])]
    info = {"ids": ids, "n": n, "gtm": gtm, "planted": planted, "diff_cells": [], "deltas": [],
            "rb_miss_cells": [], "gt_miss_cell": None, "override": {}}
    if planted:
        assert missing == [(BLANK_I, BLANK_V)], missing
        assert len(present) >= 5, len(present)
        info["diff_cells"] = present[:3]
        info["deltas"] = [0.05, -0.5, 7.0]
        info["rb_miss_cells"] = present[3:5]
        info["gt_miss_cell"] = (BLANK_I, BLANK_V)
        for (i, v), d in zip(info["diff_cells"], info["deltas"]):
            info["override"][(i, v)] = gtm[v][i] + d
        for (i, v) in info["rb_miss_cells"]:
            info["override"][(i, v)] = np.nan
        i, v = info["gt_miss_cell"]
        info["override"][(i, v)] = 1.0

    rows = []
    for at in cmp.ANCHOR_TYPES:
        for i, nid in enumerate(ids):
            for v in VARS:
                g = gtm[v][i]
                rec = {"note_id": nid, "anchor_type": at, "var": v}
                for w in cmp.WINDOWS:
                    if at == "dischtime" and w == "24h":
                        x = info["override"].get((i, v), g)
                    else:
                        x = g + 100.0 if not np.isnan(g) else np.nan  # lech ro rang
                    rec[f"v_{w}"] = x
                rec["gap_any_h"] = 1.0 if not np.isnan(rec["v_any"]) else np.nan
                rows.append(rec)
    pd.DataFrame(rows, columns=["note_id", "anchor_type", "var", "v_any", "gap_any_h",
                                "v_6h", "v_12h", "v_24h", "v_48h"]).to_csv(tmp / "layer_a_rebuild.csv", index=False)
    return info


def expected_best(info):
    """Tinh tay: moi cap (note, bien) co 1 trong 8 bien; lech/thieu duoc dat co chu y."""
    n, gtm = info["n"], info["gtm"]
    exp_var = {}
    for v in VARS:
        pv = int((~np.isnan(gtm[v])).sum())
        mv = n - pv
        dv = sum(1 for (_, u) in info["diff_cells"] if u == v) if info["planted"] else 0
        rv = sum(1 for (_, u) in info["rb_miss_cells"] if u == v) if info["planted"] else 0
        gv = 1 if (info["planted"] and info["gt_miss_cell"][1] == v) else 0
        exp_var[v] = {"exact": pv - dv - rv, "both_missing": mv - gv, "rb_missing_only": rv,
                      "gt_missing_only": gv, "diff": dv}
    tot = {c: sum(exp_var[v][c] for v in VARS) for c in cmp.CATS}
    return exp_var, tot


def expected_bins(info):
    out = {v: {b: 0 for b in cmp.BIN_LABELS} for v in VARS}
    for (_, v), d in zip(info["diff_cells"], info["deltas"]):
        a = abs(d)
        label = cmp.BIN_LABELS[0] if a <= 0.1 else (cmp.BIN_LABELS[1] if a <= 1 else cmp.BIN_LABELS[2])
        out[v][label] += 1
    return out


def spy_install(log):
    def spy(*args, **kwargs):
        path = args[0] if args else kwargs.get("filepath_or_buffer")
        uc = kwargs.get("usecols")
        assert uc is not None, f"read_csv khong co usecols: {Path(str(path)).name}"
        assert "note_text" not in uc, f"read_csv doc note_text: {Path(str(path)).name}"
        log.append(Path(str(path)).name)
        return REAL_READ(*args, **kwargs)
    pd.read_csv = spy


def run_main(data_dir):
    cmp.DATA_DIR = data_dir
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cmp.main()
    return rc, buf.getvalue()


def check_counts(res, info):
    exp_var, exp_tot = expected_best(info)
    n = info["n"]
    N = n * len(VARS)
    assert res["best"] == BEST, res["best"]
    assert res["n_tie"] == 1, res["n_tie"]
    t = res["table"][BEST]
    assert t["n"] == N, (t["n"], N)
    assert t["tot"] == exp_tot, (t["tot"], exp_tot)
    for v in VARS:
        assert t["per_var"][v] == exp_var[v], (v, t["per_var"][v], exp_var[v])
    pooled = (exp_tot["exact"] + exp_tot["both_missing"]) / N
    assert abs(t["khop"] - pooled) < 1e-12
    if info["planted"]:
        assert exp_tot["diff"] == 3 and exp_tot["rb_missing_only"] == 2 and exp_tot["gt_missing_only"] == 1
        assert abs(t["khop"] - (1 - 6 / N)) < 1e-12
    else:
        assert abs(t["khop"] - 1.0) < 1e-12
    # to hop khac: charttime/any -> moi cap co gia tri deu lech, ca hai thieu giu nguyen
    M = N - sum(int((~np.isnan(info["gtm"][v])).sum()) for v in VARS)
    P = N - M
    o = res["table"][("charttime", "any")]
    assert o["tot"] == {"exact": 0, "both_missing": M, "rb_missing_only": 0, "gt_missing_only": 0,
                        "diff": P}, o["tot"]
    assert res["table"][("dischtime", "6h")]["tot"]["exact"] == 0
    assert res["bins"] == (expected_bins(info) if info["planted"] else
                           {v: {b: 0 for b in cmp.BIN_LABELS} for v in VARS}), res["bins"]
    return pooled


def main_tests():
    root = Path(tempfile.mkdtemp())
    try:
        # ---- 1. thieu file: thu muc rong + data_synth (khong co layer_a_*) ----
        empty = root / "empty"
        empty.mkdir()
        rc, out = run_main(empty)
        assert rc == 1 and "layer_a_anchors.csv" in out and "layer_a_rebuild.csv" in out, out
        rc, out = run_main(WS / "data_synth")
        assert rc == 1 and "layer_a_anchors.csv" in out and "thieu cot" in out, out
        print("missing-input branch OK")

        # ---- 2. planted: lech co chu dich ----
        d1 = root / "planted"
        d1.mkdir()
        info = make_fixture(d1, planted=True)
        log = []
        real = pd.read_csv
        spy_install(log)
        try:
            rc, out = run_main(d1)
            data = cmp.load(d1)
        finally:
            pd.read_csv = real
        assert rc == 0, out
        assert set(log) == {cmp.FILE_COHORT, cmp.FILE_SPLIT, cmp.FILE_ANCHORS, cmp.FILE_REBUILD}, log
        res = cmp.analyze(data)
        pooled = check_counts(res, info)
        assert res["verdict"] == "KHOP MOT PHAN", res["verdict"]
        assert "KET LUAN: KHOP MOT PHAN" in out, out
        assert "[2b] To hop tot nhat: anchor=dischtime, cua_so=24h" in out, out
        a = res["anchor"]
        assert a["n"] == info["n"] and a["subj"] == a["n"] - 1 and a["hadm"] == a["n"] - 2, a
        assert a["anchor"]["charttime"]["exact"] == 0 and a["anchor"]["charttime"]["same_day"] == a["n"]
        assert a["anchor"]["storetime"]["exact"] == 0 and a["anchor"]["storetime"]["same_day"] == a["n"]
        assert a["anchor"]["dischtime"]["exact"] == a["n"] and a["anchor"]["dischtime"]["same_day"] == a["n"]
        assert all(a["anchor"][t]["parse_fail"] == 0 for t in cmp.ANCHOR_TYPES) and a["parse_fail_note"] == 0
        # khong lo note_id / subject / hadm trong stdout
        forbidden = info["ids"] + [str(10000000 + i) for i in range(info["n"])] + \
            [str(20000000 + i) for i in range(info["n"])]
        for tok in forbidden:
            assert not re.search(rf"(?<![0-9A-Za-z_-]){re.escape(tok)}(?![0-9A-Za-z_-])", out), "LEAK"
        print("planted OK: pooled =", round(pooled * 100, 2), "%")

        # ---- 3. perfect: khong lech -> TAI LAP DUOC ----
        d2 = root / "perfect"
        d2.mkdir()
        info2 = make_fixture(d2, planted=False)
        rc, out = run_main(d2)
        assert rc == 0, out
        res2 = cmp.analyze(cmp.load(d2))
        check_counts(res2, info2)
        assert res2["verdict"] == "TAI LAP DUOC (>=98% khop)", res2["verdict"]
        assert "KET LUAN: TAI LAP DUOC (>=98% khop)" in out, out
        print("perfect OK")

        # ---- 4. nguong verdict ----
        assert cmp.verdict_label(0.98) == "TAI LAP DUOC (>=98% khop)"
        assert cmp.verdict_label(0.9799) == "KHOP MOT PHAN"
        assert cmp.verdict_label(0.80) == "KHOP MOT PHAN"
        assert cmp.verdict_label(0.7999) == "KHONG KHOP (<80%)"
        print("verdict thresholds OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main_tests()
    print("PASS")
