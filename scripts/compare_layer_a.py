#!/usr/bin/env python3
"""So sanh Layer A dung lai voi GT hien co cua cohort. CHI IN SO TONG HOP (khong in note_id, note_text, gia tri tung ca).

Doc (chi cac cot can thiet, KHONG bao gio doc note_text):
  mimic_cohort_500.csv        : note_id + 8 bien GT (creatinine, bilirubin, sodium, inr, albumin, alt, ast, platelet)
  mimic_cohort_split_500.csv  : note_id, subject_id, hadm_id, note_anchor_time
  layer_a_anchors.csv         : tu make_layer_a_sql.py (1_anchors.sql), nguoi dung tai ve
  layer_a_rebuild.csv         : tu make_layer_a_sql.py (2_labs.sql), dang dai (note_id, anchor_type, var, v_*)

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/compare_layer_a.py
Mac dinh: data_synth/ (thu muc nay khong co layer_a_*.csv nen script se bao thieu file, exit 1).
"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "alt", "ast", "platelet"]
ANCHOR_TYPES = ["charttime", "storetime", "dischtime"]
WINDOWS = ["6h", "12h", "24h", "48h", "any"]
CATS = ("exact", "both_missing", "rb_missing_only", "gt_missing_only", "diff")
TOL = 1e-6
BIN_EDGES = (0.1, 1.0)
BIN_LABELS = ("<=0.1", "(0.1,1]", ">1")

# Nguong verdict: tinh tren ty le khop CHI o cap co it nhat mot gia tri (khong thoi phong boi o hai ben cung thieu)
NGUONG_TAI_LAP = 0.98
NGUONG_KHOP_MOT_PHAN = 0.80

FILE_COHORT = "mimic_cohort_500.csv"
FILE_SPLIT = "mimic_cohort_split_500.csv"
FILE_ANCHORS = "layer_a_anchors.csv"
FILE_REBUILD = "layer_a_rebuild.csv"

REQUIRED = {
    FILE_COHORT: ["note_id"] + VARS,
    FILE_SPLIT: ["note_id", "subject_id", "hadm_id", "note_anchor_time"],
    FILE_ANCHORS: ["note_id", "subject_id", "hadm_id"] + ANCHOR_TYPES,
    FILE_REBUILD: ["note_id", "anchor_type", "var"] + [f"v_{w}" for w in WINDOWS],
}
ID_COLS = {"note_id", "subject_id", "hadm_id", "anchor_type", "var", "note_anchor_time", *ANCHOR_TYPES}


class InputError(Exception):
    pass


# ---------------------------------------------------------------- doc du lieu
def _header(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f), [])


def check_inputs(data_dir):
    """Tra ve danh sach van de (ten file / ten cot). Chi doc dong tieu de, khong doc du lieu."""
    problems = []
    for fname, cols in REQUIRED.items():
        path = data_dir / fname
        if not path.is_file():
            problems.append(f"thieu file: {fname}")
            continue
        have = _header(path)
        missing = [c for c in cols if c not in have]
        if missing:
            problems.append(f"{fname} thieu cot: {', '.join(missing)}")
    return problems


def _read(data_dir, fname):
    cols = REQUIRED[fname]
    dtype = {c: str for c in cols if c in ID_COLS}
    return pd.read_csv(data_dir / fname, usecols=cols, dtype=dtype, encoding="utf-8-sig")


def _norm(s, dot0=False):
    out = s.astype(object).map(lambda x: x if pd.isna(x) else str(x).strip())
    if dot0:
        out = out.map(lambda x: x if pd.isna(x) else re.sub(r"\.0$", "", x))
    return out


def _dedup(df, keys, label):
    dup = int(df.duplicated(subset=keys, keep="first").sum())
    if dup:
        print(f"  canh bao: {label} co {dup} dong trung khoa {keys}; giu dong dau tien")
    return df.drop_duplicates(subset=keys, keep="first")


def load(data_dir):
    gt = _read(data_dir, FILE_COHORT)
    for v in VARS:
        if not pd.api.types.is_numeric_dtype(gt[v]):
            raise InputError(f"{FILE_COHORT}: cot {v} khong phai so")
    gt["note_id"] = _norm(gt["note_id"])
    gt = _dedup(gt, ["note_id"], FILE_COHORT)

    split = _read(data_dir, FILE_SPLIT)
    split["note_id"] = _norm(split["note_id"])
    split["subject_id"] = _norm(split["subject_id"], dot0=True)
    split["hadm_id"] = _norm(split["hadm_id"], dot0=True)
    split = _dedup(split, ["note_id"], FILE_SPLIT)

    anchors = _read(data_dir, FILE_ANCHORS)
    anchors["note_id"] = _norm(anchors["note_id"])
    anchors["subject_id"] = _norm(anchors["subject_id"], dot0=True)
    anchors["hadm_id"] = _norm(anchors["hadm_id"], dot0=True)
    anchors = _dedup(anchors, ["note_id"], FILE_ANCHORS)

    rb = _read(data_dir, FILE_REBUILD)
    for c in [f"v_{w}" for w in WINDOWS]:
        if not pd.api.types.is_numeric_dtype(rb[c]):
            raise InputError(f"{FILE_REBUILD}: cot {c} khong phai so")
    rb["note_id"] = _norm(rb["note_id"])
    rb["anchor_type"] = _norm(rb["anchor_type"])
    rb["var"] = _norm(rb["var"])
    rb = rb[rb["anchor_type"].isin(ANCHOR_TYPES) & rb["var"].isin(VARS)]
    rb = _dedup(rb, ["note_id", "anchor_type", "var"], FILE_REBUILD)

    gt_long = gt.melt(id_vars="note_id", value_vars=VARS, var_name="var", value_name="gt")
    gt_ids, rb_ids = set(gt["note_id"]), set(rb["note_id"])
    return {
        "gt_long": gt_long, "split": split, "anchors": anchors, "rb": rb,
        "n_gt": len(gt), "n_split": len(split), "n_anchor": len(anchors), "n_rb": len(rb_ids),
        "rb_not_gt": len(rb_ids - gt_ids), "gt_not_rb": len(gt_ids - rb_ids),
    }


# ---------------------------------------------------------------- 1. khop moc
def _to_dt(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="ISO8601")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")


def anchor_stats(split, anchors):
    sp = split.rename(columns={"subject_id": "subj_s", "hadm_id": "hadm_s", "note_anchor_time": "anchor_s"})
    an = anchors.rename(columns={"subject_id": "subj_a", "hadm_id": "hadm_a"})
    m = sp.merge(an, on="note_id", how="inner")
    s_dt = _to_dt(m["anchor_s"])
    out = {
        "n": len(m),
        "no_anchor_row": len(sp) - len(m),
        "parse_fail_note": int((m["anchor_s"].notna() & s_dt.isna()).sum()),
        "subj": int((m["subj_s"].notna() & m["subj_a"].notna() & (m["subj_s"] == m["subj_a"])).sum()),
        "hadm": int((m["hadm_s"].notna() & m["hadm_a"].notna() & (m["hadm_s"] == m["hadm_a"])).sum()),
        "anchor": {},
    }
    for at in ANCHOR_TYPES:
        a_dt = _to_dt(m[at])
        ok = s_dt.notna() & a_dt.notna()
        out["anchor"][at] = {
            "exact": int((ok & (s_dt == a_dt)).sum()),
            "same_day": int((ok & (s_dt.dt.normalize() == a_dt.dt.normalize())).sum()),
            "parse_fail": int((m[at].notna() & a_dt.isna()).sum()),
        }
    return out


# ---------------------------------------------------------------- 2. khop gia tri
def _merged(gt_long, rb, at, w):
    col = f"v_{w}"
    r = rb.loc[rb["anchor_type"] == at, ["note_id", "var", col]].rename(columns={col: "rb"})
    m = gt_long.merge(r, on=["note_id", "var"], how="left")
    m["rb"] = m["rb"].astype(float)
    return m


def _classify(m):
    a, b = m["gt"], m["rb"]
    pa, pb = a.notna(), b.notna()
    close = pa & pb & ((a - b).abs() <= TOL)
    cat = np.select([close, pa & pb, ~pa & ~pb, pa & ~pb],
                    ["exact", "diff", "both_missing", "rb_missing_only"],
                    default="gt_missing_only")
    return m.assign(cat=cat)


def _counts(mc):
    cnt = mc.groupby(["var", "cat"]).size().unstack(fill_value=0)
    per = {}
    for v in VARS:
        per[v] = {c: int(cnt.loc[v, c]) if (v in cnt.index and c in cnt.columns) else 0 for c in CATS}
    return per


def value_table(gt_long, rb):
    table = {}
    for at in ANCHOR_TYPES:
        for w in WINDOWS:
            mc = _classify(_merged(gt_long, rb, at, w))
            per = _counts(mc)
            tot = {c: sum(per[v][c] for v in VARS) for c in CATS}
            n = sum(tot.values())
            ok = tot["exact"] + tot["both_missing"]
            co_gia_tri = n - tot["both_missing"]
            table[(at, w)] = {
                "per_var": per, "tot": tot, "n": n, "ok": ok,
                "khop": ok / n if n else float("nan"),
                "khop_co_gia_tri": tot["exact"] / co_gia_tri if co_gia_tri else float("nan"),
            }
    return table


def disagreement_bins(gt_long, rb, at, w):
    mc = _classify(_merged(gt_long, rb, at, w))
    d = mc.loc[mc["cat"] == "diff"]
    dif = (d["gt"] - d["rb"]).abs()
    out = {}
    for v in VARS:
        x = dif[d["var"] == v]
        out[v] = {
            BIN_LABELS[0]: int((x <= BIN_EDGES[0]).sum()),
            BIN_LABELS[1]: int(((x > BIN_EDGES[0]) & (x <= BIN_EDGES[1])).sum()),
            BIN_LABELS[2]: int((x > BIN_EDGES[1]).sum()),
        }
    return out


# ---------------------------------------------------------------- 3-4. ket luan
def verdict_label(p):
    if p >= NGUONG_TAI_LAP:
        return f"TAI LAP DUOC (>={round(NGUONG_TAI_LAP * 100)}% khop)"
    if p >= NGUONG_KHOP_MOT_PHAN:
        return "KHOP MOT PHAN"
    return f"KHONG KHOP (<{round(NGUONG_KHOP_MOT_PHAN * 100)}%)"


def analyze(data):
    table = value_table(data["gt_long"], data["rb"])
    best = max(table, key=lambda k: table[k]["ok"])
    n_tie = sum(1 for k in table if table[k]["ok"] == table[best]["ok"])
    return {
        "anchor": anchor_stats(data["split"], data["anchors"]),
        "table": table,
        "best": best,
        "n_tie": n_tie,
        "bins": disagreement_bins(data["gt_long"], data["rb"], *best),
        "verdict": verdict_label(table[best]["khop_co_gia_tri"]),  # khong tinh o hai ben cung thieu
    }


# ---------------------------------------------------------------- in
def _pct(x):
    return "nan" if x != x else f"{100 * x:.1f}%"


def report(data, res):
    print(f"note: cohort {data['n_gt']} | split {data['n_split']} | anchors {data['n_anchor']} | "
          f"rebuild {data['n_rb']}; rebuild ngoai cohort: {data['rb_not_gt']}; cohort khong co trong rebuild: {data['gt_not_rb']}")

    a = res["anchor"]
    print(f"\n[1] Khop moc (N = {a['n']} note co trong split va anchors; split khong co dong anchors: {a['no_anchor_row']})")
    print(f"  subject_id khop: {a['subj']}/{a['n']} | hadm_id khop: {a['hadm']}/{a['n']}")
    print(f"  note_anchor_time khong parse duoc: {a['parse_fail_note']}")
    for at in ANCHOR_TYPES:
        s = a["anchor"][at]
        print(f"  {at:<10}: trung chinh xac {s['exact']}/{a['n']} | cung ngay {s['same_day']}/{a['n']} "
              f"| khong parse duoc: {s['parse_fail']}")

    tot_n = res["table"][res["best"]]["n"]
    print(f"\n[2] Khop gia tri (N = {tot_n} cap note x bien moi to hop; khop = trung (|a-b|<=1e-6) + ca hai thieu)")
    print(f"  {'anchor':<10} {'cua_so':<6} {'bien':<11} {'khop':>6} {'ca_thieu':>8} {'rb_thieu':>8} "
          f"{'gt_thieu':>8} {'lech':>6} {'%khop':>7}")
    for (at, w), t in res["table"].items():
        rows = [(v, t["per_var"][v]) for v in VARS] + [("TONG", t["tot"])]
        for v, c in rows:
            n = sum(c.values())
            pct = (c["exact"] + c["both_missing"]) / n if n else float("nan")
            print(f"  {at:<10} {w:<6} {v:<11} {c['exact']:>6} {c['both_missing']:>8} {c['rb_missing_only']:>8} "
                  f"{c['gt_missing_only']:>8} {c['diff']:>6} {_pct(pct):>7}")

    best_at, best_w = res["best"]
    t = res["table"][res["best"]]
    print(f"\n[2b] To hop tot nhat: anchor={best_at}, cua_so={best_w}, khop {_pct(t['khop'])} "
          f"(so to hop cung diem: {res['n_tie']})")
    print(f"  khop chi tren cap co gia tri (bo ca hai thieu): {_pct(t['khop_co_gia_tri'])}")
    for v in VARS:
        c = t["per_var"][v]
        n = sum(c.values())
        print(f"  {v:<11} khop {_pct((c['exact'] + c['both_missing']) / n if n else float('nan')):>7} "
              f"(lech {c['diff']})")

    print(f"\n[3] Phan bo |lech| trong cap 'ca hai co gia tri nhung khac nhau' (to hop tot nhat)")
    print(f"  {'bien':<11} {BIN_LABELS[0]:>7} {BIN_LABELS[1]:>8} {BIN_LABELS[2]:>6}")
    for v in VARS:
        b = res["bins"][v]
        print(f"  {v:<11} {b[BIN_LABELS[0]]:>7} {b[BIN_LABELS[1]]:>8} {b[BIN_LABELS[2]]:>6}")

    print(f"\n[4] KET LUAN: {res['verdict']} (to hop {best_at}/{best_w}, khop tren cap co gia tri {_pct(t['khop_co_gia_tri'])}; ca o hai ben thieu: {_pct(t['khop'])})")


def main():
    problems = check_inputs(DATA_DIR)
    if problems:
        print("Chua so sanh duoc. Thieu du lieu:")
        for p in problems:
            print(f"  - {p}")
        print("Hay chay make_layer_a_sql.py, dan 3 truy van vao BigQuery, roi tai layer_a_anchors.csv va "
              "layer_a_rebuild.csv ve thu muc du lieu.")
        return 1
    try:
        data = load(DATA_DIR)
    except InputError as e:
        print(f"Loi du lieu: {e}")
        return 1
    res = analyze(data)
    report(data, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
