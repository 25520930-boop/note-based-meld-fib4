#!/usr/bin/env python3
"""PHAN RA MAT TIER (DECISIONS 2026-10-13 muc 4). KHAM PHA, MO TA, post-hoc: ghi ro trong bai.
Chi import cac file dong bang (eval_v5, eval_v5_1, run_v5_multimodel, score_impact_v5); khong sua. Chi in so dem;
khong in note_id/note/gia tri tung ca; khong ghi file.

Voi moi note co diem oracle (tier O) ma model KHONG giu tier (tier tinh duoc khac O, hoac khong tinh duoc), gan nguyen nhan
theo thu bac (cao -> thap), tu nhan taxonomy v2 (tight, tol chinh) cua cac bien dau vao KHONG phai MATCH:
  1 loi_model   : dong loi output model (ParseError, BadKeys, BadType, LengthLimit)      [ca note]
  2 faithful    : FAITHFUL_MISSING (model null va note khong co gia tri GT)
  3 omission    : OMISSION (model null du note co gia tri)
  4 stale       : GT_STALE (note ghi gia tri cu: model lay gia tri khac GT co trong note, GT khong co)
  5 temporal    : TEMPORAL_ERROR (lay nham thoi diem)
  6 khac        : EXTRACTION_ERROR, FABRICATION, hoac loi tam thoi (timeout...) (Extr/Fab/Trans)
  khong_nhan_loi: mat tier du moi dau vao deu MATCH (dung sai) - bao rieng, khong ep vao nhan nao
In 2 bang: THU BAC (moi note vao 1 nguyen nhan cao nhat) va CO MAT BAT KY (note dem o moi nguyen nhan co mat, khong loai tru).
Bien: MELD = creatinine, bilirubin, sodium, inr, albumin; FIB-4 = ast, alt, platelet. PURE la chinh; HYBRID la phu (bien duoc
thay bang oracle - INR cho MELD, platelet cho FIB-4 - khong tinh la dau vao). Mac dinh 6 model.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/decompose_tier_loss.py --split test_heldout --allow-heldout
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import eval_v5_1 as E1  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)
import score_impact_v5 as S  # noqa: E402  (dong bang, chi import)

MODELS = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b"]
ORDER = ["loi_model", "faithful", "omission", "stale", "temporal", "khac"]
LABEL_CAUSE = {"FAITHFUL_MISSING": "faithful", "OMISSION": "omission", "GT_STALE": "stale",
               "TEMPORAL_ERROR": "temporal", "EXTRACTION_ERROR": "khac", "FABRICATION": "khac"}
MODEL_ERRORS = set(R.MODEL_OUTPUT_ERRORS) | {"LengthLimit"}
SCORES = (  # ten, bien, tier, bien thay bang oracle o hybrid
    ("MELD", E.MELD_VARS, S.meld_tier, "inr"),
    ("FIB4", E.FIB4_VARS, S.fib4_tier, "platelet"),
)


def err_kind(err):
    err = "" if pd.isna(err) else str(err)
    if not err:
        return ""
    return "model" if err in MODEL_ERRORS else "other"


def causes_present(labels, kind):
    """labels: nhan taxonomy cua cac bien dau vao; kind: '', 'model', 'other' (loi tam thoi). -> set nguyen nhan co mat."""
    if kind == "model":
        return {"loi_model"}
    s = {"khac"} if kind == "other" else set()
    for lab in labels:
        if lab in LABEL_CAUSE:
            s.add(LABEL_CAUSE[lab])
    return s


def top_cause(present):
    for c in ORDER:
        if c in present:
            return c
    return "khong_nhan_loi"


def decompose(oracle_tier, cond_tier, labels_by_note, kinds, note_ids, considered):
    """-> dict tong hop cho 1 diem + 1 dieu kien."""
    n_o = lost = undef = 0
    hier, anyp = {c: 0 for c in ORDER + ["khong_nhan_loi"]}, {c: 0 for c in ORDER}
    for nid, o, t in zip(note_ids, oracle_tier, cond_tier):
        if pd.isna(o):
            continue
        n_o += 1
        if not pd.isna(t) and t == o:
            continue
        lost += 1
        undef += bool(pd.isna(t))
        present = causes_present([labels_by_note[v][nid] for v in considered], kinds[nid])
        hier[top_cause(present)] += 1
        for c in present:
            anyp[c] += 1
    return {"n_oracle": n_o, "lost": lost, "undefined": undef, "hier": hier, "any": anyp}


def fmt(res):
    n, lost = res["n_oracle"], res["lost"]
    pct = f"{100 * lost / n:.1f}%" if n else "n/a"
    return [f"ca co oracle={n}; mat tier={lost} ({pct}): khong tinh duoc={res['undefined']}, "
            f"tinh duoc nhung sai tier={lost - res['undefined']}",
            "      THU BAC : " + ", ".join(f"{k}={v}" for k, v in res["hier"].items()),
            "      CO MAT  : " + ", ".join(f"{k}={v}" for k, v in res["any"].items()) + "  (note co the dem o nhieu nguyen nhan)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--prefix", default="v5", help="v5 (mac dinh) hoac v5think (file thinking, co LengthLimit)")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    S.DATA_DIR = R.DATA_DIR
    cohort = S.load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} prefix={a.prefix} (PHAN RA MAT TIER, KHAM PHA post-hoc, MO TA; "
          f"tight, tol chinh {E.PRIMARY_TOL})")
    for m in a.models:
        f = R.DATA_DIR / f"{a.prefix}_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        ids = cohort.loc[cohort["note_id"].isin(pred["note_id"]), "note_id"].tolist()
        print(f"--- {m} | note co ket qua={len(ids)}/{len(cohort)} ---")
        labels = {}
        for var in E.ALL_VARS:
            lr = E1.label_rows(cohort, pred, var, "tight", E.PRIMARY_TOL)
            labels[var] = {nid: lab for nid, (lab, _) in zip(ids, lr)}
        kinds = {nid: err_kind(e) for nid, e in zip(pred["note_id"], pred["error"])}
        df = S.scores(cohort[cohort["note_id"].isin(ids)].merge(pred, on="note_id", how="left", suffixes=("", "_run")))
        nid = df["note_id"].tolist()
        for name, vars_, tierf, hyb_var in SCORES:
            O = df[f"{name.lower()}_oracle"].map(tierf)
            for cond, tag in (("pure", "CHINH"), ("hybrid", "PHU")):
                considered = vars_ if cond == "pure" else [v for v in vars_ if v != hyb_var]
                T = df[f"{name.lower()}_{cond}"].map(tierf)
                res = decompose(O, T, labels, kinds, nid, considered)
                head, *rest = fmt(res)
                print(f"  {name} {cond} ({tag}): {head}")
                print("\n".join(rest))


if __name__ == "__main__":
    main()
