#!/usr/bin/env python3
"""Cham output prompt v5 theo taxonomy v2 KHOA. File moi.

Ham phan loai CHEP NGUYEN VAN tu taxonomy_v2_locked.py (khong import vi file do chay code o muc module;
khong sua file dong bang). Neu file khoa doi, phai chep lai.
Stdout chi in bang tong hop (dem theo nhan). Khong in note_id, note, gia tri tung ca. Khong ghi file.

Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/eval_v5.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b
G6: --split test_heldout bi chan tru khi --allow-heldout (chi sau khi dong bang v5).
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

# ---- BAT DAU: chep nguyen van tu taxonomy_v2_locked.py (dong 15-97) ----
EPS = 1e-6
PRIMARY_TOL = 0.1
SENS_TOL = {"sodium": 1.0, "platelet": 1.0}

KEYWORDS = {
    "alt": [r"\balt\b", r"\bsgpt\b"],
    "ast": [r"\bast\b", r"\bsgot\b"],
    "platelet": [r"\bplt\b", r"\bplatelet[s]?\b", r"\bthrombocyte[s]?\b", r"\bplat\b"],
    "inr": [r"\binr\b", r"inr\s*\([^)]*\)", r"pt-inr", r"pt/inr"],
    "creatinine": [r"creatinine", r"creat\b", r"\bcr\b", r"cr-", r"cr\s*:"],
    "bilirubin": [r"bilirubin", r"bili", r"total\s+bili", r"t\s*bili", r"tbili"],
    "sodium": [r"sodium", r"\bna\b", r"na\+", r"na-", r"na\s*:"],
    "albumin": [r"albumin", r"\balb\b", r"alb-", r"alb\s*:"],
}
FIB4_VARS = ["alt", "ast", "platelet"]
MELD_VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin"]
ALL_VARS = MELD_VARS + FIB4_VARS

NUM_RE = re.compile(r"\d+\.\d+|\d+")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?")
_all_pats = sorted({p for v in KEYWORDS.values() for p in v})
OTHER_RE = re.compile("|".join(f"(?:{p})" for p in _all_pats), re.I)


def get_contexts(text, var, mode, window=100, after=40):
    t = str(text)
    out = []
    for kw in KEYWORDS[var]:
        for m in re.finditer(kw, t, flags=re.I):
            if mode == "legacy":
                out.append(t[max(0, m.start() - window): min(len(t), m.end() + window)])
            else:
                seg = TIME_RE.sub(" ", t[m.end(): m.end() + after])
                cut = OTHER_RE.search(seg)
                if cut:
                    seg = seg[: cut.start()]
                out.append(seg)
    return out


def numbers_in(ctxs):
    vals = []
    for c in ctxs:
        for s in NUM_RE.findall(c):
            v = float(s)
            if v not in vals:
                vals.append(v)
    return vals


def close(a, b, tol):
    return math.isclose(float(a), float(b), abs_tol=tol + EPS)


def classify(gt, pred, vals, tol):
    if pd.isna(gt):
        return "NO_GT"
    gt_in = any(close(gt, v, tol) for v in vals)
    if pd.isna(pred):
        return "OMISSION" if gt_in else "FAITHFUL_MISSING"
    if close(pred, gt, tol):
        return "MATCH"
    pred_in = any(close(pred, v, tol) for v in vals)
    if gt_in and pred_in:
        return "TEMPORAL_ERROR"
    if gt_in and not pred_in:
        return "EXTRACTION_ERROR"
    if not gt_in and not pred_in:
        return "FABRICATION"
    return "GT_STALE"


def ground_type(gt, ctxs, vals, tol):
    if pd.isna(gt):
        return "NO_GT"
    if any(close(gt, v, tol) for v in vals):
        return "GROUNDED"
    if not ctxs:
        return "ABSENT"
    return "STALE" if vals else "MENTION_NO_VALUE"
# ---- HET phan chep ----

# MODEL_ERROR: dong co loi (parse/schema/tam thoi) -> giu trong mau so, tinh la khong MATCH (chot truoc held-out).
LABELS = ["MATCH", "TEMPORAL_ERROR", "EXTRACTION_ERROR", "FABRICATION", "OMISSION",
          "FAITHFUL_MISSING", "GT_STALE", "NO_GT", "MODEL_ERROR"]
SHORT = {"MATCH": "Match", "TEMPORAL_ERROR": "Temp", "EXTRACTION_ERROR": "Extr", "FABRICATION": "Fab",
         "OMISSION": "Omis", "FAITHFUL_MISSING": "Faith", "GT_STALE": "Stale", "NO_GT": "NoGT",
         "MODEL_ERROR": "Err"}


def load(split, allow_heldout):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    cohort = pd.read_csv(DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str},
                     usecols=["note_id", "dataset_split"])
    df = cohort.merge(sp, on="note_id")
    return df[df["dataset_split"] == split].reset_index(drop=True)


def score_model(model, cohort, split, num_ctx):
    f = DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"
    if not f.exists():
        print(f"--- {model}: CHUA CO file ket qua ---")
        return None
    pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
    err = df["error"].fillna("").astype(str)
    print(f"--- {model} | notes cham={len(df)}/{len(cohort)} | dong loi (tinh la Err, giu trong N)={int((err != '').sum())} ---")
    df = df.assign(_err=err.values)
    rows = []
    for mode in ("tight", "legacy"):
        for var in ALL_VARS:
            for tolname, tol in (("primary", PRIMARY_TOL), ("sens", SENS_TOL.get(var))):
                if tol is None:
                    continue
                labs, faith_gt = [], []
                for _, r in df.iterrows():
                    if r["_err"]:
                        labs.append("MODEL_ERROR")
                        continue
                    ctxs = get_contexts(r["note_text"], var, mode)
                    vals = numbers_in(ctxs)
                    lab = classify(r[var], r[f"{var}_pred"], vals, tol)
                    labs.append(lab)
                    if lab == "FAITHFUL_MISSING":  # tach: note khong co so (ABSENT/MENTION) vs co so cu ma model bo (STALE)
                        faith_gt.append(ground_type(r[var], ctxs, vals, tol))
                c = pd.Series(labs).value_counts()
                fg = pd.Series(faith_gt, dtype=object).value_counts()
                rows.append({"model": model, "mode": mode, "tol": tolname, "var": var, "N": len(labs),
                             **{SHORT[k]: int(c.get(k, 0)) for k in LABELS},
                             "F_stale": int(fg.get("STALE", 0)),
                             "F_nonum": int(fg.get("ABSENT", 0) + fg.get("MENTION_NO_VALUE", 0))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    cohort = load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} num_ctx={a.num_ctx} (taxonomy v2 khoa; tol chinh {PRIMARY_TOL})")
    res = [r for m in a.models if (r := score_model(m, cohort, a.split, a.num_ctx)) is not None]
    if not res:
        return
    res = pd.concat(res)
    pd.set_option("display.width", 200)
    cols = ["var", "N"] + list(SHORT.values()) + ["F_stale", "F_nonum"]
    for m in a.models:
        sub = res[(res["model"] == m) & (res["mode"] == "tight") & (res["tol"] == "primary")]
        if len(sub):
            print(f"\n[{m}] mode=tight tol=primary")
            print(sub[cols].to_string(index=False))
    print("\nTom tat Match theo model (tight/primary; legacy trong ngoac):")
    t = res[res["tol"] == "primary"].pivot_table(index="var", columns=["model", "mode"], values="Match")
    for v in ALL_VARS:
        print(f"  {v:<10} " + "  ".join(f"{m.split(':')[-1]}={int(t.loc[v, (m, 'tight')])}({int(t.loc[v, (m, 'legacy')])})"
                                       for m in a.models if (m, "tight") in t.columns))
    sens = res[(res["tol"] == "sens") & (res["mode"] == "tight")]
    if len(sens):
        print("\nSensitivity tol=1.0 (tight): Match/Temp")
        for _, r in sens.iterrows():
            print(f"  {r['model']:<12} {r['var']:<9} {r['Match']}/{r['Temp']}")


if __name__ == "__main__":
    main()
