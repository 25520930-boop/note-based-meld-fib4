#!/usr/bin/env python3
"""So sanh 8 gia tri lab Condition 1 (c1_<model>_<split>_ctx<N>.csv) voi prompt v5 (v5_<model>_<split>_ctx<N>.csv)
cho CUNG model va split. File moi; khong sua file dong bang (chi import eval_v5, run_v5_multimodel, compare_runs_v5).

Voi moi bien:
  - giong/khac theo gia tri (NaN==NaN; |a-b|<=1e-9), dem tren giao note cua 2 file va cohort
  - nhan taxonomy v2 cua moi ben: eval_v5.classify, get_contexts mode tight, tol chinh (eval_v5.PRIMARY_TOL).
    Dong loi -> nhan MODEL_ERROR (cung quy uoc eval_v5). So bao nhieu o doi nhan (va bao nhieu lien quan dong loi).
Cohort: eval_v5.load(split). test_heldout bi chan tru khi --allow-heldout (G6).
Stdout chi tong hop: dem theo bien, bang chuyen nhan (dem). Khong note_id, khong note, khong gia tri tung ca.
Exit code 0; 2 khi tham so/file sai.

Chay: MELD_DATA_DIR=<thu muc> python3 scripts/compare_c1_v5_labs.py --model qwen3:4b --split dev_tuning
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as EV  # noqa: E402  (dong bang, chi import)
import compare_runs_v5 as CR  # noqa: E402  (helper doc file, same_cell)
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi lay NUM_CTX mac dinh)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
VARS = P.VARIABLES
MODEL_ERR = "MODEL_ERROR"  # quy uoc cua eval_v5: dong loi tinh la khong MATCH


def result_name(prefix, model, split, ctx):
    return f"{prefix}_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{ctx}.csv"


def _has_err(r):
    e = r.get("error")
    return isinstance(e, str) and e != ""


def compare(model, split, c1_ctx, v5_ctx, allow_heldout=False, data_dir=None):
    d = DATA_DIR if data_dir is None else Path(data_dir)
    EV.DATA_DIR = d  # eval_v5.load doc tu DATA_DIR cua chinh no
    cohort = EV.load(split, allow_heldout).set_index("note_id")  # G6 o day
    c1, _ = CR.load_latest(d / result_name("c1", model, split, c1_ctx))
    v5, _ = CR.load_latest(d / result_name("v5", model, split, v5_ctx))
    common = [n for n in cohort.index if n in c1.index and n in v5.index]

    stats = {v: {"identical": 0, "different": 0, "label_changed": 0, "changed_with_err": 0} for v in VARS}
    transitions = Counter()
    err_c1 = err_v5 = 0
    notes_changed = 0
    for n in common:
        row, r1, r5 = cohort.loc[n], c1.loc[n], v5.loc[n]
        e1, e5 = _has_err(r1), _has_err(r5)
        err_c1 += e1
        err_v5 += e5
        changed_here = False
        for v in VARS:
            p1, p5 = r1[f"{v}_pred"], r5[f"{v}_pred"]
            stats[v]["identical" if CR.same_cell(p1, p5) else "different"] += 1
            vals = EV.numbers_in(EV.get_contexts(row["note_text"], v, "tight"))
            l1 = MODEL_ERR if e1 else EV.classify(row[v], p1, vals, EV.PRIMARY_TOL)
            l5 = MODEL_ERR if e5 else EV.classify(row[v], p5, vals, EV.PRIMARY_TOL)
            if l1 != l5:
                stats[v]["label_changed"] += 1
                transitions[f"{l5} -> {l1}"] += 1
                if e1 or e5:
                    stats[v]["changed_with_err"] += 1
                changed_here = True
        notes_changed += changed_here
    return {
        "cohort_n": len(cohort), "common_n": len(common),
        "missing_c1": sum(n not in c1.index for n in cohort.index),
        "missing_v5": sum(n not in v5.index for n in cohort.index),
        "err_c1": err_c1, "err_v5": err_v5,
        "stats": stats, "transitions": dict(transitions), "notes_changed": notes_changed,
    }


def _pct(x, y):
    return f"{100.0 * x / y:.1f}%" if y else "n/a"


def render(res, model, split, c1_ctx, v5_ctx):
    s = res["stats"]
    tot = {k: sum(s[v][k] for v in VARS) for k in ("identical", "different", "label_changed", "changed_with_err")}
    lines = [f"model={model} split={split} c1_ctx={c1_ctx} v5_ctx={v5_ctx} "
             f"(tol chinh={EV.PRIMARY_TOL}, mode=tight)",
             f"cohort N={res['cohort_n']} | o giao (ca hai file): N={res['common_n']} | "
             f"thieu: c1={res['missing_c1']} v5={res['missing_v5']}",
             f"dong loi tren giao: c1={res['err_c1']} v5={res['err_v5']}",
             f"{'bien':<12}{'giong':>7}{'khac':>7}{'doi_nhan':>10}{'doi_nhan_co_loi':>17}"]
    for v in VARS:
        x = s[v]
        lines.append(f"{v:<12}{x['identical']:>7}{x['different']:>7}{x['label_changed']:>10}{x['changed_with_err']:>17}")
    lines.append(f"{'tong':<12}{tot['identical']:>7}{tot['different']:>7}{tot['label_changed']:>10}"
                 f"{tot['changed_with_err']:>17}")
    lines.append(f"khac gia tri lam doi nhan: {tot['label_changed']}/{tot['different']} "
                 f"({_pct(tot['label_changed'], tot['different'])})")
    lines.append(f"note co it nhat 1 nhan doi: {res['notes_changed']}/{res['common_n']}")
    if res["transitions"]:
        lines.append("chuyen nhan (v5 -> C1), dem:")
        for k, c in sorted(res["transitions"].items()):
            lines.append(f"  {k}: {c}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="So sanh C1 va v5 (8 gia tri lab + nhan taxonomy), tong hop.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--c1-ctx", type=int, default=R.NUM_CTX)
    ap.add_argument("--v5-ctx", type=int, default=R.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = compare(a.model, a.split, a.c1_ctx, a.v5_ctx, a.allow_heldout)
    except FileNotFoundError as e:
        ap.error(f"khong tim thay file trong DATA_DIR: {Path(e.filename).name}")
    sys.stdout.write(render(res, a.model, a.split, a.c1_ctx, a.v5_ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
