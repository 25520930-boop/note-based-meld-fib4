#!/usr/bin/env python3
"""Kiem dinh xu huong theo kich thuoc model - ban 2 (sau review 2026-10-11, TRUOC khi xem held-out). DE XUAT.

Du lieu dai: 1 dong = (note, model, bien). GEE logistic, binomial, exchangeable, cum = note_id.
Bien doc lap: log2(ty tham so). OR = moi lan gap doi kich thuoc.
Thu tu gan nhan: NO_GT truoc (loai), loi tam thoi -> dung (QC phai = 0), loi output model = khong Match/khong Temporal.
Ho gia thuyet (Holm voi m CO DINH = so bien trong ho; bien khong uoc luong duoc nhan p = 1):
  H1  Match                ~ log2(size)   tren dong GROUNDED (GT co trong note) [chinh]; tren moi dong co GT [phu]
  H2a TEMPORAL | M or T    ~ log2(size)   (dinh nghia cua file khoa: T/(M+T))
  H2b TEMPORAL | GROUNDED  ~ log2(size)
Bao: OR + CI 95%, p, p_holm, so su kien (outcome=1) moi model, hoi tu. Su kien < MIN_EVENTS tong hoac khong hoi tu
-> ghi "khong tin cay" va bao them kiem dinh hoan vi (xao nhan model trong tung note_id).
Sensitivity: --exclude-models (vd bo 1.7b), --exclude-vars (vd platelet).
Chi so tong hop. Khong ghi file.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/trend_v5.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

MIN_EVENTS = 10
N_PERM = 2000
PERM_SEED = 2026


def size_b(model):
    m = re.search(r"(\d+(?:\.\d+)?)b", model.lower())
    if not m:
        sys.exit(f"Khong doc duoc kich thuoc tu ten model: {model}")
    return float(m.group(1))


def long_table(models, split, num_ctx, allow_heldout):
    cohort = E.load(split, allow_heldout)
    rows = []
    for m in models:
        f = E.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"
        if not f.exists():
            sys.exit(f"Thieu file ket qua cho {m}")
        pred = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
        df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
        if any(c.endswith("_run") for c in df.columns):
            sys.exit("Ghep bang tao cot trung ten (_run).")
        for _, r in df.iterrows():
            err = "" if pd.isna(r["error"]) else str(r["error"])
            if err and err not in R.MODEL_OUTPUT_ERRORS:
                sys.exit(f"QC: {m} con loi tam thoi ({err}) - chay lai suy luan truoc.")
            for var in E.ALL_VARS:
                if pd.isna(r[var]):
                    continue  # NO_GT xet truoc
                ctxs = E.get_contexts(r["note_text"], var, "tight")
                vals = E.numbers_in(ctxs)
                lab = "MODEL_ERROR" if err else E.classify(r[var], r[f"{var}_pred"], vals, E.PRIMARY_TOL)
                rows.append({"note_id": r["note_id"], "model": m, "var": var, "log2size": np.log2(size_b(m)),
                             "match": int(lab == "MATCH"), "temporal": int(lab == "TEMPORAL_ERROR"),
                             "m_or_t": int(lab in ("MATCH", "TEMPORAL_ERROR")),
                             "grounded": int(E.ground_type(r[var], ctxs, vals, E.PRIMARY_TOL) == "GROUNDED")})
    return pd.DataFrame(rows)


def gee(d, outcome):
    """-> dict(OR, lo, hi, p, converged) hoac None neu outcome/size hang so."""
    if d[outcome].nunique() < 2 or d["log2size"].nunique() < 2:
        return None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            res = smf.gee(f"{outcome} ~ log2size", groups="note_id", data=d,
                          family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        except Exception as ex:  # chi ten loai
            return {"fail": type(ex).__name__}
        conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    b, (lo, hi), p = res.params["log2size"], res.conf_int().loc["log2size"], res.pvalues["log2size"]
    return {"OR": np.exp(b), "lo": np.exp(lo), "hi": np.exp(hi), "p": p, "converged": conv}


def perm_test(d, outcome, n_perm=N_PERM, seed=PERM_SEED):
    """Hoan vi nhan kich thuoc TRONG tung note_id; thong ke = he so tuong quan size~outcome. p hai phia."""
    d = d[["note_id", "log2size", outcome]].reset_index(drop=True)
    y = d[outcome].to_numpy(float)
    x = d["log2size"].to_numpy(float)
    if y.std() == 0 or x.std() == 0:
        return np.nan
    obs = abs(np.corrcoef(x, y)[0, 1])
    groups = [np.flatnonzero(d["note_id"].to_numpy() == g) for g in pd.unique(d["note_id"])]
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        xp = x.copy()
        for idx in groups:
            xp[idx] = x[rng.permutation(idx)]
        hits += abs(np.corrcoef(xp, y)[0, 1]) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


NO_DECREASE_OR = 0.8  # Q2: "khong giam dang ke" neu can duoi CI >= 0,8 (chot truoc held-out)


def q2_verdict(r, p_holm, unreliable):
    """Quy tac dien giai H2a, chot truoc khi xem held-out (analysis_plan.md §11 Q2)."""
    if unreliable:
        return "KHONG DU CHINH XAC (khong tin cay)"
    if r["hi"] < 1 and p_holm < 0.05:
        return "GIAM"
    if r["lo"] > 1 and p_holm < 0.05:
        return "TANG"
    if r["lo"] >= NO_DECREASE_OR:
        return "KHONG GIAM DANG KE"
    return "KHONG DU CHINH XAC"


def family(lt, name, outcome, subset, variables, models):
    print(f"\n{name}")
    res, info = {}, {}
    for v in variables:
        d = subset(lt[lt["var"] == v])
        ev = {m.split(":")[-1]: int(d.loc[d["model"] == m, outcome].sum()) for m in models}
        res[v] = gee(d, outcome)
        info[v] = (len(d), ev, sum(ev.values()))
    ps = [res[v]["p"] if res[v] and "p" in res[v] else 1.0 for v in variables]
    adj = dict(zip(variables, multipletests(ps, method="holm")[1]))
    n_bad = 0
    for v in variables:
        n, ev, tot = info[v]
        r = res[v]
        head = f"  {v:<10} n={n} su_kien={ev}"
        if r is None or "fail" in r:
            n_bad += 1
            why = "outcome hang so" if r is None else f"GEE loi {r['fail']}"
            print(f"{head}  khong uoc luong ({why}); p=1 trong Holm")
            continue
        flag = "" if (r["converged"] and tot >= MIN_EVENTS) else "  [KHONG TIN CAY: " + \
            ("khong hoi tu " if not r["converged"] else "") + (f"su kien<{MIN_EVENTS}" if tot < MIN_EVENTS else "") + "]"
        verdict = f"  => {q2_verdict(r, adj[v], bool(flag))}" if name.startswith("H2a") else ""
        print(f"{head}  OR={r['OR']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  p={r['p']:.3g}  p_holm={adj[v]:.3g}{flag}{verdict}")
        if flag:
            print(f"             hoan vi trong note_id: p={perm_test(subset(lt[lt['var'] == v]), outcome):.3g}")
    print(f"  (Holm m={len(variables)}; khong uoc luong duoc: {n_bad})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--exclude-models", nargs="*", default=[])
    ap.add_argument("--exclude-vars", nargs="*", default=[])
    a = ap.parse_args()
    models = [m for m in a.models if m not in a.exclude_models]
    if len(models) < 3:
        sys.exit("Can >= 3 model de kiem dinh xu huong.")
    variables = [v for v in E.ALL_VARS if v not in a.exclude_vars]
    lt = long_table(models, a.split, a.num_ctx, a.allow_heldout)
    print(f"split={a.split} models={[m.split(':')[-1] for m in models]} bien={len(variables)} dong={len(lt)} "
          f"(GEE logistic, cum note_id; OR moi lan gap doi kich thuoc; MIN_EVENTS={MIN_EVENTS})")
    family(lt, "H1 Match | GROUNDED [chinh]", "match", lambda d: d[d["grounded"] == 1], variables, models)
    family(lt, "H1' Match | moi dong co GT [phu]", "match", lambda d: d, variables, models)
    family(lt, "H2a Temporal | Match hoac Temporal (T/(M+T))", "temporal", lambda d: d[d["m_or_t"] == 1], variables, models)
    family(lt, "H2b Temporal | GROUNDED (T/grounded)", "temporal", lambda d: d[d["grounded"] == 1], variables, models)


if __name__ == "__main__":
    main()
