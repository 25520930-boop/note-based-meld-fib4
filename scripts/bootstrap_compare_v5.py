#!/usr/bin/env python3
"""Bootstrap ghep doi (paired) so sanh model, prompt v5. File moi.

PHAN TICH PHU / MO TA: khong hieu chinh da so sanh (no multiplicity correction). Khoang tin cay 95% percentile.
Resample NOTE co hoan lai; cung mot bo chi so cho ca 2 model trong cap -> so sanh ghep doi.
Chi tieu:
  - Match rate theo bien va gop 8 bien (tight, tol chinh; NO_GT loai; dong loi = khong MATCH, giu trong mau so).
  - TEMPORAL_ERROR / dong GROUNDED theo bien va gop (dong loi giu trong mau so GROUNDED).
  - MELD 3.0 va FIB-4, pure va hybrid: MAE va ty le giu tier so voi oracle, tren note tinh duoc CHO CA
    HAI model va oracle (N ghi ro trong bang).
Tai su dung (khong sao chep): eval_v5 (classify, get_contexts, numbers_in, close, PRIMARY_TOL, ALL_VARS, load)
va score_impact_v5 (load, scores, meld_tier, fib4_tier). Khong chay lai classify trong vong bootstrap.

Stdout chi in so tong hop. Khong in note_id, note, gia tri tung ca. Khong ghi file.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/bootstrap_compare_v5.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b
G6: --split test_heldout bi chan tru khi --allow-heldout (chi sau khi dong bang v5).
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402
import score_impact_v5 as S  # noqa: E402

VARS = E.ALL_VARS  # creatinine, bilirubin, sodium, inr, albumin, alt, ast, platelet (8)
NUM_CTX_DEFAULT = 16384
ALPHA = 0.05
SCORE_KEYS = [f"{s}_{c}" for s in ("meld", "fib4") for c in ("oracle", "pure", "hybrid")]


def _sync_dirs():
    """eval_v5 va score_impact_v5 doc DATA_DIR khi goi load; dong bo voi DATA_DIR cua module nay."""
    E.DATA_DIR = DATA_DIR
    S.DATA_DIR = DATA_DIR


def result_file(model, split, num_ctx):
    return DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def ratio(num, den):
    """num/den voi den>0; nguoc lai NaN."""
    safe = np.where(den > 0, den, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / safe, np.nan)


def add_pooled(x):
    """Them cot cuoi = tong 8 bien (gop)."""
    return np.hstack([x, x.sum(axis=1, keepdims=True)])


def _extract_scores(sc):
    """Tu DataFrame co cot meld_*/fib4_* -> {ten: (gia tri, tier)} (tier = NaN neu khong tinh duoc)."""
    out = {}
    for col in SCORE_KEYS:
        val = sc[col].to_numpy(dtype=float)
        tier_fn = S.meld_tier if col.startswith("meld") else S.fib4_tier
        tier = np.array([tier_fn(x) for x in val], dtype=float)
        out[col] = (val, tier)
    return out


def prepare(models, split, num_ctx, allow_heldout):
    """Doc cohort + file ket qua, chi giu note co dong o TAT CA model. Tinh mang chi bao 1 lan."""
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    _sync_dirs()
    cohort = S.load(split, allow_heldout)
    preds = {}
    for m in models:
        f = result_file(m, split, num_ctx)
        if not f.exists():
            sys.exit(f"Chua co file ket qua: {f.name}. Chay run_v5_multimodel truoc.")
        p = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
        preds[m] = p.set_index("note_id")

    common = set(cohort["note_id"])
    for m in models:
        common &= set(preds[m].index)
    d = cohort[cohort["note_id"].isin(common)].sort_values("note_id").reset_index(drop=True)
    n = len(d)
    if n == 0:
        sys.exit("Khong co note chung giua cac model va split.")
    info = {"split_N": len(cohort), "common_N": n, "dropped_N": len(cohort) - n, "errors": {}}

    # ---- chi bao khong phu thuoc model (tinh 1 lan) ----
    gt = {v: d[v].astype(float).to_numpy() for v in VARS}
    valid = {v: ~np.isnan(gt[v]) for v in VARS}
    ctx_vals = {v: [E.numbers_in(E.get_contexts(t, v, "tight")) for t in d["note_text"]] for v in VARS}
    grounded = {}
    for v in VARS:
        g = np.zeros(n, dtype=bool)
        for i in np.flatnonzero(valid[v]):
            g[i] = any(E.close(gt[v][i], x, E.PRIMARY_TOL) for x in ctx_vals[v][i])
        grounded[v] = g
    V = np.column_stack([valid[v] for v in VARS]).astype(float)
    G = np.column_stack([grounded[v] for v in VARS]).astype(float)

    # ---- chi bao theo model ----
    models_data = {}
    for m in models:
        p = preds[m].loc[d["note_id"]]
        if "error" in p.columns:
            err = p["error"].fillna("").astype(str).to_numpy()
        else:
            err = np.array([""] * n, dtype=object)
        is_err = err != ""
        info["errors"][m] = int(is_err.sum())
        M = np.zeros((n, len(VARS)))
        T = np.zeros((n, len(VARS)))
        dfm = d.copy()
        for j, v in enumerate(VARS):
            pv = pd.to_numeric(p[f"{v}_pred"], errors="coerce").to_numpy(dtype=float)
            pv = np.where(is_err, np.nan, pv)  # dong loi: MODEL_ERROR, khong co gia tri
            dfm[f"{v}_pred"] = pv
            for i in np.flatnonzero(valid[v] & ~is_err):  # NO_GT loai; loi giu trong mau so (V)
                lab = E.classify(gt[v][i], pv[i], ctx_vals[v][i], E.PRIMARY_TOL)
                if lab == "MATCH":
                    M[i, j] = 1.0
                elif lab == "TEMPORAL_ERROR":
                    T[i, j] = 1.0
        models_data[m] = {"M": M, "T": T, "sc": _extract_scores(S.scores(dfm))}

    return {"n": n, "V": V, "G": G, "models": models_data, "info": info}


def make_weights(n, nboot, seed):
    """Ma tran dem: W[b, i] = so lan note i xuat hien trong mau bootstrap b (co hoan lai)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    W = np.zeros((nboot, n))
    np.add.at(W, (np.repeat(np.arange(nboot), n), idx.ravel()), 1.0)
    return W


def _cmp(W, X1, Y1, X2, Y2):
    """X, Y: (n, k) tu so va mau so theo note. Tra ve uoc luong va CI (model2 - model1)."""
    est1 = ratio(X1.sum(axis=0), Y1.sum(axis=0))
    est2 = ratio(X2.sum(axis=0), Y2.sum(axis=0))
    # Nhan ma tran (B,n)@(n,k): mot so ban BLAS macOS phat canh bao FP gia; input deu huu han, ket qua hop le.
    with np.errstate(all="ignore"):
        b1 = ratio(W @ X1, W @ Y1)
        b2 = ratio(W @ X2, W @ Y2)
    bd = b2 - b1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(bd, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)
    return {"N": Y1.sum(axis=0), "est1": est1, "est2": est2, "diff": est2 - est1, "lo": lo, "hi": hi}


def compare_pair(D, W, m1, m2):
    a, b = D["models"][m1], D["models"][m2]
    V, G = D["V"], D["G"]
    out = {}
    out["match"] = _cmp(W, add_pooled(a["M"]), add_pooled(V), add_pooled(b["M"]), add_pooled(V))
    out["match"]["cols"] = VARS + ["POOLED"]
    out["temporal"] = _cmp(W, add_pooled(a["T"]), add_pooled(G), add_pooled(b["T"]), add_pooled(G))
    out["temporal"]["cols"] = VARS + ["POOLED"]
    for score in ("meld", "fib4"):
        o_val, _ = a["sc"][f"{score}_oracle"]
        o_tier = a["sc"][f"{score}_oracle"][1]
        for cond in ("pure", "hybrid"):
            v1, t1 = a["sc"][f"{score}_{cond}"]
            v2, t2 = b["sc"][f"{score}_{cond}"]
            ok = ~np.isnan(o_val) & ~np.isnan(v1) & ~np.isnan(v2)  # computable cho ca 2 model + oracle
            mask = ok.astype(float)[:, None]
            e1 = np.where(ok, np.abs(v1 - o_val), 0.0)[:, None]
            e2 = np.where(ok, np.abs(v2 - o_val), 0.0)[:, None]
            k1 = np.where(ok, (t1 == o_tier).astype(float), 0.0)[:, None]
            k2 = np.where(ok, (t2 == o_tier).astype(float), 0.0)[:, None]
            key = f"{score}_{cond}"
            out[f"{key}_mae"] = _cmp(W, e1, mask, e2, mask)
            out[f"{key}_tier"] = _cmp(W, k1, mask, k2, mask)
            out[f"{key}_mae"]["cols"] = ["ALL"]
            out[f"{key}_tier"]["cols"] = ["ALL"]
    return out


def _fmt(x):
    return "NA" if x is None or pd.isna(x) else f"{x:.3f}"


def _flag(lo, hi):
    return "CI excludes 0" if (lo > 0 or hi < 0) else ""


def render_pair(m1, m2, res):
    print(f"\n=== {m2} - {m1}   (diff = model2 - model1; est1 = {m1}, est2 = {m2}) ===")
    sections = [
        ("match", "Match rate (tight, tol chinh; NO_GT loai; loi = khong MATCH)"),
        ("temporal", "TEMPORAL_ERROR / dong GROUNDED (tight, tol chinh)"),
        ("meld_pure_mae", "MELD 3.0 pure - MAE so voi oracle (don vi diem)"),
        ("meld_pure_tier", "MELD 3.0 pure - ty le giu tier so voi oracle"),
        ("meld_hybrid_mae", "MELD 3.0 hybrid (INR oracle) - MAE"),
        ("meld_hybrid_tier", "MELD 3.0 hybrid (INR oracle) - ty le giu tier"),
        ("fib4_pure_mae", "FIB-4 pure - MAE so voi oracle"),
        ("fib4_pure_tier", "FIB-4 pure - ty le giu tier so voi oracle"),
        ("fib4_hybrid_mae", "FIB-4 hybrid (PLT oracle) - MAE"),
        ("fib4_hybrid_tier", "FIB-4 hybrid (PLT oracle) - ty le giu tier"),
    ]
    for key, title in sections:
        r = res[key]
        print(f"\n[{title}]")
        for j, c in enumerate(r["cols"]):
            print(f"  {c:<11} N={int(r['N'][j]):<6} est1={_fmt(r['est1'][j]):<7} est2={_fmt(r['est2'][j]):<7} "
                  f"diff={_fmt(r['diff'][j]):<7} CI95=[{_fmt(r['lo'][j])}, {_fmt(r['hi'][j])}]  "
                  f"{_flag(r['lo'][j], r['hi'][j])}")


def resolve(tok, models):
    """Ten model day du, hoac hau to sau ':' (vd 1.7b -> qwen3:1.7b). Phai khop duy nhat."""
    hits = [m for m in models if m == tok] or [m for m in models if m.split(":")[-1] == tok]
    if len(hits) != 1:
        sys.exit(f"--pairs: '{tok}' khong khop duy nhat mot model trong --models.")
    return hits[0]


def default_pairs(models):
    pairs = [(models[i], models[i + 1]) for i in range(len(models) - 1)]
    if len(models) > 2:
        pairs.append((models[0], models[-1]))
    return pairs


def parse_pairs(tokens, models):
    out = []
    for t in tokens:
        parts = [p.strip() for p in t.split(",")]
        if len(parts) != 2:
            sys.exit("--pairs: dinh dang 'A,B' (moi cap mot doi so, A va B la ten model hoac hau to).")
        out.append((resolve(parts[0], models), resolve(parts[1], models)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bootstrap ghep doi so sanh model v5 (phan tich phu, khong hieu chinh).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX_DEFAULT)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--B", type=int, default=2000, help="so lan bootstrap")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--pairs", nargs="+", default=None,
                    help="cac cap 'A,B' (mac dinh: ke nhau theo thu tu --models + cap nho nhat vs lon nhat)")
    a = ap.parse_args(argv)
    if len(a.models) < 2:
        ap.error("can it nhat 2 model")
    if len(set(a.models)) != len(a.models):
        ap.error("model bi trung lap")
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    pairs = parse_pairs(a.pairs, a.models) if a.pairs else default_pairs(a.models)

    D = prepare(a.models, a.split, a.num_ctx, a.allow_heldout)
    W = make_weights(D["n"], a.B, a.seed)
    info = D["info"]
    print("BOOTSTRAP GHEP DOI - SO SANH MODEL v5")
    print("CANH BAO: phan tich PHU / MO TA. Khong hieu chinh da so sanh (no multiplicity correction).")
    print("CI 95% percentile; 'CI excludes 0' chi la dau hieu mo ta, khong phai ket luan xac nhan.")
    print(f"split={a.split} num_ctx={a.num_ctx} B={a.B} seed={a.seed}")
    print(f"notes: split N={info['split_N']}; chung cho moi model N={info['common_N']}; "
          f"loai do thieu o >=1 model={info['dropped_N']}")
    print("dong loi theo model (giu trong mau so, tinh la khong MATCH): "
          + ", ".join(f"{m}={info['errors'][m]}" for m in a.models))
    print("MELD/FIB-4: N = so note tinh duoc CHO CA 2 model va oracle (loi/thieu bien bi loai khoi cap do).")
    print("Ghi chu: TEMPORAL_ERROR mau so = dong GROUNDED; dong loi nam trong mau so do.")
    for m1, m2 in pairs:
        res = compare_pair(D, W, m1, m2)
        render_pair(m1, m2, res)


if __name__ == "__main__":
    main()
