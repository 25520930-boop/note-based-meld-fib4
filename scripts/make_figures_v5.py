#!/usr/bin/env python3
"""Hinh (F1-F4) va bang tong hop cho paper, tu ket qua prompt v5. File moi.

Doc file ket qua theo dung logic cua eval_v5.py (taxonomy) va score_impact_v5.py (MELD/FIB-4):
  - file: v5_<model ':'->'_'>_<split>_ctx<num_ctx>.csv, giu dong moi nhat moi note_id.
  - ham phan loai, ngưỡng, tier: import tu eval_v5 / score_impact_v5 (khong chep lai).
  - dong co cot error khac rong -> MODEL_ERROR (taxonomy) va giu trong mau so.
Ban khong in note_id, note_text, hay gia tri tung ca. Stdout chi in duong dan file va so dong tong hop.
Khong sua file dong bang (taxonomy_v2_locked, meld_calculator, eval_v5, score_impact_v5, run_v5_multimodel).

Mau so:
  F1 (ti le nhan): chi cac note co GT (gt khong NaN). MODEL_ERROR nam trong mau so.
  F2 (match rate): cung mau so voi F1.
  F3 (TEMPORAL_ERROR rate): mau so = so dong ground_type == GROUNDED (GT co trong note), tu so = TEMPORAL_ERROR.
  Tier: MELD tier <=14 / 15-24 / >=25; FIB-4 tier <1,30 / 1,30-2,67 / >2,67 (sens: tuoi>=65 nguong 2,0).

Chay (synthetic):
  python3 scripts/make_figures_v5.py --models qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b --split dev
Chay that: nguoi dung chay (cong G0), MELD_DATA_DIR=<thu muc du lieu>. Xem outputs/RUN_REQUEST*.md.
G6: --split test_heldout bi chan tru khi --allow-heldout (chi sau khi dong bang v5).
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v5 as E  # noqa: E402
import score_impact_v5 as S  # noqa: E402

WORKSPACE = HERE.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()

# Thu tu nhan co dinh (F1, va cot nhan trong bang). NO_GT chi co trong bang, khong co trong F1.
FIG_LABELS = ["MATCH", "TEMPORAL_ERROR", "EXTRACTION_ERROR", "FABRICATION", "OMISSION",
              "FAITHFUL_MISSING", "GT_STALE", "MODEL_ERROR"]
# Okabe-Ito (an toan cho mu mau)
PALETTE = {"MATCH": "#009E73", "TEMPORAL_ERROR": "#E69F00", "EXTRACTION_ERROR": "#56B4E9",
           "FABRICATION": "#D55E00", "OMISSION": "#CC79A7", "FAITHFUL_MISSING": "#F0E442",
           "GT_STALE": "#0072B2", "MODEL_ERROR": "#999999"}
VAR_COLOR = {"MELD": "#0072B2", "FIB4": "#D55E00"}
TIER_NAMES = {"meld": ["<=14", "15-24", ">=25"], "fib4": ["<1.30", "1.30-2.67", ">2.67"]}
Z95 = 1.959964


def params_b(model):
    """Tham so (B) tu the model, vi du qwen3:1.7b -> 1.7. Khong doc duoc -> None."""
    tag = model.split(":")[-1]
    m = re.search(r"(\d+(?:\.\d+)?)[bB]", tag)
    return float(m.group(1)) if m else None


def sort_models(models):
    """Thu tu theo kich thuoc tang dan (model khong doc duoc kich thuoc xep cuoi)."""
    return sorted(models, key=lambda m: (params_b(m) is None, params_b(m) or 0.0, m))


def wilson(k, n, z=Z95):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def result_file(model, split, num_ctx):
    return DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"


def read_pred(model, split, num_ctx):
    f = result_file(model, split, num_ctx)
    if not f.exists():
        return None
    return pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last")


def _bind_data_dir():
    """eval_v5 / score_impact_v5 doc DATA_DIR luc import; dong bo lai voi DATA_DIR cua file nay."""
    E.DATA_DIR = DATA_DIR
    S.DATA_DIR = DATA_DIR


def taxonomy_frame(df):
    """Mot dong moi (bien, note): nhan, co GT khong, GT co trong note khong. Khong giu note_id/note_text."""
    errs = df["error"].fillna("").astype(str).ne("").values
    notes = df["note_text"].values
    recs = []
    for var in E.ALL_VARS:
        gts = df[var].values
        preds = df[f"{var}_pred"].values
        for note, gt, pr, e in zip(notes, gts, preds, errs):
            ctxs = E.get_contexts(note, var, "tight")
            vals = E.numbers_in(ctxs)
            g = E.ground_type(gt, ctxs, vals, E.PRIMARY_TOL)
            lab = "MODEL_ERROR" if e else E.classify(gt, pr, vals, E.PRIMARY_TOL)
            recs.append((var, lab, not pd.isna(gt), g == "GROUNDED"))
    return pd.DataFrame(recs, columns=["variable", "label", "gt_present", "grounded"])


def count_matrix(sub):
    ct = pd.DataFrame(0, index=E.ALL_VARS, columns=E.LABELS, dtype=int)
    for (v, lab), c in sub.groupby(["variable", "label"]).size().items():
        ct.loc[v, lab] = int(c)
    return ct


def tiers(vals, kind, ages=None):
    if kind == "meld":
        out = [S.meld_tier(v) for v in vals]
    elif ages is None:
        out = [S.fib4_tier(v) for v in vals]
    else:
        out = [S.fib4_tier(v, a, True) for v, a in zip(vals, ages)]
    return pd.Series(out, index=vals.index, dtype=float)


def score_block(df, m, split, num_ctx):
    """df = cohort (score) merge pred (left). Tra ve (dong bang, dong bang shift, dict shift 3x3)."""
    err_n = int(df["error"].fillna("").astype(str).ne("").sum())
    miss_n = int(df["model"].isna().sum())
    df = S.scores(df)
    blocks = []
    for score in ("meld", "fib4"):
        gt = df[f"{score}_oracle"]
        tg = tiers(gt, score)
        for cond in ("pure", "hybrid"):
            pr = df[f"{score}_{cond}"]
            blocks.append((score, cond, S.compare(gt, pr, tg, tiers(pr, score))))
    ages = df["age_at_admission"]
    gt = df["fib4_oracle"]
    tg = tiers(gt, "fib4", ages)
    for cond in ("pure", "hybrid"):
        pr = df[f"fib4_{cond}"]
        blocks.append(("fib4_age_adj", cond, S.compare(gt, pr, tg, tiers(pr, "fib4", ages))))
    rows, shift_rows, shifts = [], [], {}
    for score, cond, res in blocks:
        n = res["N"]
        rows.append(dict(model=m, split=split, num_ctx=num_ctx, score=score, condition=cond,
                         N_gt=res["N_gt"], N=n,
                         coverage=(n / res["N_gt"]) if res["N_gt"] else float("nan"),
                         MAE=res.get("MAE", float("nan")), tier_agreement=res.get("tier_same", float("nan")),
                         over=res.get("over", 0), under=res.get("under", 0),
                         n_model_error=err_n, n_no_row=miss_n))
        if n:
            mat = res["shift"].values.astype(int)
            base = "meld" if score == "meld" else "fib4"
            if score != "fib4_age_adj":
                shifts[(m, score, cond)] = mat
            for gi in range(3):
                for pi in range(3):
                    shift_rows.append(dict(model=m, split=split, num_ctx=num_ctx, score=score, condition=cond,
                                           gt_tier=TIER_NAMES[base][gi], pred_tier=TIER_NAMES[base][pi],
                                           count=int(mat[gi, pi])))
    return rows, shift_rows, shifts


def save_fig(fig, outdir, stem):
    paths = [outdir / f"{stem}.png", outdir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def fig_taxonomy(tax, models, outdir):
    n = len(models)
    h = 0.42 * len(E.ALL_VARS) + 2.4
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n + 1.2, h), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        ct = count_matrix(tax[m][tax[m]["gt_present"]])
        ct = ct[FIG_LABELS]
        tot = ct.sum(axis=1)
        prop = ct.div(tot.replace(0, np.nan), axis=0).fillna(0.0)
        y = np.arange(len(E.ALL_VARS))
        left = np.zeros(len(E.ALL_VARS))
        for lab in FIG_LABELS:
            ax.barh(y, prop[lab].values, left=left, color=PALETTE[lab], edgecolor="white",
                    linewidth=0.4, label=lab)
            left = left + prop[lab].values
        ax.set_yticks(y)
        ax.set_yticklabels([f"{v} (n={int(tot[v])})" for v in E.ALL_VARS], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("Proportion of notes with GT", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Taxonomy label proportions (tight context, primary tolerance 0.1)", fontsize=10)
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    return save_fig(fig, outdir, "F1_taxonomy_proportions")


def _rate_panels(rates, metric, ylabel, title, outdir, stem, models, fixed_ylim):
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.8), squeeze=False)
    sizes = sorted({params_b(m) for m in models if params_b(m) is not None})
    for i, var in enumerate(E.ALL_VARS):
        ax = axes[i // 4][i % 4]
        sub = rates[(rates["variable"] == var) & (rates["metric"] == metric) & rates["params_b"].notna()
                    & rates["rate"].notna()]
        sub = sub.sort_values("params_b")
        color = VAR_COLOR["MELD"] if var in S.MELD_VARS else VAR_COLOR["FIB4"]
        if len(sub):
            x = sub["params_b"].values.astype(float)
            y = sub["rate"].values.astype(float)
            lo = sub["ci95_low"].values.astype(float)
            hi = sub["ci95_high"].values.astype(float)
            ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o-",
                        color=color, ecolor=color, capsize=3, markersize=4, linewidth=1.2)
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s:g}B" for s in sizes], fontsize=8)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(var, fontsize=9, color=color)
        if fixed_ylim:
            ax.set_ylim(0, 1)
        else:
            top = float(rates.loc[rates["metric"] == metric, "ci95_high"].max() or 0.0)
            ax.set_ylim(0, max(0.05, min(1.0, top * 1.15)))
        ax.tick_params(axis="y", labelsize=8)
        if i % 4 == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlabel("Model size (parameters)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return save_fig(fig, outdir, stem)


def fig_match(rates, models, outdir):
    return _rate_panels(rates, "match_rate",
                        "Match rate\n(GT present; MODEL_ERROR in denominator)",
                        "Match rate vs model size, per variable (Wilson 95% CI)",
                        outdir, "F2_match_rate_vs_size", models, fixed_ylim=True)


def fig_temporal(rates, models, outdir):
    return _rate_panels(rates, "temporal_rate_grounded",
                        "TEMPORAL_ERROR rate",
                        "TEMPORAL_ERROR rate vs model size, per variable (Wilson 95% CI). "
                        "Denominator: rows with GT value present in note (ground_type=GROUNDED)",
                        outdir, "F3_temporal_rate_vs_size", models, fixed_ylim=False)


def fig_shift(shifts, models, outdir):
    combos = [("meld", "pure"), ("meld", "hybrid"), ("fib4", "pure"), ("fib4", "hybrid")]
    nr = len(models)
    fig, axes = plt.subplots(nr, 4, figsize=(2.7 * 4 + 1.0, 2.6 * nr + 0.8), squeeze=False)
    for i, m in enumerate(models):
        for j, (score, cond) in enumerate(combos):
            ax = axes[i][j]
            mat = shifts.get((m, score, cond))
            names = TIER_NAMES[score]
            if mat is None:
                ax.text(0.5, 0.5, "N=0", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                vmax = max(int(mat.max()), 1)
                ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
                for gi in range(3):
                    for pi in range(3):
                        v = int(mat[gi, pi])
                        ax.text(pi, gi, str(v), ha="center", va="center", fontsize=8,
                                color="white" if v > 0.5 * vmax else "black")
                ax.set_xticks(range(3))
                ax.set_yticks(range(3))
                ax.set_xticklabels(names, fontsize=7)
                ax.set_yticklabels(names, fontsize=7)
            if i == 0:
                ax.set_title(f"{score.upper()} {cond}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{m}\nGT tier", fontsize=8)
            if i == nr - 1:
                ax.set_xlabel("Predicted tier", fontsize=8)
    fig.suptitle("Tier shift (count). MELD: <=14/15-24/>=25. FIB-4: <1.30/1.30-2.67/>2.67. "
                 "Hybrid: MELD uses oracle INR; FIB-4 uses oracle PLT.", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return save_fig(fig, outdir, "F4_tier_shift_heatmaps")


def write_csv(df, outdir, name, written):
    p = outdir / name
    df.to_csv(p, index=False)
    written.append((p, len(df)))


def run(models, split, num_ctx, allow_heldout, outdir):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    _bind_data_dir()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    models = sort_models(models)
    cohort_tax = E.load(split, True)
    cohort_sc = S.load(split, True)

    present, tax, tax_rows, rate_rows, score_rows, shift_rows, shifts = [], {}, [], [], [], [], {}
    for m in models:
        pred = read_pred(m, split, num_ctx)
        if pred is None:
            print(f"SKIP {m}: khong co file ket qua")
            continue
        present.append(m)
        df_t = cohort_tax.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
        long = taxonomy_frame(df_t)
        tax[m] = long
        for var in E.ALL_VARS:
            lv = long[long["variable"] == var]
            cnt = lv["label"].value_counts()
            for lab in E.LABELS:
                tax_rows.append(dict(model=m, split=split, num_ctx=num_ctx, variable=var, label=lab,
                                     count=int(cnt.get(lab, 0)), n_rows=len(lv),
                                     n_gt_present=int(lv["gt_present"].sum())))
            gp = lv[lv["gt_present"]]
            k = int((gp["label"] == "MATCH").sum())
            p, lo, hi = wilson(k, len(gp))
            rate_rows.append(dict(model=m, params_b=params_b(m) if params_b(m) is not None else float("nan"),
                                  split=split, num_ctx=num_ctx, variable=var, metric="match_rate",
                                  numerator=k, denominator=len(gp), rate=p, ci95_low=lo, ci95_high=hi))
            g = lv[lv["grounded"]]
            k2 = int((g["label"] == "TEMPORAL_ERROR").sum())
            p2, lo2, hi2 = wilson(k2, len(g))
            rate_rows.append(dict(model=m, params_b=params_b(m) if params_b(m) is not None else float("nan"),
                                  split=split, num_ctx=num_ctx, variable=var, metric="temporal_rate_grounded",
                                  numerator=k2, denominator=len(g), rate=p2, ci95_low=lo2, ci95_high=hi2))
        df_s = cohort_sc.merge(pred, on="note_id", how="left", suffixes=("", "_run"))
        rows, srows, sh = score_block(df_s, m, split, num_ctx)
        score_rows += rows
        shift_rows += srows
        shifts.update(sh)

    if not present:
        sys.exit("Khong co file ket qua nao cho cac model da chon.")

    written = []
    tax_df = pd.DataFrame(tax_rows)
    rates_df = pd.DataFrame(rate_rows)
    write_csv(tax_df, outdir, "table_taxonomy_labels.csv", written)
    write_csv(rates_df, outdir, "table_match_temporal_rates.csv", written)
    write_csv(pd.DataFrame(score_rows), outdir, "table_score_impact.csv", written)
    write_csv(pd.DataFrame(shift_rows), outdir, "table_tier_shift.csv", written)

    fig_paths = []
    fig_paths += fig_taxonomy(tax, present, outdir)
    sized = [m for m in present if params_b(m) is not None]
    for m in present:
        if params_b(m) is None:
            print(f"WARN {m}: khong doc duoc kich thuoc, bo khoi F2/F3")
    fig_paths += fig_match(rates_df, sized, outdir)
    fig_paths += fig_temporal(rates_df, sized, outdir)
    fig_paths += fig_shift(shifts, present, outdir)

    print(f"split={split} num_ctx={num_ctx} models_co_file={len(present)}/{len(models)}")
    for p in fig_paths:
        print(f"wrote {p}")
    for p, n in written:
        print(f"wrote {p} rows={n}")
    return fig_paths + [p for p, _ in written]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--outdir", default=None, help="mac dinh: DATA_DIR/figures_v5")
    a = ap.parse_args(argv)
    if a.split == "test_heldout" and not a.allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    outdir = Path(a.outdir) if a.outdir else DATA_DIR / "figures_v5"
    return run(a.models, a.split, a.num_ctx, a.allow_heldout, outdir)


if __name__ == "__main__":
    main()
