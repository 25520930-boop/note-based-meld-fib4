#!/usr/bin/env python3
"""Redraw Figures 2 and 3 of the JMIR manuscript from AGGREGATE tables only (no data access, no note text).

Inputs (written earlier by scripts/make_figures_v5.py at gate G0):
  results/2026-10-23/figures_v5/table_taxonomy_labels.csv       (counts per model x variable x label)
  results/2026-10-23/figures_v5/table_match_temporal_rates.csv  (rates and Wilson CIs per model x variable)
Outputs: results/2026-11-17/figures_jmir/Figure2_taxonomy_labels.{png,pdf}, Figure3_match_temporal_by_size.{png,pdf}
Changes versus the 2026-10-23 drawings (user request 2026-11-17): readable model and variable names, no in-figure titles,
no "GT" wording on axes, a single combined Figure 3 (left column Match, right column TEMPORAL_ERROR) as the caption states.
Values are not recomputed: proportions = count / n_gt_present; rates and CIs are read as stored.
Figures 1, S1 and S2 redrawn the same way (user request 2026-11-17, second round): no in-figure titles; labels
"note-only", "oracle-assisted", "Qwen3 1.7B", "FIB-4", "Reference tier"; no section symbol; Figure S1 names the samples as
the paper does and adds the separate replication set. Inputs (aggregate only):
  Figure 1:  results/2026-10-20/tier_confusion.txt (parsed with scripts/make_fig_tier_its.parse)
  Figure S2: results/2026-10-23/figures_v5/table_tier_shift.csv (counts per model x score x condition x tier pair)
  Figure S1: counts from the caption sources listed in FLOW_SOURCES (no file is read for the drawing itself)
Cross-checks (assert): Figure S2 MELD cells equal the computable cells of Figure 1 for the four Qwen3 models; Figure 1
ranges equal the numbers quoted in Results (Severity tiers under intention-to-score).
Usage: python3 scripts/make_figures_jmir.py [figure2 figure3 figure1 figureS1 figureS2]   (default: all)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results/2026-10-23/figures_v5"
OUT = ROOT / "results/2026-11-17/figures_jmir"
MODELS = ["qwen3:1.7b", "qwen3:4b", "qwen3:8b", "qwen3:14b"]
MODEL_NAME = {"qwen3:1.7b": "Qwen3 1.7B", "qwen3:4b": "Qwen3 4B", "qwen3:8b": "Qwen3 8B", "qwen3:14b": "Qwen3 14B"}
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "alt", "ast", "platelet"]
VAR_NAME = {"creatinine": "Creatinine", "bilirubin": "Bilirubin", "sodium": "Sodium", "inr": "INR", "albumin": "Albumin",
            "alt": "ALT", "ast": "AST", "platelet": "Platelet count"}
LABELS = ["MATCH", "TEMPORAL_ERROR", "EXTRACTION_ERROR", "FABRICATION", "OMISSION", "FAITHFUL_MISSING", "GT_STALE", "MODEL_ERROR"]
COLORS = ["#009E73", "#E69F00", "#56B4E9", "#D55E00", "#CC79A7", "#F0E442", "#0072B2", "#999999"]  # Okabe-Ito


def figure2():
    t = pd.read_csv(SRC / "table_taxonomy_labels.csv")
    t = t[t["split"] == "test_heldout"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), sharey=True)
    order = VARS[::-1]
    for ax, m in zip(axes, MODELS):
        sub = t[t["model"] == m]
        left = [0.0] * len(order)
        for lab, col in zip(LABELS, COLORS):
            vals = []
            for v in order:
                r = sub[(sub["variable"] == v) & (sub["label"] == lab)]
                den = float(sub[sub["variable"] == v]["n_gt_present"].iloc[0])
                vals.append(float(r["count"].iloc[0]) / den if len(r) else 0.0)
            ax.barh(range(len(order)), vals, left=left, color=col, label=lab, edgecolor="white", linewidth=0.4)
            left = [a + b for a, b in zip(left, vals)]
        assert all(abs(x - 1) < 1e-9 for x in left), (m, left)  # labels partition the notes with a reference value
        ax.set_title(MODEL_NAME[m])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Proportion of notes")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([VAR_NAME[v] for v in order])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure2_taxonomy_labels.{ext}", dpi=300)
    plt.close(fig)


def figure3():
    t = pd.read_csv(SRC / "table_match_temporal_rates.csv")
    t = t[t["split"] == "test_heldout"]
    sizes = [1.7, 4, 8, 14]
    fig, axes = plt.subplots(len(VARS), 2, figsize=(8, 15), sharex=True)
    for i, v in enumerate(VARS):
        for j, (metric, ylab) in enumerate((("match_rate", "Match"), ("temporal_rate_grounded", "TEMPORAL_ERROR"))):
            ax = axes[i, j]
            sub = t[(t["variable"] == v) & (t["metric"] == metric)].set_index("model").loc[MODELS]
            y = sub["rate"].to_numpy()
            err = [y - sub["ci95_low"].to_numpy(), sub["ci95_high"].to_numpy() - y]
            ax.errorbar(sizes, y, yerr=err, fmt="o-", color="#0072B2" if j == 0 else "#D55E00", capsize=3)
            ax.set_xscale("log")
            ax.set_xlim(1.3, 18)
            ax.minorticks_off()
            ax.set_xticks(sizes)
            ax.set_xticklabels(["1.7B", "4B", "8B", "14B"])
            ax.set_ylim(0, 1 if j == 0 else 0.5)
            if i == 0:
                ax.set_title("Match (all notes)" if j == 0 else "TEMPORAL_ERROR (latest value in note)")
            if j == 0:
                ax.set_ylabel(VAR_NAME[v])
            if i == len(VARS) - 1:
                ax.set_xlabel("Qwen3 model size (parameters)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure3_match_temporal_by_size.{ext}", dpi=300)
    plt.close(fig)


TIERS = {"meld": ["≤14", "15–24", "≥25"], "fib4": ["<1.30", "1.30–2.67", ">2.67"]}
F1_MODELS = ["qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b", "qwen3:1.7b"]
F1_NAME = {**MODEL_NAME, "gemma3:12b": "Gemma 3 12B", "llama3.1:8b": "Llama 3.1 8B"}


def _tier_matrix():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_fig_tier_its as T
    d = T.parse()
    return {"note-only": d["note-only"], "oracle-assisted": d["hybrid (structured INR)"]}


def _check_figure1(data):
    """Ranges quoted in Results (paper_draft, 'Severity tiers under intention-to-score')."""
    import numpy as np
    five = [m for m in F1_MODELS if m != "qwen3:1.7b"]
    pct = lambda x: round(100 * x, 1)  # noqa: E731
    agree = [pct(np.trace(data["note-only"][m][:, :3]) / 480) for m in five]
    hyb = [pct(np.trace(data["oracle-assisted"][m][:, :3]) / 480) for m in five]
    top = [data["note-only"][m][2] for m in five]
    rec = [pct(data["oracle-assisted"][m][2, 2] / data["oracle-assisted"][m][2].sum()) for m in five]
    assert all(data[c][m].sum() == 480 for c in data for m in F1_MODELS)
    assert (min(agree), max(agree)) == (4.8, 12.1), agree
    assert {int(r.sum()) for r in top} == {67} and (min(r[2] for r in top), max(r[2] for r in top)) == (7, 16)
    assert (min(r[3] for r in top), max(r[3] for r in top)) == (46, 60)
    assert (min(hyb), max(hyb)) == (61.7, 75.8), hyb
    assert (min(rec), max(rec)) == (62.7, 70.1), rec
    return f"Figure 1 checks OK: ITS note-only {min(agree)}-{max(agree)}%; oracle-assisted {min(hyb)}-{max(hyb)}%; >=25 recall {min(rec)}-{max(rec)}%"


def figure1():
    data = _tier_matrix()
    print(_check_figure1(data))
    fig, axes = plt.subplots(2, len(F1_MODELS), figsize=(18, 5.6), constrained_layout=True)
    for r, (cond, mats) in enumerate(data.items()):
        for c, model in enumerate(F1_MODELS):
            ax, m = axes[r, c], mats[model]
            prop = m / m.sum(axis=1, keepdims=True)
            ax.imshow(prop, cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(4):
                    ax.text(j, i, m[i, j], ha="center", va="center", fontsize=10,
                            color="white" if prop[i, j] > 0.6 else "black")
            ax.set_xticks(range(4))
            ax.set_xticklabels(TIERS["meld"] + ["Not\ncomputable"], fontsize=9)
            ax.set_yticks(range(3))
            ax.set_yticklabels(TIERS["meld"], fontsize=9)
            if r == 0:
                ax.set_title(F1_NAME[model], fontsize=11)
            if c == 0:
                ax.set_ylabel(("Note-only" if r == 0 else "Oracle-assisted (reference INR)") + "\nReference tier",
                              fontsize=10)
            if r == 1:
                ax.set_xlabel("Assigned tier", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure1_meld_tier_its.{ext}", dpi=300)
    plt.close(fig)


def figureS2():
    t = pd.read_csv(SRC / "table_tier_shift.csv")
    t = t[t["split"] == "test_heldout"]
    combos = [("meld", "pure", "MELD 3.0, note-only"), ("meld", "hybrid", "MELD 3.0, oracle-assisted"),
              ("fib4", "pure", "FIB-4, note-only"), ("fib4", "hybrid", "FIB-4, oracle-assisted")]
    raw = {"meld": ["<=14", "15-24", ">=25"], "fib4": ["<1.30", "1.30-2.67", ">2.67"]}
    f1 = _tier_matrix()
    fig, axes = plt.subplots(len(MODELS), 4, figsize=(12, 12))
    for i, m in enumerate(MODELS):
        for j, (score, cond, title) in enumerate(combos):
            sub = t[(t["model"] == m) & (t["score"] == score) & (t["condition"] == cond)]
            mat = sub.pivot(index="gt_tier", columns="pred_tier", values="count").reindex(
                index=raw[score], columns=raw[score]).fillna(0).astype(int).to_numpy()
            if score == "meld":  # same counts as the computable cells of Figure 1
                ref = f1["note-only" if cond == "pure" else "oracle-assisted"][m][:, :3]
                assert (mat == ref).all(), (m, cond)
            ax = axes[i, j]
            vmax = max(int(mat.max()), 1)
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
            for gi in range(3):
                for pi in range(3):
                    ax.text(pi, gi, mat[gi, pi], ha="center", va="center", fontsize=10,
                            color="white" if mat[gi, pi] > 0.5 * vmax else "black")
            ax.set_xticks(range(3))
            ax.set_xticklabels(TIERS[score], fontsize=9)
            ax.set_yticks(range(3))
            ax.set_yticklabels(TIERS[score], fontsize=9)
            if i == 0:
                ax.set_title(title, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{MODEL_NAME[m]}\nReference tier", fontsize=10)
            if i == len(MODELS) - 1:
                ax.set_xlabel("Assigned tier", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigureS2_tier_shift_computable.{ext}", dpi=300)
    plt.close(fig)
    print("Figure S2 checks OK: MELD cells equal Figure 1 computable cells for the four Qwen3 models")


FLOW_SOURCES = """500 notes, 500 admissions, 484 patients: results/2026-10-17/cohort_description.txt:8,15
20 development / 480 test: results/2026-10-17/cohort_description.txt:15
6 models x 480: results/2026-10-13 analysis (paper section 2.5); Condition 1 x 480: results/2026-10-13/c1_heldout/eval_c1_heldout.txt:1
thinking 100: results/2026-10-22/compare_think_heldout.txt:1
human annotation 50 notes, two annotators: results/2026-10-13/layer_b/layer_b_sample_random.txt:1; results/2026-11-07/layer_b_interrater.txt:2
40 TEMPORAL_ERROR + 10 GT_STALE pairs: results/2026-10-13/layer_b/layer_b_sample_enriched.txt:4
fresh 480 notes / 480 patients: results/2026-11-13/fresh_select.txt:19
fresh runs: results/2026-11-16/fresh/fresh_posthoc/tier_confusion.txt:1 (6 models); results/2026-11-16/fresh/c1/eval_c1_heldout.txt:1"""


def figureS1():
    from matplotlib.patches import FancyBboxPatch
    boxes = {  # key: (x, y, width, text)
        "src": (0.36, 0.91, 0.56, "MIMIC-IV-Note discharge summaries with all eight laboratory tests\n"
                                  "within 24 h before discharge (inclusion criteria, section 2.1)"),
        "sel": (0.36, 0.70, 0.34, "Original cohort: 500 notes selected by hash order\n(500 admissions, 484 patients)"),
        "dev": (0.10, 0.48, 0.16, "Development set\n20 notes\n(prompt check only;\n0 revision rounds)"),
        "ho": (0.42, 0.48, 0.16, "Test set\n480 notes"),
        "v5": (0.07, 0.15, 0.12, "Main evaluation\n6 models × 480\n(prompt v5.0)"),
        "c1": (0.208, 0.15, 0.12, "Condition 1\n(model computes\nthe score)\nQwen3 4B, 14B × 480"),
        "th": (0.346, 0.15, 0.12, "Thinking\nQwen3 8B\n100 random notes"),
        "ann": (0.484, 0.15, 0.12, "Human annotation\nsample\n50 random notes\n(two annotators)"),
        "adj": (0.64, 0.15, 0.155, "TEMPORAL_ERROR\nadjudication sample\n40 pairs (+10 GT_STALE\npairs, not analysed)\nfrom the other 430 notes"),
        "fr": (0.87, 0.70, 0.20, "Fresh test set (replication,\nsection 2.11): 480 notes,\n480 patients; original notes,\ntheir patients and pilot\nsets excluded"),
        "frr": (0.87, 0.36, 0.20, "6 models × 480\nCondition 1\nQwen3 4B, 14B × 480\n(frozen prompt, models\nand analysis scripts)"),
    }
    arrows = [("src", "sel"), ("sel", "dev"), ("sel", "ho"), ("ho", "v5"), ("ho", "c1"), ("ho", "th"), ("ho", "ann"),
              ("ho", "adj"), ("src", "fr"), ("fr", "frr")]
    h = {"src": 0.11, "fr": 0.19, "frr": 0.19, "adj": 0.19}
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for key, (x, y, w, txt) in boxes.items():
        bh = h.get(key, 0.15)
        rep = key in ("fr", "frr")
        ax.add_patch(FancyBboxPatch((x - w / 2, y - bh / 2), w, bh, boxstyle="round,pad=0.005",
                                    fc="#fdf3e7" if rep else "#eef3f8", ec="#b0651a" if rep else "#2b5d8a", lw=1))
        ax.text(x, y, txt, ha="center", va="center", fontsize=8.5)
    for a, b in arrows:
        (xa, ya, _, _), (xb, yb, _, _) = boxes[a], boxes[b]
        ya -= h.get(a, 0.15) / 2 + 0.005
        yb += h.get(b, 0.15) / 2 + 0.005
        if a == "src" and b == "fr":  # leave the source box from its right edge
            xa, ya = boxes["src"][0] + boxes["src"][2] / 2 + 0.01, boxes["src"][1]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))
    ax.plot([0.745, 0.745], [0.03, 0.80], ls="--", color="#b0651a", lw=0.9)
    ax.text(0.87, 0.06, "Separate; not pooled\nwith the original test set", ha="center", va="center", fontsize=9,
            color="#b0651a", style="italic")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigureS1_study_flow.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["figure2", "figure3", "figure1", "figureS1", "figureS2"]:
        globals()[name]()
    print(f"written to {OUT.relative_to(ROOT)}")
