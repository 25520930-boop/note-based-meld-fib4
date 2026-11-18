#!/usr/bin/env python3
"""Ve Figure 3: ma tran tier MELD 3.0 theo intention-to-score (co cot 'khong tinh duoc'), note-only va hybrid.
Chi doc so tong hop da co trong results/2026-10-20/tier_confusion.txt (khong doc du lieu that). Ghi PNG/PDF vao results/2026-10-23/figures_v5/.
Chay: python3 scripts/make_fig_tier_its.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WS = Path(__file__).resolve().parent.parent
SRC = WS / "results/2026-10-20/tier_confusion.txt"
OUT = WS / "results/2026-10-23/figures_v5"
MODELS = ["qwen3:4b", "qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.1:8b", "qwen3:1.7b"]
LABEL = {"qwen3:4b": "Qwen3 4B", "qwen3:8b": "Qwen3 8B", "qwen3:14b": "Qwen3 14B",
         "gemma3:12b": "Gemma 3 12B", "llama3.1:8b": "Llama 3.1 8B", "qwen3:1.7b": "Qwen3 1.7B"}
ROW_RE = re.compile(r"^\s+(\S+)\s+((?:\d+\s+){3}\d+)\s*\|\s*((?:\d+\s+){3}\d+)\s*\|\s*((?:\d+\s*){4})$")


def parse():
    """-> {condition: {model: 3x4 array}} cho khoi MELD (hai khoi confusion dau tien: pure, hybrid)."""
    blocks, cur = [], None
    for line in SRC.read_text(encoding="utf-8").split("\n"):
        if line.startswith("===== FIB-4"):
            break
        if "confusion (rows = GT tier" in line:
            cur = {}
            blocks.append(cur)
            continue
        m = ROW_RE.match(line)
        if m and cur is not None and m.group(1) in MODELS:
            cur[m.group(1)] = np.array([[int(x) for x in g.split()] for g in m.groups()[1:]])
    assert len(blocks) >= 2 and all(set(MODELS) <= set(b) for b in blocks[:2]), "khong doc du 2 khoi MELD"
    return {"note-only": blocks[0], "hybrid (structured INR)": blocks[1]}


def main():
    data = parse()
    fig, axes = plt.subplots(2, len(MODELS), figsize=(3.0 * len(MODELS), 6.4), constrained_layout=True)
    for r, (cond, mats) in enumerate(data.items()):
        for c, model in enumerate(MODELS):
            ax, m = axes[r, c], mats[model]
            ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(4):
                    ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9,
                            color="white" if m[i, j] / m[i].sum() > 0.6 else "black")
            ax.set_xticks(range(4), ["≤14", "15–24", "≥25", "not\ncomputable"], fontsize=8)
            ax.set_yticks(range(3), ["≤14", "15–24", "≥25"], fontsize=8)
            if r == 0:
                ax.set_title(LABEL[model], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{cond}\nreference tier", fontsize=9)
            if r == 1:
                ax.set_xlabel("assigned tier", fontsize=9)
    fig.suptitle("MELD 3.0 tier, intention-to-score (counts; shading = row proportion), N = 480 test-set notes", fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig3_meld_tier_its.{ext}", dpi=200)
    print("wrote", OUT / "Fig3_meld_tier_its.png")


if __name__ == "__main__":
    main()
