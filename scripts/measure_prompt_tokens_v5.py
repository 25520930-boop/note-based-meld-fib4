#!/usr/bin/env python3
"""Dem CHINH XAC so token prompt v5 (system + few-shot + note) cho cac note dai nhat. File moi.

Muc dich: chon num_ctx co dinh cho ca 4 model Qwen3 (cung tokenizer). Khong sinh du doan:
num_predict=1, khong luu output. Stdout chi in so token (khong note_id, khong noi dung).
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/measure_prompt_tokens_v5.py --top 10
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
OLLAMA = "http://localhost:11434"
MEASURE_CTX = 32768  # du lon de khong cat khi do


def count_tokens(model, note_text, post=requests.post):
    r = post(f"{OLLAMA}/api/chat", timeout=600, json={
        "model": model, "messages": P.build_messages(note_text), "stream": False, "think": False,
        "options": {"temperature": 0, "num_ctx": MEASURE_CTX, "num_predict": 1}})
    r.raise_for_status()
    return int(r.json().get("prompt_eval_count", -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    notes = pd.read_csv(DATA_DIR / "mimic_cohort_500.csv", usecols=["note_text"])["note_text"].astype(str)
    longest = notes.loc[notes.str.len().sort_values(ascending=False).index[:a.top]]
    rows = []
    for t in longest:
        try:
            rows.append((len(t), count_tokens(a.model, t)))
        except Exception as e:  # chi ten loai loi
            rows.append((len(t), type(e).__name__))
    toks = [n for _, n in rows if isinstance(n, int) and n > 0]
    print(f"model={a.model} measure_ctx={MEASURE_CTX} top={a.top}")
    print("chars -> prompt_tokens (dai nhat truoc):")
    for c, n in rows:
        print(f"  {c} -> {n}")
    if toks:
        print(f"max_prompt_tokens={max(toks)}; chars/token (top) median="
              f"{sorted(c / n for c, n in rows if isinstance(n, int) and n > 0)[len(toks) // 2]:.2f}")
        print(f"de xuat num_ctx >= {max(toks) + 512} (cho output JSON ~100 token + bien)")
    try:  # giai phong RAM
        requests.post(f"{OLLAMA}/api/generate", json={"model": a.model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


if __name__ == "__main__":
    main()
