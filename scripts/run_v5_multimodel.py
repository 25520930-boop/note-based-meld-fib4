#!/usr/bin/env python3
"""Chay prompt v5 tren cohort bang mot hoac nhieu model Ollama. File moi.

An toan: thu muc du lieu lay tu bien moi truong MELD_DATA_DIR (mac dinh data_synth/). Ket qua ghi vao
thu muc do (v5_<model>_<split>_ctx<num_ctx>.csv), moi note ghi NGAY (chay tiep duoc neu dung giua chung). Khong luu
raw response hay note. Stdout chi in so tong hop (khong note_id, khong note_text, khong noi dung loi).
Cot error: ten loai loi.

Chay (synthetic):
  python3 scripts/run_v5_multimodel.py --models qwen3:14b --split dev_tuning --limit 5
Chay that: xem outputs/RUN_REQUEST_v5*.md (cong G0, nguoi dung chay).
G6: --split test_heldout bi chan, chi mo bang --allow-heldout SAU KHI dong bang v5.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
OLLAMA = "http://localhost:11434"
SEED = 42
NUM_CTX = 16384  # do 10/10: prompt v5 dai nhat 11.933 token (measure_prompt_tokens_v5.py)
NEAR_CTX = 0.95  # prompt_eval_count >= 95% num_ctx -> co the bi cat (Ollama cat im lang)
TIMEOUT = 900
MAX_CONSEC_TRANSIENT = 3  # loi tam thoi lien tiep -> dung han (Ollama chet / het RAM)
# Loi do output cua model (tat dinh o temperature 0): tinh la xong, khong chay lai.
MODEL_OUTPUT_ERRORS = {"ParseError", "BadKeys", "BadType"}
PRED_COLS = [f"{v}_pred" for v in P.VARIABLES]
COLS = (["note_id", "model", "digest", "quant", "ollama_version", "prompt_version", "seed", "num_ctx"]
        + PRED_COLS + ["prompt_eval_count", "eval_count", "note_chars", "total_ms", "near_ctx_limit", "error"])


def http_chat(model, messages):
    r = requests.post(f"{OLLAMA}/api/chat", timeout=TIMEOUT, json={
        "model": model, "messages": messages, "stream": False, "think": False,
        "format": P.SCHEMA, "keep_alive": "30m",
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX}})
    r.raise_for_status()
    return r.json()


def model_meta(model):
    """(ollama_version, digest, quant); loi -> chuoi rong."""
    ver = digest = quant = ""
    try:
        ver = requests.get(f"{OLLAMA}/api/version", timeout=10).json().get("version", "")
        for m in requests.get(f"{OLLAMA}/api/tags", timeout=10).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                digest = m.get("digest", "")
                quant = m.get("details", {}).get("quantization_level", "")
    except Exception:
        pass
    return ver, digest, quant


def parse_response(resp):
    """-> (dict 8 pred hoac None, ten loai loi hoac '')."""
    try:
        data = json.loads(resp["message"]["content"])
    except Exception:
        return None, "ParseError"
    if not isinstance(data, dict) or set(data) != set(P.VARIABLES):
        return None, "BadKeys"
    out = {}
    for v in P.VARIABLES:
        x = data[v]
        if x is None:
            out[v] = None
        elif isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return None, "BadType"
        else:
            out[v] = float(x)
    return out, ""


def load_cohort(split, limit, allow_heldout):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    cohort = pd.read_csv(DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    ids = set(sp.loc[sp["dataset_split"] == split, "note_id"])
    cohort = cohort[cohort["note_id"].isin(ids)].sort_values("note_id")
    return cohort.head(limit) if limit else cohort


def is_done(err):
    """Xong = thanh cong hoac loi do output model. Loi tam thoi (timeout, mat ket noi) -> chay lai."""
    err = "" if pd.isna(err) else str(err)
    return err == "" or err in MODEL_OUTPUT_ERRORS


def latest_rows(df):
    """File giu moi lan thu (ca loi tam thoi duoc ghi them dong moi); phan tich dung dong cuoi moi note."""
    return df.drop_duplicates("note_id", keep="last")


def run_model(model, cohort, split, chat_fn=http_chat, meta_fn=model_meta):
    out_file = DATA_DIR / f"v5_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{NUM_CTX}.csv"
    done = set()
    if out_file.exists():
        prev = latest_rows(pd.read_csv(out_file, dtype={"note_id": str}))
        done = set(prev.loc[prev["error"].map(is_done), "note_id"])
    else:
        pd.DataFrame(columns=COLS).to_csv(out_file, index=False)
    ver, digest, quant = meta_fn(model)
    consec = 0
    for _, row in cohort[~cohort["note_id"].isin(done)].iterrows():
        rec = {c: "" for c in COLS}
        rec.update(note_id=row["note_id"], model=model, digest=digest, quant=quant,
                   ollama_version=ver, prompt_version=P.PROMPT_VERSION, seed=SEED, num_ctx=NUM_CTX,
                   note_chars=len(str(row["note_text"])))
        t0 = time.time()
        try:
            resp = chat_fn(model, P.build_messages(row["note_text"]))
            preds, err = parse_response(resp)
            rec["prompt_eval_count"] = resp.get("prompt_eval_count", "")
            rec["eval_count"] = resp.get("eval_count", "")
            if rec["prompt_eval_count"] != "":
                rec["near_ctx_limit"] = int(rec["prompt_eval_count"] >= NEAR_CTX * NUM_CTX)
            if preds:
                for v in P.VARIABLES:
                    rec[f"{v}_pred"] = "" if preds[v] is None else preds[v]
            rec["error"] = err
        except Exception as e:  # chi ten loai, khong noi dung
            rec["error"] = type(e).__name__
        rec["total_ms"] = int((time.time() - t0) * 1000)
        pd.DataFrame([rec], columns=COLS).to_csv(out_file, mode="a", header=False, index=False)
        consec = 0 if is_done(rec["error"]) else consec + 1
        if consec >= MAX_CONSEC_TRANSIENT:
            sys.exit(f"Dung: {consec} loi tam thoi lien tiep ({rec['error']}). "
                     "Kiem tra Ollama/RAM roi chay lai lenh cu; ca loi se duoc chay lai.")
    return out_file


def unload(model):
    """Giai phong model khoi RAM truoc khi nap model ke tiep."""
    try:
        requests.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


def ollama_ps(model):
    try:
        for m in requests.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return m
    except Exception:
        pass
    return None


def summarize(model, out_file, ps=None):
    raw = pd.read_csv(out_file, dtype={"note_id": str})
    print(f"--- {model} ---")
    if not len(raw):
        print("notes=0")
        return
    df = latest_rows(raw)
    print(f"notes={len(df)} attempts={len(raw)} digest={df['digest'].iloc[0]} "
          f"n_digests={df['digest'].nunique()} quant={df['quant'].iloc[0]} ollama={df['ollama_version'].iloc[0]} n_ollama_versions={df['ollama_version'].nunique()}")
    err = df["error"].fillna("")
    print("errors:", {k: int(v) for k, v in err[err != ""].value_counts().items()} or 0)
    ok = df[err == ""]
    print(f"ok={len(ok)}; near_ctx_limit={int(df['near_ctx_limit'].fillna(0).sum())}")
    print("null_per_var (trong ok):", {v: int(ok[f'{v}_pred'].isna().sum()) for v in P.VARIABLES})
    pe = raw["prompt_eval_count"].dropna()
    if len(pe):
        print(f"prompt_eval_count min/median/max: {int(pe.min())}/{int(statistics.median(pe))}/{int(pe.max())}")
        # Kiem cache tien to: neu lan goi dau lon hon han cac lan sau, prompt_eval_count khong dem phan da cache
        if len(pe) > 1:
            print(f"prompt_eval_count lan goi dau / median cac lan sau: {int(pe.iloc[0])}/{int(statistics.median(pe.iloc[1:]))}")
        nc = raw.loc[pe.index, "note_chars"]
        print(f"ky_tu/token (median, xap xi): {statistics.median(nc / pe):.2f}")
    ms = df["total_ms"].dropna()
    print(f"latency_s median/max: {statistics.median(ms) / 1000:.1f}/{ms.max() / 1000:.1f}")
    if ps:
        print(f"ollama ps: size_bytes={ps.get('size')} size_vram_bytes={ps.get('size_vram')}")


def main():
    global NUM_CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    NUM_CTX = a.num_ctx
    cohort = load_cohort(a.split, a.limit, a.allow_heldout)
    print(f"split={a.split} notes={len(cohort)} prompt={P.PROMPT_VERSION} num_ctx={NUM_CTX}")
    for m in a.models:
        f = run_model(m, cohort, a.split)
        summarize(m, f, ollama_ps(m))
        unload(m)


if __name__ == "__main__":
    main()
