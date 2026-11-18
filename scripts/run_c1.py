#!/usr/bin/env python3
"""Chay Condition 1 (end-to-end, prompt_c1) - file moi, NHAP chua dong bang.

Tai dung tien ich cua run_v5_multimodel (chi import, file dong bang): metadata, chay tiep, dung khi loi lien tiep.
Ket qua: <data dir>/c1_<model>_<split>_ctx<N>.csv; moi note ghi ngay; khong luu raw/note. Stdout chi so tong hop.
G6: test_heldout bi chan tru --allow-heldout (chi sau khi dong bang prompt_c1).
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/run_c1.py --models qwen3:4b --split dev_tuning
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_c1 as C  # noqa: E402
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

COLS = (["note_id", "model", "digest", "quant", "ollama_version", "prompt_version", "seed", "num_ctx"]
        + [f"{v}_pred" for v in C.VARIABLES] + [f"{s}_pred" for s in C.SCORES]
        + ["prompt_eval_count", "eval_count", "total_ms", "near_ctx_limit", "error"])


def http_chat(model, messages, num_ctx):
    r = requests.post(f"{R.OLLAMA}/api/chat", timeout=R.TIMEOUT, json={
        "model": model, "messages": messages, "stream": False, "think": False,
        "format": C.SCHEMA, "keep_alive": "30m",
        "options": {"temperature": 0, "seed": R.SEED, "num_ctx": num_ctx}})
    r.raise_for_status()
    return r.json()


def parse_response(resp):
    try:
        data = json.loads(resp["message"]["content"])
    except Exception:
        return None, "ParseError"
    keys = C.VARIABLES + C.SCORES
    if not isinstance(data, dict) or set(data) != set(keys):
        return None, "BadKeys"
    out = {}
    for k in keys:
        x = data[k]
        if x is None:
            out[k] = None
        elif isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return None, "BadType"
        else:
            out[k] = float(x)
    return out, ""


def load_cohort(split, limit, allow_heldout):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang prompt_c1 truoc, roi them --allow-heldout.")
    cohort = pd.read_csv(R.DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(R.DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    extra = [c for c in ("gender", "age_at_admission") if c in sp.columns and c not in cohort.columns]
    df = cohort.merge(sp[["note_id", "dataset_split"] + extra], on="note_id")
    if "gender" not in df.columns or "age_at_admission" not in df.columns:
        sys.exit("Thieu cot gender/age_at_admission.")
    df = df[df["dataset_split"] == split].sort_values("note_id")
    return df.head(limit) if limit else df


def run_model(model, cohort, split, num_ctx, chat_fn=http_chat, meta_fn=R.model_meta):
    out_file = R.DATA_DIR / f"c1_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{num_ctx}.csv"
    done = set()
    if out_file.exists():
        prev = R.latest_rows(pd.read_csv(out_file, dtype={"note_id": str}))
        done = set(prev.loc[prev["error"].map(R.is_done), "note_id"])
    else:
        pd.DataFrame(columns=COLS).to_csv(out_file, index=False)
    ver, digest, quant = meta_fn(model)
    consec = 0
    for _, row in cohort[~cohort["note_id"].isin(done)].iterrows():
        rec = {c: "" for c in COLS}
        rec.update(note_id=row["note_id"], model=model, digest=digest, quant=quant, ollama_version=ver,
                   prompt_version=C.PROMPT_VERSION, seed=R.SEED, num_ctx=num_ctx)
        sex = "female" if str(row["gender"]).upper().startswith("F") else "male"
        t0 = time.time()
        try:
            resp = chat_fn(model, C.build_messages(row["note_text"], sex, int(row["age_at_admission"])), num_ctx)
            preds, err = parse_response(resp)
            rec["prompt_eval_count"] = resp.get("prompt_eval_count", "")
            rec["eval_count"] = resp.get("eval_count", "")
            if rec["prompt_eval_count"] != "":
                rec["near_ctx_limit"] = int(rec["prompt_eval_count"] >= R.NEAR_CTX * num_ctx)
            if preds:
                for k, v in preds.items():
                    rec[f"{k}_pred"] = "" if v is None else v
            rec["error"] = err
        except Exception as e:  # chi ten loai
            rec["error"] = type(e).__name__
        rec["total_ms"] = int((time.time() - t0) * 1000)
        pd.DataFrame([rec], columns=COLS).to_csv(out_file, mode="a", header=False, index=False)
        consec = 0 if R.is_done(rec["error"]) else consec + 1
        if consec >= R.MAX_CONSEC_TRANSIENT:
            sys.exit(f"Dung: {consec} loi tam thoi lien tiep ({rec['error']}). Chay lai lenh cu de tiep tuc.")
    return out_file


def summarize(model, out_file):
    df = R.latest_rows(pd.read_csv(out_file, dtype={"note_id": str}))
    err = df["error"].fillna("")
    ok = df[err == ""]
    print(f"--- {model} --- notes={len(df)} errors={ {k: int(v) for k, v in err[err != ''].value_counts().items()} or 0} "
          f"near_ctx_limit={int(df['near_ctx_limit'].fillna(0).sum())} digest={df['digest'].iloc[0]}")
    print("null (trong ok):", {k: int(ok[f'{k}_pred'].isna().sum()) for k in C.VARIABLES + C.SCORES})
    print(f"latency_s median/max: {df['total_ms'].median() / 1000:.1f}/{df['total_ms'].max() / 1000:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-ctx", type=int, default=R.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    cohort = load_cohort(a.split, a.limit, a.allow_heldout)
    print(f"split={a.split} notes={len(cohort)} prompt={C.PROMPT_VERSION} num_ctx={a.num_ctx}")
    for m in a.models:
        f = run_model(m, cohort, a.split, a.num_ctx)
        summarize(m, f)
        R.unload(m)


if __name__ == "__main__":
    main()
