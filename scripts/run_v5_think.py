#!/usr/bin/env python3
"""Chay prompt v5 voi THINKING BAT (think:true) tren mot mau con co dinh. File moi (thi nghiem phu).

Thi nghiem phu da dang ky (DECISIONS 2026-10-11): so sanh thinking on vs off tren cung mau con.
Suy luan giong run_v5_multimodel.run_model (cung prompt_v5.build_messages, cung SCHEMA, seed 42,
temperature 0, num_ctx 16384 mac dinh, keep_alive 30m), chi khac: think=True, timeout 1800 s.
Dung lai cac ham dong bang cua run_v5_multimodel (import, khong sao chep): model_meta, parse_response,
latest_rows, is_done, MODEL_OUTPUT_ERRORS, unload, ollama_ps, summarize.

Quy tac: parse CHI doc resp["message"]["content"]. Thinking chi luu do dai (thinking_chars), KHONG luu
noi dung. Cot them so voi file v5: thinking_chars (0 neu khong co truong thinking).
Output: <DATA_DIR>/v5think_<model>_<split>_ctx<N>.csv (ghi NGAY tung note; chay tiep duoc).
Resume, retry loi tam thoi, dung sau 3 loi tam thoi lien tiep: giong run_v5_multimodel.

An toan: thu muc du lieu lay tu MELD_DATA_DIR (mac dinh data_synth/). Stdout chi in so tong hop.
G6: --split test_heldout bi chan, chi mo bang --allow-heldout (sau khi dong bang v5).

Chay (synthetic, KHONG chay khi Ollama dang ban):
  python3 scripts/run_v5_think.py --models qwen3:8b --split dev --subset think_subset_dev_n100.txt
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
OLLAMA = R.OLLAMA
SEED = R.SEED
NUM_CTX = R.NUM_CTX
NEAR_CTX = R.NEAR_CTX
TIMEOUT = 3600  # luoi an toan; gioi han token (NUM_PREDICT) moi la co che dung chinh. Chot 2026-10-11 tu dev
MAX_CONSEC_TRANSIENT = R.MAX_CONSEC_TRANSIENT
# Thinking co the khong dung (lap vo han o temperature 0). Gioi han token sinh (thinking + tra loi);
# cham gioi han = model THAT BAI (LengthLimit), tinh nhu loi output model, KHONG chay lai. Chot 2026-10-11 tu dev.
NUM_PREDICT = 8192
MODEL_OUTPUT_ERRORS = set(R.MODEL_OUTPUT_ERRORS) | {"LengthLimit"}


def is_done(err):
    err = "" if pd.isna(err) else str(err)
    return err == "" or err in MODEL_OUTPUT_ERRORS
COLS = R.COLS + ["thinking_chars"]


def think_chat(model, messages):
    """Giong R.http_chat nhung think=True. NUM_CTX doc tu bien module (main co the doi)."""
    r = requests.post(f"{OLLAMA}/api/chat", timeout=TIMEOUT, json={
        "model": model, "messages": messages, "stream": False, "think": True,
        "format": P.SCHEMA, "keep_alive": "30m",
        "options": {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}})
    r.raise_for_status()
    return r.json()


def thinking_chars(resp):
    """Do dai truong thinking (ky tu). Khong tra ve noi dung. Khong co -> 0."""
    msg = resp.get("message") or {}
    t = msg.get("thinking")
    return len(t) if isinstance(t, str) else 0


def out_path(model, split, num_ctx=None):
    n = NUM_CTX if num_ctx is None else num_ctx
    return DATA_DIR / f"v5think_{model.replace(':', '_').replace('/', '_')}_{split}_ctx{n}.csv"


def load_subset(subset, split):
    """Doc danh sach note_id cua mau con. Ten file phai bat dau bang think_subset_<split>_n."""
    p = Path(subset).expanduser()
    if not p.is_absolute() and not p.exists():
        p = DATA_DIR / p
    if not p.exists():
        sys.exit("Khong tim thay file --subset.")
    if not p.name.startswith(f"think_subset_{split}_n"):
        sys.exit(f"--subset phai co ten think_subset_{split}_n<N>.txt (khop --split).")
    ids = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != len(set(ids)):
        sys.exit("--subset co note_id trung lap.")
    return ids


def load_cohort(split, subset, allow_heldout, limit=0):
    if split == "test_heldout" and not allow_heldout:
        sys.exit("G6: test_heldout bi chan. Dong bang v5 truoc, roi them --allow-heldout.")
    cohort = pd.read_csv(DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    ids = set(sp.loc[sp["dataset_split"] == split, "note_id"])
    want = set(subset)
    missing = len(want - ids)
    if missing:
        sys.exit(f"Tu choi: {missing} note trong --subset khong thuoc split '{split}'.")
    cohort = cohort[cohort["note_id"].isin(want)].sort_values("note_id")
    if len(cohort) != len(want):
        sys.exit(f"Tu choi: chi tim thay {len(cohort)}/{len(want)} note cua --subset trong cohort.")
    return cohort.head(limit) if limit else cohort


def run_think(model, cohort, split, chat_fn=None, meta_fn=None):
    chat_fn = chat_fn or think_chat
    meta_fn = meta_fn or R.model_meta
    out_file = out_path(model, split)
    done = set()
    if out_file.exists():
        prev = R.latest_rows(pd.read_csv(out_file, dtype={"note_id": str}))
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
            preds, err = R.parse_response(resp)
            if resp.get("done_reason") == "length":
                preds, err = None, "LengthLimit"
            rec["prompt_eval_count"] = resp.get("prompt_eval_count", "")
            rec["eval_count"] = resp.get("eval_count", "")
            rec["thinking_chars"] = thinking_chars(resp)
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


def summarize_think(model, out_file, ps=None):
    R.summarize(model, out_file, ps)
    raw = pd.read_csv(out_file, dtype={"note_id": str})
    if not len(raw):
        return
    df = R.latest_rows(raw)
    ev = pd.to_numeric(df["eval_count"], errors="coerce").dropna()
    th = pd.to_numeric(df["thinking_chars"], errors="coerce").dropna()
    if len(ev):
        print(f"eval_count median/max: {int(ev.median())}/{int(ev.max())}")
    if len(th):
        print(f"thinking_chars median/max: {int(th.median())}/{int(th.max())}; "
              f"so note thinking_chars=0: {int((th == 0).sum())}")


def main(argv=None):
    global NUM_CTX
    ap = argparse.ArgumentParser(description="Prompt v5 voi thinking bat tren mau con (thi nghiem phu).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--subset", required=True, help="file think_subset_<split>_n<N>.txt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    NUM_CTX = a.num_ctx
    subset = load_subset(a.subset, a.split)
    cohort = load_cohort(a.split, subset, a.allow_heldout, a.limit)
    print(f"split={a.split} subset_notes={len(cohort)} prompt={P.PROMPT_VERSION} think=on "
          f"num_ctx={NUM_CTX} timeout_s={TIMEOUT}")
    for m in a.models:
        f = run_think(m, cohort, a.split)
        summarize_think(m, f, R.ollama_ps(m))
        R.unload(m)


if __name__ == "__main__":
    main()
