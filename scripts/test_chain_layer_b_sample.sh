#!/bin/bash
# Test chain_layer_b_sample.sh tren cohort MINI synthetic tu dung (khong dung data_synth that, khong Ollama, khong /Volumes/meld_data).
# Dung: bash scripts/test_chain_layer_b_sample.sh
set -u
WS="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
# State of the REAL inbox marker before the test (it exists once the real Layer B sampling has been done): the test must
# not create or modify it. (Before 2026-11-18 the check required that the file not exist, which fails after a real run.)
mstate() { python3 -c 'import os,sys; p=sys.argv[1]; print(os.stat(p).st_mtime_ns if os.path.exists(p) else "none")' "$1"; }
REAL_DONE_BEFORE="$(mstate "$WS/outputs/g0_inbox/layer_b/DONE")"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/data"
python3 -W ignore - "$T/data" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
rows, sp = [], []
for i in range(20):
    nid = f"99000{i:03d}-DS-01"
    text = " ".join(f"{v} 1.0 early, {v} 2.0 later." for v in VARS)
    r = {"note_id": nid, "note_text": text, "age_at_admission": 60}
    for v in VARS:
        r[v] = 2.0 if i < 10 else 3.0      # 10 note: GT trong note (TEMPORAL neu pred=1.0); 10 note: GT khong co (STALE)
    rows.append(r); sp.append({"note_id": nid, "dataset_split": "test_heldout", "gender": "F"})
pd.DataFrame(rows).to_csv(d + "/mimic_cohort_500.csv", index=False)
pd.DataFrame(sp).to_csv(d + "/mimic_cohort_split_500.csv", index=False)
for m in ("a", "b"):
    v5 = pd.DataFrame({"note_id": [r["note_id"] for r in rows], "error": ""})
    for v in VARS:
        v5[f"{v}_pred"] = 1.0
    v5.to_csv(f"{d}/v5_qwen3_{m}_test_heldout_ctx16384.csv", index=False)
PY
fail=0
chk() { if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; fail=1; fi; }
cd "$WS"
export LB_N=5 LB_N_TEMPORAL=6 LB_N_STALE=3

LB_INBOX="$T/inbox" LB_RUN="$T/run" bash scripts/chain_layer_b_sample.sh "$T/data" qwen3:a qwen3:b > "$T/chain.txt" 2>&1
echo "chain exit=$?"; tail -2 "$T/chain.txt"
chk "co DONE"                          '[ -f "$T/inbox/DONE" ] && [ ! -f "$T/inbox/FAILED" ]'
chk "ids ngau nhien: 5 note"           '[ "$(wc -l < "$T/data/layer_b_ids_test_heldout_n5.txt" | tr -d " ")" = 5 ]'
chk "enriched csv: 9 hang (6T + 3S)"   '[ "$(tail -n +2 "$T/data/layer_b_enriched_test_heldout.csv" | wc -l | tr -d " ")" = 9 ]'
chk "hai tap note khong giao nhau"     'grep -q "giao voi mau ngau nhien: 0" "$T/inbox/layer_b_enriched_ids.txt"'
chk "ids enriched khong chua id ngau nhien" '[ -z "$(comm -12 <(sort "$T/data/layer_b_ids_test_heldout_n5.txt") <(sort "$T/data/layer_b_enriched_ids_test_heldout.txt"))" ]'
chk "inbox khong chua file ids/csv"    '[ -z "$(ls "$T/inbox" | grep -E "ids_test|enriched_test|\.csv")" ] || ! ls "$T/inbox" | grep -qE "^layer_b_ids_test|^layer_b_enriched_test|\.csv$"'
chk "inbox khong chua note_id gia"     '! grep -rq "99000[0-9][0-9][0-9]-DS" "$T/inbox"'
chk "summary co kich thuoc tang"       'grep -q "stratum T (TEMPORAL_ERROR): size=" "$T/inbox/layer_b_sample_enriched.txt" && grep -q "stratum S (STALE): size=" "$T/inbox/layer_b_sample_enriched.txt"'
chk "khong ghi layer_b that"           '[ "$(mstate "$WS/outputs/g0_inbox/layer_b/DONE")" = "$REAL_DONE_BEFORE" ]'

# chay lai -> mau co dinh, khong ghi de -> FAILED
LB_INBOX="$T/inbox2" LB_RUN="$T/run2" bash scripts/chain_layer_b_sample.sh "$T/data" qwen3:a qwen3:b > "$T/chain2.txt" 2>&1
chk "chay lai -> FAILED (khong ghi de)" '[ -f "$T/inbox2/FAILED" ] && [ ! -f "$T/inbox2/DONE" ]'

# C1 chua dong bang (danh sach bam sai) -> DUNG truoc khi lam gi
printf '%s  scripts/prompt_c1.py\n' "$(printf 0 | shasum -a 256 | cut -d' ' -f1)" > "$T/bad.sha256"
mkdir -p "$T/data3"; cp "$T/data"/mimic_*.csv "$T/data3/"
LB_HASH_LIST="$T/bad.sha256" LB_INBOX="$T/inbox3" LB_RUN="$T/run3" bash scripts/chain_layer_b_sample.sh "$T/data3" qwen3:a > "$T/chain3.txt" 2>&1
chk "bam C1 lech -> FAILED, chua rut mau" '[ -f "$T/inbox3/FAILED" ] && [ ! -e "$T/data3/layer_b_ids_test_heldout_n5.txt" ]'

# thieu danh sach model -> thoat loi
bash scripts/chain_layer_b_sample.sh "$T/data" > "$T/chain4.txt" 2>&1; rc=$?
chk "thieu model -> loi (exit 2)"      '[ $rc = 2 ]'
chk "3 file C1 khong doi"              'shasum -a 256 -c outputs/frozen_hashes_c1.sha256 > /dev/null 2>&1'
[ $fail = 0 ] && echo "ALL PASS" || { echo "CO LOI"; exit 1; }
