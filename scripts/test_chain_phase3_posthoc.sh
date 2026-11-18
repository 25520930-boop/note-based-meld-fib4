#!/bin/bash
# Test end-to-end chain_phase3_posthoc.sh tren ban sao data_synth/ (khong Ollama, khong dung /Volumes/meld_data).
# Inbox va thu muc chay la thu muc tam (KHONG phai outputs/g0_inbox that). Dung: bash scripts/test_chain_phase3_posthoc.sh
set -u
WS="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/data"
cp "$WS/data_synth/mimic_cohort_500.csv" "$WS/data_synth/mimic_cohort_split_500.csv" "$T/data/"
python3 -W ignore - "$T/data" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
sp = pd.read_csv(d + "/mimic_cohort_split_500.csv", dtype={"note_id": str}); sp["gender"] = "F"; sp.to_csv(d + "/mimic_cohort_split_500.csv", index=False)
co = pd.read_csv(d + "/mimic_cohort_500.csv", dtype={"note_id": str})
g = co[co["note_id"].isin(sp.loc[sp["dataset_split"] == "test_heldout", "note_id"])].reset_index(drop=True)
V = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
def mk(prompt=None):
    x = pd.DataFrame({"note_id": g["note_id"], "error": ""})
    for v in V: x[f"{v}_pred"] = g[v]
    x["platelet_pred"] = 987654.0
    if prompt is not None: x["prompt_eval_count"] = prompt
    return x
for tag in ("qwen3_1.7b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "gemma3_12b", "llama3.1_8b"):
    mk([1000.0 * (i + 1) for i in range(len(g))]).to_csv(f"{d}/v5_{tag}_test_heldout_ctx16384.csv", index=False)
th = mk([1000.0 * (i + 1) for i in range(len(g))]); th["error"] = ["LengthLimit" if i >= len(g) - 3 else "" for i in range(len(g))]
th["thinking_chars"] = 100; th.to_csv(f"{d}/v5think_qwen3_8b_test_heldout_ctx16384.csv", index=False)
PY
fail=0
chk() { if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; fail=1; fi; }
cd "$WS"

P3_INBOX="$T/inbox" P3_RUN="$T/run" bash scripts/chain_phase3_posthoc.sh "$T/data" > "$T/chain.txt" 2>&1
echo "chain exit=$?"; tail -2 "$T/chain.txt"
chk "co DONE"                         '[ -f "$T/inbox/DONE" ] && [ ! -f "$T/inbox/FAILED" ]'
chk "provenance co 2 script"          '[ "$(wc -l < "$T/inbox/provenance.txt" 2>/dev/null || echo 0)" -ge 0 ] && [ "$(grep -c "scripts/" "$T/run/provenance.txt")" = 2 ]'
chk "decompose 6 model"               '[ "$(grep -c "^--- " "$T/inbox/decompose_tier_loss_heldout.txt")" = 6 ]'
chk "decompose thinking qwen3:8b"     'grep -q "prefix=v5think" "$T/inbox/decompose_tier_loss_think_qwen3_8b.txt" && grep -q "loi_model=" "$T/inbox/decompose_tier_loss_think_qwen3_8b.txt"'
chk "describe: LengthLimit + Fab"     'grep -q "LengthLimit=3" "$T/inbox/describe_lengthlimit_platelet_heldout.txt" && grep -q "qwen3:8b .*Fab=" "$T/inbox/describe_lengthlimit_platelet_heldout.txt"'
chk "khong ghi vao g0_inbox that"     '[ ! -e "$WS/outputs/g0_inbox/decompose/DONE" ]'

# thieu file v5 -> FAILED, khong chay script
mkdir -p "$T/data2"; cp "$T/data"/*.csv "$T/data2/"; rm "$T/data2/v5_gemma3_12b_test_heldout_ctx16384.csv"
P3_INBOX="$T/inbox2" P3_RUN="$T/run2" bash scripts/chain_phase3_posthoc.sh "$T/data2" > "$T/chain2.txt" 2>&1
chk "thieu file -> FAILED, khong DONE" '[ -f "$T/inbox2/FAILED" ] && [ ! -f "$T/inbox2/DONE" ] && [ ! -f "$T/run2/decompose_tier_loss_heldout.txt" ]'

# khong co file thinking -> van DONE, bo qua phan thinking
mkdir -p "$T/data3"; cp "$T/data"/*.csv "$T/data3/"; rm "$T/data3/v5think_qwen3_8b_test_heldout_ctx16384.csv"
P3_INBOX="$T/inbox3" P3_RUN="$T/run3" bash scripts/chain_phase3_posthoc.sh "$T/data3" > "$T/chain3.txt" 2>&1
chk "khong thinking -> van DONE"      '[ -f "$T/inbox3/DONE" ] && [ ! -f "$T/inbox3/decompose_tier_loss_think_qwen3_8b.txt" ] && grep -q "bo qua phan thinking" "$T/inbox3/inputs.txt"'

# publish phai CHAN file co note_id dang MIMIC (id gia)
mkdir -p "$T/run4"; echo "ca 19999999-DS-1" > "$T/run4/leak.txt"
P3_INBOX="$T/inbox4" P3_RUN="$T/run4" bash scripts/chain_phase3_posthoc.sh "$T/data" > "$T/chain4.txt" 2>&1
chk "publish chan file co note_id"    '[ ! -e "$T/inbox4/leak.txt" ] && grep -q "CANH BAO: leak.txt" "$T/chain4.txt" && [ -f "$T/inbox4/DONE" ]'
[ $fail = 0 ] && echo "ALL PASS" || { echo "CO LOI"; exit 1; }
