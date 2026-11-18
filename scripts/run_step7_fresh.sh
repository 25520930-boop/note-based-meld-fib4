#!/bin/bash
# Buoc 7 tap test moi (RUN_REQUEST_fresh.md 7a-7d) gop thanh MOT lenh tuan tu. Chi dieu phoi, khong goi Ollama,
# khong can file C1. Nguoi dung chay (cong G0): bash scripts/run_step7_fresh.sh
# 7a lech bam/loi -> DUNG ngay (khong chay 7b-7d). Moi lenh giu NGUYEN dong lenh trong RUN_REQUEST_fresh.md.
set -u
DATA=/Volumes/meld_data/fresh
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS" || exit 1
MODELS="qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b gemma3:12b llama3.1:8b"
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }

say "7a run_analyses_v5.sh"
bash scripts/run_analyses_v5.sh "$DATA" ~/meld/fresh_analysis || { say "7a LOI -> DUNG"; exit 1; }

say "7b post hoc"
mkdir -p ~/meld/fresh_posthoc
export MELD_DATA_DIR="$DATA"
python3 -W ignore scripts/tier_confusion.py --split test_heldout --allow-heldout --models $MODELS > ~/meld/fresh_posthoc/tier_confusion.txt 2>&1 || say "7b tier_confusion LOI"
python3 -W ignore scripts/inr_baseline_meld.py --split test_heldout --allow-heldout > ~/meld/fresh_posthoc/inr_baseline_meld.txt 2>&1 || say "7b inr_baseline_meld LOI"
python3 -W ignore scripts/missing_inputs_by_variable.py --split test_heldout --allow-heldout > ~/meld/fresh_posthoc/missing_inputs_by_variable.txt 2>&1 || say "7b missing_inputs_by_variable LOI"
python3 -W ignore scripts/patient_cluster_bootstrap.py --allow-heldout --models $MODELS > ~/meld/fresh_posthoc/patient_cluster_bootstrap.txt 2>&1 || say "7b patient_cluster_bootstrap LOI"

say "7c chain_phase3_posthoc.sh"
P3_INBOX=outputs/g0_inbox/fresh/decompose P3_RUN=~/meld/fresh_decompose bash scripts/chain_phase3_posthoc.sh "$DATA" || say "7c LOI (xem outputs/g0_inbox/fresh/decompose/FAILED)"

say "7d quet note_id + chep"
for d in fresh_analysis fresh_posthoc; do
  mkdir -p outputs/g0_inbox/fresh/$d
  for f in ~/meld/$d/*.txt; do
    [ -f "$f" ] || continue
    if grep -qE '\b1[0-9]{7}-DS-[0-9]+' "$f"; then echo "CO note_id, KHONG chep: $f"; else cp "$f" outputs/g0_inbox/fresh/$d/; fi
  done
done
for f in ~/meld/fresh_night*.txt; do
  if grep -qE '\b1[0-9]{7}-DS-[0-9]+' "$f"; then echo "CO note_id, KHONG chep: $f"; else cp "$f" outputs/g0_inbox/fresh/; fi
done
say "XONG BUOC 7"
