#!/bin/bash
# G0: IN SHA-256 CUA 6 FILE v5_*_test_heldout_ctx16384.csv (chi in ma bam + ten file + so dong; KHONG in noi dung) de ghi vao DECISIONS (tai lap
# nhan theo model cua mau lam giau Layer B). Ghi ket qua vao outputs/g0_inbox/hashes/v5_hashes.txt sau khi kiem khong co note_id; ghi DONE/FAILED.
# Dung: bash scripts/hash_v5_files.sh <THU_MUC_DU_LIEU>
set -u
DATA="${1:?Thieu thu muc du lieu}"
WS="$(cd "$(dirname "$0")/.." && pwd)"
INBOX="${H_INBOX:-$WS/outputs/g0_inbox/hashes}"
mkdir -p "$INBOX"; rm -f "$INBOX/DONE" "$INBOX/FAILED"
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT
echo "SHA-256 cua file ket qua v5 held-out (tinh $(date '+%Y-%m-%d %H:%M'); chi ma bam + so dong, khong noi dung)" > "$OUT"
miss=0
for m in qwen3_1.7b qwen3_4b qwen3_8b qwen3_14b gemma3_12b llama3.1_8b; do
  f="$DATA/v5_${m}_test_heldout_ctx16384.csv"
  if [ -f "$f" ]; then
    printf '%s  %s  dong=%s\n' "$(shasum -a 256 "$f" | cut -d' ' -f1)" "$(basename "$f")" "$(wc -l < "$f" | tr -d ' ')" >> "$OUT"
  else
    echo "THIEU  $(basename "$f")" >> "$OUT"; miss=1
  fi
done
if grep -qE '\b1[0-9]{7}-DS-[0-9]+' "$OUT"; then echo "CANH BAO: co note_id -> KHONG chep" > "$INBOX/FAILED"; exit 1; fi
cp "$OUT" "$INBOX/v5_hashes.txt"
cat "$OUT"
if [ $miss = 0 ]; then date > "$INBOX/DONE"; else echo "thieu file" > "$INBOX/FAILED"; exit 1; fi
