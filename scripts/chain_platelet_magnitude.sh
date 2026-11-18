#!/bin/bash
# G0: Platelet FABRICATION theo bac do lon pred/GT (platelet_fab_magnitude.py; qwen3:8b va qwen3:1.7b; MO TA post-hoc; chi doc CSV, khong goi Ollama,
# chay song song voi C1 duoc). Ghi tong hop vao outputs/g0_inbox/platelet_magnitude/ sau khi kiem khong co note_id; ghi DONE/FAILED.
# Dung: bash scripts/chain_platelet_magnitude.sh <THU_MUC_DU_LIEU>
set -u
DATA="${1:?Thieu thu muc du lieu}"
WS="$(cd "$(dirname "$0")/.." && pwd)"
INBOX="${PM_INBOX:-$WS/outputs/g0_inbox/platelet_magnitude}"
mkdir -p "$INBOX"; rm -f "$INBOX/DONE" "$INBOX/FAILED"
OUT="$(mktemp)"; trap 'rm -f "$OUT"' EXIT
export MELD_DATA_DIR="$DATA"
cd "$WS" || exit 1
for m in qwen3_8b qwen3_1.7b; do
  [ -f "$DATA/v5_${m}_test_heldout_ctx16384.csv" ] || { echo "THIEU v5_${m}_test_heldout_ctx16384.csv" > "$INBOX/FAILED"; exit 1; }
done
shasum -a 256 scripts/platelet_fab_magnitude.py > "$OUT.prov"
python3 -W ignore scripts/platelet_fab_magnitude.py --models qwen3:8b qwen3:1.7b --split test_heldout --allow-heldout > "$OUT" 2>&1 \
  || { cp "$OUT" "$INBOX/platelet_fab_magnitude_error.txt"; echo "script loi" > "$INBOX/FAILED"; exit 1; }
if grep -qE '\b1[0-9]{7}-DS-[0-9]+' "$OUT"; then echo "CANH BAO: co note_id -> KHONG chep" > "$INBOX/FAILED"; exit 1; fi
cp "$OUT" "$INBOX/platelet_fab_magnitude_heldout.txt"; cp "$OUT.prov" "$INBOX/provenance.txt"; rm -f "$OUT.prov"
cat "$OUT"
date > "$INBOX/DONE"
