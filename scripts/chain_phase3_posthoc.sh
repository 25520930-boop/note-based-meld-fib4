#!/bin/bash
# PHASE 3 POST-HOC (nguoi dung khoi dong MOT lan = cong G0; KHONG goi Ollama, chi doc CSV v5 -> chay song song voi C1 duoc, vai phut). Lam lan luot:
#   0. Kiem du file dau vao: v5 held-out 6 model (bat buoc), v5think qwen3:8b (tuy chon: thieu thi bo qua phan thinking).
#   1. decompose_tier_loss.py (DECISIONS 2026-10-13 muc 4): phan ra mat tier, 6 model, held-out.
#      Neu co file thinking: chay them voi --prefix v5think cho qwen3:8b (de LengthLimit vao nguyen nhan "loi_model").
#   2. describe_lengthlimit_platelet.py (muc 5): LengthLimit thinking theo do dai note; Platelet Fab theo model.
#   3. Chep KET QUA TONG HOP (.txt) vao outputs/g0_inbox/decompose/ SAU KHI kiem khong co note_id dang MIMIC; co thi KHONG chep.
#      Ghi DONE (hoac FAILED) khi ket thuc.
# Ma bam cua hai script ghi vao provenance (khong bat buoc khop: chua dong bang). Du lieu that va file cap ca KHONG bao gio duoc chep.
# Dung: bash scripts/chain_phase3_posthoc.sh <THU_MUC_DU_LIEU>
set -u
DATA="${1:?Thieu thu muc du lieu}"
WS="$(cd "$(dirname "$0")/.." && pwd)"
# Ghi de de TEST (mac dinh = chay that): P3_INBOX, P3_RUN.
INBOX="${P3_INBOX:-$WS/outputs/g0_inbox/decompose}"
RUN="${P3_RUN:-$HOME/meld/phase3_posthoc_$(date +%Y%m%d_%H%M)}"
mkdir -p "$INBOX" "$RUN"
rm -f "$INBOX/DONE" "$INBOX/FAILED"
LOG="$RUN/chain.log"
export MELD_DATA_DIR="$DATA"
cd "$WS" || exit 1
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

publish() {  # chep file tong hop vao inbox, chan neu co note_id
  for f in "$RUN"/*.txt; do
    [ -f "$f" ] || continue
    if grep -qE '\b1[0-9]{7}-DS-[0-9]+' "$f"; then
      say "CANH BAO: $(basename "$f") co note_id -> KHONG chep"; continue
    fi
    cp "$f" "$INBOX/$(basename "$f")"
  done
}
fail() { say "DUNG: $*"; publish; echo "$*" > "$INBOX/FAILED"; exit 1; }

say "Bat dau phase3 post-hoc. Provenance + kiem file dau vao..."
shasum -a 256 scripts/decompose_tier_loss.py scripts/describe_lengthlimit_platelet.py > "$RUN/provenance.txt" 2>&1
missing=0
for m in qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b gemma3:12b llama3.1:8b; do
  tag="${m//:/_}"
  if [ ! -f "$DATA/v5_${tag}_test_heldout_ctx16384.csv" ]; then echo "THIEU v5_${tag}_test_heldout_ctx16384.csv" >> "$RUN/inputs.txt"; missing=1; fi
done
[ $missing = 0 ] || fail "thieu file v5 held-out (xem inputs.txt)"
HAVE_THINK=0
if [ -f "$DATA/v5think_qwen3_8b_test_heldout_ctx16384.csv" ]; then HAVE_THINK=1; else echo "khong co v5think_qwen3_8b_test_heldout_ctx16384.csv: bo qua phan thinking" >> "$RUN/inputs.txt"; fi
echo "v5 held-out 6 model: du; thinking: $HAVE_THINK" >> "$RUN/inputs.txt"
publish

say "Phan ra mat tier (6 model)..."
python3 -W ignore scripts/decompose_tier_loss.py --split test_heldout --allow-heldout > "$RUN/decompose_tier_loss_heldout.txt" 2>&1 \
  || fail "decompose_tier_loss loi (xem decompose_tier_loss_heldout.txt)"
if [ $HAVE_THINK = 1 ]; then
  python3 -W ignore scripts/decompose_tier_loss.py --prefix v5think --models qwen3:8b --split test_heldout --allow-heldout \
    > "$RUN/decompose_tier_loss_think_qwen3_8b.txt" 2>&1 || fail "decompose_tier_loss (thinking) loi"
fi
publish

say "LengthLimit thinking + Platelet Fab..."
python3 -W ignore scripts/describe_lengthlimit_platelet.py --split test_heldout --allow-heldout > "$RUN/describe_lengthlimit_platelet_heldout.txt" 2>&1 \
  || fail "describe_lengthlimit_platelet loi (xem describe_lengthlimit_platelet_heldout.txt)"
publish
say "XONG."
date > "$INBOX/DONE"
