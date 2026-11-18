#!/bin/bash
# LAYER B: RUT MAU (nguoi dung khoi dong MOT lan = cong G0; KHONG goi Ollama; chi doc CSV; chay vai giay).
# Chi chay SAU KHI prompt C1 da dong bang (DECISIONS 2026-10-11 Q6) -> script kiem outputs/frozen_hashes_c1.sha256, lech thi DUNG.
#   1. sample_layer_b.py --split test_heldout --n 50 --c1-frozen   (mau ngau nhien don gian, seed 20261011)
#   2. sample_layer_b_enriched.py --models <MODEL...> --split test_heldout --allow-heldout --exclude-ids <mau ngau nhien>
#        --n-temporal 40 --n-stale 10   (mau lam giau, seed 20261012; danh sach MODEL do nguoi dung truyen vao: dinh nghia "it nhat 1 model")
#   3. Tao layer_b_enriched_ids_test_heldout.txt (note_id duy nhat cua mau lam giau) de cong cu gan nhan mo; kiem hai tap note KHONG giao nhau.
#   4. Chep KET QUA TONG HOP (.txt: chi so dem, ten file) vao outputs/g0_inbox/layer_b/ SAU KHI kiem khong co note_id dang MIMIC.
#      Ghi DONE (hoac FAILED). CAC FILE CHUA note_id (ids, enriched csv) o lai trong thu muc du lieu, KHONG chep ra workspace.
# Cac script nay tu choi ghi de file da co (mau phai co dinh); chay lai se FAILED, dung nhu y.
# Dung: bash scripts/chain_layer_b_sample.sh <THU_MUC_DU_LIEU> <MODEL> [<MODEL> ...]
set -u
DATA="${1:?Thieu thu muc du lieu}"; shift
[ $# -ge 1 ] || { echo "Thieu danh sach model cho mau lam giau (vi du: qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b)"; exit 2; }
MODELS=("$@")
WS="$(cd "$(dirname "$0")/.." && pwd)"
# Ghi de de TEST (mac dinh = chay that): LB_INBOX, LB_RUN, LB_N, LB_N_TEMPORAL, LB_N_STALE, LB_HASH_LIST.
INBOX="${LB_INBOX:-$WS/outputs/g0_inbox/layer_b}"
RUN="${LB_RUN:-$HOME/meld/layer_b_sample_$(date +%Y%m%d_%H%M)}"
N="${LB_N:-50}"; NT="${LB_N_TEMPORAL:-40}"; NS="${LB_N_STALE:-10}"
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

say "Bat dau Layer B rut mau. Kiem C1 da dong bang..."
shasum -a 256 -c "${LB_HASH_LIST:-outputs/frozen_hashes_c1.sha256}" > "$RUN/hash_check_c1.txt" 2>&1 || fail "ma bam C1 lech: C1 chua dong bang hoac file bi sua (xem hash_check_c1.txt)"
echo "models mau lam giau: ${MODELS[*]}; n ngau nhien=$N; n_temporal=$NT; n_stale=$NS" > "$RUN/params.txt"

say "1/3 mau ngau nhien ($N ca, seed co dinh)..."
python3 -W ignore scripts/sample_layer_b.py --split test_heldout --n "$N" --c1-frozen > "$RUN/layer_b_sample_random.txt" 2>&1 \
  || fail "sample_layer_b loi hoac da co file (xem layer_b_sample_random.txt)"
publish

say "2/3 mau lam giau ($NT TEMPORAL + $NS STALE; loai cac note cua mau ngau nhien)..."
python3 -W ignore scripts/sample_layer_b_enriched.py --models "${MODELS[@]}" --split test_heldout --allow-heldout \
  --exclude-ids "layer_b_ids_test_heldout_n${N}.txt" --n-temporal "$NT" --n-stale "$NS" > "$RUN/layer_b_sample_enriched.txt" 2>&1 \
  || fail "sample_layer_b_enriched loi hoac da co file (xem layer_b_sample_enriched.txt)"
publish

say "3/3 danh sach note cua mau lam giau (de gan nhan mo) + kiem khong giao..."
python3 -W ignore - "$DATA" "$N" > "$RUN/layer_b_enriched_ids.txt" 2>&1 <<'PY' || fail "tao ids mau lam giau loi hoac giao nhau (xem layer_b_enriched_ids.txt)"
import sys, pandas as pd
from pathlib import Path
d, n = Path(sys.argv[1]), sys.argv[2]
e = pd.read_csv(d / "layer_b_enriched_test_heldout.csv", dtype={"note_id": str})
rnd = set((d / f"layer_b_ids_test_heldout_n{n}.txt").read_text().split())
ids = sorted(set(e["note_id"]))
out = d / "layer_b_enriched_ids_test_heldout.txt"
if out.exists():
    sys.exit("layer_b_enriched_ids_test_heldout.txt da co; khong ghi de")
ov = len(set(ids) & rnd)
if ov:
    sys.exit(f"mau lam giau giao voi mau ngau nhien: {ov} note")
out.write_text("\n".join(ids) + "\n")
print(f"mau lam giau: {len(e)} cap note x bien, {len(ids)} note duy nhat; giao voi mau ngau nhien: {ov}; ids -> {out.name} (o thu muc du lieu)")
PY
publish
say "XONG. File ids o thu muc du lieu: layer_b_ids_test_heldout_n${N}.txt, layer_b_enriched_ids_test_heldout.txt, layer_b_enriched_test_heldout.csv"
date > "$INBOX/DONE"
