#!/bin/bash
# C1 HELD-OUT (nguoi dung khoi dong MOT lan = cong G0). Lam lan luot:
#   0. Kiem ma bam outputs/frozen_hashes_c1.sha256 (prompt_c1.py, run_c1.py, eval_c1.py) va
#      outputs/frozen_hashes_c1_extra.sha256 (c1_formula_nearest.py) va
#      outputs/frozen_hashes_c1_extra2.sha256 (compare_c1_v5_labs.py, c1_decompose.py); lech -> DUNG.
#   1. Chay C1 held-out 480 ca cho qwen3:4b roi qwen3:14b (chay tiep duoc neu bi ngat: chay lai dung lenh).
#   2. QC (so note, loi, digest, phien ban Ollama, near_ctx) roi cham eval_c1.py (dang ky truoc, DECISIONS 2026-10-13),
#      roi c1_formula_nearest.py (nhan FIB-4 gan nhat + sensitivity bo tuoi >89; MO TA post-hoc),
#      compare_c1_v5_labs.py (4B, 14B) va c1_decompose.py (tach loi trich xuat / so hoc; MO TA).
#      Can co san file v5 held-out cung model (v5_qwen3_{4b,14b}_test_heldout_ctx16384.csv).
#   3. Chep KET QUA TONG HOP (.txt) vao outputs/g0_inbox/c1_heldout/ SAU KHI kiem khong co note_id dang MIMIC; co thi KHONG chep.
#      Ghi DONE (hoac FAILED) khi ket thuc.
# Du lieu that va file cap ca KHONG bao gio duoc chep. File nay KHONG nam trong danh sach dong bang (chi dieu phoi).
# Dung: bash scripts/chain_c1_heldout.sh <THU_MUC_DU_LIEU>
set -u
DATA="${1:?Thieu thu muc du lieu}"
WS="$(cd "$(dirname "$0")/.." && pwd)"
# Ghi de de TEST (mac dinh = chay that): C1_INBOX, C1_RUN, C1_RUN_SCRIPT (driver mo phong thay run_c1.py), C1_EXPECT_N,
# C1_HASH_LIST, C1_HASH_LIST_EXTRA (danh sach bam giả de thu nhanh "lech bam -> DUNG").
INBOX="${C1_INBOX:-$WS/outputs/g0_inbox/c1_heldout}"
RUN="${C1_RUN:-$HOME/meld/c1_heldout_$(date +%Y%m%d_%H%M)}"
RUN_C1="${C1_RUN_SCRIPT:-scripts/run_c1.py}"
EXPECT_N="${C1_EXPECT_N:-480}"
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

say "Bat dau C1 held-out. Kiem ma bam..."
shasum -a 256 -c "${C1_HASH_LIST:-outputs/frozen_hashes_c1.sha256}" > "$RUN/hash_check.txt" 2>&1 || fail "ma bam C1 lech (xem hash_check.txt)"
shasum -a 256 -c "${C1_HASH_LIST_EXTRA:-outputs/frozen_hashes_c1_extra.sha256}" >> "$RUN/hash_check.txt" 2>&1 || fail "ma bam C1 extra lech (xem hash_check.txt)"
shasum -a 256 -c "${C1_HASH_LIST_EXTRA2:-outputs/frozen_hashes_c1_extra2.sha256}" >> "$RUN/hash_check.txt" 2>&1 || fail "ma bam C1 extra2 lech (xem hash_check.txt)"
cat "$RUN/hash_check.txt" | tee -a "$LOG"

for m in qwen3:4b qwen3:14b; do
  tag="${m//:/_}"
  say "== $m: C1 held-out 480 ca"
  caffeinate -i python3 -W ignore "$RUN_C1" --models "$m" --split test_heldout --allow-heldout > "$RUN/run_c1_${tag}.txt" 2>&1 \
    || fail "$m run_c1 dung giua chung (xem run_c1_${tag}.txt); chay lai dung lenh de tiep tuc"
  publish
done

say "QC..."
python3 -W ignore - "$DATA" "$EXPECT_N" > "$RUN/qc_c1.txt" 2>&1 <<'PY' || fail "QC C1 khong dat (xem qc_c1.txt)"
import sys, pandas as pd
ok_all = True
for m in ["4b", "14b"]:
    d = pd.read_csv(f"{sys.argv[1]}/c1_qwen3_{m}_test_heldout_ctx16384.csv", dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
    e = d["error"].fillna("")
    ok = len(d) == int(sys.argv[2]) and d["digest"].nunique() == 1 and d["ollama_version"].nunique() == 1
    ok_all &= ok
    print(m, "notes=", len(d), "errors=", e[e != ""].value_counts().to_dict() or 0, "n_digests=", d["digest"].nunique(),
          "n_ollama_versions=", d["ollama_version"].nunique(), "near_ctx=", int(d["near_ctx_limit"].fillna(0).sum()),
          "->", "DAT" if ok else "KHONG DAT")
sys.exit(0 if ok_all else 1)
PY
publish

say "Cham eval_c1.py (held-out)..."
python3 -W ignore scripts/eval_c1.py --models qwen3:4b qwen3:14b --split test_heldout --allow-heldout > "$RUN/eval_c1_heldout.txt" 2>&1 \
  || fail "eval_c1 loi (xem eval_c1_heldout.txt)"
publish

say "Nhan FIB-4 gan nhat + sensitivity bo tuoi >89 (c1_formula_nearest.py, MO TA post-hoc)..."
python3 -W ignore scripts/c1_formula_nearest.py --models qwen3:4b qwen3:14b --split test_heldout --allow-heldout > "$RUN/c1_formula_nearest_heldout.txt" 2>&1 \
  || fail "c1_formula_nearest loi (xem c1_formula_nearest_heldout.txt)"
publish

say "So lab C1 vs lab v5 theo note (compare_c1_v5_labs.py)..."
for m in qwen3:4b qwen3:14b; do
  tag="${m//:/_}"
  python3 -W ignore scripts/compare_c1_v5_labs.py --model "$m" --split test_heldout --allow-heldout > "$RUN/compare_c1_v5_labs_${tag}.txt" 2>&1 \
    || fail "compare_c1_v5_labs $m loi (xem compare_c1_v5_labs_${tag}.txt)"
done
publish

say "Tach loi trich xuat / so hoc (c1_decompose.py, MO TA)..."
python3 -W ignore scripts/c1_decompose.py --models qwen3:4b qwen3:14b --split test_heldout --allow-heldout > "$RUN/c1_decompose_heldout.txt" 2>&1 \
  || fail "c1_decompose loi (xem c1_decompose_heldout.txt)"
publish
say "XONG."
date > "$INBOX/DONE"
