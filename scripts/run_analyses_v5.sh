#!/bin/bash
# Chay TOAN BO phan tich da dang ky truoc (outputs/analysis_plan.md) tren held-out, sau khi:
#   (1) ca 4 model chay xong 480 ca, khong con loi tam thoi; (2) nguoi dung chot Q1-Q7; (3) script da bam SHA-256.
# Cong G0: NGUOI DUNG chay tren may minh. Moi file .txt chi chua so tong hop (khong note_id, khong note).
# Dung: bash scripts/run_analyses_v5.sh <THU_MUC_DU_LIEU> [THU_MUC_KET_QUA, mac dinh ~/meld/v5_analysis]
set -u
DATA="${1:?Thieu thu muc du lieu}"
OUT="${2:-$HOME/meld/v5_analysis}"
SPLIT=test_heldout
MODELS=(qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b)
export MELD_DATA_DIR="$DATA"
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
fail=0
run() {
  local name="$1"; shift
  printf '%-34s' "$name"
  local t0=$SECONDS
  if python3 -W ignore "$@" > "$OUT/$name.txt" 2>&1; then echo "ok ($((SECONDS - t0)) s)"; else echo "LOI (xem $OUT/$name.txt)"; fail=1; fi
}
H=(--split "$SPLIT" --allow-heldout)

# 0. Kiem ban bam: moi script phan tich phai trung voi ban da dong bang (outputs/frozen_hashes_v5.sha256)
if ! shasum -a 256 -c outputs/frozen_hashes_v5.sha256 > "$OUT/00_sha256_check.txt" 2>&1; then
  echo "DUNG: co script khac ban dong bang (xem $OUT/00_sha256_check.txt)"; exit 2
fi
echo "00_sha256_check                   ok"

# 1. Taxonomy (P1) + sensitivity
run 01_eval_v5_1_tight         scripts/eval_v5_1.py "${H[@]}" --models "${MODELS[@]}"
run 02_eval_v5_1_legacy        scripts/eval_v5_1.py "${H[@]}" --models "${MODELS[@]}" --mode legacy
run 03_eval_v5_1_sens_tol      scripts/eval_v5_1.py "${H[@]}" --models "${MODELS[@]}" --sens
run 04_eval_v5_frozen          scripts/eval_v5.py "${H[@]}" --models "${MODELS[@]}"
# 2. Xu huong theo kich thuoc: xac nhan (khong platelet, Q4) + sensitivity
run 05_trend_confirm           scripts/trend_v5.py "${H[@]}" --models "${MODELS[@]}" --exclude-vars platelet
run 06_trend_no_1_7b           scripts/trend_v5.py "${H[@]}" --models "${MODELS[@]}" --exclude-vars platelet --exclude-models qwen3:1.7b
run 07_trend_all_vars_descr    scripts/trend_v5.py "${H[@]}" --models "${MODELS[@]}"
run 08_bootstrap_pairs         scripts/bootstrap_compare_v5.py "${H[@]}" --models "${MODELS[@]}"
# 3. Muc diem (P2): xac nhan Q5 + mo ta
run 09_confirm_scores          scripts/confirm_scores_v5.py "${H[@]}" --model qwen3:14b
run 10_score_impact_v5_1       scripts/score_impact_v5_1.py "${H[@]}" --models "${MODELS[@]}" --show-shift
run 11_score_impact_v5_frozen  scripts/score_impact_v5.py "${H[@]}" --models "${MODELS[@]}" --show-shift
# 4. Note vs du lieu cau truc (P3, doc lap model)
run 12_note_structured         scripts/note_structured_discrepancy_v5.py "${H[@]}"
# 5. Hinh + bang tong hop (ghi vao <DATA>/figures_v5)
run 13_figures                 scripts/make_figures_v5.py "${H[@]}" --models "${MODELS[@]}"

echo "Ket qua: $OUT"
[ "$fail" = 0 ] && echo "TAT CA OK" || echo "CO LOI - xem file tuong ung"
exit $fail
