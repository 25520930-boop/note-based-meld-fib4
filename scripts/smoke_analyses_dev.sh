#!/bin/bash
# Chay THU toan bo phan tich tren DEV (khong phai held-out) de kiem script chay duoc voi dinh dang du lieu THAT
# truoc khi cham held-out. Cung cac script da dong bang, chi doi split. Ket qua dev duoc xem binh thuong.
# Dung: bash scripts/smoke_analyses_dev.sh <THU_MUC_DU_LIEU> [OUT, mac dinh ~/meld/v5_smoke_dev] [SPLIT, mac dinh dev_tuning]
set -u
DATA="${1:?Thieu thu muc du lieu}"
OUT="${2:-$HOME/meld/v5_smoke_dev}"
SPLIT="${3:-dev_tuning}"
MODELS=(qwen3:1.7b qwen3:4b qwen3:8b qwen3:14b)
export MELD_DATA_DIR="$DATA"
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
fail=0
run() {
  local name="$1"; shift
  printf '%-30s' "$name"
  local t0=$SECONDS
  if nice -n 19 python3 -W ignore "$@" > "$OUT/$name.txt" 2>&1; then echo "ok ($((SECONDS - t0)) s)"; else echo "LOI -> $OUT/$name.txt"; fail=1; fi
}
S=(--split "$SPLIT")
run eval_v5_1           scripts/eval_v5_1.py "${S[@]}" --models "${MODELS[@]}"
run eval_v5_1_sens      scripts/eval_v5_1.py "${S[@]}" --models "${MODELS[@]}" --sens
run trend_confirm       scripts/trend_v5.py "${S[@]}" --models "${MODELS[@]}" --exclude-vars platelet
run bootstrap_pairs     scripts/bootstrap_compare_v5.py "${S[@]}" --models "${MODELS[@]}" --B 200
run confirm_scores      scripts/confirm_scores_v5.py "${S[@]}" --model qwen3:14b
run score_impact_v5_1   scripts/score_impact_v5_1.py "${S[@]}" --models "${MODELS[@]}" --show-shift --B 200
run score_impact_v5     scripts/score_impact_v5.py "${S[@]}" --models "${MODELS[@]}" --show-shift
run note_structured     scripts/note_structured_discrepancy_v5.py "${S[@]}"
run figures             scripts/make_figures_v5.py "${S[@]}" --models "${MODELS[@]}" --outdir "$OUT/figures"
echo "Ket qua: $OUT"
[ "$fail" = 0 ] && echo "TAT CA OK" || echo "CO LOI - gui noi dung file LOI (chi thong bao loi, khong co du lieu)"
exit $fail
