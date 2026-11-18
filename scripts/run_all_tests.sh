#!/usr/bin/env bash
# Chay tat ca scripts/test_*.py voi `nice -n 19 python3 -W ignore`. In PASS/FAIL theo tung file va tong ket.
# Quyet dinh theo EXIT CODE (mot so test in PASS cuoi file nhung van co the thoat khac 0 -> tinh la FAIL).
# Khong goi Ollama (khong chay test nao goi localhost:11434). Khong doc du lieu that: unset MELD_DATA_DIR
# de moi test dung data_synth/ (hoac thu muc tam tu test).
# Exit code: 0 neu khong co FAIL; 1 neu co it nhat 1 FAIL. Test trong EXCLUDE bi bo qua (xem ly do ben duoi).

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unset MELD_DATA_DIR

# EXCLUDE: file test khong chay trong bo nay. Moi file co ly do ngay tren dong.
EXCLUDE=(
  # test_patch_cases_05_09_12.py: goi truc tiep http://localhost:11434/api/generate (Ollama). Khong duoc chay trong bo test.
  "test_patch_cases_05_09_12.py"
  # test_panel_filter_case12_and_pilot.py: doc ten file tuong doi 'mimic_cohort_500.csv' tu thu muc hien hanh (thoi pilot).
  # Khong con file nay o scripts/ hay goc workspace -> FileNotFoundError truoc khi assert. Chua sua (theo yeu cau).
  "test_panel_filter_case12_and_pilot.py"
  # test_sodium_hypotheses.py: doc 'taxonomy_v2_locked_cases.csv' va 'mimic_cohort_500.csv' tuong doi tu thu muc hien hanh
  # (thoi pilot). Khong co trong scripts/ hay goc workspace -> FileNotFoundError. Chua sua (theo yeu cau).
  "test_sodium_hypotheses.py"
)

is_excluded() {
  local name="$1" e
  for e in "${EXCLUDE[@]}"; do
    if [ "$e" = "$name" ]; then
      return 0
    fi
  done
  return 1
}

PASS=0
FAIL=0
SKIP=0
FAILED=()
SKIPPED=()

for path in "$SCRIPTS_DIR"/test_*.py; do
  [ -f "$path" ] || continue
  name="$(basename "$path")"
  if is_excluded "$name"; then
    echo "SKIP  $name (EXCLUDE)"
    SKIP=$((SKIP + 1))
    SKIPPED+=("$name")
    continue
  fi
  out="$(cd "$SCRIPTS_DIR" && nice -n 19 python3 -W ignore "$path" 2>&1)"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "PASS  $name"
    PASS=$((PASS + 1))
  else
    last="$(printf '%s\n' "$out" | grep -v '^[[:space:]]*$' | tail -n 1)"
    echo "FAIL  $name (exit $rc) | dong cuoi: $last"
    FAIL=$((FAIL + 1))
    FAILED+=("$name")
  fi
done

TOTAL=$((PASS + FAIL + SKIP))
echo ""
echo "==== TONG KET ===="
echo "PASS=$PASS  FAIL=$FAIL  SKIP(EXCLUDE)=$SKIP  TOTAL=$TOTAL"
if [ "$FAIL" -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
fi
if [ "$SKIP" -gt 0 ]; then
  echo "EXCLUDED: ${SKIPPED[*]}"
fi

if [ "$FAIL" -gt 0 ]; then
  exit 1
fi
exit 0
