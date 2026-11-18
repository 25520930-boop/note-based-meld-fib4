#!/bin/bash
# Noi chuoi chay khong can trong: cho qwen3:14b held-out xong -> voi moi model ho khac (gemma3:12b, llama3.1:8b):
#   chay dev 20 ca (kiem ky thuat) -> CHI KHI dev sach (20 ca, 0 loi, co digest) moi chay held-out 480 ca.
# Dev loi -> DUNG ca chuoi (vd model khong nhan tham so think) de khong phi mot dem.
# Nguoi dung chay (cong G0). Moi output chi so tong hop. Log: ~/meld/chain_families_<ngay>.log
# Dung: bash scripts/chain_families.sh <THU_MUC_DU_LIEU>
set -u
DATA="${1:?Thieu thu muc du lieu}"
MODELS=(gemma3:12b llama3.1:8b)
LOG="$HOME/meld/chain_families_$(date +%Y%m%d_%H%M).log"
export MELD_DATA_DIR="$DATA"
cd "$(dirname "$0")/.." || exit 1
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

say "Bat dau. Cho qwen3:14b held-out chay xong..."
while pgrep -f "run_v5_multimodel.py.*qwen3:14b" > /dev/null; do sleep 120; done
say "qwen3:14b da dung."

for m in "${MODELS[@]}"; do
  if ! ollama list | awk '{print $1}' | grep -qx "$m"; then
    say "THIEU model $m (chua ollama pull) -> DUNG."; exit 1
  fi
  say "== $m: dev 20 ca (kiem ky thuat)"
  caffeinate -i python3 -W ignore scripts/run_v5_multimodel.py --models "$m" --split dev_tuning >> "$LOG" 2>&1
  tag="${m//:/_}"; tag="${tag//\//_}"
  if ! python3 -W ignore - "$DATA/v5_${tag}_dev_tuning_ctx16384.csv" >> "$LOG" 2>&1 <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]).drop_duplicates("note_id", keep="last")
err = d["error"].fillna("")
ok = len(d) == 20 and (err == "").all() and d["digest"].fillna("").ne("").all()
print(f"QC dev: notes={len(d)} loi={err[err != ''].value_counts().to_dict() or 0} -> {'DAT' if ok else 'KHONG DAT'}")
sys.exit(0 if ok else 1)
PY
  then
    say "$m: dev KHONG DAT -> DUNG chuoi (xem log, bao lai)."; exit 1
  fi
  say "== $m: held-out 480 ca"
  caffeinate -i python3 -W ignore scripts/run_v5_multimodel.py --models "$m" --split test_heldout --allow-heldout >> "$LOG" 2>&1
  say "$m: held-out xong."
done
say "XONG ca chuoi. Gui log cho Claude: cat $LOG"
