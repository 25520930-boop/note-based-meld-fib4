#!/bin/bash
# Test end-to-end chain_c1_heldout.sh tren ban sao data_synth/ voi model GIA (khong Ollama, khong dung /Volumes/meld_data).
# Inbox va thu muc chay la thu muc tam (KHONG phai outputs/g0_inbox that). Dung: bash scripts/test_chain_c1_heldout.sh
set -u
WS="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
# State of the REAL inbox marker before the test (it exists once the real C1 run has been done): the test must not
# create or modify it. (Before 2026-11-18 the check required that the file not exist, which fails after a real run.)
mstate() { python3 -c 'import os,sys; p=sys.argv[1]; print(os.stat(p).st_mtime_ns if os.path.exists(p) else "none")' "$1"; }
REAL_DONE_BEFORE="$(mstate "$WS/outputs/g0_inbox/c1_heldout/DONE")"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/data"
cp "$WS/data_synth/mimic_cohort_500.csv" "$WS/data_synth/mimic_cohort_split_500.csv" "$T/data/"
python3 -W ignore - "$T/data" <<'PY'
import sys, pandas as pd
p = sys.argv[1] + "/mimic_cohort_split_500.csv"
sp = pd.read_csv(p); sp["gender"] = ["F", "M"] * (len(sp) // 2) + ["F"] * (len(sp) % 2); sp.to_csv(p, index=False)
print("held-out synthetic:", int((sp["dataset_split"] == "test_heldout").sum()))
PY
# file v5 held-out GIA (= GT) cho 4b va 14b, de compare_c1_v5_labs.py / c1_decompose.py co cai so sanh
python3 -W ignore - "$T/data" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
co = pd.read_csv(d + "/mimic_cohort_500.csv", dtype={"note_id": str})
sp = pd.read_csv(d + "/mimic_cohort_split_500.csv", dtype={"note_id": str})
ids = sp.loc[sp["dataset_split"] == "test_heldout", "note_id"]
g = co[co["note_id"].isin(ids)].reset_index(drop=True)
v5 = pd.DataFrame({"note_id": g["note_id"], "error": ""})
for v in ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]:
    v5[f"{v}_pred"] = g[v]
for m in ("4b", "14b"):
    v5.to_csv(f"{d}/v5_qwen3_{m}_test_heldout_ctx16384.csv", index=False)
PY
N=$(python3 -W ignore -c "import pandas as pd,sys; print(int((pd.read_csv(sys.argv[1])['dataset_split']=='test_heldout').sum()))" "$T/data/mimic_cohort_split_500.csv")
fail=0
chk() { if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; fail=1; fi; }

cd "$WS"
C1_INBOX="$T/inbox" C1_RUN="$T/run" C1_RUN_SCRIPT="$WS/scripts/fake_run_c1.py" C1_EXPECT_N="$N" \
  bash scripts/chain_c1_heldout.sh "$T/data" > "$T/chain_stdout.txt" 2>&1
echo "chain exit=$?"; tail -3 "$T/chain_stdout.txt"
chk "co DONE"                        '[ -f "$T/inbox/DONE" ] && [ ! -f "$T/inbox/FAILED" ]'
chk "kiem bam: 6 file OK"            '[ "$(grep -c ": OK" "$T/inbox/hash_check.txt")" = 6 ]'
chk "compare_c1_v5_labs 4b va 14b"   'grep -q "model=qwen3:4b" "$T/inbox/compare_c1_v5_labs_qwen3_4b.txt" && grep -q "model=qwen3:14b" "$T/inbox/compare_c1_v5_labs_qwen3_14b.txt"'
chk "c1_decompose co 3 phan"         'grep -q "\[1\]" "$T/inbox/c1_decompose_heldout.txt" && grep -q "\[2\]" "$T/inbox/c1_decompose_heldout.txt" && grep -q "HAI QUY TRINH" "$T/inbox/c1_decompose_heldout.txt"'
chk "QC dat ca 4b va 14b"            '[ "$(grep -c "DAT" "$T/inbox/qc_c1.txt")" = 2 ] && ! grep -q "KHONG DAT" "$T/inbox/qc_c1.txt"'
chk "eval_c1 in nhan MELD/FIB4"      'grep -q "FIB4 cong thuc" "$T/inbox/eval_c1_heldout.txt" && grep -q "MELD cong thuc" "$T/inbox/eval_c1_heldout.txt"'
chk "c1_formula_nearest co ket qua"  'grep -q "GAN NHAT" "$T/inbox/c1_formula_nearest_heldout.txt" && grep -q "bo>89" "$T/inbox/c1_formula_nearest_heldout.txt"'
chk "run_c1 4b va 14b da in tom tat" 'grep -q "notes=$N" "$T/inbox/run_c1_qwen3_4b.txt" && grep -q "notes=$N" "$T/inbox/run_c1_qwen3_14b.txt"'
chk "khong ghi vao g0_inbox that"    '[ "$(mstate "$WS/outputs/g0_inbox/c1_heldout/DONE")" = "$REAL_DONE_BEFORE" ]'

# publish phai CHAN file co note_id dang MIMIC (id gia 19999999-DS-1): dat san leak.txt trong thu muc chay
mkdir -p "$T/run3"; echo "ca 19999999-DS-1" > "$T/run3/leak.txt"
C1_INBOX="$T/inbox3" C1_RUN="$T/run3" C1_RUN_SCRIPT="$WS/scripts/fake_run_c1.py" C1_EXPECT_N="$N" \
  bash scripts/chain_c1_heldout.sh "$T/data" > "$T/chain3.txt" 2>&1
chk "publish chan file co note_id"   '[ ! -e "$T/inbox3/leak.txt" ] && grep -q "CANH BAO: leak.txt" "$T/chain3.txt" && [ -f "$T/inbox3/eval_c1_heldout.txt" ]'

# ma bam lech (danh sach bam gia) -> chain phai DUNG voi FAILED, khong DONE, khong chay model
printf '%s  scripts/c1_formula_nearest.py\n' "$(printf 0 | shasum -a 256 | cut -d' ' -f1)" > "$T/bad_extra.sha256"
C1_HASH_LIST_EXTRA="$T/bad_extra.sha256" C1_INBOX="$T/inbox2" C1_RUN="$T/run2" C1_RUN_SCRIPT="$WS/scripts/fake_run_c1.py" C1_EXPECT_N="$N" \
  bash scripts/chain_c1_heldout.sh "$T/data" > "$T/chain2.txt" 2>&1
chk "bam lech -> FAILED, khong DONE" '[ -f "$T/inbox2/FAILED" ] && [ ! -f "$T/inbox2/DONE" ] && [ ! -f "$T/run2/run_c1_qwen3_4b.txt" ]'
printf '%s  scripts/c1_decompose.py\n' "$(printf 1 | shasum -a 256 | cut -d' ' -f1)" > "$T/bad_extra2.sha256"
C1_HASH_LIST_EXTRA2="$T/bad_extra2.sha256" C1_INBOX="$T/inbox4" C1_RUN="$T/run4" C1_RUN_SCRIPT="$WS/scripts/fake_run_c1.py" C1_EXPECT_N="$N" \
  bash scripts/chain_c1_heldout.sh "$T/data" > "$T/chain4.txt" 2>&1
chk "bam extra2 lech -> FAILED"      '[ -f "$T/inbox4/FAILED" ] && [ ! -f "$T/inbox4/DONE" ] && [ ! -f "$T/run4/run_c1_qwen3_4b.txt" ]'
chk "moi danh sach bam khong doi"    'for h in outputs/frozen_hashes_c1.sha256 outputs/frozen_hashes_c1_extra.sha256 outputs/frozen_hashes_c1_extra2.sha256; do shasum -a 256 -c $h > /dev/null 2>&1 || exit 1; done'
[ $fail = 0 ] && echo "ALL PASS" || { echo "CO LOI"; exit 1; }
