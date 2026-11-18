#!/usr/bin/env python3
"""CHON TAP TEST MOI (PREREG 1.3-1.4). Tap test moi, theo PREREG (outputs/PREREG_fresh_test_draft.md).

Chay CONG TAI TAO (fresh_check_backup.run_check) truoc; khong dat thi dung ngay (exit 2, khong ghi file).
Tu layer_a_eligible_backup.csv (trong MELD_DATA_DIR):
  - bo hash_rank <= 500 (500 note goc);
  - bo moi dong co subject_id thuoc cohort goc (subject_id cua 500 dong dau);
  - duyet theo hash_rank tang dan, moi subject_id chi giu dong dau tien; lay 480 dong dau.
Ghi VAO THU MUC MOI --out-dir (phai khong ton tai hoac rong, khong nam trong workspace):
  fresh_selection.csv   (toan bo cot cua 480 dong + fresh_rank)
  fresh_note_ids.sql    (SQL lay note_id + text cua dung 480 note tu physionet-data.mimiciv_note.discharge;
                         nguoi dung chay tren console, cong G0; agent khong chay)
Stdout chi in so dem. Khong in note_id, subject_id, note.

Chay that (sau khi cong tai tao DAT, cong G0):
  MELD_DATA_DIR=<thu muc du lieu> python3 scripts/fresh_select.py --out-dir <thu muc moi ngoai workspace>
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh_check_backup as C  # noqa: E402

N_DRAW = 480
NOTE_TABLE = "physionet-data.mimiciv_note"
SAFE_ID = re.compile(r"[A-Za-z0-9_\-]+")


def check_outdir(raw):
    out = Path(raw).expanduser().resolve()
    if out == C.WORKSPACE.resolve() or C.WORKSPACE.resolve() in out.parents:
        sys.exit("THU MUC DAU RA nam trong workspace: khong duoc phep. Chon thu muc moi ngoai workspace.")
    if out.exists() and not out.is_dir():
        sys.exit("THU MUC DAU RA khong phai thu muc.")
    if out.exists() and any(out.iterdir()):
        sys.exit("THU MUC DAU RA da co noi dung: phai moi hoac rong.")
    return out


def build_sql(ids, note):
    for i in ids:
        if not SAFE_ID.fullmatch(i):
            sys.exit("note_id co ky tu la: khong dua vao SQL.")
    id_list = ", ".join(f"'{i}'" for i in ids)
    return (
        "-- TAP TEST MOI, theo PREREG (outputs/PREREG_fresh_test_draft.md, muc 1.6).\n"
        "-- Nguoi dung chay tren console BigQuery (cong G0). Agent khong chay.\n"
        "-- Luu ket qua CSV vao thu muc dau ra voi ten fresh_notes.csv (cot: note_id, text).\n"
        f"DECLARE ids ARRAY<STRING> DEFAULT [{id_list}];\n"
        "SELECT d.note_id, d.text\n"
        f"FROM `{note}.discharge` d\n"
        "WHERE d.note_id IN UNNEST(ids)\n"
        "ORDER BY d.note_id;\n"
    )


def select(bk):
    """-> (DataFrame 480 dong, dict so dem). Khong in gi."""
    rank = pd.to_numeric(bk["hash_rank"]).astype(int)
    bk = bk.assign(_r=rank).sort_values("_r", kind="mergesort")
    top = bk[bk["_r"] <= C.N_TOP]
    if top["subject_id"].isna().any() or bk.loc[bk["_r"] > C.N_TOP, "subject_id"].isna().any():
        sys.exit("subject_id bi trong trong backup: dung.")
    old_subj = set(top["subject_id"])
    rest = bk[bk["_r"] > C.N_TOP]
    chosen, seen = [], set()
    n_old = n_dup = 0
    for idx, s in zip(rest.index, rest["subject_id"]):
        if s in old_subj:
            n_old += 1
            continue
        if s in seen:
            n_dup += 1
            continue
        seen.add(s)
        chosen.append(idx)
        if len(chosen) == N_DRAW:
            break
    if len(chosen) < N_DRAW:
        sys.exit(f"Backup khong du note moi: chi {len(chosen)}/{N_DRAW}. Dung.")
    sel = bk.loc[chosen].drop(columns="_r").copy()
    sel = sel.assign(fresh_rank=range(1, N_DRAW + 1))
    counts = {
        "n_backup": len(bk),
        "n_top_removed": int((bk["_r"] <= C.N_TOP).sum()),
        "n_old_patient": n_old,
        "n_dup_in_new": n_dup,
        "last_rank": int(bk.loc[chosen, "_r"].max()),
        "n_notes": len(sel),
        "n_patients": int(sel["subject_id"].nunique()),
        "n_note_overlap_top": int(len(set(sel["note_id"]) & set(top["note_id"]))),
        "n_patient_overlap_top": len(set(sel["subject_id"]) & old_subj),
    }
    assert sel["note_id"].is_unique and sel["subject_id"].is_unique
    assert counts["n_note_overlap_top"] == 0 and counts["n_patient_overlap_top"] == 0
    return sel, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="thu muc MOI (khong ton tai hoac rong), ngoai workspace")
    ap.add_argument("--note", default=NOTE_TABLE, help="dataset note tren BigQuery")
    a = ap.parse_args()
    out = check_outdir(a.out_dir)

    d = C.data_dir()
    res = C.run_check(d)
    C.print_report(res)
    if not res["ok"]:
        print("CONG TAI TAO: KHONG DAT. Dung, khong chon tap moi.")
        return 2
    print("CONG TAI TAO: DAT")

    sel, c = select(C.read_backup(d))
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "fresh_selection.csv", index=False)
    (out / "fresh_note_ids.sql").write_text(build_sql(list(sel["note_id"]), a.note), encoding="utf-8")

    print(f"dong backup: {c['n_backup']}")
    print(f"bi loai vi hash_rank <= {C.N_TOP}: {c['n_top_removed']}")
    print(f"trong doan duyet: bi loai vi benh nhan cu (cohort goc): {c['n_old_patient']}")
    print(f"trong doan duyet: bi loai vi benh nhan lap trong tap moi: {c['n_dup_in_new']}")
    print(f"hash_rank lon nhat da dung: {c['last_rank']}")
    print(f"tap moi: {c['n_notes']} note / {c['n_patients']} benh nhan")
    print(f"trung note cohort goc: {c['n_note_overlap_top']}; trung benh nhan cohort goc: {c['n_patient_overlap_top']} (assert)")
    print(f"da ghi: fresh_selection.csv, fresh_note_ids.sql")
    return 0


if __name__ == "__main__":
    sys.exit(main())
