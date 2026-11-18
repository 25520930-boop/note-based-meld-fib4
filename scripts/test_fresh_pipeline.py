#!/usr/bin/env python3
"""Test tap test moi, theo PREREG (outputs/PREREG_fresh_test_draft.md): cong tai tao, chon, dung thu muc.

Chi chay tren DU LIEU GIA (synthetic) trong thu muc tam. Khong dong vao du lieu that.
Kiem: cong dat/khong dat; chon dung 480 theo dap an tinh tay; thu muc dung chay duoc voi eval_v5.load
va run_v5_multimodel.load_cohort (split test_heldout, allow_heldout=True); stdout khong chua id.
Chay: python3 scripts/test_fresh_pipeline.py
"""
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent.parent
SCRIPTS = WS / "scripts"
sys.path.insert(0, str(SCRIPTS))
import fresh_check_backup as C  # noqa: E402

PY = sys.executable
LABS = C.LABS
N_COH = 500
N_OLD_REAPPEAR = 20
N_NEW_SUBJ = 490  # moi benh nhan moi co 2 note -> 980 dong
TOP_IDS = []
ALL_IDS = set()
STDOUT_ALL = []


def coh_id(i):
    return f"{99000000 + i:08d}-DS-{(i % 3) + 1:02d}"


def old_again_id(k):
    return f"{99600000 + k:08d}-DS-01"


def new_id(j, second=False):
    return f"{97000000 + 2 * j + (1 if second else 0):08d}-DS-01"


def make_text(rng):
    base = ["Admission Date: ___ Discharge Date: ___", 'Labs: ALT, AST, INR (PT), "quoted", Na+ 138',
            "Creatinine: 1.2; Plt 210, bili 2.1", "line\nbreak here", ", comma, comma", "Hct 33 %"]
    n = rng.randint(1100, 2000)
    s = ""
    while len(s) < n:
        s += rng.choice(base) + " " + str(rng.randint(0, 999)) + "\n"
    return s[:n]


def labs(rng):
    return {c: f"{rng.uniform(0.5, 9.0):.2f}" for c in LABS}


def make_dataset(d, seed=7):
    """Tao cohort goc (500), backup (1500), split va fresh_notes da chon (480) trong thu muc d."""
    rng = random.Random(seed)
    d.mkdir(parents=True, exist_ok=True)
    perm = list(range(N_COH))
    rng.shuffle(perm)
    texts, cohort_rows, backup_rows = {}, [], []
    coh_info = {}
    for i in range(N_COH):
        nid = coh_id(i)
        t = make_text(rng)
        texts[nid] = t
        L = labs(rng)
        age = 40 + i % 40
        gender = "M" if i % 2 else "F"
        sub, hadm = 10000000 + i, 30000000 + i
        coh_info[i] = dict(nid=nid, sub=sub, hadm=hadm, gender=gender, age=age, L=L, text=t)
        cohort_rows.append({"note_id": nid, "note_text": t, "age_at_admission": age,
                            **{c: L[c] for c in ["ast", "alt", "platelet", "creatinine", "bilirubin", "sodium", "inr", "albumin"]}})
    split_rows = [{"note_id": coh_info[i]["nid"], "dataset_split": "dev_tuning" if k < 20 else "test_heldout"}
                  for k, i in enumerate(range(N_COH))]
    for r, i in enumerate(perm, start=1):
        c = coh_info[i]
        backup_rows.append(dict(hash_rank=r, note_id=c["nid"], subject_id=c["sub"], hadm_id=c["hadm"],
                                note_charttime="2150-01-01 10:00:00", note_anchor_time="2150-01-01 12:00:00",
                                gender=c["gender"], age_at_admission=c["age"], **c["L"],
                                note_length=len(c["text"])))
    # 20 benh nhan cu xuat hien lai o hash_rank 501..520 (note moi, cung subject_id voi 500 goc)
    for k in range(N_OLD_REAPPEAR):
        i = perm[k]
        c = coh_info[i]
        backup_rows.append(dict(hash_rank=N_COH + 1 + k, note_id=old_again_id(k), subject_id=c["sub"],
                                hadm_id=c["hadm"] + 1000, note_charttime="2151-01-01 10:00:00",
                                note_anchor_time="2151-01-01 12:00:00", gender=c["gender"],
                                age_at_admission=c["age"], **labs(rng), note_length=1500))
    # 490 benh nhan moi, moi nguoi 2 note lien tiep: hash_rank 521+2j, 522+2j
    new_texts = {}
    for j in range(N_NEW_SUBJ):
        for second in (False, True):
            r = N_COH + N_OLD_REAPPEAR + 1 + 2 * j + (1 if second else 0)
            nid = new_id(j, second)
            t = make_text(rng) if not second else None
            if t is not None:
                new_texts[nid] = t
            backup_rows.append(dict(hash_rank=r, note_id=nid, subject_id=20000000 + j, hadm_id=40000000 + j,
                                    note_charttime="2150-06-01 10:00:00", note_anchor_time="2150-06-01 12:00:00",
                                    gender="F", age_at_admission=55, **labs(rng),
                                    note_length=len(t) if t is not None else 1700))
    expected = [new_id(j) for j in range(480)]
    # note_length cua 480 note duoc chon phai bang do dai text (dat lai sau khi co text)
    for row in backup_rows:
        if row["note_id"] in new_texts:
            row["note_length"] = len(new_texts[row["note_id"]])
    fresh_notes = pd.DataFrame({"note_id": expected, "text": [new_texts[n] for n in expected]})
    # tra ve: ten file -> DataFrame
    pd.DataFrame(cohort_rows).to_csv(d / C.COHORT_FILE, index=False)
    pd.DataFrame(split_rows).to_csv(d / C.SPLIT_FILE, index=False)
    pd.DataFrame(backup_rows)[[
        "hash_rank", "note_id", "subject_id", "hadm_id", "note_charttime", "note_anchor_time", "gender",
        "age_at_admission", "creatinine", "sodium", "inr", "bilirubin", "albumin", "alt", "ast", "platelet",
        "note_length"]].to_csv(d / C.BACKUP_FILE, index=False)
    ALL_IDS.update(r["note_id"] for r in cohort_rows)
    ALL_IDS.update(r["note_id"] for r in backup_rows)
    return {"expected": expected, "fresh_notes": fresh_notes, "perm": perm, "coh_info": coh_info}


def clone_with_backup(src, dst, fn):
    dst.mkdir(parents=True, exist_ok=True)
    for f in (C.COHORT_FILE, C.SPLIT_FILE):
        shutil.copy(src / f, dst / f)
    bk = pd.read_csv(src / C.BACKUP_FILE, dtype=str)
    bk = fn(bk)
    bk.to_csv(dst / C.BACKUP_FILE, index=False)


def run_cli(script, args, data_dir):
    env = dict(os.environ)
    env["MELD_DATA_DIR"] = str(data_dir)
    p = subprocess.run([PY, str(SCRIPTS / script)] + args, env=env, capture_output=True, text=True)
    STDOUT_ALL.append(p.stdout + p.stderr)
    return p


def ok(msg):
    print("OK  " + msg)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="fresh_test_"))
    try:
        data = tmp / "synth_data"
        D = make_dataset(data)
        expected = D["expected"]

        # (1) cong tai tao DAT
        r = C.run_check(data)
        assert r["ok"], r
        assert r["n_backup"] == 1500 and r["n_ref_in_top"] == 500 and r["n_val_ok"] == 4000
        assert r["n_ref_not_in_top"] == 0 and r["rank_contiguous"] and r["note_id_unique"]
        p = run_cli("fresh_check_backup.py", [], data)
        assert p.returncode == 0 and "CONG TAI TAO: DAT" in p.stdout, p.stdout
        ok("cong tai tao DAT (500/500, 4000/4000) va exit 0")

        # (2) doi 1 gia tri lab -> KHONG DAT
        bad_val = tmp / "bad_value"
        def chg_lab(bk):
            v = float(bk.loc[bk["hash_rank"] == "7", "creatinine"].iloc[0]) + 0.5
            bk.loc[bk["hash_rank"] == "7", "creatinine"] = f"{v:.2f}"
            return bk
        clone_with_backup(data, bad_val, chg_lab)
        r2 = C.run_check(bad_val)
        assert not r2["ok"] and r2["n_val_ok"] == 3999, r2["n_val_ok"]
        p2 = run_cli("fresh_check_backup.py", [], bad_val)
        assert p2.returncode == 2 and "CONG TAI TAO: KHONG DAT" in p2.stdout
        ok("doi 1 gia tri lab: 3999/4000, KHONG DAT, exit 2")

        # (3) trao 1 note -> KHONG DAT
        bad_note = tmp / "bad_note"
        def swap_note(bk):
            bk.loc[bk["hash_rank"] == "7", "note_id"] = "97999999-DS-01"
            return bk
        clone_with_backup(data, bad_note, swap_note)
        r3 = C.run_check(bad_note)
        assert not r3["ok"] and r3["n_ref_in_top"] == 499 and r3["n_ref_not_in_top"] == 1, r3
        p3 = run_cli("fresh_check_backup.py", [], bad_note)
        assert p3.returncode == 2 and "CONG TAI TAO: KHONG DAT" in p3.stdout
        ok("trao 1 note: 499/500, KHONG DAT, exit 2")

        # (4) chon: dung 480 theo dap an tinh tay
        out1 = tmp / "fresh_out1"
        p4 = run_cli("fresh_select.py", ["--out-dir", str(out1)], data)
        assert p4.returncode == 0, p4.stdout + p4.stderr
        sel = pd.read_csv(out1 / "fresh_selection.csv", dtype=str)
        assert list(sel["note_id"]) == expected, "chon sai"
        assert list(sel["fresh_rank"].astype(int)) == list(range(1, 481))
        assert sel["subject_id"].is_unique and len(sel) == 480
        assert sel["hash_rank"].astype(int).min() > 500
        assert "hash_rank lon nhat da dung: 1479" in p4.stdout
        assert "bi loai vi hash_rank <= 500: 500" in p4.stdout
        assert "benh nhan cu (cohort goc): 20" in p4.stdout
        assert "benh nhan lap trong tap moi: 479" in p4.stdout
        assert "tap moi: 480 note / 480 benh nhan" in p4.stdout
        ok("chon dung 480 note (dap an tinh tay); loai 500 + 20 cu + 479 lap; hash_rank max 1479")

        sql = (out1 / "fresh_note_ids.sql").read_text(encoding="utf-8")
        assert "DECLARE ids ARRAY<STRING>" in sql and "physionet-data.mimiciv_note.discharge" in sql
        for nid in expected:
            assert f"'{nid}'" in sql
        assert sql.count("'") == 2 * 480
        ok("fresh_note_ids.sql: 480 id, ten bang dung")

        # (5) cong KHONG DAT -> select dung, khong tao thu muc
        out_bad_gate = tmp / "fresh_out_badgate"
        p5 = run_cli("fresh_select.py", ["--out-dir", str(out_bad_gate)], bad_note)
        assert p5.returncode == 2 and not out_bad_gate.exists()
        ok("cong KHONG DAT: select dung (exit 2), khong tao thu muc")

        # (6) thu muc dau ra: khong rong / trong workspace -> tu choi
        p6 = run_cli("fresh_select.py", ["--out-dir", str(out1)], data)
        assert p6.returncode != 0
        ws_try = WS / "_fresh_test_should_not_exist"
        p6b = run_cli("fresh_select.py", ["--out-dir", str(ws_try)], data)
        assert p6b.returncode != 0 and not ws_try.exists()
        ok("thu muc khac rong / nam trong workspace: tu choi")

        # (7) dung thu muc: notes that tu SQL (text co xuong dong, dau phay, ngoac kep)
        notes_csv = out1 / "fresh_notes.csv"
        D["fresh_notes"].to_csv(notes_csv, index=False)
        p7 = run_cli("fresh_build_dir.py", ["--out-dir", str(out1)], data)
        assert p7.returncode == 0, p7.stdout + p7.stderr
        assert "note co text: 480/480" in p7.stdout and "do dai text == note_length: 480/480" in p7.stdout
        coh = pd.read_csv(out1 / C.COHORT_FILE, dtype=str)
        assert list(coh.columns) == ["note_id", "note_text", "age_at_admission", "ast", "alt", "platelet",
                                     "creatinine", "bilirubin", "sodium", "inr", "albumin"]
        assert len(coh) == 480 and list(coh["note_id"]) == expected
        for nid, t in zip(coh["note_id"], coh["note_text"]):
            assert t == D["fresh_notes"].set_index("note_id").loc[nid, "text"], "text khong khop sau CSV"
        spl = pd.read_csv(out1 / C.SPLIT_FILE, dtype=str)
        assert list(spl.columns) == ["note_id", "subject_id", "hadm_id", "gender", "age_at_admission", "dataset_split"] and len(spl) == 480
        assert spl["gender"].notna().all() and spl["subject_id"].nunique() == 480
        assert set(spl["dataset_split"]) == {"test_heldout"}
        ok("dung thu muc: 480 dong, cot dung thu tu, text round-trip CSV, toan bo test_heldout")

        # (8) do dai text lech -> KHONG ghi file
        out_len = tmp / "fresh_out_len"
        out_len.mkdir()
        shutil.copy(out1 / "fresh_selection.csv", out_len / "fresh_selection.csv")
        bad_notes = D["fresh_notes"].copy()
        bad_notes.loc[0, "text"] = bad_notes.loc[0, "text"][:-1]
        bad_notes.to_csv(out_len / "fresh_notes.csv", index=False)
        p8 = run_cli("fresh_build_dir.py", ["--out-dir", str(out_len)], data)
        assert p8.returncode == 2 and not (out_len / C.COHORT_FILE).exists()
        ok("do dai text lech: exit 2, khong ghi file")

        # (9) thu muc co v5_*.csv -> tu choi
        out_v5 = tmp / "fresh_out_v5"
        shutil.copytree(out1, out_v5, ignore=shutil.ignore_patterns(C.COHORT_FILE, C.SPLIT_FILE))
        (out_v5 / "v5_qwen3_1.7b_test_heldout_ctx16384.csv").write_text("note_id\n")
        p9 = run_cli("fresh_build_dir.py", ["--out-dir", str(out_v5)], data)
        assert p9.returncode == 2 and not (out_v5 / C.COHORT_FILE).exists()
        ok("thu muc co v5_*.csv: tu choi (exit 2)")

        # (10) loader cua script dong bang (eval_v5, run_v5_multimodel) doc duoc thu muc moi
        os.environ["MELD_DATA_DIR"] = str(out1)
        import eval_v5 as E  # noqa: E402
        import run_v5_multimodel as R  # noqa: E402
        df = E.load("test_heldout", True)
        assert len(df) == 480 and set(df["note_id"]) == set(expected)
        assert "note_text" in df.columns and set(df["dataset_split"]) == {"test_heldout"}
        try:
            E.load("test_heldout", False)
            raise AssertionError("G6 khong chan")
        except SystemExit:
            pass
        assert len(E.load("dev_tuning", True)) == 0
        rc = R.load_cohort("test_heldout", 0, True)
        assert len(rc) == 480 and set(rc["note_id"]) == set(expected)
        try:
            R.load_cohort("test_heldout", 0, False)
            raise AssertionError("G6 khong chan (run)")
        except SystemExit:
            pass
        ok("eval_v5.load / run_v5_multimodel.load_cohort doc duoc: 480 test_heldout, G6 van chan")

        # (11) stdout khong chua id
        joined = "\n".join(STDOUT_ALL)
        assert not re.search(r"[0-9]{8}-DS-", joined), "stdout co note_id"
        leaked = [i for i in ALL_IDS if i and i in joined]
        assert not leaked, f"stdout co {len(leaked)} id"
        ok("stdout khong chua id (regex va danh sach id synthetic)")

        print("TAT CA TEST DAT")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
