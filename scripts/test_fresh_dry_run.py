#!/usr/bin/env python3
"""DRY RUN TOAN CHUOI tren TAP TEST MOI (outputs/PREREG_fresh_test_draft.md muc 1.6 va 3). Chi synthetic.

Thu muc du lieu tam chi co split test_heldout: 60 note, 60 benh nhan (moi benh nhan 1 note), file split co
note_id, subject_id, hadm_id, gender, age_at_admission, dataset_split. Khong co dev_tuning.
  - Tao bang fresh_build_dir.py (ham main dung lai; chi doi N_DRAW 480 -> 60 TRONG TIEN TRINH, khong sua file).
  - Sinh ket qua gia lap v5 (6 model) va c1 (qwen3:4b, qwen3:14b) bang CHINH run_model cua run_v5_multimodel /
    run_c1, voi ham chat gia (khong goi Ollama). Dinh dang cot lay tu code, khong tu viet lai.
  - Chay tung buoc (lenh that trong chain_*.sh va run_analyses_v5.sh) va in bang: buoc | exit | ghi chu.

An toan: duong dan du lieu lay tu bien moi truong MELD_DATA_DIR (dat trong script, tro vao thu muc tam).
Moi subprocess chay voi HOME = thu muc tam (kiem thu muc mac dinh $HOME/meld/... khong bi ghi).
Ket qua va log chain ghi vao thu muc tam. Stdout chi so tong hop; khong in note, note_id, subject_id, gia tri tung ca.
Khong sua file co san; khong ghi .pyc. Chay: python3 scripts/test_fresh_dry_run.py [--keep] [--workdir DIR]
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parent.parent
SCRIPTS = WS / "scripts"
SYN = WS / "data_synth"
N_PAT = 60
LABS = ["ast", "alt", "platelet", "creatinine", "bilirubin", "sodium", "inr", "albumin"]
V5_MODELS = [("qwen3:1.7b", 0.6), ("qwen3:4b", 0.4), ("qwen3:8b", 0.3), ("qwen3:14b", 0.2),
             ("gemma3:12b", 0.35), ("llama3.1:8b", 0.45)]
C1_MODELS = [("qwen3:4b", 0.4), ("qwen3:14b", 0.2)]
SIX = [m for m, _ in V5_MODELS]
TWO = [m for m, _ in C1_MODELS]
NOTE_ID_RE = re.compile(r"\b1[0-9]{7}-DS-[0-9]+")
# Nguyen van QC cua bang chain_families.sh (bo phan dev 20 ca), giu nguyen de kiem dung ket qua.
QC_DEV_SNIPPET = """import sys, pandas as pd
d = pd.read_csv(sys.argv[1]).drop_duplicates("note_id", keep="last")
err = d["error"].fillna("")
ok = len(d) == 20 and (err == "").all() and d["digest"].fillna("").ne("").all()
print(f"QC dev: notes={len(d)} loi={err[err != ''].value_counts().to_dict() or 0} -> {'DAT' if ok else 'KHONG DAT'}")
sys.exit(0 if ok else 1)
"""

# ---- thu muc tam va bien moi truong (truoc khi import cac script de chung doc dung duong dan) ----
_ap = argparse.ArgumentParser()
_ap.add_argument("--keep", action="store_true", help="giu thu muc tam sau khi chay")
_ap.add_argument("--workdir", default=None, help="thu muc cha cho thu muc tam (mac dinh: thu muc tam he thong)")
ARGS = _ap.parse_args()
ROOT = Path(tempfile.mkdtemp(prefix="fresh_dry_run_", dir=ARGS.workdir))
DATA = ROOT / "data"
OUT_A = ROOT / "ket_qua_analysis"
HOME = ROOT / "home_cach_ly"
DATA.mkdir()
HOME.mkdir()
(HOME / "meld").mkdir()
os.environ["MELD_DATA_DIR"] = str(DATA)

sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import eval_v5 as E  # noqa: E402
import fresh_build_dir as FB  # noqa: E402
import prompt_v5 as P  # noqa: E402
import run_c1 as RC1  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import score_impact_v5 as S  # noqa: E402
from meld_calculator import calculate_meld_3_0  # noqa: E402

R.DATA_DIR = DATA
rows = []  # (buoc, exit, ghi chu)
details = []  # (buoc, 3 dong cuoi)
checks = []  # (ten kiem, ket qua)


def tail3(text):
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return lines[-3:]


def run(args, env, stdin=None, timeout=900):
    try:
        p = subprocess.run(args, cwd=str(WS), env=env, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return "TIMEOUT", "", str(e)


def env_cach_ly():
    env = dict(os.environ)
    env["MELD_DATA_DIR"] = str(DATA)
    env["HOME"] = str(HOME)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # HOME cach ly lam mat site-packages o user site: truyen nguyen sys.path cua tien trinh cha
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return env


def record(name, rc, ok_note, out, err):
    if rc == 0:
        rows.append((name, rc, ok_note))
        return
    t = tail3(err) or tail3(out)
    rows.append((name, rc, "LOI: " + (t[-1][:160] if t else "(khong co stderr)")))
    details.append((name, t))


def snap_tree(p):
    out = {}
    if not p.exists():
        return out
    for dp, dns, fns in os.walk(p):
        for n in dns + fns:
            fp = Path(dp) / n
            try:
                st = fp.stat()
                out[str(fp.relative_to(p))] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return out


def git_status():
    r = subprocess.run(["git", "status", "--porcelain"], cwd=str(WS), capture_output=True, text=True)
    return set(r.stdout.splitlines())


# ---- 1. sinh thu muc du lieu fresh (60 note, 1 note/benh nhan, chi test_heldout) ----
ws_before = git_status()
home_before = snap_tree(HOME)

base = pd.read_csv(SYN / "mimic_cohort_500.csv", dtype={"note_id": str})
sel_rows, note_rows = [], []
for k in range(N_PAT):
    b = base.iloc[k % len(base)]
    text = f"{b['note_text']}\n[dry-run {k:02d}]"
    nid = f"1{9000000 + k}-DS-01"
    age = b["age_at_admission"]
    age = 65 if pd.isna(age) else int(age)
    rec = {"note_id": nid, "fresh_rank": k + 1, "subject_id": str(20000000 + k), "hadm_id": str(25000000 + k),
           "gender": "F" if k % 2 == 0 else "M", "age_at_admission": age}
    for v in LABS:
        x = b[v]
        rec[v] = "" if pd.isna(x) else repr(float(x))
    rec["note_length"] = len(text)
    sel_rows.append(rec)
    note_rows.append({"note_id": nid, "text": text})
pd.DataFrame(sel_rows).to_csv(DATA / "fresh_selection.csv", index=False)
pd.DataFrame(note_rows).to_csv(DATA / "fresh_notes.csv", index=False)

# bang chinh fresh_build_dir.py (N_DRAW doi thanh 60 trong tien trinh; file khong sua)
FB.N_DRAW = N_PAT
buf = io.StringIO()
old_argv = sys.argv
sys.argv = ["fresh_build_dir.py", "--out-dir", str(DATA)]
try:
    with contextlib.redirect_stdout(buf):
        build_rc = FB.main()
except SystemExit as e:
    build_rc = e.code
finally:
    sys.argv = old_argv
build_out = buf.getvalue()
build_rows = [ln for ln in build_out.splitlines() if ln.strip()]
rows.append(("0 fresh_build_dir (in-process, N=60)", build_rc, " | ".join(build_rows)[:160] if build_rc == 0 else "LOI"))
if build_rc != 0:
    details.append(("0 fresh_build_dir", build_rows[-3:]))

cohort = pd.read_csv(DATA / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(DATA / "mimic_cohort_split_500.csv", dtype={"note_id": str, "subject_id": str, "hadm_id": str})
checks.append(("cot split dung 6 cot", list(split.columns) == ["note_id", "subject_id", "hadm_id", "gender", "age_at_admission", "dataset_split"]))
checks.append(("split: chi test_heldout", set(split["dataset_split"]) == {"test_heldout"} and len(split) == N_PAT))
checks.append(("split: khong co dev_tuning", int((split["dataset_split"] == "dev_tuning").sum()) == 0))
checks.append(("moi benh nhan 1 note (subject_id duy nhat)", split["subject_id"].nunique() == N_PAT))
checks.append(("note_id cohort = note_id split", set(cohort["note_id"]) == set(split["note_id"]) and len(cohort) == N_PAT))
checks.append(("note_id dang MIMIC (1xxxxxxx-DS-n)", all(NOTE_ID_RE.fullmatch(x) for x in split["note_id"])))

# ---- 2. ket qua gia lap v5 va c1 (ham chat gia, CHINH run_model cua cac script dong bang) ----
merged = cohort.merge(split[["note_id", "gender"]], on="note_id")
recs = {r["note_text"]: r for r in merged.to_dict("records")}
assert len(recs) == N_PAT, "note_text khong duy nhat"


def corrupt(rng, p, note, r, v):
    g = r[v]
    if pd.isna(g):
        return None
    g = float(g)
    other = [x for x in E.numbers_in(E.get_contexts(note, v, "tight")) if abs(x - g) > 0.2]
    if rng.random() < p:
        return other[0] if other and rng.random() < 0.5 else g * 1.5
    return g


def meld(o, female):
    vals = [o[v] for v in S.MELD_VARS]
    if any(x is None for x in vals):
        return None
    m = calculate_meld_3_0(*vals, is_female=bool(female))
    return None if m is None or (isinstance(m, float) and math.isnan(m)) else int(round(m))


def fib4(o, age):
    a, l, pl = o["ast"], o["alt"], o["platelet"]
    if a is None or l is None or pl is None or l <= 0 or pl <= 0:
        return None
    return round(age * a / (pl * math.sqrt(l)), 2)


def make_chat(p, seed, c1):
    rng = random.Random(seed)

    def chat(model, msgs, *extra):
        note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
        r = recs[note]
        o = {v: corrupt(rng, p, note, r, v) for v in P.VARIABLES}
        body = dict(o)
        if c1:
            body["meld_3_0"] = meld(o, r["gender"] == "F")
            body["fib4"] = fib4(o, int(r["age_at_admission"]))
        return {"message": {"content": json.dumps(body)}, "prompt_eval_count": 2000 + len(note) // 4, "eval_count": 30}
    return chat


def meta(m):
    return ("0.40.2", "synthetic-" + hashlib.sha256(m.encode()).hexdigest()[:12], "Q4_K_M")


for i, (m, p) in enumerate(V5_MODELS):
    coh = R.load_cohort("test_heldout", 0, True)
    R.run_model(m, coh, "test_heldout", make_chat(p, 100 + i, False), meta)
for i, (m, p) in enumerate(C1_MODELS):
    coh = RC1.load_cohort("test_heldout", 0, True)
    RC1.run_model(m, coh, "test_heldout", R.NUM_CTX, chat_fn=make_chat(p, 200 + i, True), meta_fn=meta)

for m in SIX:
    f = DATA / f"v5_{m.replace(':', '_')}_test_heldout_ctx16384.csv"
    d = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
    checks.append((f"v5 {m}: {len(d)} dong, loi={int(d['error'].fillna('').ne('').sum())}",
                   len(d) == N_PAT and d["error"].fillna("").eq("").all()))
for m in TWO:
    f = DATA / f"c1_{m.replace(':', '_')}_test_heldout_ctx16384.csv"
    d = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
    checks.append((f"c1 {m}: {len(d)} dong, loi={int(d['error'].fillna('').ne('').sum())}",
                   len(d) == N_PAT and d["error"].fillna("").eq("").all()))

for name, ok in checks:
    print(("PASS " if ok else "FAIL ") + name)
print(f"thu muc du lieu tam: {len(list(DATA.iterdir()))} file (1 cohort, 1 split, 2 fresh, 6 v5, 2 c1)")

ENV = env_cach_ly()
PY = [sys.executable, "-W", "ignore"]
TAG = lambda m: m.replace(":", "_")  # noqa: E731
CHAIN_ENV = {"C1_INBOX": str(ROOT / "inbox_c1"), "C1_RUN": str(ROOT / "run_c1"), "C1_EXPECT_N": str(N_PAT),
             "P3_INBOX": str(ROOT / "inbox_p3"), "P3_RUN": str(ROOT / "run_p3")}
for d in ("inbox_c1", "run_c1", "inbox_p3", "run_p3"):
    (ROOT / d).mkdir(exist_ok=True)

# ---- (a) run_analyses_v5.sh, thu muc ket qua RIENG ----
OUT_A.mkdir()
rc, out, err = run(["bash", str(SCRIPTS / "run_analyses_v5.sh"), str(DATA), str(OUT_A)], ENV, timeout=900)
txts = sorted(p.name for p in OUT_A.glob("*.txt"))
fail_names = [m.group(1) for m in (re.match(r"^(\S+)\s+LOI \(xem", ln) for ln in out.splitlines()) if m]
note_a = f"{len(txts)} file .txt; 'TAT CA OK' = {'TAT CA OK' in out}" + (f"; buoc loi: {fail_names}" if fail_names else "")
record("(a) run_analyses_v5.sh (OUT rieng)", rc, note_a, out, err)
for name in fail_names:
    t = tail3((OUT_A / f"{name}.txt").read_text(errors="replace") if (OUT_A / f"{name}.txt").exists() else "")
    details.append((f"(a) buoc {name}", t))
home_after = snap_tree(HOME)
new_home = sorted(set(home_after) - set(home_before))
rows.append(("(a) kiem HOME cach ly: meld/v5_analysis co khong", "-",
             "KHONG (khong ghi mac dinh)" if not (HOME / "meld" / "v5_analysis").exists() else "CO - BAT THUONG"))
rows.append(("(a) file moi trong HOME cach ly", "-", f"{len(new_home)} muc: " + ", ".join(new_home[:6])))

# ---- (b) chuoi ho Gemma/Llama (chain_families.sh) ----
rc, out, err = run(["bash", str(SCRIPTS / "chain_families.sh"), str(DATA)], ENV, timeout=900)
record("(b1) chain_families.sh (nguyen ban)", rc, "ok", out, err)
for m in ["gemma3:12b", "llama3.1:8b"]:
    rc, out, err = run(PY + [str(SCRIPTS / "run_v5_multimodel.py"), "--models", m, "--split", "dev_tuning"], ENV)
    record(f"(b2) {m} dev_tuning (lenh chain)", rc, "ok", out, err)
    qc_file = DATA / f"v5_{TAG(m)}_dev_tuning_ctx16384.csv"
    rc2, out2, err2 = run(PY + ["-", str(qc_file)], ENV, stdin=QC_DEV_SNIPPET)
    qc_line = out2.strip().splitlines()[-1] if out2.strip() else ""
    record(f"(b2) {m} QC dev 20 ca", rc2, qc_line, out2, err2)
    rc, out, err = run(PY + [str(SCRIPTS / "run_v5_multimodel.py"), "--models", m, "--split", "test_heldout",
                             "--allow-heldout"], ENV)
    record(f"(b3) {m} test_heldout (lenh chain)", rc, "ok (resume, khong goi Ollama)", out, err)

# ---- (c) phan tich v5 tren held-out ----
H = ["--split", "test_heldout", "--allow-heldout"]
steps_c = [
    ("(c1) tier_confusion.py", ["tier_confusion.py", *H, "--models", *SIX]),
    ("(c2) decompose_tier_loss.py", ["decompose_tier_loss.py", *H]),
    ("(c3) inr_baseline_meld.py", ["inr_baseline_meld.py", *H, "--models", *SIX]),
    ("(c4) missing_inputs_by_variable.py", ["missing_inputs_by_variable.py", *H, "--models", *SIX]),
    ("(c5) patient_cluster_bootstrap.py", ["patient_cluster_bootstrap.py", *H, "--models", *SIX]),
]
for name, a in steps_c:
    rc, out, err = run(PY + [str(SCRIPTS / a[0])] + a[1:], ENV)
    record(name, rc, "ok", out, err)

# ---- (d) Condition 1 (C1) ----
steps_d = [
    ("(d1) eval_c1.py", ["eval_c1.py", *H, "--models", *TWO]),
    ("(d2) c1_decompose.py", ["c1_decompose.py", *H, "--models", *TWO]),
    ("(d3) c1_formula_nearest.py", ["c1_formula_nearest.py", *H, "--models", *TWO]),
]
for name, a in steps_d:
    rc, out, err = run(PY + [str(SCRIPTS / a[0])] + a[1:], ENV)
    record(name, rc, "ok", out, err)
for m in TWO:
    rc, out, err = run(PY + [str(SCRIPTS / "compare_c1_v5_labs.py"), "--model", m, *H], ENV)
    record(f"(d4) compare_c1_v5_labs.py {m}", rc, "ok", out, err)

# ---- (e) chain_c1_heldout.sh (ghi de inbox/run/so note) ----
rc, out, err = run(["bash", str(SCRIPTS / "chain_c1_heldout.sh"), str(DATA)], {**ENV, **CHAIN_ENV}, timeout=1200)
done_c1 = (ROOT / "inbox_c1" / "DONE").exists()
record("(e) chain_c1_heldout.sh", rc, f"ok; DONE={done_c1}", out, err)

# ---- (f) chain_phase3_posthoc.sh: khong co file think, roi co file think (gia, copy v5 qwen3:8b) ----
rc, out, err = run(["bash", str(SCRIPTS / "chain_phase3_posthoc.sh"), str(DATA)], {**ENV, **CHAIN_ENV}, timeout=900)
record("(f1) chain_phase3 (khong co think)", rc, "ok", out, err)
think = DATA / "v5think_qwen3_8b_test_heldout_ctx16384.csv"
shutil_ok = True
try:
    think.write_bytes((DATA / "v5_qwen3_8b_test_heldout_ctx16384.csv").read_bytes())
except OSError:
    shutil_ok = False
(ROOT / "inbox_p3b").mkdir(exist_ok=True)
(ROOT / "run_p3b").mkdir(exist_ok=True)
rc, out, err = run(["bash", str(SCRIPTS / "chain_phase3_posthoc.sh"), str(DATA)],
                   {**ENV, "P3_INBOX": str(ROOT / "inbox_p3b"), "P3_RUN": str(ROOT / "run_p3b")}, timeout=900)
record("(f2) chain_phase3 (co think, file gia)", rc, "ok" if shutil_ok else "khong copy duoc", out, err)

# ---- kiem tra ro ri note_id trong moi file .txt tao ra ----
leak_files = []
for p in ROOT.rglob("*.txt"):
    try:
        if NOTE_ID_RE.search(p.read_text(errors="replace")):
            leak_files.append(p.name)
    except OSError:
        pass
rows.append(("ro ri note_id trong .txt tao ra", "-", f"{len(leak_files)} file co note_id (ky vong 0)"))

# ---- kiem workspace: git status truoc/sau ----
ws_after = git_status()
new_ws = sorted(ws_after - ws_before)
rows.append(("workspace: muc git status moi sau khi chay", "-",
             "KHONG" if not new_ws else f"{len(new_ws)}: " + " | ".join(new_ws[:8])))

# ---- bang ket qua ----
print()
w1 = max(len(r[0]) for r in rows) + 2
print(f"{'buoc':<{w1}}| {'exit':<8}| ghi chu")
print("-" * (w1 + 60))
for name, rc, note in rows:
    print(f"{name:<{w1}}| {str(rc):<8}| {note}")
if details:
    print("\nCHI TIET LOI (3 dong cuoi):")
    for name, t in details:
        print(f"- {name}:")
        for ln in t:
            print(f"    {ln[:220]}")
n_ok = sum(1 for _, rc, _ in rows if rc == 0)
n_bad = sum(1 for _, rc, _ in rows if rc not in (0, "-"))
print(f"\nTONG: buoc exit 0 = {n_ok}; buoc loi = {n_bad}; kiem tra du lieu: {sum(ok for _, ok in checks)}/{len(checks)} PASS")
if ARGS.keep:
    print(f"Giu thu muc tam: {ROOT}")
else:
    import shutil
    shutil.rmtree(ROOT, ignore_errors=True)
