"""Test compare_runs_v5.py va compare_c1_v5_labs.py tren ban sao cua data_synth (chat GIA, khong goi Ollama).

Khong doc MELD_DATA_DIR: gan thuoc tinh module (R.DATA_DIR, CR.DATA_DIR, CL.DATA_DIR) = thu muc tam.
Cohort dev trong data_synth co 8 note (i = 0..7 theo thu tu note_id). Cac con so ky vong ghi tay o duoi.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_v5 as P
import run_v5_multimodel as R
import run_c1 as RC
import compare_runs_v5 as CR
import compare_c1_v5_labs as CL

VARS = P.VARIABLES
MODEL = "qwen3:cmp"
MODEL_C1 = "qwen3:c1"
MODEL_ERR = "qwen3:c1e"
GT = lambda i, v, g: g  # chat tra dung gia tri vang
META = lambda m: ("0.12.0", "sha256:AAA", "Q4_K_M")
META_DIGEST2 = lambda m: ("0.12.0", "sha256:BBB", "Q4_K_M")
tmp = Path(tempfile.mkdtemp())
ORIG_NUM_CTX = R.NUM_CTX


def setup():
    global cohort, rows, IDX, N
    src = R.WORKSPACE / "data_synth"
    for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
        shutil.copy(src / f, tmp / f)
    sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    sp["gender"] = ["F" if i % 2 == 0 else "M" for i in range(len(sp))]  # cot gioi cho C1 (nhu test_c1)
    sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    R.DATA_DIR = tmp
    CR.DATA_DIR = tmp
    CL.DATA_DIR = tmp
    cohort = R.load_cohort("dev", 0, False)
    rows = [{"text": str(r["note_text"]), **{v: float(r[v]) for v in VARS}} for _, r in cohort.iterrows()]
    IDX = {r["text"]: i for i, r in enumerate(rows)}
    N = len(rows)
    assert N == 8 and len(IDX) == N, N  # dev = 8 note, khong trung text
    assert all(not pd.isna(r[v]) for r in rows for v in VARS)  # khong co gt NaN trong ban synthetic nay


def make_chat(rule, fail_calls=(), scores=False):
    """Chat gia: rule(i, bien, gt) -> gia tri tra ve (None = null). fail_calls: so thu tu lan goi bi loi tam thoi."""
    k = {"n": 0}

    def chat(model, msgs, num_ctx=None):
        k["n"] += 1
        if k["n"] in fail_calls:
            raise TimeoutError("synthetic timeout")
        i = IDX[msgs[-1]["content"].split("Clinical note:\n", 1)[1]]
        out = {v: rule(i, v, rows[i][v]) for v in VARS}
        if scores:
            out.update(meld_3_0=None, fib4=None)
        return {"message": {"content": json.dumps(out)}, "prompt_eval_count": 1000, "eval_count": 20}
    return chat


def run_v5(split, chat, meta=META, model=MODEL, sub=None):
    f = R.run_model(model, cohort if sub is None else sub, split, chat, meta)
    return f.name


def run_cli(fn, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(argv)
    return rc, buf.getvalue()


def test_runs():
    A = run_v5("runA", make_chat(GT))
    # 1. chay lai y het -> IDENTICAL
    B = run_v5("runB", make_chat(GT))
    res = CR.compare_names(A, B)
    assert res["N"] == N and res["only_a"] == 0 and res["only_b"] == 0, res
    assert res["notes_diff"] == 0 and res["err_a"] == 0 and res["err_b"] == 0
    assert all(c == {"identical": N, "different": 0} for c in res["per_var"].values())
    assert all(m["same"] for m in res["meta"].values()) and res["verdict"] == "IDENTICAL"
    rc, out = run_cli(CR.main, ["--a", A, "--b", B])
    assert rc == 0 and out.strip().splitlines()[-1] == "IDENTICAL", out

    # 2. vai o doi: creatinine +1e-12 (van giong), sodium -> null (khac), bilirubin +0.5 (khac)
    def rule_c(i, v, g):
        if (i, v) == (0, "creatinine"):
            return g + 1e-12
        if (i, v) == (1, "sodium"):
            return None
        if (i, v) == (2, "bilirubin"):
            return g + 0.5
        return g
    C = run_v5("runC", make_chat(rule_c))
    res = CR.compare_names(A, C)
    assert res["per_var"]["creatinine_pred"] == {"identical": N, "different": 0}
    assert res["per_var"]["sodium_pred"] == {"identical": N - 1, "different": 1}
    assert res["per_var"]["bilirubin_pred"] == {"identical": N - 1, "different": 1}
    assert res["per_var"]["inr_pred"] == {"identical": N, "different": 0}
    assert res["notes_diff"] == 2 and res["verdict"] == "DIFFERENT"
    assert all(m["same"] for m in res["meta"].values())
    rc, out = run_cli(CR.main, ["--a", A, "--b", C])
    assert rc == 0 and out.strip().splitlines()[-1] == "DIFFERENT"
    assert "note co it nhat 1 o khac: 2" in out
    assert all(r["text"] not in out for r in rows)  # khong in note

    # 3. digest khac, gia tri giong -> DIFFERENT do metadata
    D = run_v5("runD", make_chat(GT), meta=META_DIGEST2)
    res = CR.compare_names(A, D)
    assert res["notes_diff"] == 0 and all(c["different"] == 0 for c in res["per_var"].values())
    assert res["meta"]["digest"]["same"] is False and res["meta"]["digest"]["b"] == ["sha256:BBB"]
    assert res["meta"]["ollama_version"]["same"] and res["meta"]["seed"]["same"]
    assert res["verdict"] == "DIFFERENT"

    # 4. chi chay tren 5 note dau (tap con): giao = 5, 3 note chi o A khong tinh -> IDENTICAL
    S = run_v5("runS", make_chat(GT), sub=cohort.head(5))
    res = CR.compare_names(A, S)
    assert res["N"] == 5 and res["only_a"] == N - 5 and res["only_b"] == 0, res
    assert res["verdict"] == "IDENTICAL"

    # 5. hai lan goi loi tam thoi (lan 2 va 5): dong loi ben B, ca 8 o cua 2 note khac
    F = run_v5("runE", make_chat(GT, fail_calls={2, 5}))
    res = CR.compare_names(A, F)
    assert res["err_a"] == 0 and res["err_b"] == 2, res
    assert res["notes_diff"] == 2
    assert all(c["different"] == 2 for c in res["per_var"].values())
    assert res["verdict"] == "DIFFERENT"

    # 6. chay lai voi num_ctx khac (8192): gia tri giong, metadata num_ctx khac -> DIFFERENT
    R.NUM_CTX = 8192
    try:
        G = run_v5("runN", make_chat(GT))
    finally:
        R.NUM_CTX = ORIG_NUM_CTX
    res = CR.compare_names(A, G)
    assert res["notes_diff"] == 0 and res["meta"]["num_ctx"] == {"a": ["16384"], "b": ["8192"], "same": False}
    assert res["verdict"] == "DIFFERENT"

    # 7. duong dan co '/', '..', dau '\\', file khong ton tai -> thoat ma 2, khong doc file
    for bad in (["--a", "sub/" + A, "--b", A], ["--a", "..", "--b", A],
                ["--a", "a\\b.csv", "--b", A], ["--a", "khong_co.csv", "--b", A]):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            try:
                CR.main(bad)
                raise AssertionError(f"khong chan: {bad[1]!r}")
            except SystemExit as e:
                assert e.code == 2, (bad, e.code)
    return A


def test_c1_vs_v5():
    # v5: sodium = gt+3 khi i%4==1 (i = 1,5). C1: creatinine = gt+1000 khi i%3==0 (0,3,6); albumin = null khi i%5==0 (0,5);
    # sodium = gt+3 khi i%4==1 (giong v5 -> khong doi nhan).
    def v5_rule(i, v, g):
        return g + 3.0 if (v == "sodium" and i % 4 == 1) else g

    def c1_rule(i, v, g):
        if v == "creatinine" and i % 3 == 0:
            return g + 1000.0
        if v == "albumin" and i % 5 == 0:
            return None
        if v == "sodium" and i % 4 == 1:
            return g + 3.0
        return g

    R.run_model(MODEL_C1, cohort, "dev", make_chat(v5_rule), META)
    RC.run_model(MODEL_C1, RC.load_cohort("dev", 0, False), "dev", 16384, make_chat(c1_rule, scores=True), META)
    cre = [i for i in range(N) if i % 3 == 0]
    alb = [i for i in range(N) if i % 5 == 0]
    assert cre == [0, 3, 6] and alb == [0, 5]  # tay: N=8
    res = CL.compare(MODEL_C1, "dev", 16384, 16384)
    s = res["stats"]
    assert res["cohort_n"] == N and res["common_n"] == N and res["missing_c1"] == res["missing_v5"] == 0
    assert res["err_c1"] == 0 and res["err_v5"] == 0
    assert s["creatinine"] == {"identical": N - len(cre), "different": len(cre),
                               "label_changed": len(cre), "changed_with_err": 0}
    assert s["albumin"] == {"identical": N - len(alb), "different": len(alb),
                            "label_changed": len(alb), "changed_with_err": 0}
    for v in ("sodium", "bilirubin", "inr", "ast", "alt", "platelet"):
        assert s[v] == {"identical": N, "different": 0, "label_changed": 0, "changed_with_err": 0}, (v, s[v])
    assert res["notes_changed"] == len(set(cre) | set(alb)) == 4
    assert sum(res["transitions"].values()) == len(cre) + len(alb) == 5
    assert all(k.startswith("MATCH -> ") for k in res["transitions"])  # v5 dung gt, moi doi deu tu MATCH

    rc, out = run_cli(CL.main, ["--model", MODEL_C1, "--split", "dev", "--c1-ctx", "16384", "--v5-ctx", "16384"])
    assert rc == 0 and "khac gia tri lam doi nhan: 5/5" in out, out
    assert all(r["text"] not in out for r in rows)

    # G6: test_heldout bi chan khi khong co --allow-heldout (chan truoc khi doc ket qua)
    try:
        CL.compare(MODEL_C1, "test_heldout", 16384, 16384, allow_heldout=False)
        raise AssertionError("heldout khong bi chan")
    except SystemExit as e:
        assert "G6" in str(e.code)
    try:
        CL.main(["--model", MODEL_C1, "--split", "test_heldout"])
        raise AssertionError("heldout khong bi chan (CLI)")
    except SystemExit as e:
        assert "G6" in str(e.code)

    # thieu file C1 -> thoat ma 2 (khong traceback)
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        try:
            CL.main(["--model", "qwen3:khong_co", "--split", "dev"])
            raise AssertionError("thieu file khong bi bao")
        except SystemExit as e:
            assert e.code == 2


def test_c1_error_row():
    # C1 loi o lan goi dau (note 0): 8 o khac (NaN vs gt), 8 nhan doi MATCH -> MODEL_ERROR, tat ca lien quan loi
    R.run_model(MODEL_ERR, cohort, "dev", make_chat(GT), META)
    RC.run_model(MODEL_ERR, RC.load_cohort("dev", 0, False), "dev", 16384,
                 make_chat(GT, fail_calls={1}, scores=True), META)
    res = CL.compare(MODEL_ERR, "dev", 16384, 16384)
    assert res["err_c1"] == 1 and res["err_v5"] == 0
    assert all(res["stats"][v] == {"identical": N - 1, "different": 1, "label_changed": 1,
                                   "changed_with_err": 1} for v in VARS), res["stats"]
    assert res["notes_changed"] == 1
    assert res["transitions"] == {"MATCH -> MODEL_ERROR": 8}


setup()
A_NAME = test_runs()
test_c1_vs_v5()
test_c1_error_row()
shutil.rmtree(tmp)
print("PASS")
