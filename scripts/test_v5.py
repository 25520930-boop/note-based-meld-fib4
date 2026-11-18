"""Test v5 tren data_synth voi ham model GIA (khong goi Ollama)."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_v5 as P
import run_v5_multimodel as R

tmp = Path(tempfile.mkdtemp())
src = R.WORKSPACE / "data_synth"
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(src / f, tmp / f)
R.DATA_DIR = tmp

m = P.build_messages("NOTE X")
assert m[0]["role"] == "system" and len(m) == 8 and "NOTE X" in m[-1]["content"]
for _, out in P.FEWSHOT:
    assert set(out) == set(P.VARIABLES)
assert set(P.SCHEMA["required"]) == set(P.VARIABLES)

calls = []


def fake(model, msgs):
    calls.append(1)
    n = len(calls)
    if n == 2:
        raise TimeoutError("secret note text")
    if n == 3:
        return {"message": {"content": "not json"}, "prompt_eval_count": 100, "eval_count": 5}
    if n == 4:
        return {"message": {"content": json.dumps({v: "x" for v in P.VARIABLES})}}
    c = {v: 1.0 for v in P.VARIABLES}
    c["platelet"] = None
    return {"message": {"content": json.dumps(c)},
            "prompt_eval_count": R.NUM_CTX if n == 5 else 3000, "eval_count": 40}


meta = lambda m: ("0.40.2", "dg", "Q4_K_M")
cohort = R.load_cohort("dev", 0, False)
assert len(cohort) >= 5, len(cohort)
try:
    R.load_cohort("test_heldout", 0, False)
    raise AssertionError("heldout khong bi chan")
except SystemExit as e:
    assert "G6" in str(e)
f = R.run_model("qwen3:test", cohort, "dev", fake, meta)
df = pd.read_csv(f, dtype={"note_id": str})
assert len(df) == len(cohort)
errs = df["error"].fillna("").tolist()
assert errs[1] == "TimeoutError" and errs[2] == "ParseError" and errs[3] == "BadType", errs
assert "secret" not in f.read_text()
assert df.loc[4, "near_ctx_limit"] == 1
if len(df) > 5:
    assert df.loc[5, "near_ctx_limit"] == 0
assert pd.isna(df.loc[0, "platelet_pred"]) and df.loc[0, "ast_pred"] == 1.0
assert (df["note_chars"] > 0).all()

# Chay tiep: chi ca loi tam thoi (TimeoutError) duoc chay lai; ParseError/BadType la output model -> xong.
n1 = len(calls)
R.run_model("qwen3:test", cohort, "dev", fake, meta)
assert len(calls) == n1 + 1, ("chi 1 ca loi tam thoi phai chay lai", len(calls) - n1)
df2 = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
assert len(df2) == len(cohort) and (df2["error"].fillna("") != "TimeoutError").all()
n2 = len(calls)
R.run_model("qwen3:test", cohort, "dev", fake, meta)
assert len(calls) == n2, "khong chay tiep duoc"
R.summarize("qwen3:test", f)

# Ollama chet: dung sau MAX_CONSEC_TRANSIENT loi lien tiep, khong danh dau ca con lai la xong.
def dead(model, msgs):
    raise ConnectionError("down")
try:
    R.run_model("qwen3:dead", cohort, "dev", dead, meta)
    raise AssertionError("khong dung khi Ollama chet")
except SystemExit as e:
    assert "lien tiep" in str(e)
fd = R.DATA_DIR / f"v5_qwen3_dead_dev_ctx{R.NUM_CTX}.csv"
assert len(pd.read_csv(fd)) == R.MAX_CONSEC_TRANSIENT
shutil.rmtree(tmp)
print("PASS")
