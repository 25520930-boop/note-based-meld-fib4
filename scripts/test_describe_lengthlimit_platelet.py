"""Test describe_lengthlimit_platelet.py tren ban sao synthetic (khong Ollama, khong du lieu that)."""
import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import describe_lengthlimit_platelet as D
import eval_v5 as E
import run_v5_multimodel as R

nan = np.nan
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv")
sp["gender"] = "F"
sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
co = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
co["platelet"] = 777.0          # GT platelet khong co trong note -> pred sai & khong o ngu canh = FABRICATION
co.to_csv(tmp / "mimic_cohort_500.csv", index=False)
R.DATA_DIR = tmp
ids = sp.loc[sp["dataset_split"] == "test_heldout", "note_id"].astype(str)
g = co[co["note_id"].isin(ids)].reset_index(drop=True)
n = len(g)
VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]


def v5file(tag, plt_pred, prompt=None):
    d = pd.DataFrame({"note_id": g["note_id"], "error": ""})
    for v in VARS:
        d[f"{v}_pred"] = g[v]
    d["platelet_pred"] = plt_pred
    if prompt is not None:
        d["prompt_eval_count"] = prompt
    return d


# model "x": pred khong co trong note -> Fab=n, in_note=0
v5file("x", 987654.0).to_csv(tmp / "v5_qwen3_x_test_heldout_ctx16384.csv", index=False)
# model "y": pred = so co trong note nhung NGOAI ngu canh platelet (dua vao cung ham ngu canh cua eval_v5)
pl = []
for t in g["note_text"]:
    ctx_vals = E.numbers_in(E.get_contexts(t, "platelet", "tight"))
    cand = [float(x) for x in E.NUM_RE.findall(str(t)) if not any(E.close(float(x), v, E.PRIMARY_TOL) for v in ctx_vals)
            and not E.close(float(x), 777.0, E.PRIMARY_TOL)]
    pl.append(cand[0] if cand else nan)
v5file("y", pl).to_csv(tmp / "v5_qwen3_y_test_heldout_ctx16384.csv", index=False)
n_y = int(sum(not np.isnan(p) for p in pl))
# thinking qwen3:8b: do dai 1000..n*1000, 5 ca dai nhat = LengthLimit, 2 ca thieu do dai (lay tu file tat thinking)
off = v5file("8b", g["platelet"], prompt=[1000.0 * (i + 1) for i in range(n)])
off.to_csv(tmp / "v5_qwen3_8b_test_heldout_ctx16384.csv", index=False)
th = off.copy()
th["error"] = ["LengthLimit" if i >= n - 5 else "" for i in range(n)]
th.loc[[0, 1], "prompt_eval_count"] = nan
th["thinking_chars"] = 5000
th.to_csv(tmp / "v5think_qwen3_8b_test_heldout_ctx16384.csv", index=False)

sys.argv = ["x", "--models", "qwen3:x", "qwen3:y", "--think-models", "qwen3:8b", "--split", "test_heldout", "--allow-heldout"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    D.main()
out = buf.getvalue()
print(out)
# (A)
assert f"dong thinking={n} | LengthLimit=5 | loi khac=0 | do dai lay tu file tat thinking: 2 ca" in out
rows = [l for l in out.splitlines() if re.match(r"\s+\(.*\]\s+n=", l)]
assert len(rows) == 4, rows
nn = [int(re.search(r"n=\s*(\d+)", l).group(1)) for l in rows]
ll = [int(re.search(r"LengthLimit=\s*(\d+)", l).group(1)) for l in rows]
assert sum(nn) == n and sum(ll) == 5 and ll[-1] == 5 and ll[0] == 0, (nn, ll)
assert "trung vi prompt_eval_count: LengthLimit=" in out
# (B)
x = [l for l in out.splitlines() if l.strip().startswith("qwen3:x")][0]
y = [l for l in out.splitlines() if l.strip().startswith("qwen3:y")][0]
assert f"Fab={n} / co_GT={n}" in x and "xuat hien dang so trong note=0" in x and f"KHONG xuat hien o dau={n}" in x, x
assert f"Fab={n_y} / co_GT={n}" in y and f"xuat hien dang so trong note={n_y}" in y and "KHONG xuat hien o dau=0" in y, y
assert "99000001" not in out and "Chief Complaint" not in out
shutil.rmtree(tmp)
print("PASS describe_lengthlimit_platelet")
