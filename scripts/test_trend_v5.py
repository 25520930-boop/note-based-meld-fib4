"""Test trend_v5 (ban 2) tren data_synth nhan ban, model GIA co loi temporal giam theo kich thuoc."""
import contextlib, io, json, random, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import eval_v5 as E, prompt_v5 as P, run_v5_multimodel as R, trend_v5 as T

tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
c = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
s = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
dev = c[c["note_id"].isin(s.loc[s["dataset_split"] == "dev", "note_id"])]
big = pd.concat([dev.assign(note_id=dev["note_id"] + f"-{k}", note_text=dev["note_text"] + f"\n#{k}") for k in range(12)])
big.to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame({"note_id": big["note_id"], "dataset_split": "dev"}).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = E.DATA_DIR = tmp
gt = big.set_index("note_id")

def make(p_temp, seed, transient_on=None):
    rng = random.Random(seed)
    def chat(model, msgs):
        note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
        nid = gt.index[gt["note_text"] == note][0]
        if nid == transient_on:
            raise TimeoutError("x")
        out = {}
        for v in P.VARIABLES:
            g = float(gt.loc[nid, v])
            other = [x for x in E.numbers_in(E.get_contexts(note, v, "tight")) if abs(x - g) > 0.2]
            out[v] = other[0] if (other and rng.random() < p_temp) else g   # chon so khac gan keyword -> TEMPORAL
        return {"message": {"content": json.dumps(out)}}
    return chat

cohort = R.load_cohort("dev", 0, False)
models = [("qwen3:1.7b", .7), ("qwen3:4b", .5), ("qwen3:8b", .3), ("qwen3:14b", .1)]
for m, p in models:
    R.run_model(m, cohort, "dev", make(p, 1), lambda m: ("", "", ""))

def run(args):
    sys.argv = ["x", "--split", "dev", "--models"] + [m for m, _ in models] + args
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        T.main()
    return buf.getvalue()

out = run([]); print(out)
assert out.count("(Holm m=8;") == 4, "Holm m phai co dinh = 8 o moi ho"
h2a = out.split("H2a")[1].split("H2b")[0]
ors = [float(l.split("OR=")[1].split()[0]) for l in h2a.splitlines() if "OR=" in l]
assert ors and all(o < 1 for o in ors), ("temporal phai giam theo kich thuoc", ors)
out2 = run(["--exclude-vars", "platelet", "--exclude-models", "qwen3:1.7b"])
assert "(Holm m=7;" in out2 and "'1.7b'" not in out2.splitlines()[0]
# QC: loi tam thoi con lai -> dung
R.run_model("qwen3:2b", cohort, "dev", make(.1, 2, transient_on=cohort["note_id"].iloc[0]), lambda m: ("", "", ""))
sys.argv = ["x", "--split", "dev", "--models", "qwen3:2b", "qwen3:4b", "qwen3:8b"]
try:
    with contextlib.redirect_stdout(io.StringIO()):
        T.main()
    raise AssertionError("QC khong dung")
except SystemExit as e:
    assert "QC" in str(e)
# hoan vi: du lieu khong lien quan kich thuoc -> p lon
d = pd.DataFrame({"note_id": [i // 4 for i in range(400)], "log2size": [0, 1, 2, 3] * 100,
                  "y": [random.Random(i).random() < .3 for i in range(400)]}).astype({"y": int})
assert T.perm_test(d, "y", n_perm=300) > 0.05
shutil.rmtree(tmp)
print("PASS")
