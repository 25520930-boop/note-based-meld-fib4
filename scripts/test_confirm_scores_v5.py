"""Test confirm_scores_v5 tren synthetic: model gia nhan 3 bilirubin -> MELD lech len."""
import contextlib, io, json, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import confirm_scores_v5 as CS, prompt_v5 as P, run_v5_multimodel as R, score_impact_v5 as S
tmp = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
c = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str}); s = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
dev = c[c["note_id"].isin(s.loc[s["dataset_split"] == "dev", "note_id"])]
big = pd.concat([dev.assign(note_id=dev["note_id"] + f"-{k}", note_text=dev["note_text"] + f"\n#{k}") for k in range(6)])
big.to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame({"note_id": big["note_id"], "dataset_split": "dev", "gender": "F"}).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = S.DATA_DIR = tmp
gt = big.set_index("note_id")
def chat(model, msgs):
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"] == note].iloc[0]
    return {"message": {"content": json.dumps({v: float(r[v]) * (6 if v == "bilirubin" else 1) for v in P.VARIABLES})}}
R.run_model("qwen3:14b", R.load_cohort("dev", 0, False), "dev", chat, lambda m: ("", "", ""))
sys.argv = ["x", "--split", "dev"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    CS.main()
out = buf.getvalue(); print(out)
assert "MELD:" in out and "LECH LEN" in out, out
assert "FIB4:" in out and "over/under=0/0" in out and "KHONG CO BANG CHUNG LECH" in out
try:
    sys.argv = ["x", "--split", "test_heldout"]; CS.main(); raise AssertionError("G6")
except SystemExit as e:
    assert "G6" in str(e)
shutil.rmtree(tmp); print("PASS")
