"""Test end-to-end run_analyses_v5.sh tren synthetic (split test_heldout cua data_synth), 4 model gia."""
import json, random, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import eval_v5 as E, prompt_v5 as P, run_v5_multimodel as R
tmp = Path(tempfile.mkdtemp()); out = Path(tempfile.mkdtemp())
for f in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
    shutil.copy(R.WORKSPACE / "data_synth" / f, tmp / f)
c = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str}); s = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
ho = c[c["note_id"].isin(s.loc[s["dataset_split"] == "test_heldout", "note_id"])]
big = pd.concat([ho.assign(note_id=ho["note_id"] + f"-{k}", note_text=ho["note_text"] + f"\n#{k}") for k in range(int(__import__('os').environ.get('COPIES', '4')))])
big.to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame({"note_id": big["note_id"], "dataset_split": "test_heldout",
              "gender": ["F", "M"] * (len(big) // 2) + ["F"] * (len(big) % 2)}).to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
R.DATA_DIR = tmp
gt = big.set_index("note_id")
def make(p, seed):
    rng = random.Random(seed)
    def chat(model, msgs):
        note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
        r = gt[gt["note_text"] == note].iloc[0]
        o = {}
        for v in P.VARIABLES:
            g = float(r[v]); other = [x for x in E.numbers_in(E.get_contexts(note, v, "tight")) if abs(x - g) > .2]
            o[v] = (other[0] if other and rng.random() < .5 else g * 1.5) if rng.random() < p else g
        return {"message": {"content": json.dumps(o)}}
    return chat
coh = R.load_cohort("test_heldout", 0, True)
for m, p in (("qwen3:1.7b", .6), ("qwen3:4b", .4), ("qwen3:8b", .3), ("qwen3:14b", .2)):
    R.run_model(m, coh, "test_heldout", make(p, 3), lambda m: ("0.40.2", "d", "Q4_K_M"))
r = subprocess.run(["nice", "-n", "19", "bash", str(R.WORKSPACE / "scripts" / "run_analyses_v5.sh"), str(tmp), str(out)],
                   capture_output=True, text=True)
print(r.stdout[-2500:])
files = sorted(p.name for p in out.glob("*.txt"))
assert len(files) == 14, files  # 13 phan tich + 00_sha256_check
assert r.returncode == 0 and "TAT CA OK" in r.stdout, r.stdout
ids = set(big["note_id"])
for f in out.glob("*.txt"):
    txt = f.read_text()
    assert not any(i in txt for i in ids), f"note_id lot vao {f.name}"
assert "=> " in (out / "05_trend_confirm.txt").read_text()
assert "Holm m=7" in (out / "05_trend_confirm.txt").read_text()
assert (tmp / "figures_v5").exists()
shutil.rmtree(tmp); shutil.rmtree(out); print("PASS")
