"""Test layer_b_vs_taxonomy on a hand-made synthetic mini cohort (temp dir only).

Synthetic notes (no real data) with hand-computed expected 2x2 counts, recall, kappa.
Layer B file has: an edited pair (the later row must win), round-2 rows (must be ignored in round 1),
uncertain rows, a note outside the cohort. Model outputs come from run_v5_multimodel.run_model with a
fake chat function (no Ollama). Checks the G6 block for --models with a held-out annotated note.
Run: nice -n 19 python3 scripts/test_layer_b_vs_taxonomy.py
"""
import contextlib
import csv
import io
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layer_b_vs_taxonomy as B  # noqa: E402
import eval_v5 as E  # noqa: E402
import run_v5_multimodel as R  # noqa: E402

tmp = Path(tempfile.mkdtemp())
B.DATA_DIR = tmp
R.DATA_DIR = tmp

# note_id -> (note text, GT dict, split label)
NOTES = {
    "91000001": ("Discharge labs: Creatinine 1.2 mg/dL today.", {"creatinine": 1.2}, "dev_tuning"),
    "91000002": ("Patient was discharged home in stable condition with follow-up in clinic.",
                 {"creatinine": 1.0}, "dev_tuning"),
    "91000003": ("Creatinine was checked and was within the normal range.", {"creatinine": 0.9}, "dev_tuning"),
    "91000004": ("Creatinine 2.5 on admission, improved to 1.1 at discharge.", {"creatinine": 1.4}, "dev_tuning"),
    "91000005": ("Creatinine 1.1 on admission and 1.5 on the day of discharge.", {"creatinine": 1.1}, "dev_tuning"),
    "91000006": ("Creatinine 0.9 mg/dL at discharge.", {"creatinine": 0.7}, "dev_tuning"),
    "91000007": ("Creatinine 1.8 at discharge.", {"creatinine": 1.8}, "dev_tuning"),
    "91000008": ("Sodium 131 on admission. Creatinine 1.0 today.", {"creatinine": 1.0, "sodium": 131.0}, "dev_tuning"),
    "91000009": ("Sodium 138 at discharge.", {"sodium": 138.0}, "dev_tuning"),
    "91000010": ("Discharge exam unremarkable. No sodium result recorded in this note.", {"sodium": 135.0},
                 "dev_tuning"),
    "91000011": ("Na 129 on admission, Na 133 on discharge.", {"sodium": 129.0}, "dev_tuning"),
    "91000012": ("Sodium was not measured this admission. Potassium 4.1 mg/L.", {"sodium": 140.0}, "test_heldout"),
}
NOTE_IDS = set(NOTES)

cohort_rows = []
for nid, (text, gt, _) in NOTES.items():
    row = {"note_id": nid, "note_text": text}
    row.update({v: gt.get(v, math.nan) for v in E.ALL_VARS})
    cohort_rows.append(row)
pd.DataFrame(cohort_rows).to_csv(tmp / "mimic_cohort_500.csv", index=False)
pd.DataFrame([{"note_id": n, "dataset_split": s} for n, (_, _, s) in NOTES.items()]).to_csv(
    tmp / "mimic_cohort_split_500.csv", index=False)

# Layer B rows in file order (later rows override earlier ones within a round).
FIELDS = ["note_id", "variable", "value", "absent", "uncertain", "annotator_round", "timestamp"]
LB = [
    ("91000001", "creatinine", "1.2", "0", "0", "1"),
    ("91000002", "creatinine", "1.0", "0", "0", "1"),   # superseded by the next row
    ("91000002", "creatinine", "", "1", "0", "1"),      # edit: absent (latest must win)
    ("91000003", "creatinine", "", "1", "0", "1"),
    ("91000004", "creatinine", "1.1", "0", "0", "1"),
    ("91000005", "creatinine", "1.5", "0", "0", "1"),
    ("91000006", "creatinine", "0.7", "0", "0", "1"),
    ("91000007", "creatinine", "1.8", "0", "1", "1"),   # uncertain
    ("91000008", "creatinine", "1.0", "0", "0", "1"),
    ("91000008", "sodium", "131", "0", "0", "1"),
    ("91000009", "sodium", "138", "0", "1", "1"),       # uncertain
    ("91000010", "sodium", "", "1", "0", "1"),
    ("91000011", "sodium", "133", "0", "0", "1"),
    ("91000012", "sodium", "", "1", "0", "1"),          # held-out note
    ("91000001", "creatinine", "9.9", "0", "0", "2"),   # round 2: ignored in round 1
    ("91999999", "creatinine", "", "1", "0", "1"),      # not in cohort: skipped
]
LB_PATH = tmp / B.LAYER_B_FILE
with open(LB_PATH, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(FIELDS)
    for nid, var, val, ab, unc, rnd in LB:
        w.writerow([nid, var, val, ab, unc, rnd, "2026-10-11T00:00:00Z"])

# Model outputs (fake chat). 91000007 raises an error; the rest return the dict below.
MODEL_OUT = {
    "91000001": {"creatinine": 1.2},
    "91000002": {},
    "91000003": {"creatinine": 0.9},
    "91000004": {"creatinine": 1.1},
    "91000005": {"creatinine": 1.1},
    "91000006": {"creatinine": 0.9},
    "91000008": {"creatinine": 1.0, "sodium": 131.0},
    "91000009": {"sodium": 138.0},
    "91000010": {},
    "91000011": {"sodium": 129.0},
    "91000012": {},
}


def fake(model, msgs):
    content = msgs[-1]["content"]
    hit = [nid for nid, (text, _, _) in NOTES.items() if text in content]
    assert len(hit) == 1, "fake chat could not identify the note"
    nid = hit[0]
    if nid == "91000007":
        raise ValueError("boom")
    d = {v: None for v in R.P.VARIABLES}
    d.update(MODEL_OUT[nid])
    return {"message": {"content": json.dumps(d)}, "prompt_eval_count": 100, "eval_count": 5}


meta = lambda m: ("0.0", "dg", "Q4")  # noqa: E731
coh = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
dev = coh[coh["note_id"].isin(split.loc[split["dataset_split"] == "dev_tuning", "note_id"])]
ho = coh[coh["note_id"].isin(split.loc[split["dataset_split"] == "test_heldout", "note_id"])]
R.run_model("fakeA", dev, "dev_tuning", fake, meta)
R.run_model("fakeA", ho, "test_heldout", fake, meta)


def near(a, b):
    if isinstance(b, float) and math.isnan(b):
        return isinstance(a, float) and math.isnan(a)
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)


def pooled(df, var="POOLED"):
    return df.set_index("var").loc[var]


def quiet(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = B.main(argv)
    return res, buf.getvalue()


# ---- (0) stats and round filter
res, out = quiet(["--round", "1"])
st = res["stats"]
assert st["pairs"] == 13 and st["notes"] == 12 and st["not_in_cohort"] == 1, st
assert st["invalid_value"] == 0 and st["unknown_variable"] == 0, st
tokens = set(re.findall(r"\S+", out))
assert not (tokens & NOTE_IDS), "stdout contains note_id"
for text, _, _ in NOTES.values():
    assert text[:25] not in out, "stdout contains note text"

# ---- (a) absent vs no-number. Hand computed:
# all/tight: TT=4 (n02,n03,n10,n12) TF=0 FT=0 FF=9 kappa=1
# all/legacy: n12 has 4.1 inside the 100-char window -> TT=3 TF=1 FF=9; kappa=(12/13-102/169)/(1-102/169)=54/67
# no_uncertain drops n07 and n09 (both FF): tight FF=7 kappa 1; legacy FF=7 kappa 42/53
r = pooled(res[("a", "all", "tight")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (13, 4, 0, 0, 9) and near(r.kappa, 1.0), r.to_dict()
r = pooled(res[("a", "all", "legacy")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (13, 3, 1, 0, 9) and near(r.kappa, 54 / 67), r.to_dict()
assert near(r["agree%"], 100 * 12 / 13)
r = pooled(res[("a", "no_uncertain", "tight")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (11, 4, 0, 0, 7) and near(r.kappa, 1.0), r.to_dict()
r = pooled(res[("a", "no_uncertain", "legacy")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (11, 3, 1, 0, 7) and near(r.kappa, 42 / 53), r.to_dict()
r = pooled(res[("a", "all", "legacy")], "creatinine")
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (8, 2, 0, 0, 6) and near(r.kappa, 1.0), r.to_dict()
r = pooled(res[("a", "all", "legacy")], "sodium")  # TT=n10, TF=n12 (legacy), FF=n08,n09,n11
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (5, 1, 1, 0, 3) and near(r.kappa, 6 / 11), r.to_dict()
r = pooled(res[("a", "all", "tight")], "sodium")
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (5, 2, 0, 0, 3) and near(r.kappa, 1.0), r.to_dict()

# ---- (b) recall of V for the human latest value. Value rows: 9 (creat 6, sodium 3); hits 8 (n06 0.7 vs 0.9 miss)
r = pooled(res[("b", "all", "tight")])
assert r.value_rows == 9 and r.in_V == 8 and near(r["recall%"], 100 * 8 / 9), r.to_dict()
r = pooled(res[("b", "all", "legacy")])
assert r.value_rows == 9 and r.in_V == 8, r.to_dict()
r = pooled(res[("b", "all", "tight")], "creatinine")
assert r.value_rows == 6 and r.in_V == 5, r.to_dict()
r = pooled(res[("b", "all", "tight")], "sodium")
assert r.value_rows == 3 and r.in_V == 3, r.to_dict()
r = pooled(res[("b", "no_uncertain", "tight")])
assert r.value_rows == 7 and r.in_V == 6, r.to_dict()
r = pooled(res[("b", "no_uncertain", "tight")], "creatinine")
assert r.value_rows == 5 and r.in_V == 4, r.to_dict()
r = pooled(res[("b", "no_uncertain", "tight")], "sodium")
assert r.value_rows == 2 and r.in_V == 2, r.to_dict()

# ---- (c) human latest == GT vs automatic GROUNDED (value rows with GT).
# all pooled: TT=5 TF=1 FT=2 FF=1 kappa=2/11 ; creatinine: TT3 TF1 FT1 FF1 kappa=1/4 ; sodium: TT2 TF0 FT1 FF0 kappa=0
r = pooled(res[("c", "all", "tight")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (9, 5, 1, 2, 1) and near(r.kappa, 2 / 11), r.to_dict()
r = pooled(res[("c", "all", "legacy")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (9, 5, 1, 2, 1) and near(r.kappa, 2 / 11), r.to_dict()
r = pooled(res[("c", "all", "tight")], "creatinine")
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (6, 3, 1, 1, 1) and near(r.kappa, 0.25), r.to_dict()
r = pooled(res[("c", "all", "tight")], "sodium")
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (3, 2, 0, 1, 0) and near(r.kappa, 0.0), r.to_dict()
r = pooled(res[("c", "no_uncertain", "tight")])
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (7, 3, 1, 2, 1) and near(r.kappa, 2 / 23), r.to_dict()
r = pooled(res[("c", "no_uncertain", "tight")], "creatinine")
assert (r.n, r.TT, r.TF, r.FT, r.FF) == (5, 2, 1, 1, 1) and near(r.kappa, 1 / 6), r.to_dict()

# ---- (d) models. Human-ref agreement: 8/13 (creat 4/8, sodium 4/5); auto MATCH: 7/13 (creat 4/8, sodium 3/5).
# error row (91000007) counts as disagreement and is in the denominator; without uncertain it is gone.
try:
    B.main(["--models", "fakeA"])
    raise AssertionError("held-out annotated note with --models was not blocked")
except SystemExit as e:
    assert "G6" in str(e), str(e)

res_d, out_d = quiet(["--models", "fakeA", "--allow-heldout"])
assert "91000" not in out_d and not (set(re.findall(r"\S+", out_d)) & NOTE_IDS)
assert res_d[("d_pairs", "fakeA")] == (13, 13)
r = pooled(res_d[("d", "fakeA", "all")])
assert r.pairs == 13 and r.model_err == 1 and near(r["human_ref_agree%"], 100 * 8 / 13) \
    and near(r["auto_MATCH%"], 100 * 7 / 13), r.to_dict()
r = pooled(res_d[("d", "fakeA", "all")], "creatinine")
assert r.pairs == 8 and r.model_err == 1 and near(r["human_ref_agree%"], 50.0) and near(r["auto_MATCH%"], 50.0)
r = pooled(res_d[("d", "fakeA", "all")], "sodium")
assert r.pairs == 5 and r.model_err == 0 and near(r["human_ref_agree%"], 80.0) and near(r["auto_MATCH%"], 60.0)
r = pooled(res_d[("d", "fakeA", "no_uncertain")])
assert r.pairs == 11 and r.model_err == 0 and near(r["human_ref_agree%"], 100 * 7 / 11) \
    and near(r["auto_MATCH%"], 100 * 6 / 11), r.to_dict()
r = pooled(res_d[("d", "fakeA", "no_uncertain")], "sodium")
assert r.pairs == 4 and near(r["human_ref_agree%"], 75.0) and near(r["auto_MATCH%"], 50.0), r.to_dict()

# ---- round 2 selects only the round-2 row (value 9.9, not in V)
res2, _ = quiet(["--round", "2"])
assert res2["stats"]["pairs"] == 1
r = pooled(res2[("b", "all", "tight")])
assert r.value_rows == 1 and r.in_V == 0, r.to_dict()

# ---- missing Layer B file -> clean exit
try:
    B.main(["--layer-b", "no_such_layer_b.csv"])
    raise AssertionError("missing Layer B file not reported")
except SystemExit as e:
    assert "Layer B file absent" in str(e), str(e)

shutil.rmtree(tmp)
print("PASS")
