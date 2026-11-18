#!/usr/bin/env python3
"""Driver MO PHONG cho test chain_c1_heldout.sh (C1_RUN_SCRIPT): chay run_c1.main() that nhung model GIA (khong goi Ollama).
Chi dung voi du lieu synthetic. Doc nhan GT tu cohort trong thu muc du lieu va tra lai gia tri (kem vai bien the FIB-4)."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import prompt_c1 as C
import run_c1 as RC
import run_v5_multimodel as R
from meld_calculator import calculate_meld_3_0

gt = pd.read_csv(R.DATA_DIR / "mimic_cohort_500.csv", dtype={"note_id": str}).set_index("note_id")
sp = pd.read_csv(R.DATA_DIR / "mimic_cohort_split_500.csv", dtype={"note_id": str}).set_index("note_id")
k = {"n": 0}


def fake_chat(model, msgs, num_ctx):
    k["n"] += 1
    note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
    r = gt[gt["note_text"].astype(str) == note].iloc[0]
    labs = {v: float(r[v]) for v in C.VARIABLES}
    age = int(r["age_at_admission"])
    std = age * labs["ast"] / (labs["platelet"] * math.sqrt(labs["alt"]))
    fib = [round(std, 2), round(age * labs["ast"] / (labs["platelet"] * labs["alt"]), 2),
           round(age * labs["alt"] / (labs["platelet"] * math.sqrt(labs["ast"])), 2), round(std * 10, 2)][k["n"] % 4]
    female = str(sp.loc[r.name, "gender"]).upper().startswith("F") if r.name in sp.index else True
    meld = calculate_meld_3_0(labs["bilirubin"], labs["inr"], labs["creatinine"], labs["sodium"], labs["albumin"], is_female=int(female))
    meld = None if k["n"] % 5 == 0 else int(meld) + (1 if k["n"] % 3 == 0 else 0)
    return {"message": {"content": json.dumps({**labs, "meld_3_0": meld, "fib4": fib})}, "prompt_eval_count": 5000, "eval_count": 60}


RC.run_model.__defaults__ = (fake_chat, lambda m: ("0.0-fake", "fakedigest", "Q4_K_M"))
R.unload = lambda m: None
RC.main()
