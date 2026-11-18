#!/usr/bin/env python3
"""Sinh du lieu GIA (synthetic) cho data_synth/. Khong dung du lieu that.

Cot cohort suy ra tu scripts/ (xem bao cao):
  note_id, note_text                      (omission_triage.py, evaluate_cohort_500.py)
  age_at_admission                        (evaluate_fib4_cross_arch.py)
  ast, alt, platelet                      (taxonomy_v2_locked.py FIB4 vars)
  creatinine, bilirubin, sodium, inr, albumin (taxonomy_v2_locked.py MELD vars)
Cot cases suy ra tu taxonomy_v2_locked.py (res/cases.to_csv):
  note_id, mode, tolset, variable, gt, pred, label, ground_type

Mo rong (parse_diagnostic / analyte_swap_check), dung RNG rieng nen khong doi du lieu cu:
  meld_scores_500_qwen.csv           note_id + 5 cot *_pred (co ca null toan bo, ca null mot phan)
  mimic_cohort_split_500.csv         note_id, dataset_split (dev / test_heldout)
  taxonomy_v2_locked_cases.csv       them hang alt/ast (legacy primary) co ca hoan doi ALT<->AST

Seed co dinh. Chay: python3 scripts/make_synth.py
"""
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261009
WS = Path(__file__).resolve().parent.parent
OUT = WS / "data_synth"
OUT.mkdir(exist_ok=True)
rng = random.Random(SEED)

FILL = [
    "The patient reported a several day history of intermittent symptoms that worsened over the past week.",
    "He denied fever, chills, or recent travel, and reported no new medications before presentation.",
    "She lives with a family member and was independent in activities of daily living until this episode.",
    "On arrival the vital signs were stable with mild tachycardia that resolved after fluid administration.",
    "Physical examination was notable for a soft abdomen without rebound and no peripheral edema.",
    "The patient was admitted to the general medicine service for monitoring and supportive care.",
    "Symptoms improved steadily with conservative management and oral intake was tolerated by hospital day two.",
    "Diet was advanced as tolerated and ambulation was encouraged throughout the admission.",
    "Consultation was obtained and the recommendations were incorporated into the plan of care.",
    "No procedures were performed during this admission and no transfusions were required.",
    "Home medications were reconciled with the patient and a pharmacy review was completed.",
    "The patient was counseled on warning signs and when to return to the emergency department.",
    "Follow up with the primary care provider was arranged within two weeks of discharge.",
    "Social work was involved to assist with transportation to outpatient appointments.",
    "Her chronic conditions were stable during the stay and no acute exacerbation was observed.",
    "Nursing reported adequate pain control and the patient was alert and oriented throughout.",
    "A repeat examination on the day of discharge showed improvement in the presenting complaint.",
    "Oxygen saturation remained above ninety percent on room air for the entire admission.",
    "Blood cultures were not sent because the clinical picture did not suggest bacteremia.",
    "The family was updated by phone and agreed with the discharge plan.",
    "Medication adherence was discussed and a written schedule was provided to the patient.",
    "Weight was recorded daily and remained within a narrow range during the hospitalization.",
    "The patient denied any new focal neurologic symptoms during the course of the stay.",
    "Activity was restricted to walking with assistance until the physical therapy evaluation.",
    "Wound care was not required and the skin examination was unremarkable.",
    "A brief course of symptomatic therapy was given and tapered before discharge.",
    "Discharge was planned for the next morning pending stable overnight observation.",
]


def para(n):
    return " ".join(rng.sample(FILL, n))


def lab_creat(t, creat, na):
    k = round(rng.uniform(3.5, 5.2), 1)
    cl = rng.randint(96, 108)
    hco3 = rng.randint(20, 30)
    ag = rng.randint(8, 16)
    return f"___ {t} BLOOD Creat-{creat:.1f} Na-{na} K-{k:.1f} Cl-{cl} HCO3-{hco3} AnGap-{ag}"


def lab_cbc(t):
    w = round(rng.uniform(4.0, 12.0), 1)
    h = round(rng.uniform(28.0, 40.0), 1)
    p = rng.randint(120, 380)
    return f"___ {t} BLOOD WBC-{w:.1f} Hct-{h:.1f} Plt-{p}"


def lab_liver(t):
    alt = rng.randint(12, 60)
    ast = rng.randint(14, 70)
    ap = rng.randint(60, 130)
    tb = round(rng.uniform(0.3, 1.6), 1)
    al = round(rng.uniform(2.8, 4.3), 1)
    inr = round(rng.uniform(0.9, 1.4), 1)
    return f"___ {t} BLOOD ALT-{alt} AST-{ast} AlkPhos-{ap} TotBili-{tb:.1f} Albumin-{al:.1f} INR(PT)-{inr:.1f}"


def header(sex, svc):
    return (
        "Name: ___ Unit No: ___\n"
        "Admission Date: ___ Discharge Date: ___\n"
        f"Date of Birth: ___ Sex: {sex}\n"
        f"Service: {svc}\n"
        "Allergies: ___\n"
        "Attending: ___\n"
    )


def render(sex, svc, sections):
    body = "\n".join(f"{title}:\n{txt}\n" for title, txt in sections)
    return header(sex, svc) + "\n" + body


def std_tail():
    return [
        ("Discharge Medications", para(4)),
        ("Discharge Diagnosis", para(2)),
        ("Discharge Instructions", para(3)),
        ("Followup Instructions", para(2)),
    ]


def build_early(gt, na, a_unused):
    t = "04:15AM"
    pr = "Admission labs:\n" + "\n".join([lab_cbc(t), lab_creat(t, gt, na), lab_liver(t)])
    secs = [("Chief Complaint", para(1)), ("Pertinent Results", pr),
            ("History of Present Illness", para(6)), ("Past Medical History", para(3)),
            ("Physical Exam", para(3)), ("Brief Hospital Course", para(8))] + std_tail()
    return secs


def build_late(gt, na, a, b):
    secs = [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Past Medical History", para(3)), ("Physical Exam", para(3)),
            ("Brief Hospital Course", para(8))] + std_tail()
    pr = ("Admission labs:\n" + lab_creat("09:10AM", a, na) + "\n"
          + "Day three labs:\n" + lab_creat("06:00AM", b, na) + "\n"
          + "Discharge labs:\n" + lab_creat("05:30AM", gt, na) + "\n" + lab_cbc("05:30AM"))
    secs.append(("Pertinent Results", pr))
    return secs


def build_middle(gt, na, c):
    pr = ("Day one labs:\n" + lab_creat("06:20AM", c, na) + "\n"
          + "Day two labs:\n" + lab_creat("06:05AM", gt, na) + "\n" + lab_cbc("06:05AM"))
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Past Medical History", para(3)), ("Physical Exam", para(3)),
            ("Brief Hospital Course", para(8)), ("Pertinent Results", pr),
            ("Brief Hospital Course (continued)", para(8))] + std_tail()


ALT_FORMS = [
    "Labs at discharge included Creatinine: {v:.1f}.",
    "Renal labs on the final draw showed Creat={v:.1f}.",
    "Chemistry on the last draw: Cr={v:.1f}.",
]


def build_alt(gt, na, form_idx):
    t = "04:15AM"
    narrative = ALT_FORMS[form_idx].format(v=gt)
    course = para(4) + " " + narrative + " " + para(4)
    pr = "Admission labs:\n" + "\n".join([lab_cbc(t), lab_creat(t, gt, na), lab_liver(t)])
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Past Medical History", para(3)), ("Brief Hospital Course", course),
            ("Pertinent Results", pr)] + std_tail()


def build_serum(gt, na):
    course = (para(3) + f" Creatinine (serum) {gt:.1f} mg/dL on admission and Sodium {na} mEq/L. "
              + para(3))
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Brief Hospital Course", course)] + std_tail()


def build_far(gt, na, a):
    t = "04:15AM"
    pr = "Admission labs:\n" + "\n".join([lab_cbc(t), lab_creat(t, a, na), lab_liver(t)])
    course = para(4) + f" Creatinine trended to {gt:.1f} by day three. " + para(4)
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Brief Hospital Course", course), ("Pertinent Results", pr)] + std_tail()


def build_mismatch(a, na):
    t = "04:15AM"
    pr = "Admission labs:\n" + "\n".join([lab_cbc(t), lab_creat(t, a, na), lab_liver(t)])
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Brief Hospital Course", para(8)), ("Pertinent Results", pr)] + std_tail()


def build_none():
    t = "04:15AM"
    pr = "Admission labs:\n" + "\n".join([lab_cbc(t), lab_liver(t)])
    return [("Chief Complaint", para(1)), ("History of Present Illness", para(6)),
            ("Brief Hospital Course", para(8)), ("Pertinent Results", pr)] + std_tail()


KINDS = [("early", 9), ("late", 6), ("middle", 4), ("alt", 4),
         ("serum", 2), ("far", 2), ("mismatch", 2), ("none", 1)]

notes = []  # dicts: kind, note_id, text, creatinine, sodium, bilirubin, inr, albumin, ast, alt, platelet, age
idx = 0
by_kind = {k: [] for k, _ in KINDS}
alt_form_counter = 0
for kind, n in KINDS:
    for _ in range(n):
        idx += 1
        sex = rng.choice(["M", "F"])
        svc = rng.choice(["MEDICINE", "GENERAL MEDICINE", "SURGERY"])
        na = rng.randint(128, 142)
        gt = round(rng.uniform(0.6, 3.5), 1)
        a = b = c = None
        creat_cohort = gt
        if kind == "early":
            secs = build_early(gt, na, None)
        elif kind == "late":
            a = round(gt + 0.9, 1)
            b = round(gt + 0.4, 1)
            secs = build_late(gt, na, a, b)
        elif kind == "middle":
            c = round(gt + 0.6, 1)
            secs = build_middle(gt, na, c)
        elif kind == "alt":
            secs = build_alt(gt, na, alt_form_counter % 3)
            alt_form_counter += 1
        elif kind == "serum":
            secs = build_serum(gt, na)
        elif kind == "far":
            a = round(gt + 0.3, 1)
            secs = build_far(gt, na, a)
        elif kind == "mismatch":
            # text carries value a; cohort GT is a different value not present in text
            a = round(rng.uniform(1.0, 3.0), 1)
            creat_cohort = round(a + 0.5, 1)
            secs = build_mismatch(a, na)
        else:  # none
            creat_cohort = 1.1
            secs = build_none()
            na = None
        text = render(sex, svc, secs)
        sodium = na if na is not None else rng.randint(128, 142)
        notes.append({
            "note_id": f"99{idx:06d}-DS-01",
            "note_text": text,
            "age_at_admission": rng.randint(40, 85),
            "ast": rng.randint(14, 70),
            "alt": rng.randint(12, 60),
            "platelet": rng.randint(120, 380),
            "creatinine": creat_cohort,
            "bilirubin": round(rng.uniform(0.3, 1.6), 1),
            "sodium": sodium,
            "inr": round(rng.uniform(0.9, 1.4), 1),
            "albumin": round(rng.uniform(2.8, 4.3), 1),
        })
        by_kind[kind].append(notes[-1])

cohort = pd.DataFrame(notes)
cohort["note_id"] = cohort["note_id"].astype(str)
cohort.to_csv(OUT / "mimic_cohort_500.csv", index=False)

# ---- mo rong: meld_scores + split (RNG rieng) ----
rng2 = random.Random(SEED + 1)
ALL_NULL_IDX = {3, 8, 14, 21, 27}
PARTIAL_IDX = {1, 5, 11, 17}
MELD_COLS = ["creatinine", "bilirubin", "sodium", "inr", "albumin"]
ms_rows = []
for i, n in enumerate(notes):
    row = {"note_id": n["note_id"]}
    for c in MELD_COLS:
        row[f"{c}_pred"] = n[c]
    if i in ALL_NULL_IDX:
        for c in MELD_COLS:
            row[f"{c}_pred"] = np.nan
    elif i in PARTIAL_IDX:
        keep = rng2.sample(MELD_COLS, rng2.randint(1, 4))
        for c in MELD_COLS:
            if c not in keep:
                row[f"{c}_pred"] = np.nan
    row["extraction_error"] = np.nan
    ms_rows.append(row)
pd.DataFrame(ms_rows).to_csv(OUT / "meld_scores_500_qwen.csv", index=False)
split_df = pd.DataFrame({
    "note_id": [n["note_id"] for n in notes],
    "dataset_split": ["dev" if i % 4 == 0 else "test_heldout" for i in range(len(notes))],
})
split_df.to_csv(OUT / "mimic_cohort_split_500.csv", index=False)

# ---- cases ----
E, L, M, A, S, F, X, N = (by_kind[k] for k in ["early", "late", "middle", "alt", "serum", "far", "mismatch", "none"])
cases = []


def add(n, mode, tolset, var, gt, pred, label, gtype):
    cases.append({"note_id": n["note_id"], "mode": mode, "tolset": tolset, "variable": var,
                  "gt": gt, "pred": pred, "label": label, "ground_type": gtype})


# creatinine OMISSION, legacy/primary (15 rows incl. 1 note_id not in cohort)
for n in E[0:4] + L[0:3] + M[0:2] + A[0:2] + S[0:2] + F[0:1]:
    add(n, "legacy", "primary", "creatinine", n["creatinine"], np.nan, "OMISSION", "GROUNDED")
cases.append({"note_id": "99000999-DS-01", "mode": "legacy", "tolset": "primary",
              "variable": "creatinine", "gt": 1.3, "pred": np.nan, "label": "OMISSION",
              "ground_type": "GROUNDED"})

# noise rows (must be excluded by the filter)
add(E[4], "legacy", "primary", "creatinine", E[4]["creatinine"], E[4]["creatinine"], "MATCH", "GROUNDED")
add(E[5], "tight", "primary", "creatinine", E[5]["creatinine"], np.nan, "OMISSION", "GROUNDED")
for n in X:
    add(n, "legacy", "primary", "creatinine", n["creatinine"], n["creatinine"] - 0.5, "GT_STALE", "STALE")
add(N[0], "legacy", "primary", "creatinine", N[0]["creatinine"], np.nan, "FAITHFUL_MISSING", "ABSENT")
for n in E[6:8]:
    add(n, "legacy", "primary", "sodium", n["sodium"], np.nan, "OMISSION", "GROUNDED")
for n in E[6:8]:
    add(n, "legacy", "sensitivity", "sodium", n["sodium"], np.nan, "OMISSION", "GROUNDED")

# ---- mo rong: hang ALT/AST (legacy primary) cho analyte_swap_check ----
# Kich ban theo i % 10 (i = vi tri note trong cohort):
#  0 ALT->AST | 1 AST->ALT | 2 ca hai chieu | 3,4,5,8,9 khop dung | 6 mo ho (GT gan nhau) | 7 pred ALT null
def _aa(n, mode, tolset, var, gt, pred):
    cases.append({"note_id": n["note_id"], "mode": mode, "tolset": tolset, "variable": var,
                  "gt": gt, "pred": pred, "label": "SYNTH", "ground_type": "GROUNDED"})


for i, n in enumerate(notes):
    sc = i % 10
    g_alt, g_ast = float(n["alt"]), float(n["ast"])
    if sc == 6:
        g_ast = g_alt + 0.05
    elif abs(g_alt - g_ast) <= 0.15:
        g_ast = g_alt + 10.0
    p_alt, p_ast = g_alt, g_ast
    if sc in (0, 2):
        p_alt = g_ast
    if sc in (1, 2):
        p_ast = g_alt
    if sc == 7:
        p_alt = np.nan
    if sc in (8, 9):
        p_alt = g_alt + 0.05  # trong tolerance
    # ten bien: mot so ca viet HOA de test khop khong phan biet hoa/thuong
    va, vs = ("ALT", "AST") if i % 3 == 0 else ("alt", "ast")
    _aa(n, "legacy", "primary", va, g_alt, p_alt)
    _aa(n, "legacy", "primary", vs, g_ast, p_ast)
    # nhieu: mode tight va hang trung lap phai bi bo qua
    _aa(n, "tight", "primary", "alt", g_alt, g_ast)
    _aa(n, "tight", "primary", "ast", g_ast, g_alt)

cases_df = pd.DataFrame(cases)
cases_df.to_csv(OUT / "taxonomy_v2_locked_cases.csv", index=False)

# ---- self-check: OMISSION rows must have gt within legacy window (+-100 chars) of a keyword ----
KW = {
    "creatinine": [r"creatinine", r"creat\b", r"\bcr\b", r"cr-", r"cr\s*:"],
    "sodium": [r"sodium", r"\bna\b", r"na\+", r"na-", r"na\s*:"],
}
NUM_RE = re.compile(r"\d+\.\d+|\d+")
ok = total = 0
for _, r in cases_df[cases_df["label"] == "OMISSION"].iterrows():
    row = cohort[cohort["note_id"] == r["note_id"]]
    if row.empty:
        continue
    total += 1
    t = row.iloc[0]["note_text"]
    vals = []
    for kw in KW[r["variable"]]:
        for m in re.finditer(kw, t, flags=re.I):
            seg = t[max(0, m.start() - 100): min(len(t), m.end() + 100)]
            vals += [float(s) for s in NUM_RE.findall(seg)]
    gt_in = any(abs(v - float(r["gt"])) <= 0.1 + 1e-6 for v in vals)
    ok += int(gt_in and pd.isna(r["pred"]))
print(f"make_synth: notes={len(cohort)} cases={len(cases_df)} "
      f"omission_selfcheck={ok}/{total} (cohort-matched OMISSION rows)")
print(f"make_synth: wrote {OUT / 'mimic_cohort_500.csv'} and {OUT / 'taxonomy_v2_locked_cases.csv'}")
