"""Prompt Condition 1 (end-to-end): model tu trich 8 bien VA tu tinh MELD 3.0 + FIB-4. File moi. NHAP, chua dong bang.

Thiet ke: giu nguyen quy tac trich cua v5.0 (tai dung SYSTEM_PROMPT va 3 note few-shot TU CHE cua prompt_v5),
them cong thuc + yeu cau tinh diem. Output gom ca 8 gia tri da trich -> tach duoc:
  loi so hoc  = diem model bao != calculator(cac gia tri chinh model trich)
  loi trich   = cac gia tri trich != GT (nhu v5)
Gioi va tuoi dua vao dau prompt (cung thong tin ma Condition 2 lay tu du lieu cau truc).
Diem cua few-shot tinh bang calculator dong bang (scripts/meld_calculator.py) - xem test_c1.py.
"""
import json

import prompt_v5 as V

PROMPT_VERSION = "c1.0-draft"
VARIABLES = V.VARIABLES
SCORES = ["meld_3_0", "fib4"]

SYSTEM_PROMPT = V.SYSTEM_PROMPT.replace(
    "Return a JSON object with exactly these keys: creatinine, bilirubin, sodium, inr, albumin, ast, alt, platelet.",
    "Return a JSON object with exactly these keys: creatinine, bilirubin, sodium, inr, albumin, ast, alt, platelet, "
    "meld_3_0, fib4.").replace(
    "1. Each value is a number copied from the note, without units. Do not compute, convert or estimate anything.",
    "1. Each lab value is a number copied from the note, without units. Do not compute, convert or estimate lab values."
).replace("Output only the JSON object.","""6. Then compute two scores from the values you extracted (and the sex and age given above the note):
   MELD 3.0: first bound the inputs: bilirubin, INR and creatinine below 1.0 become 1.0; creatinine above 3.0 becomes 3.0;
   sodium is limited to 125-137; albumin is limited to 1.5-3.5. Then
   MELD 3.0 = 1.33*(1 if female else 0) + 4.56*ln(bilirubin) + 0.82*(137-sodium) - 0.24*(137-sodium)*ln(bilirubin)
              + 9.09*ln(INR) + 11.14*ln(creatinine) + 1.85*(3.5-albumin) - 1.83*(3.5-albumin)*ln(creatinine) + 6,
   rounded to a whole number and limited to 6-40.
   FIB-4 = age * AST / (platelet * sqrt(ALT)), rounded to 2 decimals.
   If any input needed for a score is null, that score is null.
Output only the JSON object.""")

_DEMOGRAPHICS = [("male", 58), ("female", 71), ("female", 45)]
# Diem cua 3 vi du (calculator dong bang, kiem trong test_c1.py)
_SCORES = [{"meld_3_0": 18, "fib4": 6.28}, {"meld_3_0": None, "fib4": None}, {"meld_3_0": 20, "fib4": 2.18}]

SCHEMA = {
    "type": "object",
    "properties": {**{v: {"type": ["number", "null"]} for v in VARIABLES},
                   "meld_3_0": {"type": ["integer", "null"]}, "fib4": {"type": ["number", "null"]}},
    "required": VARIABLES + SCORES,
    "additionalProperties": False,
}


def _user(note_text, sex, age):
    return f"Patient sex: {sex}. Age: {age} years.\nClinical note:\n{note_text}"


def build_messages(note_text, sex, age):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for (note, labs), (s, a), sc in zip(V.FEWSHOT, _DEMOGRAPHICS, _SCORES):
        msgs.append({"role": "user", "content": _user(note, s, a)})
        msgs.append({"role": "assistant", "content": json.dumps({**labs, **sc})})
    msgs.append({"role": "user", "content": _user(str(note_text), sex, age)})
    return msgs
