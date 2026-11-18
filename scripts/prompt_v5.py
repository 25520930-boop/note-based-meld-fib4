"""Prompt v5 (MELD + FIB-4, 8 bien, 1 lan goi). File moi; khong sua file dong bang.

Quyet dinh thiet ke: DECISIONS.md 2026-10-10. Few-shot hoan toan TU CHE (khong lay tu MIMIC).
Quy tac B: lay gia tri GAN NHAT ghi trong note; null chi khi note khong co so nao cho bien do.
"""
import json

PROMPT_VERSION = "v5.0"
VARIABLES = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]

SYSTEM_PROMPT = """You extract laboratory values from one clinical note (a hospital discharge summary).
Return a JSON object with exactly these keys: creatinine, bilirubin, sodium, inr, albumin, ast, alt, platelet.

Rules:
1. Each value is a number copied from the note, without units. Do not compute, convert or estimate anything.
2. If a test appears more than once in the note (for example on admission and at discharge), return the most recent value written in the note.
3. If the note contains no number at all for a test, return null for that key. Never guess.
4. bilirubin means total bilirubin. ast is AST (SGOT). alt is ALT (SGPT). platelet is the platelet count as written (for example 95 for 95 K/uL).
5. Lab shorthand is common, for example "T BILI-2.2", "INR(PT)-1.9", "Plt-95", "ALT(SGPT)-40", "Na 131", or a table with one column per day.
Output only the JSON object."""

_EX1_NOTE = """Name: ___   Unit No: ___
Service: MEDICINE
History of Present Illness:
Mr. ___ is a ___ man with alcohol-related cirrhosis admitted with confusion and abdominal distension.
Pertinent Results:
___ 02:10PM BLOOD WBC-8.1 RBC-3.20* Hgb-9.8* Hct-29.0* Plt Ct-88*
___ 02:10PM BLOOD PT-18.2* INR(PT)-1.7*
___ 02:10PM BLOOD Glucose-101 UreaN-34* Creat-1.9* Na-129* K-4.1
___ 02:10PM BLOOD ALT-52* AST-96* TotBili-3.4* Albumin-2.6*
___ 06:05AM BLOOD WBC-6.4 Plt Ct-101*
___ 06:05AM BLOOD PT-16.0* INR(PT)-1.5*
___ 06:05AM BLOOD UreaN-22* Creat-1.2 Na-134 K-3.8
___ 06:05AM BLOOD ALT-41 AST-70* TotBili-2.1*
Discharge Condition: Stable."""
_EX1_OUT = {"creatinine": 1.2, "bilirubin": 2.1, "sodium": 134, "inr": 1.5,
            "albumin": 2.6, "ast": 70, "alt": 41, "platelet": 101}

_EX2_NOTE = """Name: ___   Unit No: ___
Chief Complaint: Fever, cough.
Brief Hospital Course:
Treated for community-acquired pneumonia with ceftriaxone and azithromycin. No liver disease.
Discharge Labs:
Creatinine 0.8, sodium 139, platelets 245.
Discharge Instructions: Follow up with primary care in 1 week."""
_EX2_OUT = {"creatinine": 0.8, "bilirubin": None, "sodium": 139, "inr": None,
            "albumin": None, "ast": None, "alt": None, "platelet": 245}

_EX3_NOTE = """Name: ___   Unit No: ___
Service: SURGERY
Pertinent Results:
Lab         ___    ___    ___
Creat       1.0    1.3    1.6
Na          141    137    135
T Bili      0.9    1.4    2.0
INR         1.1    1.2    1.4
Plt         310    280    190
AST         33     48     61
ALT         29     40     44
Albumin     3.9    3.5    3.1
Discharge Diagnosis: Acute cholecystitis, s/p cholecystectomy."""
_EX3_OUT = {"creatinine": 1.6, "bilirubin": 2.0, "sodium": 135, "inr": 1.4,
            "albumin": 3.1, "ast": 61, "alt": 44, "platelet": 190}

FEWSHOT = [(_EX1_NOTE, _EX1_OUT), (_EX2_NOTE, _EX2_OUT), (_EX3_NOTE, _EX3_OUT)]

SCHEMA = {
    "type": "object",
    "properties": {v: {"type": ["number", "null"]} for v in VARIABLES},
    "required": list(VARIABLES),
    "additionalProperties": False,
}


def _user(note_text: str) -> str:
    return f"Clinical note:\n{note_text}"


def build_messages(note_text: str):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for note, out in FEWSHOT:
        msgs.append({"role": "user", "content": _user(note)})
        msgs.append({"role": "assistant", "content": json.dumps(out)})
    msgs.append({"role": "user", "content": _user(str(note_text))})
    return msgs
