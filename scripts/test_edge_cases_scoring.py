#!/usr/bin/env python3
"""Test CA BIEN cho cac ham tinh diem / parse / cham nhan (chi import, KHONG sua file dong bang). Chi so gia.

Muc dich: ghi lai HANH VI THAT cua code o cac tinh huong de sai ngam. Moi test hoac khang dinh hanh vi dung,
hoac (danh dau "GHI NHAN") khang dinh hanh vi hien tai can biet khi dien giai ket qua. Chay: python3 scripts/test_edge_cases_scoring.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meld_calculator import calculate_meld_3_0 as meld  # noqa: E402  (dong bang)
from score_impact_v5 import fib4, fib4_tier, meld_tier  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import eval_v5 as E  # noqa: E402

NOTES = []
BASE = dict(bilirubin=2.0, inr=1.5, creatinine=1.5, sodium=130, albumin=2.5, is_female=0)


def m(**kw):
    a = dict(BASE)
    a.update(kw)
    return meld(**a)


def note(msg):
    NOTES.append(msg)


def test_meld_clamps():
    assert m(creatinine=4.2) == m(creatinine=3.0), "Cr > 3 phai chan ve 3"
    assert m(creatinine=0.6) == m(creatinine=1.0), "Cr < 1 phai nang len 1"
    assert m(sodium=119) == m(sodium=125) and m(sodium=142) == m(sodium=137), "Na chan 125-137"
    assert m(bilirubin=0.4) == m(bilirubin=1.0) and m(inr=0.9) == m(inr=1.0), "bili/INR < 1 -> 1"
    assert m(albumin=1.2) == m(albumin=1.5) and m(albumin=4.1) == m(albumin=3.5), "albumin chan 1.5-3.5"
    assert meld(0.5, 1.0, 0.8, 140, 4.2, 0) == 6, "san 6"
    assert meld(25, 4.5, 3.8, 121, 1.4, 1) == 40, "tran 40"
    assert m(is_female=1) - m(is_female=0) in (1, 2), "nu cong 1.33 diem tho"
    assert m(creatinine=1.1, on_dialysis=True) == m(creatinine=3.0), "loc mau -> Cr = 3.0"


def test_meld_missing_and_bad():
    for k in ("bilirubin", "inr", "creatinine", "sodium", "albumin"):
        assert math.isnan(m(**{k: np.nan})) and math.isnan(m(**{k: None})), f"thieu {k} -> NaN"
    # GHI NHAN: gia tri am / bang 0 KHONG bi bao loi, bi nang len san 1.0 (bili/INR/Cr) mot cach im lang
    assert m(creatinine=-1) == m(creatinine=1.0) and m(inr=0) == m(inr=1.0)
    note("MELD: gia tri <= 0 (vd INR 0, Cr -1) KHONG bi bao loi, im lang thanh 1.0 -> nen dem so du doan <= 0 tren du lieu that.")
    # GHI NHAN: chuoi so duoc chap nhan ("2.0")
    assert m(bilirubin="2.0") == m(bilirubin=2.0)
    # vo cung -> loi (khong im lang)
    try:
        m(bilirubin=float("inf"))
        raise AssertionError("inf phai gay loi")
    except (OverflowError, ValueError):
        pass
    # GHI NHAN: is_female=NaN bi coi la NU (NaN la truthy); pipeline tinh is_female = int(gender=='F') nen khong gap
    assert m(is_female=np.nan) == m(is_female=1)
    note("MELD: is_female=NaN -> tinh la nu; pipeline luon truyen 0/1 tu cot gender (0 thieu, results/2026-10-17/cohort_description.txt) nen khong anh huong.")


def test_tiers():
    assert [meld_tier(x) for x in (6, 14, 15, 24, 25, 40)] == [0, 0, 1, 1, 2, 2]
    assert fib4_tier(1.2999) == 0 and fib4_tier(1.30) == 1 and fib4_tier(2.67) == 1 and fib4_tier(2.6701) == 2
    assert fib4_tier(1.9, age=65, age_adjusted=True) == 0 and fib4_tier(1.9, age=64, age_adjusted=True) == 1
    assert fib4_tier(1.9, age=70) == 1, "khong bat age_adjusted -> nguong 1.30"
    assert math.isnan(meld_tier(np.nan)) and math.isnan(fib4_tier(np.nan))


def test_fib4():
    assert abs(fib4(50, 40, 35, 220) - 50 * 40 / (220 * math.sqrt(35))) < 1e-12
    for args in ((50, 40, 0, 220), (50, 40, 35, 0), (50, 40, -5, 220), (np.nan, 40, 35, 220), (50, None, 35, 220)):
        assert math.isnan(fib4(*args)), f"phai NaN: {args}"
    # GHI NHAN: AST am / bang 0 cho FIB-4 am / 0 -> nhom 'thap', khong bao loi
    assert fib4(50, -10, 35, 220) < 0 and fib4_tier(fib4(50, 0, 35, 220)) == 0
    note("FIB-4: AST <= 0 khong bi chan (ra FIB-4 <= 0, nhom thap); ALT/PLT <= 0 -> NaN (khong tinh duoc).")


def resp(d):
    return {"message": {"content": d if isinstance(d, str) else json.dumps(d)}}


def test_parse_response():
    ok = {v: 1.0 for v in R.P.VARIABLES}
    out, err = R.parse_response(resp(ok))
    assert err == "" and all(out[v] == 1.0 for v in R.P.VARIABLES)
    out, err = R.parse_response(resp({**ok, "inr": None}))
    assert err == "" and out["inr"] is None
    assert R.parse_response(resp({**ok, "inr": "1.2"}))[1] == "BadType", "chuoi so -> loi, khong doan"
    assert R.parse_response(resp({**ok, "inr": True}))[1] == "BadType"
    assert R.parse_response(resp({**ok, "extra": 1}))[1] == "BadKeys"
    assert R.parse_response(resp({k: v for k, v in ok.items() if k != "inr"}))[1] == "BadKeys"
    assert R.parse_response(resp("```json\n" + json.dumps(ok) + "\n```"))[1] == "ParseError"
    assert R.parse_response(resp(json.dumps(ok).replace('"inr": 1.0', '"inr": NaN')))[1] == "BadType"
    out, err = R.parse_response(resp({**ok, "inr": -1}))
    assert err == "" and out["inr"] == -1.0
    note("parse_response: so AM duoc chap nhan (khong loi). Khong co quy doi don vi (vd PLT 150000 vs 150 de nguyen).")


def test_classify():
    c = E.classify
    assert c(1.0, 1.1, [], 0.1) == "MATCH" and c(1.0, 1.11, [1.0, 1.11], 0.1) == "TEMPORAL_ERROR"
    assert c(np.nan, 1.0, [1.0], 0.1) == "NO_GT"
    assert c(1.0, np.nan, [1.0], 0.1) == "OMISSION" and c(1.0, np.nan, [2.0], 0.1) == "FAITHFUL_MISSING"
    assert c(1.0, 2.0, [1.0, 2.0], 0.1) == "TEMPORAL_ERROR"
    assert c(1.0, 2.0, [1.0], 0.1) == "EXTRACTION_ERROR"
    assert c(1.0, 2.0, [3.0], 0.1) == "FABRICATION"
    assert c(1.0, 2.0, [2.0], 0.1) == "GT_STALE"


def test_contexts():
    vals = lambda t, v: E.numbers_in(E.get_contexts(t, v, "tight"))  # noqa: E731
    assert vals("Creatinine 1.2 Na 135", "creatinine") == [1.2], "cat o tu khoa bien khac"
    assert 135.0 in vals("Creatinine 1.2 Na 135", "sodium")
    assert vals("Cr 1.4 at 08:30 then 1.6", "creatinine") == [1.4, 1.6], "bo gio"
    # GHI NHAN: dau am bi mat; '150,000' tach thanh 150 va 0; tu khoa khong thuoc 8 bien (vd K) KHONG cat
    assert vals("Platelets 150,000", "platelet") == [150.0, 0.0]
    assert 4.0 in vals("Na 135 K 4.0", "sodium")
    note("taxonomy: cua so 40 ky tu sau tu khoa khong cat o tu khoa ngoai 8 bien (vd 'K 4.0' lot vao sodium); '150,000' -> 150 va 0; dau am bi bo. Da biet: platelet van xuoi (Limitations 3).")


def main():
    for t in (test_meld_clamps, test_meld_missing_and_bad, test_tiers, test_fib4, test_parse_response, test_classify, test_contexts):
        t()
        print(f"PASS {t.__name__}")
    print("\nGHI NHAN (hanh vi hien tai, khong phai loi test):")
    for n in NOTES:
        print(f"- {n}")
    print("ALL PASS")


if __name__ == "__main__":
    main()
