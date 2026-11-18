#!/usr/bin/env python3
"""Tao bang kiem tay calculator MELD 3.0 va FIB-4 voi MDCalc (SO GIA, khong lien quan benh nhan nao).
Chi import calculator dong bang va ham FIB-4 cua score_impact_v5 (khong sua). Ghi outputs/calc_check_sheet.md.
Nguoi dung nhap tung ca vao MDCalc (hoac cong cu MELD 3.0 cua OPTN) va dien cot "MDCalc".
TUYET DOI khong nhap gia tri lab cua benh nhan MIMIC vao trang web ben ngoai (DUA).

Chay: python3 scripts/make_calc_check_sheet.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_meld3_formula import raw_meld3  # noqa: E402  (cai dat doc lap, chi de hien diem tho)
from meld_calculator import calculate_meld_3_0  # noqa: E402  (dong bang, chi import)
from score_impact_v5 import fib4, fib4_tier, meld_tier  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs" / "calc_check_sheet.md"
TIER = {0: "<=14", 1: "15-24", 2: ">=25"}
FTIER = {0: "<1.30 (low)", 1: "1.30-2.67", 2: ">2.67 (high)"}

# (ma, mo ta, nu?, bili, INR, Cr, Na, albumin, dialysis)
MELD_CASES = [
    ("M01", "dien hinh, nam", 0, 2.0, 1.5, 1.5, 130, 2.5, False),
    ("M02", "giong M01, nu (+1.33)", 1, 2.0, 1.5, 1.5, 130, 2.5, False),
    ("M03", "Cr > 3.0 (phai chan ve 3.0)", 0, 3.1, 1.8, 4.2, 132, 2.8, False),
    ("M04", "Cr < 1.0 (phai nang len 1.0)", 1, 1.6, 1.3, 0.6, 134, 3.0, False),
    ("M05", "Na < 125 (phai chan ve 125)", 0, 4.5, 2.1, 1.9, 119, 2.2, False),
    ("M06", "Na > 137 (phai chan ve 137)", 1, 2.4, 1.6, 1.2, 142, 3.1, False),
    ("M07", "bili < 1 va INR < 1 (nang len 1.0)", 0, 0.4, 0.9, 1.4, 136, 3.4, False),
    ("M08", "albumin < 1.5 (nang len 1.5)", 1, 3.0, 1.7, 1.6, 131, 1.2, False),
    ("M09", "albumin > 3.5 (chan ve 3.5)", 0, 2.2, 1.4, 1.3, 135, 4.1, False),
    ("M10", "moi chi so binh thuong -> san 6", 0, 0.5, 1.0, 0.8, 140, 4.2, False),
    ("M11", "rat nang -> tran 40", 1, 25.0, 4.5, 3.8, 121, 1.4, False),
    ("M12", "bili cao, Na thap (so hang tuong tac)", 0, 12.0, 2.4, 2.1, 126, 2.0, False),
    ("M13", "Cr dung 3.0, albumin thap (tuong tac alb x Cr)", 1, 1.8, 1.2, 3.0, 133, 1.8, False),
    ("M14", "LOC MAU (dialysis): Cr bi dat = 3.0", 0, 2.0, 1.5, 1.1, 130, 2.5, True),
    ("M15", "gan nguong tier 14/15", 0, 1.9, 1.4, 1.2, 136, 3.2, False),
    ("M16", "gan nguong 24/25: diem tho 24.68 -> lam tron thanh 25 (doi tier)", 1, 2.5, 1.5, 1.8, 133, 2.8, False),
    ("M19", "gan nguong 24/25: diem tho 24.36 -> 24", 1, 2.5, 1.9, 1.4, 133, 2.8, False),
    ("M17", "so le 2 chu so thap phan", 0, 1.37, 1.23, 1.18, 134, 2.95, False),
    ("M18", "INR cao doc lap", 1, 1.1, 3.2, 1.0, 138, 3.6, False),
]
# (ma, mo ta, tuoi, AST, ALT, PLT)
FIB_CASES = [
    ("F01", "dien hinh", 50, 40, 35, 220),
    ("F02", "nguy co thap", 35, 22, 30, 300),
    ("F03", "nguy co cao", 62, 120, 60, 95),
    ("F04", "tuoi >= 65, FIB-4 giua 1.30 va 2.0 (nhom doi neu dung nguong 2.0)", 68, 33, 36, 210),
    ("F05", "PLT rat thap", 55, 80, 50, 40),
    ("F06", "ALT rat thap (can bac 2)", 48, 60, 9, 150),
    ("F07", "AST > ALT nhieu", 58, 200, 45, 130),
    ("F08", "tuoi 90 (MIMIC che tuoi > 89)", 91, 35, 25, 210),
    ("F09", "PLT cao", 40, 30, 28, 450),
    ("F10", "gia tri thap phan", 63, 37.5, 41.2, 167.0),
]


def main():
    L = ["# Bang kiem tay calculator voi MDCalc (SO GIA) — tao boi scripts/make_calc_check_sheet.py",
         "",
         "Cach lam: mo MDCalc (\"MELD 3.0\"; \"Fibrosis-4 (FIB-4) Index\"), nhap TUNG ca, ghi so MDCalc vao cot trong.",
         "Neu MDCalc khong co MELD 3.0 thi dung cong cu MELD 3.0 cua OPTN. Hoi dialysis: tra loi KHONG, tru M14.",
         "TUYET DOI khong nhap gia tri cua benh nhan MIMIC vao web ben ngoai; day la so tu che.",
         "Don vi: bili/Cr/albumin mg/dL va g/dL; Na mmol/L; PLT 10^3/uL (vd 220 = 220.000/uL); AST/ALT U/L.",
         "Code lam tron diem MELD bang np.round (lam tron ve so chan khi dung .5); diem tho de doi chieu neu lech 1 diem.",
         "",
         "## MELD 3.0",
         "",
         "| Ma | Mo ta | Gioi | Bili | INR | Cr | Na | Alb | Dialysis | Diem tho | Code | Tier code | MDCalc | Khop? |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, d, f, b, i, cr, na, al, dia in MELD_CASES:
        s = calculate_meld_3_0(b, i, cr, na, al, is_female=f, on_dialysis=dia)
        raw = raw_meld3(b, i, cr, na, al, f, dialysis=dia)
        L.append(f"| {c} | {d} | {'Nu' if f else 'Nam'} | {b} | {i} | {cr} | {na} | {al} | {'Co' if dia else 'Khong'} "
                 f"| {raw:.2f} | {s} | {TIER[meld_tier(s)]} |  |  |")
    L += ["", "Luu y: pipeline nghien cuu KHONG bao gio bat dialysis (khong co du lieu loc mau); M14 chi de kiem ham.",
          "", "## FIB-4 = tuoi x AST / (PLT x sqrt(ALT))", "",
          "| Ma | Mo ta | Tuoi | AST | ALT | PLT | Code | Nhom code | MDCalc | Khop? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c, d, a, ast, alt, plt in FIB_CASES:
        v = fib4(a, ast, alt, plt)
        L.append(f"| {c} | {d} | {a} | {ast} | {alt} | {plt} | {v:.2f} | {FTIER[fib4_tier(v)]} |  |  |")
    L += ["", "FIB-4 so sanh den 2 chu so thap phan (MDCalc thuong hien 2 chu so). Lech nho hon 0.01 coi la khop.",
          "Ket qua: ghi so ca lech va ma ca vao BOARD.md (khong can dan ca bang)."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Da ghi {OUT} ({len(MELD_CASES)} ca MELD, {len(FIB_CASES)} ca FIB-4)")


if __name__ == "__main__":
    main()
