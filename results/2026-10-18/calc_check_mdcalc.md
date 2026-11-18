# Bang kiem tay calculator voi MDCalc (SO GIA) — tao boi scripts/make_calc_check_sheet.py

Cach lam: mo MDCalc ("MELD 3.0"; "Fibrosis-4 (FIB-4) Index"), nhap TUNG ca, ghi so MDCalc vao cot trong.
Neu MDCalc khong co MELD 3.0 thi dung cong cu MELD 3.0 cua OPTN. Hoi dialysis: tra loi KHONG, tru M14.
TUYET DOI khong nhap gia tri cua benh nhan MIMIC vao web ben ngoai; day la so tu che.
Don vi: bili/Cr/albumin mg/dL va g/dL; Na mmol/L; PLT 10^3/uL (vd 220 = 220.000/uL); AST/ALT U/L.
Code lam tron diem MELD bang np.round (lam tron ve so chan khi dung .5); diem tho de doi chieu neu lech 1 diem.

## MELD 3.0

| Ma | Mo ta | Gioi | Bili | INR | Cr | Na | Alb | Dialysis | Diem tho | Code | Tier code | MDCalc | Khop? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M01 | dien hinh, nam | Nam | 2.0 | 1.5 | 1.5 | 130 | 2.5 | Khong | 23.05 | 23 | 15-24 | 23 | Co |
| M02 | giong M01, nu (+1.33) | Nu | 2.0 | 1.5 | 1.5 | 130 | 2.5 | Khong | 24.38 | 24 | 15-24 | 24 | Co |
| M03 | Cr > 3.0 (phai chan ve 3.0) | Nam | 3.1 | 1.8 | 4.2 | 132 | 2.8 | Khong | 31.37 | 31 | >=25 | 31 | Co |
| M04 | Cr < 1.0 (phai nang len 1.0) | Nu | 1.6 | 1.3 | 0.6 | 134 | 3.0 | Khong | 14.90 | 15 | 15-24 | 15 | Co |
| M05 | Na < 125 (phai chan ve 125) | Nam | 4.5 | 2.1 | 1.9 | 119 | 2.2 | Khong | 33.14 | 33 | >=25 | 33 | Co |
| M06 | Na > 137 (phai chan ve 137) | Nu | 2.4 | 1.6 | 1.2 | 142 | 3.1 | Khong | 18.23 | 18 | 15-24 | 18 | Co |
| M07 | bili < 1 va INR < 1 (nang len 1.0) | Nam | 0.4 | 0.9 | 1.4 | 136 | 3.4 | Khong | 10.69 | 11 | <=14 | 11 | Co |
| M08 | albumin < 1.5 (nang len 1.5) | Nu | 3.0 | 1.7 | 1.6 | 131 | 1.2 | Khong | 27.72 | 28 | >=25 | 28 | Co |
| M09 | albumin > 3.5 (chan ve 3.5) | Nam | 2.2 | 1.4 | 1.3 | 135 | 4.1 | Khong | 16.84 | 17 | 15-24 | 17 | Co |
| M10 | moi chi so binh thuong -> san 6 | Nam | 0.5 | 1.0 | 0.8 | 140 | 4.2 | Khong | 6.00 | 6 | <=14 | 6 | Co |
| M11 | rat nang -> tran 40 | Nu | 25.0 | 4.5 | 3.8 | 121 | 1.4 | Khong | 48.17 | 40 | >=25 | 48 | KHAC (MDCalc khong chan tran 40; diem tho 48.17) |
| M12 | bili cao, Na thap (so hang tuong tac) | Nam | 12.0 | 2.4 | 2.1 | 126 | 2.0 | Khong | 36.75 | 37 | >=25 | 37 | Co |
| M13 | Cr dung 3.0, albumin thap (tuong tac alb x Cr) | Nu | 1.8 | 1.2 | 3.0 | 133 | 1.8 | Khong | 26.35 | 26 | >=25 | 26 | Co |
| M14 | LOC MAU (dialysis): Cr bi dat = 3.0 | Nam | 2.0 | 1.5 | 1.1 | 130 | 2.5 | Co | 29.50 | 30 | >=25 | 30 | Co |
| M15 | gan nguong tier 14/15 | Nam | 1.9 | 1.4 | 1.2 | 136 | 3.2 | Khong | 15.14 | 15 | 15-24 | 15 | Co |
| M16 | gan nguong 24/25: diem tho 24.68 -> lam tron thanh 25 (doi tier) | Nu | 2.5 | 1.5 | 1.8 | 133 | 2.8 | Khong | 24.68 | 25 | >=25 | 25 | Co |
| M19 | gan nguong 24/25: diem tho 24.36 -> 24 | Nu | 2.5 | 1.9 | 1.4 | 133 | 2.8 | Khong | 24.36 | 24 | 15-24 | 24 | Co |
| M17 | so le 2 chu so thap phan | Nam | 1.37 | 1.23 | 1.18 | 134 | 2.95 | Khong | 14.25 | 14 | <=14 | 14 | Co |
| M18 | INR cao doc lap | Nu | 1.1 | 3.2 | 1.0 | 138 | 3.6 | Khong | 18.34 | 18 | 15-24 | 18 | Co |

Luu y: pipeline nghien cuu KHONG bao gio bat dialysis (khong co du lieu loc mau); M14 chi de kiem ham.

## FIB-4 = tuoi x AST / (PLT x sqrt(ALT))

| Ma | Mo ta | Tuoi | AST | ALT | PLT | Code | Nhom code | MDCalc | Khop? |
|---|---|---|---|---|---|---|---|---|---|
| F01 | dien hinh | 50 | 40 | 35 | 220 | 1.54 | 1.30-2.67 | 1.54 | Co |
| F02 | nguy co thap | 35 | 22 | 30 | 300 | 0.47 | <1.30 (low) | 0.47 | Co |
| F03 | nguy co cao | 62 | 120 | 60 | 95 | 10.11 | >2.67 (high) | 10.11 | Co |
| F04 | tuoi >= 65, FIB-4 giua 1.30 va 2.0 (nhom doi neu dung nguong 2.0) | 68 | 33 | 36 | 210 | 1.78 | 1.30-2.67 | 1.78 | Co |
| F05 | PLT rat thap | 55 | 80 | 50 | 40 | 15.56 | >2.67 (high) | 15.56 | Co |
| F06 | ALT rat thap (can bac 2) | 48 | 60 | 9 | 150 | 6.40 | >2.67 (high) | 6.40 | Co |
| F07 | AST > ALT nhieu | 58 | 200 | 45 | 130 | 13.30 | >2.67 (high) | 13.30 | Co |
| F08 | tuoi 90 (MIMIC che tuoi > 89) | 91 | 35 | 25 | 210 | 3.03 | >2.67 (high) | 3.03 | Co |
| F09 | PLT cao | 40 | 30 | 28 | 450 | 0.50 | <1.30 (low) | 0.50 | Co |
| F10 | gia tri thap phan | 63 | 37.5 | 41.2 | 167.0 | 2.20 | 1.30-2.67 | 2.20 | Co |

FIB-4 so sanh den 2 chu so thap phan (MDCalc thuong hien 2 chu so). Lech nho hon 0.01 coi la khop.
Ket qua: ghi so ca lech va ma ca vao BOARD.md (khong can dan ca bang).

## Ket qua doi chieu (2026-10-18; agent nhap tren MDCalc trong trinh duyet cua app, so gia, khong chup anh theo yeu cau nguoi dung)
- MDCalc: "Model for End-Stage Liver Disease (Combined MELD)", che do MELD 3.0, tuoi >=18, don vi US (mg/dL, g/dL); "Fibrosis-4 (FIB-4) Index for Liver Fibrosis".
- MELD 3.0: 18/19 ca khop dung tung diem. M11 KHAC co chu y: MDCalc hien diem tho lam tron 48 va KHONG chan tran (trang ghi chu "OPTN considers a maximum score of 40"); code chan 40 theo OPTN 9.1.D -> dung theo quy dinh, khong phai loi.
- Ca bien deu khop: Cr > 3 (M03), Cr < 1 (M04), Na ngoai 125-137 (M05, M06), bili/INR < 1 (M07), albumin ngoai 1.5-3.5 (M08, M09), san 6 (M10), loc mau (M14, diem tho 29.50 -> 30), sat nguong 24/25 (M16 -> 25, M19 -> 24).
- Kiem them: M03 voi gioi NU: MDCalc 33 = code 33.
- FIB-4: 10/10 khop den 2 chu so thap phan. Luu y: MDCalc phan nhom theo nguong Sterling 2006 (1.45/3.25), bai dung 1.30/2.67 (Shah 2009) -> chi so gia tri, khong so nhom.
- Ket luan: calculator MELD 3.0 (dong bang) va ham FIB-4 cho ket qua trung voi cong cu chuan doc lap tren 29 ca, gom moi nhanh chan gia tri va loc mau.
