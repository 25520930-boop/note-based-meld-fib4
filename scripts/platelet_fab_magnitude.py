#!/usr/bin/env python3
"""MO TA post-hoc, chi so tong hop (nguoi dung duyet 2026-10-13): Platelet FABRICATION theo BAC DO LON cua ty so du doan / GT.
Chi import file dong bang; khong sua. Chi in so dem; khong in note_id/note/gia tri tung ca; khong ghi file.

Voi moi model (mac dinh qwen3:8b va qwen3:1.7b): cac dong Platelet co nhan FABRICATION (taxonomy v2 khoa, tight, tol chinh), tinh r = pred / GT
(GT > 0). Chia nhom theo log10(r):
  ~x0.001 (<-2.5) | ~x0.01 (-2.5..-1.5) | ~x0.1 (-1.5..-0.5) | x0.3-0.8 (-0.5..-0.1) | ~x1 (-0.1..0.1, nghia la 0.8-1.26)
  | x1.3-3 (0.1..0.5) | ~x10 (0.5..1.5) | ~x100 (1.5..2.5) | ~x1000 (>2.5) | pred<=0
cung voi so ca ma gia tri du doan DA xuat hien dang so o dau do trong note (tol chinh; so khong dau: "PLT-123" doc la 123, khong phai -123),
so ca chi xuat hien o DANG QUY DOI (dau phay nghin "150,000" -> 150000 va 150; hau to K "150K" -> 150000 va 150; luy thua "1.5 x10^5" ->
150000 va 150; chi tinh khi KHONG xuat hien dang so thuan), va so ca "lech don vi x1000" (pred*1000 hoac pred/1000 trong +-25% GT).
In them trung vi r, so pred la so nguyen.
Chay: MELD_DATA_DIR=<thu muc du lieu> python3 scripts/platelet_fab_magnitude.py --split test_heldout --allow-heldout
"""
import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402  (dong bang, chi import)
import eval_v5_1 as E1  # noqa: E402  (dong bang, chi import)
import run_v5_multimodel as R  # noqa: E402  (dong bang, chi import)

BINS = [  # (ten, can duoi, can tren) theo log10(r); (lo, hi]
    ("~x0.001", -math.inf, -2.5), ("~x0.01", -2.5, -1.5), ("~x0.1", -1.5, -0.5), ("x0.3-0.8", -0.5, -0.1),
    ("~x1 (0.8-1.26)", -0.1, 0.1), ("x1.3-3", 0.1, 0.5), ("~x10", 0.5, 1.5), ("~x100", 1.5, 2.5), ("~x1000", 2.5, math.inf),
]


SUPERSCRIPT = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789")
_RE_COMMA = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_RE_K = re.compile(r"(\d+(?:\.\d+)?)\s*[kK]\b")
_RE_POW = re.compile(r"(\d+(?:\.\d+)?)\s*[x\u00d7*]\s*10\s*(?:\^|\*\*)?\s*([0-9\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)")


def alt_values(text):
    """Gia tri o dang quy doi trong note: dau phay nghin, hau to K, luy thua 10 (moi dang cho ca gia tri goc va gia tri chia 1000/nhan 1000)."""
    t = str(text)
    out = []
    for m in _RE_COMMA.finditer(t):
        v = float(m.group().replace(",", ""))
        out += [v, v / 1000]
    for m in _RE_K.finditer(t):
        v = float(m.group(1))
        out += [v * 1000, v]
    for m in _RE_POW.finditer(t):
        mant, n = float(m.group(1)), int(m.group(2).translate(SUPERSCRIPT))
        out += [mant * 10 ** n, mant * 10 ** (n - 3)]
    return out


def appears(text, pred):
    """'literal' neu pred bang mot so (khong dau) o dau do trong note; 'alt' neu chi bang gia tri o dang quy doi; None neu khong."""
    nums = [float(x) for x in E.NUM_RE.findall(str(text))]
    if any(E.close(pred, v, E.PRIMARY_TOL) for v in nums):
        return "literal"
    if any(E.close(pred, v, E.PRIMARY_TOL) for v in alt_values(text)):
        return "alt"
    return None


def bin_of(pred, gt):
    if pred is None or pred <= 0 or gt is None or gt <= 0:
        return "pred<=0"
    x = math.log10(pred / gt)
    for name, lo, hi in BINS:
        if lo < x <= hi:
            return name
    return "pred<=0"


def unit_factor(pred, gt):
    """True neu pred*1000 hoac pred/1000 nam trong +-25% GT."""
    if pred is None or pred <= 0 or gt is None or gt <= 0:
        return False
    return any(abs(v - gt) <= 0.25 * gt for v in (pred * 1000, pred / 1000))


def summarize(rows):
    """rows: list (pred, gt, status) voi status True/'literal' (xuat hien dang so), 'alt' (chi dang quy doi), hoac False/None."""
    cnt, cnt_in, cnt_alt = {}, {}, {}
    for p, g, inn in rows:
        b = bin_of(p, g)
        cnt[b] = cnt.get(b, 0) + 1
        cnt_in[b] = cnt_in.get(b, 0) + (inn is True or inn == "literal")
        cnt_alt[b] = cnt_alt.get(b, 0) + (inn == "alt")
    ratios = sorted(p / g for p, g, _ in rows if p is not None and p > 0 and g is not None and g > 0)
    med = ratios[len(ratios) // 2] if len(ratios) % 2 else (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2 if ratios else float("nan")
    return {"n": len(rows), "cnt": cnt, "cnt_in": cnt_in, "cnt_alt": cnt_alt, "median_ratio": med,
            "unit_factor": sum(unit_factor(p, g) for p, g, _ in rows),
            "integer": sum(p is not None and float(p).is_integer() for p, _, _ in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3:8b", "qwen3:1.7b"])
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args()
    E.DATA_DIR = R.DATA_DIR
    cohort = E.load(a.split, a.allow_heldout)
    print(f"split={a.split} N={len(cohort)} (Platelet FABRICATION theo bac do lon pred/GT; MO TA post-hoc, chi so dem; tight, tol {E.PRIMARY_TOL})")
    for m in a.models:
        f = R.DATA_DIR / f"v5_{m.replace(':', '_').replace('/', '_')}_{a.split}_ctx{a.num_ctx}.csv"
        if not f.exists():
            print(f"--- {m}: chua co file ---")
            continue
        pred = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        lr = E1.label_rows(cohort, pred, "platelet", "tight", E.PRIMARY_TOL)
        df = cohort.merge(pred, on="note_id", how="inner", suffixes=("", "_run"))
        rows = []
        for (lab, _), (_, r) in zip(lr, df.iterrows()):
            if lab != "FABRICATION":
                continue
            p, g = float(r["platelet_pred"]), float(r["platelet"])
            rows.append((p, g, appears(r["note_text"], p)))
        s = summarize(rows)
        print(f"--- {m} | Platelet Fab={s['n']} | trung vi pred/GT={s['median_ratio']:.3g} | pred la so nguyen={s['integer']} | "
              f"lech don vi x1000 (pred*1000 hoac /1000 trong +-25% GT)={s['unit_factor']} | "
              f"chi xuat hien o dang quy doi (K, dau phay nghin, x10^n)={sum(s['cnt_alt'].values())} ---")
        for name in [b[0] for b in BINS] + ["pred<=0"]:
            if s["cnt"].get(name):
                print(f"    {name:<16} n={s['cnt'][name]:>3}  (gia tri du doan xuat hien dang so trong note: {s['cnt_in'].get(name, 0)}; chi dang quy doi: {s['cnt_alt'].get(name, 0)})")


if __name__ == "__main__":
    main()
