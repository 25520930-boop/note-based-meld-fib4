#!/usr/bin/env python3
"""Kiem calculator MELD 3.0 dong bang (chi import, khong sua) - viec B6. Khong dung du lieu that.

1. Doi chieu voi cai dat DOC LAP (viet lai tu cong thuc Kim 2021, khong chep code) tren luoi gia tri.
2. Lam tron: dem bao nhieu to hop co diem tho dung .5 (np.round lam tron ve so chan) va bao nhieu
   to hop doi diem neu OPTN lam tron 2 buoc (den 0,1 roi den so nguyen, kieu MELD cu).
Mau ngau nhien (seed 42) o do phan giai bao cao lab (buoc 0,1; Na buoc 1), 2 gioi.
"""
import math
import random
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meld_calculator import calculate_meld_3_0  # noqa: E402


def raw_meld3(bili, inr, cr, na, alb, female, dialysis=False):
    """Diem tho (chua lam tron) - viet doc lap."""
    cr = 3.0 if dialysis else cr
    b, i = max(bili, 1.0), max(inr, 1.0)
    c = min(max(cr, 1.0), 3.0)
    n = min(max(na, 125.0), 137.0)
    a = min(max(alb, 1.5), 3.5)
    lb, lc = math.log(b), math.log(c)
    return (1.33 * female + 4.56 * lb + 0.82 * (137 - n) - 0.24 * (137 - n) * lb
            + 9.09 * math.log(i) + 11.14 * lc + 1.85 * (3.5 - a) - 1.83 * (3.5 - a) * lc + 6)


N_SAMPLE = 200_000


def clamp(s):
    return min(max(s, 6), 40)


def half_up(x, q="1"):
    return Decimal(repr(x)).quantize(Decimal(q), rounding=ROUND_HALF_UP)


def main():
    rng = random.Random(42)
    axes = ([x / 10 for x in range(3, 301)],       # bili 0,3-30
            [x / 10 for x in range(9, 41)],        # INR 0,9-4,0
            [x / 10 for x in range(4, 46)],        # Cr 0,4-4,5
            list(range(118, 148)),                 # Na
            [x / 10 for x in range(10, 51)],       # alb 1,0-5,0
            (0, 1))
    grid = (tuple(rng.choice(ax) for ax in axes) for _ in range(N_SAMPLE))
    n = mism = exact_half = two_step_diff = 0
    for bili, inr, cr, na, alb, f in grid:
        n += 1
        raw = raw_meld3(bili, inr, cr, na, alb, f)
        direct = clamp(int(half_up(raw)))
        if calculate_meld_3_0(bili, inr, cr, na, alb, f) != clamp(int(round(raw))):
            mism += 1
        if abs(raw - math.floor(raw) - 0.5) < 1e-9:
            exact_half += 1
        two = clamp(int(half_up(float(half_up(raw, "0.1")))))
        two_step_diff += two != direct
    print(f"to hop: {n}")
    print(f"lech giua calculator dong bang va cai dat doc lap (cung quy tac lam tron): {mism}")
    print(f"diem tho dung .5 (np.round half-to-even co the khac half-up): {exact_half}")
    print(f"doi diem neu lam tron 2 buoc (0,1 roi so nguyen) thay vi 1 buoc: {two_step_diff} "
          f"({100 * two_step_diff / n:.2f}%)")


if __name__ == "__main__":
    main()
