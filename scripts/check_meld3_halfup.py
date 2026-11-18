#!/usr/bin/env python3
"""So calculator MELD 3.0 dong bang voi lam tron HALF-UP (OPTN 9.1.D "nearest whole number"). Synthetic, khong dung du lieu that.
Dung lai raw_meld3 va luoi mau cua check_meld3_formula.py (seed 42). Chi in so dem.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_meld3_formula as C  # noqa: E402
from meld_calculator import calculate_meld_3_0  # noqa: E402


def main():
    rng = random.Random(42)
    axes = ([x / 10 for x in range(3, 301)], [x / 10 for x in range(9, 41)], [x / 10 for x in range(4, 46)],
            list(range(118, 148)), [x / 10 for x in range(10, 51)], (0, 1))
    n = diff = 0
    for _ in range(C.N_SAMPLE):
        bili, inr, cr, na, alb, f = (rng.choice(ax) for ax in axes)
        raw = C.raw_meld3(bili, inr, cr, na, alb, f)
        n += 1
        diff += calculate_meld_3_0(bili, inr, cr, na, alb, f) != C.clamp(int(C.half_up(raw)))
    print(f"to hop: {n}; lech giua calculator dong bang (np.round) va half-up: {diff}")


if __name__ == "__main__":
    main()
