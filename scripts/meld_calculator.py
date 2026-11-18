import numpy as np
import pandas as pd

def calculate_meld_3_0(
    bilirubin: float,
    inr: float,
    creatinine: float,
    sodium: float,
    albumin: float,
    is_female: int,
    on_dialysis: bool = False
) -> float:
    """
    Tính điểm MELD 3.0 theo chuẩn OPTN/UNOS.
    Nếu thiếu bất kỳ biến nào trong 5 lab labs chính -> Trả về np.nan.
    """
    labs = [bilirubin, inr, creatinine, sodium, albumin]
    if any(pd.isna(v) or v is None for v in labs):
        return np.nan

    cr_val = 3.0 if on_dialysis else float(creatinine)

    bili = max(float(bilirubin), 1.0)
    inr_val = max(float(inr), 1.0)
    cr = min(max(cr_val, 1.0), 3.0)
    na = min(max(float(sodium), 125.0), 137.0)
    alb = min(max(float(albumin), 1.5), 3.5)
    female = 1 if is_female else 0

    score = (
        1.33 * female
        + 4.56 * np.log(bili)
        + 0.82 * (137.0 - na)
        - 0.24 * (137.0 - na) * np.log(bili)
        + 9.09 * np.log(inr_val)
        + 11.14 * np.log(cr)
        + 1.85 * (3.5 - alb)
        - 1.83 * (3.5 - alb) * np.log(cr)
        + 6.0
    )

    final_score = int(np.round(score))
    return min(max(final_score, 6), 40)

def get_transplant_tier(score: float) -> str:
    """Phân loại Transplant Priority Tier theo lâm sàng."""
    if pd.isna(score):
        return "UNCLASSIFIED_MISSING"
    if score <= 14:
        return "Tier 1 (<=14)"
    elif score <= 24:
        return "Tier 2 (15-24)"
    else:
        return "Tier 3 (>=25)"
