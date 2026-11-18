"""
Taxonomy v2 hop nhat (MELD + FIB-4), Qwen, held-out N=480.
CHUA CHAY THU: chay tren may ban, doi chieu tong moi hang = 480 truoc khi tin.
"""
import re
import math
import numpy as np
import pandas as pd

COHORT_FILE = "mimic_cohort_500.csv"
SPLIT_FILE = "mimic_cohort_split_500.csv"
FIB4_FILE = "fib4_extracted_500_qwen_v4_3_clean.csv"
MELD_FILE = "meld_scores_500_qwen.csv"

EPS = 1e-6
PRIMARY_TOL = 0.1
SENS_TOL = {"sodium": 1.0, "platelet": 1.0}
N_REVIEW = 30
SEED = 42

KEYWORDS = {
    "alt": [r"\balt\b", r"\bsgpt\b"],
    "ast": [r"\bast\b", r"\bsgot\b"],
    "platelet": [r"\bplt\b", r"\bplatelet[s]?\b", r"\bthrombocyte[s]?\b", r"\bplat\b"],
    "inr": [r"\binr\b", r"inr\s*\([^)]*\)", r"pt-inr", r"pt/inr"],
    "creatinine": [r"creatinine", r"creat\b", r"\bcr\b", r"cr-", r"cr\s*:"],
    "bilirubin": [r"bilirubin", r"bili", r"total\s+bili", r"t\s*bili", r"tbili"],
    "sodium": [r"sodium", r"\bna\b", r"na\+", r"na-", r"na\s*:"],
    "albumin": [r"albumin", r"\balb\b", r"alb-", r"alb\s*:"],
}
FIB4_VARS = ["alt", "ast", "platelet"]
MELD_VARS = ["creatinine", "bilirubin", "sodium", "inr", "albumin"]
ALL_VARS = MELD_VARS + FIB4_VARS
OTHER_ANALYTE = {"alt": "ast", "ast": "alt"}

NUM_RE = re.compile(r"\d+\.\d+|\d+")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?")
_all_pats = sorted({p for v in KEYWORDS.values() for p in v})
OTHER_RE = re.compile("|".join(f"(?:{p})" for p in _all_pats), re.I)


def get_contexts(text, var, mode, window=100, after=40):
    t = str(text)
    out = []
    for kw in KEYWORDS[var]:
        for m in re.finditer(kw, t, flags=re.I):
            if mode == "legacy":
                out.append(t[max(0, m.start() - window): min(len(t), m.end() + window)])
            else:
                seg = TIME_RE.sub(" ", t[m.end(): m.end() + after])
                cut = OTHER_RE.search(seg)
                if cut:
                    seg = seg[: cut.start()]
                out.append(seg)
    return out


def numbers_in(ctxs):
    vals = []
    for c in ctxs:
        for s in NUM_RE.findall(c):
            v = float(s)
            if v not in vals:
                vals.append(v)
    return vals


def close(a, b, tol):
    return math.isclose(float(a), float(b), abs_tol=tol + EPS)


def classify(gt, pred, vals, tol):
    if pd.isna(gt):
        return "NO_GT"
    gt_in = any(close(gt, v, tol) for v in vals)
    if pd.isna(pred):
        return "OMISSION" if gt_in else "FAITHFUL_MISSING"
    if close(pred, gt, tol):
        return "MATCH"
    pred_in = any(close(pred, v, tol) for v in vals)
    if gt_in and pred_in:
        return "TEMPORAL_ERROR"
    if gt_in and not pred_in:
        return "EXTRACTION_ERROR"
    if not gt_in and not pred_in:
        return "FABRICATION"
    return "GT_STALE"


def ground_type(gt, ctxs, vals, tol):
    if pd.isna(gt):
        return "NO_GT"
    if any(close(gt, v, tol) for v in vals):
        return "GROUNDED"
    if not ctxs:
        return "ABSENT"
    return "STALE" if vals else "MENTION_NO_VALUE"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - a) / d, (c + a) / d)


def snippet(text, value, width=70):
    t = str(text)
    for fmt in {f"{value:g}", f"{value:.1f}"}:
        m = re.search(r"(?<![\d.])" + re.escape(fmt) + r"(?!\d)", t)
        if m:
            return t[max(0, m.start() - width): m.end() + width].replace("\n", " ")
    return ""


def norm(df):
    df["note_id"] = df["note_id"].astype(str).str.strip()
    return df

cohort = norm(pd.read_csv(COHORT_FILE))
split = norm(pd.read_csv(SPLIT_FILE))
fib4 = norm(pd.read_csv(FIB4_FILE))
meld = norm(pd.read_csv(MELD_FILE))

df = cohort.merge(split[["note_id", "dataset_split"]], on="note_id")
df = df.merge(fib4[["note_id", "alt_pred", "ast_pred", "platelet_pred"]], on="note_id", how="left")
df = df.merge(meld[["note_id"] + [f"{v}_pred" for v in MELD_VARS]], on="note_id", how="left")
test = df[df["dataset_split"] == "test_heldout"].reset_index(drop=True)
print(f"Held-out N = {len(test)} (ky vong 480)")

rows, case_rows = [], []
configs = [("primary", {v: PRIMARY_TOL for v in ALL_VARS}),
           ("sensitivity", {v: t for v, t in SENS_TOL.items()})]

for mode in ("legacy", "tight"):
    for tolset, tols in configs:
        for var, tol in tols.items():
            labels, gts, ctypes = [], [], []
            other_hit = 0
            for _, r in test.iterrows():
                ctxs = get_contexts(r["note_text"], var, mode)
                vals = numbers_in(ctxs)
                lab = classify(r[var], r[f"{var}_pred"], vals, tol)
                gtp = ground_type(r[var], ctxs, vals, tol)
                labels.append(lab)
                ctypes.append(gtp)
                if (lab == "TEMPORAL_ERROR" and var in OTHER_ANALYTE
                        and not pd.isna(r[OTHER_ANALYTE[var]])
                        and close(r[f"{var}_pred"], r[OTHER_ANALYTE[var]], tol)):
                    other_hit += 1
                case_rows.append({"note_id": r["note_id"], "mode": mode, "tolset": tolset,
                                  "variable": var, "gt": r[var], "pred": r[f"{var}_pred"],
                                  "label": lab, "ground_type": gtp})
            s = pd.Series(labels)
            g = pd.Series(ctypes)
            m, t = int((s == "MATCH").sum()), int((s == "TEMPORAL_ERROR").sum())
            lo, hi = wilson(t, m + t)
            rows.append({
                "mode": mode, "tolset": tolset, "variable": var.upper(), "tol": tol, "N": len(s),
                "Match": m, "Temporal": t,
                "Extraction": int((s == "EXTRACTION_ERROR").sum()),
                "Fabrication": int((s == "FABRICATION").sum()),
                "Omission": int((s == "OMISSION").sum()),
                "Faithful": int((s == "FAITHFUL_MISSING").sum()),
                "GT_Stale": int((s == "GT_STALE").sum()),
                "NO_GT": int((s == "NO_GT").sum()),
                "Grounded": int((g == "GROUNDED").sum()),
                "Stale": int((g == "STALE").sum()),
                "MentionNoValue": int((g == "MENTION_NO_VALUE").sum()),
                "Absent": int((g == "ABSENT").sum()),
                "TemporalRate": round(t / (m + t), 4) if (m + t) else np.nan,
                "CI_lo": round(lo, 4), "CI_hi": round(hi, 4),
                "Temporal_pred_eq_other_analyte_GT": other_hit,
            })

res = pd.DataFrame(rows)
res.to_csv("taxonomy_v2_locked_summary.csv", index=False)
cases = pd.DataFrame(case_rows)
cases.to_csv("taxonomy_v2_locked_cases.csv", index=False)

chk = res[["Match", "Temporal", "Extraction", "Fabrication", "Omission", "Faithful", "GT_Stale", "NO_GT"]].sum(axis=1)
bad = res[chk != res["N"]]
print("\nHang co tong != N (phai rong):")
print(bad[["mode", "tolset", "variable"]].to_string(index=False) if len(bad) else "  (khong co)")

pd.set_option("display.width", 250)
for mode in ("legacy", "tight"):
    print("\n" + "=" * 100)
    print(f"MODE = {mode}  |  tolerance chinh = {PRIMARY_TOL} cho moi bien")
    print("=" * 100)
    sub = res[(res["mode"] == mode) & (res["tolset"] == "primary")]
    print(sub.drop(columns=["mode", "tolset"]).to_string(index=False))
    print(f"\nSensitivity (tol=1.0) - {mode}")
    sub = res[(res["mode"] == mode) & (res["tolset"] == "sensitivity")]
    print(sub[["variable", "tol", "Match", "Temporal", "TemporalRate"]].to_string(index=False))

note_text = test.set_index("note_id")["note_text"].to_dict()
review = []
tc = cases[(cases["mode"] == "tight") & (cases["tolset"] == "primary") & (cases["label"] == "TEMPORAL_ERROR")]
for var, grp in tc.groupby("variable"):
    for _, r in grp.sample(min(N_REVIEW, len(grp)), random_state=SEED).iterrows():
        txt = note_text[r["note_id"]]
        review.append({"note_id": r["note_id"], "variable": var, "gt": r["gt"], "pred": r["pred"],
                       "gt_context": snippet(txt, r["gt"]), "pred_context": snippet(txt, r["pred"]),
                       "manual_label": "",
                       "manual_note": ""})
pd.DataFrame(review).to_csv("manual_review_temporal_sample_LOCAL_ONLY.csv", index=False)
print("\nDa luu: taxonomy_v2_locked_summary.csv, taxonomy_v2_locked_cases.csv,")
print("        manual_review_temporal_sample_LOCAL_ONLY.csv (khong gui di dau, khong dan vao chatbot)")
