#!/usr/bin/env python3
"""POST HOC (mo ta, khong dang ky truoc): INR duoc viet duoi dang khac trong note held-out (480).

Voi moi note: ground_type INR (tight, qua note_structured_discrepancy_v5.grounded_types) va co/khong co
cac chuoi substring sau trong van ban (KHONG phan biet hoa thuong, BAT KY vi tri, KHONG can ranh gioi tu):
  'inr', 'pt/inr', 'pt-inr', 'international normalized', 'international normalised', 'protime', 'prothrombin', 'coag'

In:
  (1) bang: ground_type (GROUNDED / STALE / MENTION_NO_VALUE / ABSENT / NO_GT) x tung substring = so note co substring.
  (2) nhom ABSENT: so note co IT NHAT 1 trong 'international normali', 'protime', 'prothrombin' (INR viet khac);
      so note co 'inr' dang substring (bat ky dau), va trong do so note 'inr' KHONG phai tu nguyen ven (\\binr\\b).
Chi in SO DEM. Khong in note_id, subject_id, note, doan trich.

Tai su dung: eval_v5 (E.load: G6 chan test_heldout neu thieu --allow-heldout), note_structured_discrepancy_v5 (N.grounded_types).
Chay (held-out, dung CAM tren may ho, G0/G1 theo CLAUDE.md):
  MELD_DATA_DIR=<thu muc du lieu> python3 scripts/inr_substring_check.py --split test_heldout --allow-heldout
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v5 as E  # noqa: E402
import note_structured_discrepancy_v5 as N  # noqa: E402

SUBSTRINGS = ["inr", "pt/inr", "pt-inr", "international normalized", "international normalised",
              "protime", "prothrombin", "coag"]
ABSENT_ALT = ["international normali", "protime", "prothrombin"]
CATS = ["GROUNDED", "STALE", "MENTION_NO_VALUE", "ABSENT", "NO_GT"]
INR_WORD = re.compile(r"\binr\b", re.I)


def count_table(cohort):
    """Dem thuan tuy (khong in). Tra ve dict so dem."""
    types = N.grounded_types(cohort, "inr")["tight"].to_numpy()
    n_by = {c: 0 for c in CATS}
    counts = {c: {s: 0 for s in SUBSTRINGS} for c in CATS}
    absent_alt = absent_inr_sub = absent_inr_nonword = 0
    for t, text in zip(types, cohort["note_text"]):
        raw = str(text)
        low = raw.lower()
        n_by[t] += 1
        for s in SUBSTRINGS:
            if s in low:
                counts[t][s] += 1
        if t == "ABSENT":
            if any(s in low for s in ABSENT_ALT):
                absent_alt += 1
            if "inr" in low:
                absent_inr_sub += 1
                if not INR_WORD.search(raw):
                    absent_inr_nonword += 1
    return {"N": len(cohort), "n_by_type": n_by, "counts": counts, "absent_alt": absent_alt,
            "absent_inr_sub": absent_inr_sub, "absent_inr_nonword": absent_inr_nonword}


def main(argv=None, out=print):
    ap = argparse.ArgumentParser(description="POST HOC: INR viet khac (substring), theo ground_type. Chi so dem.")
    ap.add_argument("--split", default="test_heldout")
    ap.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    cohort = E.load(a.split, a.allow_heldout)  # G6 guard o day
    if len(cohort) == 0:
        sys.exit(f"split={a.split}: 0 dong.")
    r = count_table(cohort)
    out(f"split={a.split} N={r['N']} (INR tight; substring = chuoi thuong, bat ky vi tri, khong ranh gioi tu)")
    out("(1) So note co substring, theo ground_type INR (tight)")
    out("  so note moi nhom: " + ", ".join(f"{c}={r['n_by_type'][c]}" for c in CATS))
    out(f"  {'substring':<26}" + "".join(f"{c:>20}" for c in CATS[:4]))
    for s in SUBSTRINGS:
        out(f"  {s:<26}" + "".join(f"{r['counts'][c][s]:>20}" for c in CATS[:4]))
    out("  (NO_GT: " + ", ".join(f"{s}={r['counts']['NO_GT'][s]}" for s in SUBSTRINGS) + ")")
    out("(2) Nhom ABSENT")
    out(f"  so note ABSENT co it nhat 1 trong {ABSENT_ALT}: {r['absent_alt']}")
    out(f"  so note ABSENT co 'inr' dang substring (bat ky dau): {r['absent_inr_sub']}")
    out(f"  trong do 'inr' KHONG phai tu nguyen ven (\\binr\\b khong khop): {r['absent_inr_nonword']}")
    return r


if __name__ == "__main__":
    main()
