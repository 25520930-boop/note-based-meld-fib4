#!/usr/bin/env python3
"""Aggregate summary of the Layer B inter-rater adjudication. New file.

Reads the two Layer B readings (same definition as layer_b_interrater.py) and the adjudication
CSV written by scripts/adjudicate_interrater.py. Prints counts only: no note_id, no values, no note text.

Final consensus per cell:
  agreed cell (readers agree)                 -> the shared reading (not adjudicated)
  disagreement + choice A or B                -> the reading chosen (mapped to reader 1 or 2 via shown_A_source)
  disagreement + neither_value / neither_absent -> the entered value / absent
  disagreement + cannot_tell                  -> unresolved (counted separately)
  disagreement without a saved answer         -> pending (counted separately)

cannot_tell is also counted by its reason code (ambiguous_value / unclear_latest / unreadable_text /
other), over matched disagreement cells only. Rows saved before the reason column existed have no
reason and are shown as "no reason recorded". Counts only; the consensus rules above are unchanged.

Agreement of each reader with the final consensus, over ALL analysis cells (n/N):
  agreed cell: agrees. A/B: agrees only if it is the chosen reader. neither_absent: agrees if its
  reading is absent. neither_value: agrees if present and |value - entered| <= tolerance.
  cannot_tell and pending: do not agree (they stay in N; the unresolved count is printed).

Usage (names relative to the data dir):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/layer_b_interrater_adjudication_summary.py
    (two separate files: add --file1 F1 --round1 1 --file2 F2 --round2 1)
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import annotate_layer_b as AL  # noqa: E402  (frozen: import only)
import adjudicate_interrater as AI  # noqa: E402  (new: import only)

VARIABLES = AL.VARIABLES
INR = "inr"
ADJ_CHOICES = set(AI.CHOICE_CODES)
NO_REASON = "no reason recorded"


def load_adjudication(path: Path):
    """Latest row per (note_id, variable). Returns (rows dict, invalid count). Validated rows only."""
    latest = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                latest[(row["note_id"], row["variable"])] = row
    rows, invalid = {}, 0
    for key, row in latest.items():
        choice = row.get("choice", "")
        shown = row.get("shown_A_source", "")
        ok = choice in ADJ_CHOICES and shown in ("1", "2")
        value = None
        if ok and choice == "neither_value":
            value = AI._valid_value(row.get("value", ""))
            ok = value is not None
        if not ok:
            invalid += 1
            continue
        rows[key] = {"choice": choice, "shown_a": int(shown), "value": value,
                     "role": row.get("adjudicator_role", "") or "(blank)",
                     "reason": row.get("reason", "") or ""}
    return rows, invalid


def summarize(m, adj: dict, invalid: int, tol: float) -> dict:
    per_var = {v: Counter() for v in VARIABLES}
    kinds = Counter()
    roles = Counter()
    inr = Counter()
    agree = {1: 0, 2: 0}
    n_total = len(m)
    n_agreed = 0
    n_dis = 0
    n_adj = 0
    matched_keys = set()
    unresolved = 0
    reasons = Counter()  # cannot_tell by reason code (matched cells only)

    for r in m.to_dict("records"):
        nid, var = str(r["note_id"]), str(r["variable"])
        a = {1: bool(r["absent_b_1"]), 2: bool(r["absent_b_2"])}
        val = {1: float(r["value_f_1"]), 2: float(r["value_f_2"])}
        pv = per_var.setdefault(var, Counter())
        pv["pairs"] += 1
        if var == INR:
            inr["cells"] += 1
        if bool(r["agree"]):
            n_agreed += 1
            pv["agreed"] += 1
            for p in (1, 2):
                agree[p] += 1
            if var == INR:
                inr["agreed_absent" if a[1] else "agreed_present"] += 1
            continue

        n_dis += 1
        pv["disagree"] += 1
        kinds[AI.ABS_KIND if a[1] != a[2] else AI.VAL_KIND] += 1
        row = adj.get((nid, var))
        if row is None:
            pv["pending"] += 1
            unresolved += 1
            if var == INR:
                inr["pending"] += 1
            continue

        n_adj += 1
        matched_keys.add((nid, var))
        roles[row["role"]] += 1
        ch = row["choice"]
        if ch in ("A", "B"):
            src = row["shown_a"] if ch == "A" else 3 - row["shown_a"]
            pv[f"person{src}"] += 1
            agree[src] += 1
            if var == INR:
                inr["final_absent" if a[src] else "final_present"] += 1
        elif ch == "neither_value":
            pv["neither_value"] += 1
            if var == INR:
                inr["final_present"] += 1
            for p in (1, 2):
                if (not a[p]) and abs(val[p] - row["value"]) <= tol:
                    agree[p] += 1
        elif ch == "neither_absent":
            pv["neither_absent"] += 1
            if var == INR:
                inr["final_absent"] += 1
            for p in (1, 2):
                if a[p]:
                    agree[p] += 1
        else:  # cannot_tell
            pv["cannot_tell"] += 1
            code = row["reason"]
            reasons[code if code in AI.REASON_CODES else NO_REASON] += 1
            unresolved += 1
            if var == INR:
                inr["cannot_tell"] += 1

    orphans = sum(1 for k in adj if k not in matched_keys)
    return {
        "total": n_total,
        "agreed": n_agreed,
        "disagree": n_dis,
        "kinds": kinds,
        "adjudicated": n_adj,
        "pending": n_dis - n_adj,
        "orphans": orphans,
        "invalid": invalid,
        "roles": roles,
        "per_var": per_var,
        "inr": inr,
        "agree": agree,
        "unresolved": unresolved,
        "reasons": reasons,
    }


def format_lines(s: dict) -> list:
    out = []
    out.append(f"analysis cells (note x variable, both readers, notes with 8 variables by both): {s['total']}")
    out.append(f"agreed: {s['agreed']}; disagreement: {s['disagree']}")
    out.append(f"disagreement by type: absent vs present {s['kinds'][AI.ABS_KIND]}; "
               f"both present, value differs {s['kinds'][AI.VAL_KIND]}")
    out.append(f"adjudicated: {s['adjudicated']} of {s['disagree']} (pending: {s['pending']})")
    out.append(f"adjudication rows not matching a current disagreement cell: {s['orphans']}; "
               f"invalid rows skipped: {s['invalid']}")
    if s["roles"]:
        roles = ", ".join(f"{k}: {v}" for k, v in sorted(s["roles"].items()))
        out.append(f"adjudicator_role (rows used): {roles}")
    else:
        out.append("adjudicator_role (rows used): none")

    out.append("")
    out.append("Per variable: final consensus (agreed = readers agree, not adjudicated)")
    out.append(f"{'variable':<11}{'pairs':>6}{'agreed':>8}{'disagr':>8}{'reader1':>9}{'reader2':>9}"
               f"{'neitherV':>10}{'neitherA':>10}{'cannot':>8}{'pending':>9}")
    for v in VARIABLES:
        c = s["per_var"].get(v, Counter())
        out.append(f"{v:<11}{c['pairs']:>6}{c['agreed']:>8}{c['disagree']:>8}{c['person1']:>9}{c['person2']:>9}"
                   f"{c['neither_value']:>10}{c['neither_absent']:>10}{c['cannot_tell']:>8}{c['pending']:>9}")
    out.append("(reader1 / reader2 = the adjudicator chose that reader's reading; neitherV / neitherA = neither, with value / absent)")

    i = s["inr"]
    out.append("")
    out.append(f"INR notes (n = {i['cells']}): final consensus absent {i['agreed_absent'] + i['final_absent']} "
               f"(agreed absent {i['agreed_absent']}, adjudicated absent {i['final_absent']}); "
               f"present {i['agreed_present'] + i['final_present']} "
               f"(agreed present {i['agreed_present']}, adjudicated present {i['final_present']}); "
               f"cannot_tell {i['cannot_tell']} (counted separately); pending {i['pending']}")

    out.append("")
    n = s["total"]
    out.append(f"Agreement of each reader with the final consensus, over all {n} analysis cells (n/N):")
    for p in (1, 2):
        frac = f"{s['agree'][p] / n:.3f}" if n else "NA"
        out.append(f"  reader {p}: {s['agree'][p]}/{n} = {frac}")
    out.append(f"  unresolved cells counted as non-agreement (cannot_tell or pending): {s['unresolved']}")

    rs = s["reasons"]
    codes = [c for c, _ in AI.REASONS] + [NO_REASON]
    out.append("cannot_tell by reason (counts): " + "; ".join(f"{c}: {rs[c]}" for c in codes))
    return out


def main(argv=None, data_dir=None) -> int:
    ap = argparse.ArgumentParser(description="Layer B inter-rater adjudication summary (aggregate only).")
    ap.add_argument("--file", default=AL.DEFAULT_OUT)
    ap.add_argument("--file1", default=None)
    ap.add_argument("--round1", default="1")
    ap.add_argument("--file2", default=None)
    ap.add_argument("--round2", default="2")
    ap.add_argument("--tolerance", type=float, default=AI.DEFAULT_TOL)
    ap.add_argument("--adj-file", default=AI.ADJ_FILE)
    a = ap.parse_args(argv)

    ddir = AL.resolve_data_dir(data_dir)
    m = AI.load_table(ddir, a.file1 or a.file, a.round1, a.file2 or a.file, a.round2, a.tolerance)
    adj, invalid = load_adjudication(AI.resolve(ddir, a.adj_file))
    s = summarize(m, adj, invalid, a.tolerance)
    print(f"Layer B interrater adjudication summary; tolerance {a.tolerance}")
    for line in format_lines(s):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
