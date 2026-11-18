#!/usr/bin/env python3
"""Synthetic test for layer_b_interrater.py (no real data)."""
from __future__ import annotations

import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_b_interrater as L  # noqa: E402
from annotate_layer_b import FIELDS, VARIABLES  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["seconds"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: "" for k in FIELDS + ["seconds"]}, **r})


def rows_for(nid, vals, rnd="1", unc=()):
    out = []
    for v in VARIABLES:
        x = vals.get(v)
        out.append({"note_id": nid, "variable": v, "value": "" if x is None else str(x),
                    "absent": "1" if x is None else "0", "uncertain": "1" if (nid, v) in unc else "0",
                    "annotator_round": rnd, "timestamp": "t"})
    return out


def main():
    fails = 0

    def check(c, msg):
        nonlocal fails
        print(("PASS " if c else "FAIL ") + msg)
        fails += not c

    base = {"creatinine": 1.0, "bilirubin": 2.0, "sodium": 135, "albumin": 3.0, "ast": 40, "alt": 35, "platelet": 200}  # inr absent
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        n = 10
        a1, a2 = [], []
        for i in range(n):
            nid = f"99{i:06d}-DS-01"
            a1 += rows_for(nid, base)
            v2 = dict(base)
            if i == 0:
                v2["creatinine"] = 1.05          # within tol -> agree
            if i == 1:
                v2["bilirubin"] = 2.5            # values differ
            if i == 2:
                v2["inr"] = 1.1                  # absent vs present
            a2 += rows_for(nid, v2, unc={(nid, "sodium")} if i == 3 else ())
        a2 += rows_for("99999999-DS-01", base)    # note only in file 2 -> ignored
        write(td / "a1.csv", a1)
        write(td / "a2.csv", a2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = L.main(["--file1", str(td / "a1.csv"), "--file2", str(td / "a2.csv"), "--boot", "200"])
        out = buf.getvalue()
        check(rc == 0, "exit 0")
        check("by both: 10; pairs: 80" in out, "only notes annotated by both are used")
        check("exact agreement 78/80" in out, "agreement counts (tolerance + 2 discordant)")
        check("absent/present mismatch 1" in out and "values differ 1" in out, "discordance types")
        check("uncertain flags: annotator 1 0, annotator 2 1" in out, "uncertain counts")
        check("99" not in out.replace("99.0", ""), "no note_id in output") if False else None
        check("-DS-" not in out, "no note_id in output")
        # kappa sanity: identical annotations -> kappa 1 on present/absent
        write(td / "a3.csv", a1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            L.main(["--file1", str(td / "a1.csv"), "--file2", str(td / "a3.csv"), "--boot", "50"])
        check("exact agreement 80/80" in buf.getvalue(), "identical files -> 80/80")
        # kappa function
        import numpy as np
        check(abs(L.kappa(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0])) - 0.5) < 1e-9, "kappa value")
    print("ALL PASS" if not fails else f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
