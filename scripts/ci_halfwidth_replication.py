#!/usr/bin/env python3
"""Nua do rong CI 95% cua hieu (fresh - goc) doc tu file tong hop replication_diff.txt trong results/.
Chi doc so tong hop. Chay: python3 scripts/ci_halfwidth_replication.py <file replication_diff.txt>"""
import re
import sys

PAT = re.compile(r"^\s+(\S+(?: \S+)?)\s+goc .*hieu\s+[+-]\d+\.\d \[\s*([+-]\d+\.\d),\s*([+-]\d+\.\d)\]")


def main(path):
    rows = []
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            m = PAT.search(line)
            if m and "bootstrap" not in m.group(1):
                lo, hi = float(m.group(2)), float(m.group(3))
                rows.append((ln, m.group(1), (hi - lo) / 2))
    print(f"Nguon: {path} (CI 95% cua hieu; nua do rong = (hi - lo)/2, diem %)")
    for ln, name, h in rows:
        print(f"  dong {ln:>2} {name:<13} nua_CI={h:.2f}")
    hs = [h for _, _, h in rows]
    print(f"Khoang nua_CI (R1, R2 Newcombe, R3 x5, R4 x5): {min(hs):.1f}-{max(hs):.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
