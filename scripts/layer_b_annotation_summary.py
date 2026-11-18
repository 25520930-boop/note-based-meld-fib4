#!/usr/bin/env python3
"""Tong hop Layer B (cong G0): chi SO DEM, khong gia tri, khong note_id.

Doc file gan nhan cua annotate_layer_b.py (append-only: moi lan luu ghi them 8 dong, kem timestamp)
va in:
  A. Trang thai CUOI cung cua vong chon: so note da luu du 8 bien; so absent / uncertain theo bien.
  B. Lich su thay doi (so sua): so note luu >=2 lan; so o (note x bien) co trang thai doi giua cac lan luu,
     theo loai doi (uncertain 1->0, uncertain 0->1, absent<->co gia tri, doi gia tri) va theo bien; khoang ngay luu.
Khong doc file note, khong doc output model, khong doc GT. Khong in value, note_id, timestamp tung ca.

Chay: python3 scripts/layer_b_annotation_summary.py --annotations <CSV> --round 1 [--out <txt>]
(--out chi nhan duong dan .txt; noi dung duoc quet note_id truoc khi ghi.)
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

VARIABLES = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
NOTE_ID_RE = re.compile(r"\b\d{8}-DS-\d+")


def load_states(path, round_no):
    """-> {(note, var): [(absent, uncertain, value, date), ...]} theo thu tu trong file."""
    hist = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("annotator_round") != str(round_no):
                continue
            var = row.get("variable")
            if var not in VARIABLES:
                continue
            hist[(row["note_id"], var)].append((
                row.get("absent") == "1", row.get("uncertain") == "1",
                (row.get("value") or "").strip(), (row.get("timestamp") or "")[:10]))
    return hist


def _same_value(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-9
    except ValueError:
        return a == b


def summarize(hist):
    out = []
    notes = defaultdict(set)
    for (nid, var) in hist:
        notes[nid].add(var)
    n_full = sum(1 for vs in notes.values() if len(vs) == len(VARIABLES))
    out.append("A. TRANG THAI CUOI CUNG")
    out.append(f"  note co dong luu: {len(notes)}; luu du 8 bien: {n_full}; luu thieu bien: {len(notes) - n_full}")
    out.append(f"  {'bien':<11}{'n':>5}{'absent':>8}{'co gia tri':>12}{'uncertain':>11}{'unc&absent':>12}{'unc&co gt':>11}")
    tot = Counter()
    for var in VARIABLES:
        cells = [h[-1] for (nid, v), h in hist.items() if v == var]
        n = len(cells)
        ab = sum(1 for c in cells if c[0])
        un = sum(1 for c in cells if c[1])
        ua = sum(1 for c in cells if c[0] and c[1])
        out.append(f"  {var:<11}{n:>5}{ab:>8}{n - ab:>12}{un:>11}{ua:>12}{un - ua:>11}")
        tot.update(n=n, ab=ab, un=un, ua=ua)
    out.append(f"  {'TONG':<11}{tot['n']:>5}{tot['ab']:>8}{tot['n'] - tot['ab']:>12}{tot['un']:>11}{tot['ua']:>12}{tot['un'] - tot['ua']:>11}")

    out.append("")
    out.append("B. LICH SU THAY DOI GIUA CAC LAN LUU (append-only; moi lan luu = 8 dong)")
    saves = defaultdict(int)
    for (nid, var), h in hist.items():
        saves[nid] = max(saves[nid], len(h))
    multi = sum(1 for v in saves.values() if v >= 2)
    out.append(f"  note luu >=2 lan: {multi}/{len(saves)}; so lan luu lon nhat cua mot note: {max(saves.values()) if saves else 0}")
    kinds = ["unc 1->0", "unc 0->1", "absent->co gt", "co gt->absent", "doi gia tri"]
    per_var = {var: Counter() for var in VARIABLES}
    cells_changed = defaultdict(set)
    for (nid, var), h in hist.items():
        for prev, cur in zip(h, h[1:]):
            ch = []
            if prev[1] and not cur[1]:
                ch.append("unc 1->0")
            if not prev[1] and cur[1]:
                ch.append("unc 0->1")
            if prev[0] and not cur[0]:
                ch.append("absent->co gt")
            if not prev[0] and cur[0]:
                ch.append("co gt->absent")
            if not prev[0] and not cur[0] and not _same_value(prev[2], cur[2]):
                ch.append("doi gia tri")
            for k in ch:
                per_var[var][k] += 1
            if ch:
                cells_changed[var].add(nid)
    out.append("  (dem theo CHUYEN DOI giua hai lan luu lien tiep; mot o co the co nhieu loai doi)")
    out.append(f"  {'bien':<11}{'o doi':>7}" + "".join(f"{k:>15}" for k in kinds))
    tc, tk = 0, Counter()
    for var in VARIABLES:
        nc = len(cells_changed[var])
        out.append(f"  {var:<11}{nc:>7}" + "".join(f"{per_var[var][k]:>15}" for k in kinds))
        tc += nc
        tk.update(per_var[var])
    out.append(f"  {'TONG':<11}{tc:>7}" + "".join(f"{tk[k]:>15}" for k in kinds))
    n_notes_changed = len({nid for s in cells_changed.values() for nid in s})
    out.append(f"  note co it nhat 1 o doi: {n_notes_changed}")
    dates = sorted({c[3] for h in hist.values() for c in h if c[3]})
    out.append(f"  ngay luu (UTC): {dates[0]} .. {dates[-1]} ({len(dates)} ngay khac nhau)" if dates else "  ngay luu: khong co")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--round", type=int, choices=[1, 2], default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    hist = load_states(a.annotations, a.round)
    if not hist:
        print("khong co dong nao cho vong nay")
        return 1
    text = f"Layer B tong hop gan nhan, vong {a.round} (chi so dem)\n" + summarize(hist)
    if NOTE_ID_RE.search(text):
        print("DUNG: dau ra chua dang note_id")
        return 2
    print(text)
    if a.out:
        if not a.out.endswith(".txt"):
            print("--out phai la .txt")
            return 2
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
