#!/usr/bin/env python3
"""Prepare the Layer B notes file for a SECOND annotator, on the annotator's own machine.

The second annotator downloads MIMIC-IV-Note (discharge.csv.gz) from PhysioNet under their own
credentialed account and signed DUA. Nobody sends them note text: they receive only this code,
the annotation guideline and a list of note_ids. This script keeps the listed notes from their own
copy and writes the two-column file that annotate_layer_b.py reads (note_id, note_text).

Blindness: only the columns note_id and text are read from discharge.csv.gz. No structured lab
value, model prediction or first-annotator answer is read or written.

Stdout shows counts only (no note_id, no note text).

Usage (on the annotator's machine; <WORK_DIR> must be outside this repository):
    python3 scripts/prepare_layer_b_annotator2.py --discharge <PATH>/discharge.csv.gz \
        --ids layer_b_ids_test_heldout_n50.txt --out-dir <WORK_DIR>
then:
    MELD_DATA_DIR=<WORK_DIR> python3 scripts/annotate_layer_b.py \
        --ids layer_b_ids_test_heldout_n50.txt --round 1 --out layer_b_annotations_annotator2.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_layer_b import NOTES_FILE, read_ids  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CHUNK = 20000


def inside_repo(path: Path) -> bool:
    p = path.resolve()
    return p == REPO or REPO in p.parents


def filter_notes(discharge: Path, ids: list[str]) -> pd.DataFrame:
    wanted = set(ids)
    kept = []
    for chunk in pd.read_csv(discharge, usecols=["note_id", "text"], dtype=str,
                             keep_default_na=False, chunksize=CHUNK):
        hit = chunk[chunk["note_id"].isin(wanted)]
        if len(hit):
            kept.append(hit)
    df = pd.concat(kept) if kept else pd.DataFrame(columns=["note_id", "text"])
    df = df.drop_duplicates("note_id").rename(columns={"text": "note_text"})
    order = {nid: i for i, nid in enumerate(ids)}
    return df.sort_values("note_id", key=lambda s: s.map(order))[["note_id", "note_text"]]


def main(argv=None, allow_repo_out=False) -> int:
    ap = argparse.ArgumentParser(description="Keep listed notes from the annotator's own MIMIC-IV-Note copy.")
    ap.add_argument("--discharge", required=True, help="path to MIMIC-IV-Note discharge.csv(.gz)")
    ap.add_argument("--ids", required=True, help="text file, one note_id per line")
    ap.add_argument("--out-dir", required=True, help="working folder for the notes file (outside this repo)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).expanduser()
    if inside_repo(out_dir) and not allow_repo_out:
        print("Refusing: --out-dir is inside the code repository. Choose a folder outside it.")
        return 2
    out = out_dir / NOTES_FILE
    if out.exists():
        print(f"Refusing to overwrite existing {out.name} in --out-dir.")
        return 2

    ids = read_ids(Path(args.ids))
    df = filter_notes(Path(args.discharge).expanduser(), ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"ids in list: {len(ids)}; notes found: {len(df)}; not found: {len(ids) - len(df)}")
    print(f"wrote {out.name} to --out-dir")
    return 0 if len(df) == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
