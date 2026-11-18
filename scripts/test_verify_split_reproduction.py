#!/usr/bin/env python3
"""Test synthetic cho verify_split_reproduction.py: (1) split tao dung bang sample(20, 42) -> 20/20; (2) thu tu file cohort bi xao -> khong tai lap qua thu tu do; (3) khong in note_id."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_split_reproduction as V  # noqa: E402


def make(d, shuffle_cohort):
    ids = [f"{90000000 + i}-DS-{i % 7 + 1}" for i in range(500)]
    co = pd.DataFrame({"note_id": ids, "note_text": ["SYNTH TEXT"] * 500})
    dev = set(co.sample(n=20, random_state=42)["note_id"])
    sp = pd.DataFrame({"note_id": ids, "dataset_split": ["dev_tuning" if i in dev else "test_heldout" for i in ids]})
    if shuffle_cohort:
        co = co.sample(frac=1, random_state=7)
    co.to_csv(Path(d) / V.FILE_COHORT, index=False)
    sp.to_csv(Path(d) / V.FILE_SPLIT, index=False)
    return ids


def run(d):
    lines = []
    V.main(d, out=lines.append)
    return "\n".join(lines)


def main():
    with tempfile.TemporaryDirectory() as d:
        ids = make(d, False)
        o = run(d)
        assert o.count("TAI LAP DUNG") == 2, o
        assert "20/20" in o
        assert not any(i in o for i in ids), "ro note_id"
        assert "SYNTH TEXT" not in o
    with tempfile.TemporaryDirectory() as d:
        make(d, True)
        o = run(d)
        lines = o.splitlines()
        i_co = next(i for i, l in enumerate(lines) if V.FILE_COHORT in l and "thu tu" in l)
        assert "KHONG tai lap" in lines[i_co + 1], o
        i_sp = next(i for i, l in enumerate(lines) if V.FILE_SPLIT in l and "thu tu" in l)
        assert "TAI LAP DUNG" in lines[i_sp + 1], o
    print("ALL PASS")


if __name__ == "__main__":
    main()
