#!/usr/bin/env python3
"""Synthetic test for prepare_layer_b_annotator2.py (no real data).

Builds a fake MIMIC-IV-Note discharge.csv.gz from data_synth/mimic_cohort_500.csv (with the
real column layout plus a lab-like column that must not leak), filters a short id list, then
starts annotate_layer_b.py on the result and fetches its first page.
"""
from __future__ import annotations

import contextlib
import http.client
import io
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_layer_b as A  # noqa: E402
import prepare_layer_b_annotator2 as P  # noqa: E402

SYNTH = HERE.parent / "data_synth" / "mimic_cohort_500.csv"


def run(argv, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = P.main(argv, **kw)
    return rc, buf.getvalue()


def main():
    src = pd.read_csv(SYNTH, dtype=str, keep_default_na=False)
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + msg)
        fails += not cond

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dis = pd.DataFrame({
            "note_id": src["note_id"], "subject_id": "1", "hadm_id": "2", "note_type": "DS",
            "note_seq": "1", "charttime": "2150-01-01", "storetime": "2150-01-01",
            "text": src["note_text"], "inr": src["inr"],
        })
        dpath = td / "discharge.csv.gz"
        dis.to_csv(dpath, index=False, compression="gzip")
        n = len(src)
        ids = list(src["note_id"].iloc[[n - 1, 2, 3, 0, 1]])
        idf = td / "ids.txt"
        idf.write_text("\n".join(ids + ["00000000-DS-0"]) + "\n")
        work = td / "work"

        P.CHUNK = 3  # force several chunks
        rc, out = run(["--discharge", str(dpath), "--ids", str(idf), "--out-dir", str(work)])
        check(rc == 1, "missing id -> exit 1")
        check("notes found: 5; not found: 1" in out, "counts printed")
        check(not any(i in out for i in ids), "stdout has no note_id")
        got = pd.read_csv(work / A.NOTES_FILE, dtype=str, keep_default_na=False)
        check(list(got.columns) == ["note_id", "note_text"], "only note_id, note_text written")
        check(list(got["note_id"]) == ids, "list order kept")
        ref = dict(zip(src["note_id"], src["note_text"]))
        check(all(ref[n] == t for n, t in zip(got["note_id"], got["note_text"])), "note text unchanged")

        rc, out = run(["--discharge", str(dpath), "--ids", str(idf), "--out-dir", str(work)])
        check(rc == 2 and "overwrite" in out, "refuses to overwrite")
        rc, out = run(["--discharge", str(dpath), "--ids", str(idf), "--out-dir", str(HERE.parent / "tmp_x")])
        check(rc == 2 and "inside the code repository" in out, "refuses out-dir inside repo")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            server = A.main(["--ids", str(idf), "--round", "1", "--out", "ann2.csv"], data_dir=work, block=False)
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            c.request("GET", "/")
            r = c.getresponse()
            page = r.read().decode("utf-8", "replace")
            check(r.status == 200, "annotation tool serves page from prepared file")
            check("Notes in list: 5" in buf.getvalue(), "tool sees 5 notes")
            check("inr" not in got.columns, "lab column of the fake discharge file not written")
        finally:
            server.shutdown()
            server.server_close()

    print("ALL PASS" if not fails else f"{fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
