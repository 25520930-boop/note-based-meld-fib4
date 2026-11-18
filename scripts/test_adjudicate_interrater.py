#!/usr/bin/env python3
"""Synthetic tests for adjudicate_interrater.py and layer_b_interrater_adjudication_summary.py.

No real data. A temp dir holds a synthetic mimic_cohort_500.csv (note_id, note_text only) and two
synthetic readings. MELD_DATA_DIR is set to that temp dir BEFORE the modules are imported.
Server runs on 127.0.0.1 in a thread; requests use http.client (no redirects followed, no browser).

Scenario (5 notes x 8 variables, both readers; 1 more note read fully only by reader 1):
  N1 inr        : reader 1 absent,  reader 2 1.4        -> absent/present
  N2 inr        : reader 1 1.8,     reader 2 absent     -> absent/present
  N3 creatinine : reader 1 0.9,     reader 2 1.5        -> value differs (|d| 0.6 > 0.1)
  N4 sodium     : reader 1 absent,  reader 2 135        -> absent/present
  N5 platelet   : reader 1 100,     reader 2 150        -> value differs
  N2 albumin    : 3.0 vs 3.08                           -> within tolerance, NOT a disagreement
  N6 creatinine : reader 2 has only 7 variables         -> note excluded (not 8 by both)
Expected: 40 analysis cells, 35 agreed, 5 disagreement (3 absent/present, 2 value differs).
cannot_tell needs a reason code (ambiguous_value / unclear_latest / unreadable_text / other); the
TestReason class covers refusal without a reason, reading and upgrading an old file without the
reason column, and summary counts by reason.

Run:
    python3 scripts/test_adjudicate_interrater.py
"""
from __future__ import annotations

import contextlib
import csv
import http.client
import io
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

TD = Path(tempfile.mkdtemp(prefix="adj_interrater_synth_"))
os.environ["MELD_DATA_DIR"] = str(TD)  # set before importing the modules under test

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import annotate_layer_b as AL  # noqa: E402
import adjudicate_interrater as AI  # noqa: E402
import layer_b_interrater_adjudication_summary as SM  # noqa: E402

ID = {i: f"SYN{i:05d}" for i in range(1, 7)}  # synthetic ids only
ANN1_ROUND, ANN2_ROUND = "1", "2"
ADJ_PATH = TD / AI.ADJ_FILE
BASE = {"creatinine": 1.0, "bilirubin": 2.0, "sodium": 135.0, "albumin": 3.0, "ast": 40.0,
        "alt": 35.0, "platelet": 200.0}

# Substrings checked case-insensitively on each page. ("background" in the shared CSS contains
# "round", so bare "round" / "ground" are not used; the round and truth labels are checked explicitly.)
FORBIDDEN = ["annotator", "physician", "qwen", "gemma", "llama", "taxonomy", "prediction",
             "ground truth", "uncertain", "annotator_round", "round 1", "round 2", "shown_a"]


def _vals_for(nid: int):
    """Values for reader 1 and reader 2 per note (None = absent)."""
    a1 = dict(BASE)
    a2 = dict(BASE)
    a1["inr"], a2["inr"] = {1: (None, 1.4), 2: (1.8, None), 3: (None, None), 4: (1.1, 1.1), 5: (2.0, 2.0)}.get(nid, (1.0, 1.0))
    if nid == 2:
        a2["albumin"] = 3.08  # within tolerance
    if nid == 3:
        a1["creatinine"], a2["creatinine"] = 0.9, 1.5
    if nid == 4:
        a1["sodium"], a2["sodium"] = None, 135.0
    if nid == 5:
        a1["platelet"], a2["platelet"] = 100.0, 150.0
    if nid == 6:
        a1["creatinine"], a2["creatinine"] = 1.0, None
    return a1, a2


def _rows(nid_str: str, vals: dict, rnd: str, only=None):
    out = []
    for v in AL.VARIABLES:
        if only is not None and v not in only:
            continue
        x = vals.get(v)
        out.append({"note_id": nid_str, "variable": v,
                    "value": "" if x is None else repr(float(x)),
                    "absent": "1" if x is None else "0", "uncertain": "0",
                    "annotator_round": rnd, "timestamp": "2026-11-07T00:00:00Z"})
    return out


def _write_csv(path: Path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=AL.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in AL.FIELDS})


def _write_data():
    notes = [{"note_id": ID[i], "note_text": f"Admission labs for case {i}. Creatinine 1.0 mg/dL. INR 1.4. Sodium 135."}
             for i in ID]
    with open(TD / AL.NOTES_FILE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["note_id", "note_text"])
        w.writeheader()
        w.writerows(notes)
    both = []
    for i in range(1, 7):
        a1, a2 = _vals_for(i)
        both += _rows(ID[i], a1, ANN1_ROUND)
        if i == 6:
            # Note 6: reader 2 has only 7 variables (platelet missing); reader 1 has all 8.
            both += _rows(ID[i], a2, ANN2_ROUND, only=[v for v in AL.VARIABLES if v != "platelet"])
        else:
            both += _rows(ID[i], a2, ANN2_ROUND)
    _write_csv(TD / AL.DEFAULT_OUT, both)
    # Separate-file version of the same readings (reader 2 file uses round "1").
    a2_rows = []
    for i in range(1, 7):
        _, a2 = _vals_for(i)
        only = [v for v in AL.VARIABLES if v != "platelet"] if i == 6 else None
        a2_rows += _rows(ID[i], a2, ANN1_ROUND, only=only)
    _write_csv(TD / "layer_b_annotations_reader2.csv", a2_rows)


def _adj_rows(entries):
    """entries: list of (note_no, variable, choice, value, shown_a, role[, reason])."""
    rows = []
    for e in entries:
        nno, var, ch, val, shown, role = e[:6]
        reason = e[6] if len(e) > 6 else ""
        rows.append({"note_id": ID[nno], "variable": var, "choice": ch, "value": val,
                     "shown_A_source": str(shown), "adjudicator_role": role,
                     "timestamp": "2026-11-07T00:00:00Z", "reason": reason})
    _write_csv_adj(rows)


OLD_FIELDS = ["note_id", "variable", "choice", "value", "shown_A_source", "adjudicator_role", "timestamp"]


def _write_old_adj(entries):
    """Pre-reason file format (7 columns, no reason column). entries as in _adj_rows (reason ignored)."""
    with open(ADJ_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OLD_FIELDS)
        w.writeheader()
        for e in entries:
            nno, var, ch, val, shown, role = e[:6]
            w.writerow({"note_id": ID[nno], "variable": var, "choice": ch, "value": val,
                        "shown_A_source": str(shown), "adjudicator_role": role,
                        "timestamp": "2026-11-07T00:00:00Z"})


def _write_csv_adj(rows):
    with open(ADJ_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=AI.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _table(file2=None, round2=ANN2_ROUND):
    return AI.load_table(TD, AL.DEFAULT_OUT, ANN1_ROUND, file2 or AL.DEFAULT_OUT, round2, AI.DEFAULT_TOL)


EXPECTED_CELLS = {(ID[1], "inr"), (ID[2], "inr"), (ID[3], "creatinine"), (ID[4], "sodium"), (ID[5], "platelet")}


def _serve(main_argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        server = AI.main(main_argv, data_dir=TD, block=False)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, buf.getvalue()


def _stop(server):
    server.shutdown()
    server.server_close()


def _req(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {}
    if body is not None:
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    status, loc = resp.status, resp.getheader("Location")
    conn.close()
    return status, data, loc


class TestDisagreementDefinition(unittest.TestCase):
    def setUp(self):
        _write_data()
        if ADJ_PATH.exists():
            ADJ_PATH.unlink()

    def test_exactly_the_five_known_cells(self):
        m = _table()
        cells = AI.disagreement_cells(m, AI.DEFAULT_SEED)
        got = {(c["note_id"], c["variable"]) for c in cells}
        self.assertEqual(got, EXPECTED_CELLS)
        self.assertEqual(len(cells), 5)
        kinds = [c["kind"] for c in cells]
        self.assertEqual(kinds.count(AI.ABS_KIND), 3)
        self.assertEqual(kinds.count(AI.VAL_KIND), 2)
        self.assertEqual(len(m), 40)  # 5 notes x 8 variables; note 6 excluded
        self.assertFalse((ID[2], "albumin") in got)  # within tolerance

    def test_two_file_mode_same_cells(self):
        m = _table(file2="layer_b_annotations_reader2.csv", round2=ANN1_ROUND)
        got = {(c["note_id"], c["variable"]) for c in AI.disagreement_cells(m, AI.DEFAULT_SEED)}
        self.assertEqual(got, EXPECTED_CELLS)
        self.assertEqual(len(m), 40)


class TestOrderAndMapping(unittest.TestCase):
    def setUp(self):
        _write_data()

    def test_order_and_ab_mapping_reproducible(self):
        m = _table()
        c1 = AI.disagreement_cells(m, 20261107)
        c2 = AI.disagreement_cells(m, 20261107)
        self.assertEqual([(c["note_id"], c["variable"], c["shown_a"]) for c in c1],
                         [(c["note_id"], c["variable"], c["shown_a"]) for c in c2])

    def test_mapping_depends_on_seed_and_varies(self):
        m = _table()
        seen_orders = set()
        seen_swap = set()
        for seed in range(1, 31):
            cells = AI.disagreement_cells(m, seed)
            seen_orders.add(tuple((c["note_id"], c["variable"]) for c in cells))
            seen_swap.add(tuple(c["shown_a"] for c in sorted(cells, key=lambda c: (c["note_id"], c["variable"]))))
        self.assertGreater(len(seen_orders), 1)  # order depends on seed
        self.assertGreater(len(seen_swap), 1)    # A/B mapping depends on seed

    def test_readings_follow_shown_a(self):
        m = _table()
        for c in AI.disagreement_cells(m, AI.DEFAULT_SEED):
            ta, tb = AI.readings(c)
            a = c["shown_a"]
            text_of = {s: (AI.ABSENT_TEXT if c["absent"][s] else AI.fmt_value(c["value"][s])) for s in (1, 2)}
            self.assertEqual(ta, text_of[a])
            self.assertEqual(tb, text_of[3 - a])


class TestHtmlBlindness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _write_data()

    def setUp(self):
        if ADJ_PATH.exists():
            ADJ_PATH.unlink()
        self.server, self.stdout = _serve(["--adjudicator-role", "physician", "--seed", "20261107"])
        self.port = self.server.server_address[1]

    def tearDown(self):
        _stop(self.server)

    def test_pages_hide_readers_gt_models_and_flags(self):
        for i in range(5):
            status, page, _ = _req(self.port, "GET", f"/?i={i}")
            self.assertEqual(status, 200)
            low = page.lower()
            for tok in FORBIDDEN:
                self.assertNotIn(tok, low, f"forbidden token {tok!r} on page {i}")
            self.assertNotIn("annotator_round", low)
            self.assertIsNone(re.search(r"\bgt\b", low))
            self.assertIn("Reading A", page)
            self.assertIn("Reading B", page)
            self.assertIn('name="choice"', page)
            self.assertNotIn('name="shown', low)

    def test_page_readings_match_cell(self):
        cells = AI.disagreement_cells(_table(), AI.DEFAULT_SEED)
        for i, c in enumerate(cells):
            _, page, _ = _req(self.port, "GET", f"/?i={i}")
            ta, tb = AI.readings(c)
            self.assertIn(f"<td>{AI._h(ta)}</td>", page)
            self.assertIn(f"<td>{AI._h(tb)}</td>", page)
            if "not recorded in the note" in (ta, tb):
                self.assertIn("not recorded in the note", page)

    def test_stdout_has_no_note_id_or_text(self):
        self.assertIn("http://127.0.0.1:", self.stdout)
        self.assertNotIn("SYN", self.stdout)
        self.assertIsNone(re.search(r"[0-9]{8}-DS-", self.stdout))
        self.assertNotIn("Admission labs", self.stdout)
        self.assertIn("Disagreement cells: 5", self.stdout)
        self.assertIn("absent vs present: 3", self.stdout)
        self.assertIn("value differs: 2", self.stdout)


class TestSaveResume(unittest.TestCase):
    def setUp(self):
        _write_data()
        if ADJ_PATH.exists():
            ADJ_PATH.unlink()

    def test_save_lock_validate_and_resume(self):
        server, _ = _serve(["--adjudicator-role", "annotator1"])
        port = server.server_address[1]
        try:
            st, _, loc = _req(port, "POST", "/save", body="idx=0&choice=A&action=save")
            self.assertEqual(st, 303)
            self.assertEqual(loc, "/?i=1")
            st, _, _ = _req(port, "POST", "/save", body="idx=0&choice=B&action=save")
            self.assertEqual(st, 409)  # locked
            st, _, _ = _req(port, "POST", "/save", body="idx=1&choice=neither_value&value=&action=save")
            self.assertEqual(st, 400)
            st, _, _ = _req(port, "POST", "/save", body="idx=1&choice=neither_value&value=abc&action=save")
            self.assertEqual(st, 400)
            st, _, _ = _req(port, "POST", "/save", body="idx=1&choice=bogus&action=save")
            self.assertEqual(st, 400)
            st, _, _ = _req(port, "POST", "/save", body="idx=1&choice=neither_value&value=1.25&action=save")
            self.assertEqual(st, 303)
            st, _, _ = _req(port, "POST", "/save", body="idx=2&choice=cannot_tell&action=save")
            self.assertEqual(st, 400)  # cannot_tell without a reason is refused
            st, _, _ = _req(port, "POST", "/save", body="idx=2&choice=cannot_tell&reason=&action=save")
            self.assertEqual(st, 400)
            st, _, _ = _req(port, "POST", "/save", body="idx=2&choice=cannot_tell&reason=unclear_latest&action=save")
            self.assertEqual(st, 303)
        finally:
            _stop(server)

        with open(ADJ_PATH, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["choice"] for r in rows], ["A", "neither_value", "cannot_tell"])
        self.assertEqual(rows[1]["value"], "1.25")
        self.assertEqual({r["adjudicator_role"] for r in rows}, {"annotator1"})
        self.assertEqual(set(rows[0].keys()), set(AI.FIELDS))
        self.assertIn(rows[0]["shown_A_source"], ("1", "2"))
        self.assertEqual(rows[2]["reason"], "unclear_latest")
        self.assertEqual([r["reason"] for r in rows[:2]], ["", ""])

        # Restart: resumes at the first unsaved item (index 3 of 5), earlier cells stay locked.
        server, _ = _serve(["--adjudicator-role", "annotator1"])
        port = server.server_address[1]
        try:
            st, page, _ = _req(port, "GET", "/")
            self.assertEqual(st, 200)
            self.assertIn("Completed 3/5", page)
            self.assertIn("Item 4 of 5", page)
            st, _, _ = _req(port, "POST", "/save", body="idx=0&choice=B&action=save")
            self.assertEqual(st, 409)
        finally:
            _stop(server)


class TestSummary(unittest.TestCase):
    def setUp(self):
        _write_data()
        if ADJ_PATH.exists():
            ADJ_PATH.unlink()

    def test_full_adjudication_hand_counts(self):
        # N1 inr: A shown_a=2 -> reader 2 (present) ; N2 inr: B shown_a=1 -> reader 2 (absent)
        # N3 creatinine: neither_value 1.2 ; N4 sodium: neither_absent ; N5 platelet: cannot_tell
        _adj_rows([
            (1, "inr", "A", "", 2, "physician"),
            (2, "inr", "B", "", 1, "physician"),
            (3, "creatinine", "neither_value", "1.2", 1, "physician"),
            (4, "sodium", "neither_absent", "", 2, "physician"),
            (5, "platelet", "cannot_tell", "", 2, "physician"),
            (1, "albumin", "A", "", 1, "physician"),  # orphan: not a disagreement cell
        ])
        m = _table()
        adj, invalid = SM.load_adjudication(ADJ_PATH)
        s = SM.summarize(m, adj, invalid, AI.DEFAULT_TOL)
        self.assertEqual(s["total"], 40)
        self.assertEqual(s["agreed"], 35)
        self.assertEqual(s["disagree"], 5)
        self.assertEqual(s["kinds"][AI.ABS_KIND], 3)
        self.assertEqual(s["kinds"][AI.VAL_KIND], 2)
        self.assertEqual(s["adjudicated"], 5)
        self.assertEqual(s["pending"], 0)
        self.assertEqual(s["orphans"], 1)
        self.assertEqual(s["invalid"], 0)
        self.assertEqual(dict(s["roles"]), {"physician": 5})
        pv = s["per_var"]
        self.assertEqual((pv["inr"]["pairs"], pv["inr"]["agreed"], pv["inr"]["disagree"], pv["inr"]["person2"]), (5, 3, 2, 2))
        self.assertEqual((pv["creatinine"]["agreed"], pv["creatinine"]["neither_value"]), (4, 1))
        self.assertEqual((pv["sodium"]["agreed"], pv["sodium"]["neither_absent"]), (4, 1))
        self.assertEqual((pv["platelet"]["agreed"], pv["platelet"]["cannot_tell"]), (4, 1))
        self.assertEqual(pv["albumin"]["agreed"], 5)
        i = s["inr"]
        self.assertEqual((i["cells"], i["agreed_absent"], i["agreed_present"]), (5, 1, 2))
        self.assertEqual((i["final_absent"], i["final_present"], i["cannot_tell"], i["pending"]), (1, 1, 0, 0))
        self.assertEqual(i["agreed_absent"] + i["final_absent"], 2)  # INR notes absent by final consensus
        self.assertEqual(s["agree"], {1: 36, 2: 37})
        self.assertEqual(s["unresolved"], 1)

        lines = SM.format_lines(s)
        text = "\n".join(lines)
        self.assertIn("reader 1: 36/40", text)
        self.assertIn("reader 2: 37/40", text)
        self.assertNotIn("SYN", text)
        self.assertIsNone(re.search(r"[0-9]{8}-DS-", text))

    def test_pending_counts(self):
        _adj_rows([
            (1, "inr", "A", "", 2, "physician"),
            (2, "inr", "B", "", 1, "physician"),
            (3, "creatinine", "neither_value", "1.2", 1, "physician"),
        ])
        m = _table()
        adj, invalid = SM.load_adjudication(ADJ_PATH)
        s = SM.summarize(m, adj, invalid, AI.DEFAULT_TOL)
        self.assertEqual(s["adjudicated"], 3)
        self.assertEqual(s["pending"], 2)
        self.assertEqual(s["per_var"]["sodium"]["pending"], 1)
        self.assertEqual(s["per_var"]["platelet"]["pending"], 1)
        self.assertEqual(s["unresolved"], 2)
        self.assertEqual(s["agree"], {1: 35, 2: 37})
        self.assertEqual(s["inr"]["pending"], 0)

    def test_summary_main_stdout_has_no_ids(self):
        _adj_rows([(1, "inr", "A", "", 2, "physician")])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = SM.main([], data_dir=TD)
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertNotIn("SYN", out)
        self.assertIsNone(re.search(r"[0-9]{8}-DS-", out))
        self.assertIn("adjudicated: 1 of 5 (pending: 4)", out)
        self.assertIn("adjudicator_role (rows used): physician: 1", out)


class TestReason(unittest.TestCase):
    def setUp(self):
        _write_data()
        if ADJ_PATH.exists():
            ADJ_PATH.unlink()

    def test_cannot_tell_requires_fixed_reason_code(self):
        server, _ = _serve(["--adjudicator-role", "annotator1"])
        port = server.server_address[1]
        try:
            st, page, _ = _req(port, "POST", "/save", body="idx=0&choice=cannot_tell&action=save")
            self.assertEqual(st, 400)
            self.assertIn("Not saved.", page)
            self.assertIn("choose one reason", page)
            # free text is not a reason code: refused, and not echoed back on the page
            st, page, _ = _req(port, "POST", "/save",
                               body="idx=0&choice=cannot_tell&reason=SECRETTEXT123&action=save")
            self.assertEqual(st, 400)
            self.assertNotIn("SECRETTEXT123", page)
            self.assertFalse(ADJ_PATH.exists())  # nothing written by refused saves
            st, _, loc = _req(port, "POST", "/save",
                              body="idx=0&choice=cannot_tell&reason=ambiguous_value&action=save")
            self.assertEqual((st, loc), (303, "/?i=1"))
            # a reason sent with another choice is not stored
            st, _, _ = _req(port, "POST", "/save", body="idx=1&choice=A&reason=other&action=save")
            self.assertEqual(st, 303)
            st, page, _ = _req(port, "GET", "/?i=0")
            self.assertIn("Saved answer", page)
            self.assertIn(AI.REASON_TEXT["ambiguous_value"], page)
            st, page, _ = _req(port, "GET", "/?i=2")
            self.assertIn('name="reason"', page)
            for code in AI.REASON_CODES:
                self.assertIn(f'value="{code}"', page)
        finally:
            _stop(server)
        with open(ADJ_PATH, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(set(rows[0].keys()), set(AI.FIELDS))
        self.assertEqual([(r["choice"], r["reason"]) for r in rows],
                         [("cannot_tell", "ambiguous_value"), ("A", "")])
        self.assertEqual(rows[0]["value"], "")

    def test_old_file_without_reason_column_resumes_and_upgrades(self):
        _write_old_adj([(1, "inr", "A", "", 2, "physician"),
                        (2, "inr", "cannot_tell", "", 1, "annotator1")])
        # Reading the old file: summary and resume work, legacy cannot_tell is valid and has no reason.
        adj, invalid = SM.load_adjudication(ADJ_PATH)
        self.assertEqual(invalid, 0)
        self.assertEqual(adj[(ID[2], "inr")]["choice"], "cannot_tell")
        self.assertEqual(adj[(ID[2], "inr")]["reason"], "")
        # Cell order is seed-shuffled: find the index of an unsaved cell instead of assuming one.
        cells = AI.disagreement_cells(_table(), AI.DEFAULT_SEED)
        saved_keys = {(ID[1], "inr"), (ID[2], "inr")}
        todo = next(i for i, c in enumerate(cells) if (c["note_id"], c["variable"]) not in saved_keys)
        server, _ = _serve(["--adjudicator-role", "annotator1"])
        port = server.server_address[1]
        try:
            st, page, _ = _req(port, "GET", "/")
            self.assertEqual(st, 200)
            self.assertIn("Completed 2/5", page)
            self.assertIn(f"Item {todo + 1} of 5", page)
            st, _, loc = _req(port, "POST", "/save",
                              body=f"idx={todo}&choice=cannot_tell&reason=unreadable_text&action=save")
            self.assertEqual((st, loc), (303, f"/?i={todo + 1}"))
        finally:
            _stop(server)
        with open(ADJ_PATH, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            self.assertEqual(rd.fieldnames, AI.FIELDS)
            rows = list(rd)
        self.assertEqual(len(rows), 3)
        self.assertEqual([(r["note_id"], r["variable"], r["choice"], r["shown_A_source"], r["adjudicator_role"])
                          for r in rows[:2]],
                         [(ID[1], "inr", "A", "2", "physician"),
                          (ID[2], "inr", "cannot_tell", "1", "annotator1")])
        self.assertEqual([r["reason"] for r in rows], ["", "", "unreadable_text"])
        self.assertEqual(rows[2]["choice"], "cannot_tell")

    def test_summary_counts_cannot_tell_by_reason(self):
        _adj_rows([
            (5, "platelet", "cannot_tell", "", 2, "physician", "ambiguous_value"),
            (1, "inr", "cannot_tell", "", 2, "physician", "unclear_latest"),
            (4, "sodium", "cannot_tell", "", 2, "physician", "unreadable_text"),
            (3, "creatinine", "cannot_tell", "", 1, "physician", ""),        # no reason recorded
            (1, "albumin", "cannot_tell", "", 1, "physician", "other"),      # orphan: not counted
        ])
        m = _table()
        adj, invalid = SM.load_adjudication(ADJ_PATH)
        s = SM.summarize(m, adj, invalid, AI.DEFAULT_TOL)
        self.assertEqual(invalid, 0)
        # 4 matched cannot_tell + 1 pending (inr of note 2 has no row) = 5; orphan row not counted
        self.assertEqual(s["pending"], 1)
        self.assertEqual(s["unresolved"], 5)
        self.assertEqual(s["per_var"]["platelet"]["cannot_tell"], 1)
        self.assertEqual(dict(s["reasons"]), {"ambiguous_value": 1, "unclear_latest": 1,
                                              "unreadable_text": 1, SM.NO_REASON: 1})
        text = "\n".join(SM.format_lines(s))
        self.assertIn("cannot_tell by reason (counts): ambiguous_value: 1; unclear_latest: 1; "
                      "unreadable_text: 1; other: 0; no reason recorded: 1", text)
        self.assertNotIn("SYN", text)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2, exit=False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
