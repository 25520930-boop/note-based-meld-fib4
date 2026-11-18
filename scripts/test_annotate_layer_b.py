#!/usr/bin/env python3
"""Tests for annotate_layer_b.py and layer_b_agreement.py.

Runs only on a temp copy of data_synth/mimic_cohort_500.csv. The data dir is
passed as an argument (no environment variables). Server runs on 127.0.0.1
in a thread; requests use http.client.

Run:
    nice -n 19 python3 scripts/test_annotate_layer_b.py
"""
from __future__ import annotations

import contextlib
import csv
import html
import http.client
import io
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

import pandas

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import annotate_layer_b as annotate  # noqa: E402
import layer_b_agreement as agreement  # noqa: E402

from annotate_layer_b import (  # noqa: E402
    FIELDS,
    VAR_LABELS,
    VARIABLES,
    AnswerStore,
    build_order,
    parse_seconds,
    read_ids,
)

SYNTH_NOTES = SCRIPTS.parent / "data_synth" / annotate.NOTES_FILE
N_NOTES = 20


def _read_notes_plain(path: Path):
    """Stdlib read of the temp copy, only for building fixtures in this test file."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [(r["note_id"], r["note_text"]) for r in csv.DictReader(fh)]


def make_form(idx, vals=None, absent=(), uncertain=(), action="save"):
    vals = vals or {}
    d = {"idx": str(idx), "action": action}
    for var in VARIABLES:
        d["v_" + var] = str(vals.get(var, ""))
    for var in absent:
        d["a_" + var] = "on"
    for var in uncertain:
        d["u_" + var] = "on"
    return d


class AnnotateTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ddir = Path(self.tmp.name)
        shutil.copy(SYNTH_NOTES, self.ddir / annotate.NOTES_FILE)
        self.notes = _read_notes_plain(self.ddir / annotate.NOTES_FILE)
        self.ids_path = self.ddir / "ids.txt"
        self.ids = [nid for nid, _ in self.notes[:N_NOTES]]
        self.ids_path.write_text("\n".join(self.ids) + "\n", encoding="utf-8")
        self.stdout_buf = io.StringIO()
        self.stderr_buf = io.StringIO()

    def start(self, round_no, out="layer_b_annotations.csv"):
        args = ["--ids", str(self.ids_path), "--round", str(round_no), "--out", out]
        with contextlib.redirect_stdout(self.stdout_buf), contextlib.redirect_stderr(self.stderr_buf):
            server = annotate.main(args, data_dir=self.ddir, block=False)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def _stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.addCleanup(_stop)
        return server

    def port(self, server):
        return server.server_address[1]

    def post(self, server, form):
        conn = http.client.HTTPConnection("127.0.0.1", self.port(server), timeout=10)
        conn.request(
            "POST", "/save", body=urllib.parse.urlencode(form),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp = conn.getresponse()
        status, loc, body = resp.status, resp.getheader("Location"), resp.read().decode("utf-8")
        conn.close()
        return status, loc, body

    def get(self, server, path="/", host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port(server), timeout=10)
        headers = {"Host": host} if host else {}
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        status, body = resp.status, resp.read().decode("utf-8")
        conn.close()
        return status, body

    def out_rows(self, out="layer_b_annotations.csv"):
        p = self.ddir / out
        if not p.exists():
            return []
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))


class TestBlindness(AnnotateTestBase):
    def test_only_note_columns_are_read(self):
        calls = []
        real = pandas.read_csv

        def spy(*args, **kwargs):
            calls.append(kwargs.get("usecols"))
            return real(*args, **kwargs)

        with mock.patch.object(pandas, "read_csv", side_effect=spy):
            server = self.start(1)
            self.get(server)
        self.assertGreaterEqual(len(calls), 1)
        for usecols in calls:
            self.assertEqual(usecols, ["note_id", "note_text"])

    def test_loopback_bind_and_host_check(self):
        server = self.start(1)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        status, _ = self.get(server, host="evil.example")
        self.assertEqual(status, 400)

    def test_page_has_no_external_assets(self):
        server = self.start(1)
        status, body = self.get(server)
        self.assertEqual(status, 200)
        for bad in ["http://", "https://", "<link", "src=", "@import"]:
            self.assertNotIn(bad, body)
        # Script text is embedded only as JSON data or inline JS; no </script> inside note data.
        self.assertEqual(body.count("</script>"), 2)


class TestSaveAndResume(AnnotateTestBase):
    def test_save_appends_eight_rows_and_resumes(self):
        server = self.start(1)
        for idx in range(3):
            status, loc, _ = self.post(
                server, make_form(idx, {v: "1.5" for v in VARIABLES if v != "inr"}, absent=["inr"])
            )
            self.assertEqual(status, 303)
            self.assertEqual(loc, f"/?i={idx + 1}")
        rows = self.out_rows()
        self.assertEqual(len(rows), 3 * 8)
        self.assertTrue(all(r["annotator_round"] == "1" for r in rows))
        self.assertEqual({r["note_id"] for r in rows}, set(self.ids[:3]))
        inr_rows = [r for r in rows if r["variable"] == "inr"]
        self.assertTrue(all(r["absent"] == "1" and r["value"] == "" for r in inr_rows))
        self.assertTrue(all(r["absent"] == "0" and r["value"] == "1.5" for r in rows if r["variable"] != "inr"))

        # Restart: the 3 saved notes are skipped, first undone is index 3.
        server.shutdown()
        server.server_close()
        self.stdout_buf.seek(0)
        self.stdout_buf.truncate(0)
        server2 = self.start(1)
        self.assertIn("Already saved this round: 3/20.", self.stdout_buf.getvalue())
        status, body = self.get(server2)
        self.assertEqual(status, 200)
        self.assertIn("Progress 3/20", body)
        self.assertIn(f"note_id: {self.ids[3]}", body)
        self.assertEqual(len(self.out_rows()), 24)  # startup writes nothing

    def test_validation_rejects_without_writing(self):
        server = self.start(1)
        before = len(self.out_rows())
        good = {v: "2" for v in VARIABLES}
        cases = {
            "missing variable": make_form(0, {**good, "sodium": ""}),
            "both number and absent": make_form(0, good, absent=["sodium"]),
            "not a number": make_form(0, {**good, "ast": "abc"}),
            "negative": make_form(0, {**good, "alt": "-1"}),
            "nan": make_form(0, {**good, "inr": "nan"}),
        }
        for name, form in cases.items():
            status, _, body = self.post(server, form)
            self.assertEqual(status, 400, name)
            self.assertIn("Not saved", body, name)
        self.assertEqual(len(self.out_rows()), before)

    def test_back_then_edit_appends_and_latest_wins(self):
        server = self.start(1)
        for idx in range(4):
            self.post(server, make_form(idx, {v: "1" for v in VARIABLES}))
        status, loc, _ = self.post(server, make_form(4, action="back"))
        self.assertEqual((status, loc), (303, "/?i=3"))
        self.assertEqual(len(self.out_rows()), 32)  # back writes nothing

        status, loc, _ = self.post(server, make_form(3, {**{v: "1" for v in VARIABLES}, "creatinine": "2.5"}))
        self.assertEqual(status, 303)
        rows = self.out_rows()
        self.assertEqual(len(rows), 40)
        store = AnswerStore(self.ddir / "layer_b_annotations.csv", 1)
        self.assertEqual(store.latest[(self.ids[3], "creatinine")]["value"], "2.5")
        self.assertEqual(store.latest[(self.ids[0], "creatinine")]["value"], "1.0")

    def test_uncertain_flag_saved(self):
        server = self.start(1)
        self.post(server, make_form(0, {v: "3" for v in VARIABLES}, uncertain=["bilirubin"]))
        rows = [r for r in self.out_rows() if r["variable"] == "bilirubin"]
        self.assertEqual(rows[0]["uncertain"], "1")
        self.assertEqual(rows[0]["value"], "3.0")


class TestRound2(AnnotateTestBase):
    def test_round2_order_differs_and_hides_round1(self):
        server1 = self.start(1)
        marker = "91.357"
        for idx in range(N_NOTES):
            self.post(server1, make_form(idx, {v: marker for v in VARIABLES}))
        self.assertEqual(len(self.out_rows()), N_NOTES * 8)

        server2 = self.start(2)
        order1 = self.ids
        order2 = server2.app.order
        self.assertEqual(sorted(order1), sorted(order2))
        self.assertNotEqual(order1, order2)
        self.assertEqual(order2, build_order(self.ids, 2))  # deterministic

        # Round 1 answers are not loaded into round 2.
        self.assertEqual(server2.app.store.latest, {})
        self.assertEqual(server2.app.store.done, set())
        status, body = self.get(server2)
        self.assertEqual(status, 200)
        self.assertIn("Progress 0/20", body)
        self.assertNotIn(marker, body)
        self.assertNotIn('value="91', body)

    def test_round2_resumes_its_own_answers(self):
        server1 = self.start(1)
        self.post(server1, make_form(0, {v: "5" for v in VARIABLES}))
        server2 = self.start(2)
        status, loc, _ = self.post(server2, make_form(0, {v: "6" for v in VARIABLES}))
        self.assertEqual(status, 303)
        rows = self.out_rows()
        self.assertEqual({r["annotator_round"] for r in rows}, {"1", "2"})
        self.assertEqual(len(rows), 16)
        self.assertEqual(server2.app.store.latest[(server2.app.order[0], "sodium")]["value"], "6.0")
        self.assertIn(server2.app.order[0], server2.app.store.done)
        self.assertEqual(server2.app.first_undone(), 1)


class TestNoTextLeak(AnnotateTestBase):
    def test_stdout_stderr_and_output_have_no_note_text_or_values(self):
        marker = "77.123"
        server = self.start(1)
        for idx in range(3):
            self.post(server, make_form(idx, {v: marker for v in VARIABLES}))
        self.get(server)
        self.post(server, make_form(3, {"sodium": "x"}))  # validation error path
        combined = self.stdout_buf.getvalue() + self.stderr_buf.getvalue()
        self.assertNotIn(marker, combined)
        out_text = (self.ddir / "layer_b_annotations.csv").read_text(encoding="utf-8")
        for _, text in self.notes[:N_NOTES]:
            snippet = text[:60]
            if len(snippet.strip()) >= 20:
                self.assertNotIn(snippet, combined)
                self.assertNotIn(snippet, out_text)
        for nid in self.ids:
            self.assertNotIn(nid, combined)

    def test_stdout_is_counts_and_url_only(self):
        self.start(1)
        lines = [ln for ln in self.stdout_buf.getvalue().splitlines() if ln.strip()]
        self.assertTrue(any(ln.startswith("Layer B annotator, round 1: http://127.0.0.1:") for ln in lines))
        self.assertTrue(any("Notes in list: 20" in ln for ln in lines))


class TestAgreement(AnnotateTestBase):
    """Hand-computed fixture: 3 notes, both rounds complete.

    Note A: all absent in both rounds.
    Note B: r1 creatinine 1.0, bilirubin 2.0, rest absent; r2 creatinine 1.05, bilirubin 2.5,
            sodium 140 (rest absent).
    Note C: r1 platelet 100, rest absent; r2 creatinine 5.0 (later edited to absent), rest as r1
            with platelet absent.
    """

    def _build(self):
        a, b, c = self.ids[0], self.ids[1], self.ids[2]
        store = AnswerStore(self.ddir / "layer_b_annotations.csv", 1)
        absent_all = {v: {"value": "", "absent": True, "uncertain": False} for v in VARIABLES}

        def num(x):
            return {"value": repr(float(x)), "absent": False, "uncertain": False}

        r1_a = dict(absent_all)
        r1_b = dict(absent_all, creatinine=num(1.0), bilirubin=num(2.0))
        r1_c = dict(absent_all, platelet=num(100))
        store.append(a, r1_a)
        store.append(b, r1_b)
        store.append(c, r1_c)

        store2 = AnswerStore(self.ddir / "layer_b_annotations.csv", 2)
        store2.append(a, dict(absent_all))
        store2.append(b, dict(absent_all, creatinine=num(1.05), bilirubin=num(2.5), sodium=num(140)))
        store2.append(c, dict(absent_all, creatinine=num(5.0)))
        store2.append(c, dict(absent_all))  # later edit: creatinine absent, platelet absent
        return store

    def test_summary_values(self):
        self._build()
        df = agreement.load_latest(self.ddir / "layer_b_annotations.csv")
        merged = agreement.paired_complete(df)
        rows = {r["variable"]: r for r in agreement.summarize(merged, 0.1)}

        self.assertEqual(rows["creatinine"]["n_notes"], 3)
        self.assertEqual(rows["creatinine"]["exact_agreement_n"], 3)
        self.assertAlmostEqual(rows["creatinine"]["kappa_absent_vs_present"], 1.0, places=9)

        self.assertEqual(rows["bilirubin"]["exact_agreement_n"], 2)
        self.assertEqual(rows["bilirubin"]["value_outside_tol"], 1)

        self.assertEqual(rows["sodium"]["absent_status_disagree"], 1)
        self.assertAlmostEqual(rows["sodium"]["kappa_absent_vs_present"], 0.0, places=9)

        self.assertEqual(rows["platelet"]["absent_status_disagree"], 1)
        self.assertEqual(rows["platelet"]["exact_agreement_n"], 2)

        all_row = rows["ALL"]
        self.assertEqual(all_row["n_notes"], 24)
        self.assertEqual(all_row["exact_agreement_n"], 21)
        self.assertAlmostEqual(all_row["kappa_absent_vs_present"], 0.6190476, places=6)

    def test_main_prints_aggregate_only(self):
        self._build()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = agreement.main(["--file", "layer_b_annotations.csv"], data_dir=self.ddir)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Notes annotated in both rounds (all 8 variables): 3", out)
        self.assertIn("ALL", out)
        for nid in self.ids:
            self.assertNotIn(nid, out)

    def test_incomplete_notes_excluded(self):
        self._build()
        store2 = AnswerStore(self.ddir / "layer_b_annotations.csv", 2)
        # Note index 3 only has round 1 -> must not be paired.
        store1 = AnswerStore(self.ddir / "layer_b_annotations.csv", 1)
        store1.append(self.ids[3], {v: {"value": "", "absent": True, "uncertain": False} for v in VARIABLES})
        df = agreement.load_latest(self.ddir / "layer_b_annotations.csv")
        merged = agreement.paired_complete(df)
        self.assertEqual(merged["note_id"].nunique(), 3)


def script_blocks(body: str):
    """Contents of <script> tags without attributes (the inline JS; the note JSON block has an id)."""
    return re.findall(r"<script>(.*?)</script>", body, flags=re.S)


def input_tags(body: str):
    return re.findall(r"<input[^>]*>", body)


def tag_attr(tag: str, name: str):
    m = re.search(r'\b%s="([^"]*)"' % re.escape(name), tag)
    return m.group(1) if m else None


def strip_note_json(body: str) -> str:
    a = body.find('<script type="application/json" id="note-data">')
    b = body.find("</script>", a)
    return body[:a] + body[b + len("</script>"):] if a >= 0 else body


def assert_blank_entry_page(tc: unittest.TestCase, body: str):
    """No value, absent or uncertain field is pre-filled; the only checked box is the highlight toggle."""
    for tag in input_tags(body):
        name = tag_attr(tag, "name") or ""
        if name.startswith("v_"):
            tc.assertEqual(tag_attr(tag, "value"), "", tag)
        if name.startswith(("a_", "u_")):
            tc.assertIsNone(re.search(r"\schecked[\s>]", tag), tag)
    for tag in input_tags(body):
        if re.search(r"\schecked[\s>]", tag):
            tc.assertEqual(tag_attr(tag, "id"), "hl", tag)
    tc.assertIn('<pre id="note"></pre>', body)


class TestEntryAids(AnnotateTestBase):
    def _entry_js(self, body):
        blocks = script_blocks(body)
        self.assertEqual(len(blocks), 1)
        return blocks[0]

    def test_numbers_are_wrapped_client_side_only(self):
        server = self.start(1)
        status, body = self.get(server)
        self.assertEqual(status, 200)
        js = self._entry_js(body)
        for token in ["createElement", "textContent", 'className = "num"', "appendChild", r"\d+(?:\.\d+)?"]:
            self.assertIn(token, js)
        self.assertNotIn("innerHTML", js)
        self.assertNotIn("insertAdjacentHTML", js)
        self.assertNotIn("outerHTML", js)
        # Server HTML carries no number spans and no highlight marks; the note container is empty.
        self.assertIn('<pre id="note"></pre>', body)
        self.assertNotIn('class="num"', body)
        self.assertNotIn("<mark", body)
        # Number spans are mouse aids only: nothing added to the tab order.
        self.assertNotIn("tabindex", body.lower())
        # Note text reaches the page only inside the JSON data block.
        snippet = self.notes[0][1][:60]
        if len(snippet.strip()) >= 20:
            self.assertNotIn(snippet, strip_note_json(body))

    def test_click_to_fill_uses_focused_field_and_hint(self):
        server = self.start(1)
        _, body = self.get(server)
        js = self._entry_js(body)
        # Focus is kept on mousedown, the value comes from the focused value field only, and the hint
        # text is shown when no value field is focused. The number is never written into another field.
        self.assertIn("mousedown", js)
        self.assertIn("preventDefault", js)
        self.assertIn("document.activeElement", js)
        self.assertIn("focusedValueField", js)
        self.assertIn('"chon o truoc"', js)
        self.assertNotIn("__FILL_HINT__", js)
        self.assertNotIn("__KW_SOURCE__", js)

    def test_keyboard_shortcuts_and_legend(self):
        server = self.start(1)
        _, body = self.get(server)
        js = self._entry_js(body)
        for token in ["altKey", '"KeyA"', '"KeyU"', "ctrlKey", "metaKey", '"Enter"', "saveBtn.click()"]:
            self.assertIn(token, js)
        for legend in ["Alt+A", "Alt+U", "Ctrl/Cmd+Enter", "Tab / Shift+Tab"]:
            self.assertIn(legend, body)

    def test_aria_labels_on_absent_and_uncertain(self):
        server = self.start(1)
        _, body = self.get(server)
        for var in VARIABLES:
            label = html.escape(VAR_LABELS[var], quote=True)
            self.assertIn(f'aria-label="{label} absent"', body)
            self.assertIn(f'aria-label="{label} uncertain"', body)
        for tag in input_tags(body):
            name = tag_attr(tag, "name") or ""
            if name.startswith(("a_", "u_")):
                self.assertIsNotNone(tag_attr(tag, "aria-label"), tag)

    def test_fresh_note_has_no_prefilled_elements(self):
        server = self.start(1)
        self.post(server, make_form(0, {v: "9.5" for v in VARIABLES}, uncertain=["sodium"]))
        # Note 0 is saved; the first undone note (index 1) and a later note must both be blank.
        for url in ("/", "/?i=2"):
            status, body = self.get(server, url)
            self.assertEqual(status, 200)
            assert_blank_entry_page(self, body)
        # Round 2 is a fresh session: round-1 answers are not shown.
        server2 = self.start(2)
        status, body = self.get(server2)
        self.assertEqual(status, 200)
        assert_blank_entry_page(self, body)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_entry_js_passes_node_syntax_check(self):
        server = self.start(1)
        _, body = self.get(server)
        js = self._entry_js(body)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "entry_check.js"
            p.write_text(js, encoding="utf-8")
            r = subprocess.run(["node", "--check", str(p)], capture_output=True, timeout=60)
        self.assertEqual(r.returncode, 0, "node --check failed on the entry page script")


class TestTiming(AnnotateTestBase):
    def test_seconds_is_trailing_column_and_written_per_note(self):
        server = self.start(1)
        f0 = make_form(0, {v: "2" for v in VARIABLES})
        f0["elapsed"] = "12.5"
        self.assertEqual(self.post(server, f0)[0], 303)
        f1 = make_form(1, {v: "2" for v in VARIABLES})
        f1["elapsed"] = "abc"
        self.assertEqual(self.post(server, f1)[0], 303)  # invalid timing never blocks a save
        f2 = make_form(2, {v: "2" for v in VARIABLES})  # no elapsed field (JS disabled)
        self.assertEqual(self.post(server, f2)[0], 303)
        f3 = make_form(3, {v: "2" for v in VARIABLES})
        f3["elapsed"] = "-3"
        self.assertEqual(self.post(server, f3)[0], 303)

        path = self.ddir / "layer_b_annotations.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(header, FIELDS + ["seconds"])
        rows = self.out_rows()
        self.assertEqual(len(rows), 32)
        seconds_by_note = {}
        for r in rows:
            seconds_by_note.setdefault(r["note_id"], set()).add(r["seconds"])
        self.assertEqual(seconds_by_note[self.ids[0]], {"12.5"})
        self.assertEqual(seconds_by_note[self.ids[1]], {""})
        self.assertEqual(seconds_by_note[self.ids[2]], {""})
        self.assertEqual(seconds_by_note[self.ids[3]], {""})

    def test_validation_error_keeps_clock_running(self):
        server = self.start(1)
        bad = make_form(0, {v: "2" for v in VARIABLES})
        bad["v_sodium"] = "abc"
        bad["elapsed"] = "5.5"
        status, _, body = self.post(server, bad)
        self.assertEqual(status, 400)
        self.assertIn('id="t-prev" value="5.5"', body)
        self.assertEqual(self.out_rows(), [])  # rejected save writes nothing and records no timing
        self.assertEqual(annotate.timing_lines(server.app), [])

    def test_timing_lines_median_and_no_values(self):
        server = self.start(1)
        self.assertEqual(annotate.timing_lines(server.app), [])
        for idx, secs in enumerate(["10.0", "20.0", "40.0", "30.0"]):
            f = make_form(idx, {v: "1" for v in VARIABLES})
            f["elapsed"] = secs
            self.post(server, f)
        lines = annotate.timing_lines(server.app)
        self.assertEqual(
            lines, ["Median seconds per note (this session, n=4): 25.0 (saved in the seconds column)."]
        )
        for nid in self.ids:
            self.assertNotIn(nid, " ".join(lines))

    def test_exit_on_ctrl_c_prints_median_only(self):
        def fake_serve(srv):
            srv.app.timing = {self.ids[0]: 5.0, self.ids[1]: 9.0}
            raise KeyboardInterrupt

        buf = io.StringIO()
        args = ["--ids", str(self.ids_path), "--round", "1", "--out", "layer_b_annotations.csv"]
        with mock.patch.object(annotate.HTTPServer, "serve_forever", autospec=True, side_effect=fake_serve):
            with contextlib.redirect_stdout(buf):
                annotate.main(args, data_dir=self.ddir)
        out = buf.getvalue()
        self.assertIn("Median seconds per note (this session, n=2): 7.0", out)
        for nid in self.ids:
            self.assertNotIn(nid, out)

    def test_legacy_file_without_seconds_loads_and_keeps_seven_columns(self):
        path = self.ddir / "layer_b_annotations.csv"
        ts = "2026-10-01T00:00:00Z"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for var in VARIABLES:
                w.writerow({"note_id": self.ids[0], "variable": var, "value": "4.0", "absent": "0",
                            "uncertain": "0", "annotator_round": "1", "timestamp": ts})
        server = self.start(1)
        self.assertIn("no seconds column", self.stdout_buf.getvalue())
        status, body = self.get(server)
        self.assertEqual(status, 200)
        self.assertIn("Progress 1/20", body)
        f = make_form(1, {v: "3" for v in VARIABLES})
        f["elapsed"] = "7.0"
        self.assertEqual(self.post(server, f)[0], 303)

        with open(path, newline="", encoding="utf-8") as fh:
            self.assertEqual(next(csv.reader(fh)), FIELDS)
        rows = self.out_rows()
        self.assertEqual(len(rows), 16)
        for r in rows:
            self.assertNotIn(None, r)  # no misaligned extra cells
        store = AnswerStore(path, 1)
        self.assertFalse(store.has_seconds)
        self.assertEqual(store.latest[(self.ids[1], "sodium")]["value"], "3.0")
        self.assertIn(self.ids[0], store.done)
        self.assertIn("not saved", annotate.timing_lines(server.app)[0])
        status, body = self.get(server)
        self.assertIn("Progress 2/20", body)

    def test_agreement_reads_legacy_file(self):
        path = self.ddir / "layer_b_annotations.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for rnd in ("1", "2"):
                for nid in self.ids[:2]:
                    for var in VARIABLES:
                        w.writerow({"note_id": nid, "variable": var, "value": "", "absent": "1",
                                    "uncertain": "0", "annotator_round": rnd,
                                    "timestamp": "2026-10-01T00:00:00Z"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = agreement.main(["--file", "layer_b_annotations.csv"], data_dir=self.ddir)
        self.assertEqual(rc, 0)
        self.assertIn("Notes annotated in both rounds (all 8 variables): 2", buf.getvalue())

    def test_parse_seconds(self):
        self.assertEqual(parse_seconds("12.5"), "12.5")
        self.assertEqual(parse_seconds(" 0.0 "), "0.0")
        self.assertEqual(parse_seconds("7"), "7")
        for bad in ["", "abc", "-1", "1e3", "12.12345", "1234567", "nan", "inf", None]:
            self.assertEqual(parse_seconds(bad), "", bad)


class TestHelpers(unittest.TestCase):
    def test_round_order(self):
        ids = [f"id{i:03d}" for i in range(30)]
        self.assertEqual(build_order(ids, 1), ids)
        o2 = build_order(ids, 2)
        self.assertNotEqual(o2, ids)
        self.assertEqual(o2, build_order(ids, 2))
        self.assertEqual(sorted(o2), sorted(ids))

    def test_read_ids_dedupes_and_skips_blank(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ids.txt"
            p.write_text("a\n\n b \na\n", encoding="utf-8")
            self.assertEqual(read_ids(p), ["a", "b"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1, stream=sys.stderr).run(suite)
    if result.wasSuccessful():
        print("PASS")
        sys.exit(0)
    print("FAIL")
    sys.exit(1)
