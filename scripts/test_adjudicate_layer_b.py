#!/usr/bin/env python3
"""Tests for scripts/adjudicate_layer_b.py and scripts/layer_b_adjudication_summary.py. New file. Synthetic only.

No browser: the server runs on 127.0.0.1 in a thread; requests go through http.client (no redirects followed).
Fixture (temp copy of data_synth, fake models via run_v5_multimodel.run_model, enriched sample) is imported
from scripts/test_layer_b_enriched.py.

Run:
    nice -n 19 python3 scripts/test_adjudicate_layer_b.py
"""
from __future__ import annotations

import contextlib
import csv
import http.client
import io
import math
import sys
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402
import adjudicate_layer_b as ADJ  # noqa: E402
import layer_b_adjudication_summary as SUM  # noqa: E402
import layer_b_ppv_cluster_bootstrap as BS  # noqa: E402
import numpy as np  # noqa: E402
import test_layer_b_enriched as TE  # noqa: E402  (fixture helpers; its main block does not run on import)

SPLIT = TE.SPLIT
MODELS = TE.MODEL_LIST


def wilson_hand(k, n, z=1.96):
    """Independent Wilson score interval (test-side formula)."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


class AdjBase(unittest.TestCase):
    def clean_pair_index(self):
        """First pair whose GT value is not also a predicted value and not in the note text."""
        for i, (nid, var) in enumerate(self.pairs):
            gt_repr = repr(float(self.gt_of.loc[nid, var]))
            preds = [repr(v) for v in self.distinct_preds(nid, var)]
            if gt_repr not in preds and gt_repr not in self.gt_of.loc[nid, "note_text"]:
                return i
        return None

    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_ctx.cleanup)
        self.tmp = Path(self.tmp_ctx.name)
        self.big = TE.make_fixture(self.tmp)
        TE.run_fake_models(self.tmp, self.big)
        self.flags = TE.pair_flags(self.tmp, MODELS)
        TE.run_main(self.tmp)  # writes layer_b_enriched_dev.csv
        self.enr_path = self.tmp / f"layer_b_enriched_{SPLIT}.csv"
        enr = pd.read_csv(self.enr_path, dtype={"note_id": str, "variable": str, "stratum": str})
        self.enr = enr
        self.pairs = sorted(set(zip(enr["note_id"], enr["variable"])))
        self.stratum_of = {(a, b): s for a, b, s in zip(enr["note_id"], enr["variable"], enr["stratum"])}
        self.results = {m: pd.read_csv(self.tmp / f"v5_{m.replace(':', '_')}_{SPLIT}_ctx16384.csv",
                                       dtype={"note_id": str}).drop_duplicates("note_id", keep="last")
                        .set_index("note_id") for m in MODELS}
        self.gt_of = self.big.set_index("note_id")
        self.server = None

    def start(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            server = ADJ.main(["--models", *MODELS, "--split", SPLIT], data_dir=self.tmp, block=False)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def _stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.addCleanup(_stop)
        self.server = server
        self.stdout = buf.getvalue()
        return server

    def port(self):
        return self.server.server_address[1]

    def req(self, method, path, form=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port(), timeout=10)
        body = urllib.parse.urlencode(form) if form is not None else None
        headers = {"Content-Type": "application/x-www-form-urlencoded"} if form is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        status, loc, data = resp.status, resp.getheader("Location"), resp.read().decode("utf-8")
        conn.close()
        return status, loc, data

    def distinct_preds(self, nid, var):
        vals = set()
        for m in MODELS:
            row = self.results[m].loc[nid]
            err = row["error"]
            if not pd.isna(err) and str(err) != "":
                continue
            if not pd.isna(row[f"{var}_pred"]):
                vals.add(float(row[f"{var}_pred"]))
        return sorted(vals)

    def adj_rows(self):
        p = self.tmp / ADJ.ADJ_FILE
        if not p.exists():
            return []
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def stage1_form(self, idx, src_choice="latest", flags=()):
        nid, var = self.pairs[idx]
        form = {"idx": str(idx)}
        for k in range(len(self.distinct_preds(nid, var))):
            form[f"src_{k}"] = src_choice(k) if callable(src_choice) else src_choice
        for f in flags:
            form[f"flag_{f}"] = "on"
        return form

    def complete_pair(self, idx, src_choice="latest", gt="no", flags=()):
        s1 = self.req("POST", "/stage1", self.stage1_form(idx, src_choice, flags))
        s2 = self.req("POST", "/stage2", {"idx": str(idx), "gt_choice": gt})
        return s1, s2


def strip_note(body: str) -> str:
    """Page text without the note JSON block (the only place note text appears)."""
    a = body.find('<script type="application/json" id="note-data">')
    b = body.find("</script>", a)
    return body[:a] + body[b + len("</script>"):] if a >= 0 else body


class TestBlindAndPage(AdjBase):
    def test_gt_not_shown_and_no_model_names_on_stage1(self):
        self.start()
        target = self.clean_pair_index()
        self.assertIsNotNone(target, "fixture needs a pair whose GT value is not shown elsewhere")
        nid, var = self.pairs[target]
        for url in (f"/?i={target}", f"/?i={target}&stage=1", f"/?i={target}&stage=2"):
            status, _, body = self.req("GET", url)
            self.assertEqual(status, 200)
            self.assertNotIn("Is this structured value", body, url)  # step 2 hidden before step 1 is saved
            self.assertNotIn(repr(float(self.gt_of.loc[nid, var])), strip_note(body), url)
            for m in MODELS:
                self.assertNotIn(m, body)
                self.assertNotIn(m.split(":")[0], body)
            self.assertNotIn("http://", body)
            self.assertNotIn("https://", body)
        status, _, body = self.req("GET", f"/?i={target}")
        for v in self.distinct_preds(nid, var):
            self.assertIn(repr(v), body)
        self.assertIn('name="src_0"', body)

    def test_stdout_is_url_and_counts_only(self):
        self.start()
        self.assertIn("http://127.0.0.1:", self.stdout)
        for nid, _ in self.pairs[:20]:
            self.assertNotIn(nid, self.stdout)

    def test_stage1_keyboard_aids_only_where_applicable(self):
        self.start()
        status, _, body = self.req("GET", "/?i=0")
        self.assertEqual(status, 200)
        self.assertIn("Ctrl/Cmd+Enter: save this step.", body)
        self.assertIn("form.form button.primary", body)  # Ctrl/Cmd+Enter clicks the step's primary button
        self.assertNotIn('type="number"', body)  # no value fields here, so no click-to-fill or Alt+A/U
        self.assertNotIn("KeyA", body)
        self.assertNotIn("innerHTML", body)

    def test_g6_block(self):
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                ADJ.main(["--models", *MODELS, "--split", "test_heldout"], data_dir=self.tmp, block=False)
        self.assertIn("G6", str(cm.exception))


class TestSaveValidateResume(AdjBase):
    def test_stage1_validation_rejects_without_writing(self):
        self.start()
        status, _, body = self.req("POST", "/stage1", {"idx": "0"})
        self.assertEqual(status, 400)
        self.assertIn("Not saved", body)
        bad = self.stage1_form(0)
        bad["src_0"] = "not_a_code"
        status, _, body = self.req("POST", "/stage1", bad)
        self.assertEqual(status, 400)
        self.assertEqual(self.adj_rows(), [])

    def test_stage1_then_reveal_then_stage2_then_locked(self):
        self.start()
        nid, var = self.pairs[0]
        k = len(self.distinct_preds(nid, var))
        status, loc, _ = self.req("POST", "/stage1", self.stage1_form(0, "latest", flags=["unit_or_format"]))
        self.assertEqual(status, 303)
        self.assertEqual(loc, "/?i=0&stage=2")
        rows = self.adj_rows()
        self.assertEqual(len(rows), k)
        self.assertTrue(all(r["source_choice"] == "latest" and r["gt_in_note_choice"] == "" for r in rows))
        self.assertTrue(all(r["flags"] == "unit_or_format" for r in rows))
        self.assertEqual(set(r["pred_value"] for r in rows), {repr(v) for v in self.distinct_preds(nid, var)})
        # step 2 now shows the GT value, also on the default URL (resume goes to step 2)
        gt_repr = repr(float(self.gt_of.loc[nid, var]))
        status, _, body = self.req("GET", "/?i=0")
        self.assertIn("Is this structured value", body)
        self.assertIn(gt_repr, body)
        # wrong stage-2 value rejected, no write
        status, _, _ = self.req("POST", "/stage2", {"idx": "0", "gt_choice": "maybe"})
        self.assertEqual(status, 400)
        self.assertEqual(len(self.adj_rows()), k)
        status, loc, _ = self.req("POST", "/stage2", {"idx": "0", "gt_choice": "yes_earlier"})
        self.assertEqual((status, loc), (303, "/?i=1"))
        rows = self.adj_rows()
        self.assertEqual(len(rows), 2 * k)
        self.assertTrue(all(r["gt_in_note_choice"] == "yes_earlier" for r in rows[k:]))
        # locks: stage 1 and stage 2 cannot be re-saved; step 1 page is read-only and has no GT
        status, _, _ = self.req("POST", "/stage1", self.stage1_form(0, "earlier"))
        self.assertEqual(status, 409)
        status, _, _ = self.req("POST", "/stage2", {"idx": "0", "gt_choice": "no"})
        self.assertEqual(status, 409)
        status, _, body = self.req("GET", "/?i=0&stage=1")
        self.assertIn("saved, locked", body)
        self.assertNotIn('name="src_0"', body)
        self.assertEqual(len(self.adj_rows()), 2 * k)

    def test_stage2_requires_stage1(self):
        self.start()
        idx = self.clean_pair_index()
        self.assertIsNotNone(idx)
        status, _, _ = self.req("POST", "/stage2", {"idx": str(idx), "gt_choice": "no"})
        self.assertEqual(status, 409)
        status, _, body = self.req("GET", f"/?i={idx}&stage=2")
        self.assertIn("Step 1 of 2", body)  # falls back to step 1 (GT not shown)
        nid, var = self.pairs[idx]
        self.assertNotIn(repr(float(self.gt_of.loc[nid, var])), strip_note(body))
        self.assertEqual(self.adj_rows(), [])

    def test_resume_after_restart(self):
        server = self.start()
        self.complete_pair(0, "latest", "no")
        self.complete_pair(1, "other_unclear", "yes_latest")
        before = (self.tmp / ADJ.ADJ_FILE).read_bytes()
        server.shutdown()
        server.server_close()
        self.start()
        self.assertIn(f"Completed: 2/{len(self.pairs)}", self.stdout)
        status, _, body = self.req("GET", "/")
        self.assertIn(f"Pair 3 of {len(self.pairs)}", body)
        self.assertEqual(before, (self.tmp / ADJ.ADJ_FILE).read_bytes())  # startup writes nothing

    def test_done_page_after_all_pairs(self):
        self.start()
        for i in range(len(self.pairs)):
            self.complete_pair(i, "latest", "no")
        status, _, body = self.req("GET", "/")
        self.assertIn(f"All {len(self.pairs)} pairs have both steps saved", body)


class TestSummary(AdjBase):
    def complete_all(self, rule):
        """rule(i, nid, var, distinct_values) -> (src per value list, gt choice)."""
        self.start()
        for i, (nid, var) in enumerate(self.pairs):
            vals = self.distinct_preds(nid, var)
            srcs, gt = rule(i, nid, var, vals)
            self.complete_pair(i, lambda k, s=srcs: s[k], gt)

    def hand_ppv(self, pairs_subset):
        """Hand computation (test side): labels from the automatic TEMPORAL_ERROR, y from the rule
        'earlier' for the smallest distinct predicted value, else 'latest'."""
        per, pooled = {}, [0, 0]
        for nid, var in pairs_subset:
            vals = self.distinct_preds(nid, var)
            for m in MODELS:
                row = self.results[m].loc[nid]
                err = row["error"]
                if not pd.isna(err) and str(err) != "":
                    continue
                if pd.isna(row[f"{var}_pred"]):
                    continue
                gt = self.gt_of.loc[nid, var]
                ctxs = E.get_contexts(self.gt_of.loc[nid, "note_text"], var, "tight")
                vv = E.numbers_in(ctxs)
                if E.classify(gt, float(row[f"{var}_pred"]), vv, E.PRIMARY_TOL) != "TEMPORAL_ERROR":
                    continue
                y = 1 if float(row[f"{var}_pred"]) == min(vals) else 0
                per.setdefault(var, [0, 0])
                per[var][0] += 1
                per[var][1] += y
                pooled[0] += 1
                pooled[1] += y
        return per, pooled

    def test_ppv_equals_hand_computed_value(self):
        def rule(i, nid, var, vals):
            return ["earlier" if j == 0 else "latest" for j in range(len(vals))], "yes_latest"

        self.complete_all(rule)
        t_pairs = [(a, b) for (a, b) in self.pairs if self.stratum_of[(a, b)] == "T"]
        per_hand, pooled_hand = self.hand_ppv(t_pairs)
        self.assertGreater(pooled_hand[0], 0)
        SUM.bind(self.tmp)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = SUM.main(["--models", *MODELS, "--split", SPLIT], data_dir=self.tmp)
        out = buf.getvalue()
        self.assertIn("POOLED", out)
        self.assertEqual(res["pooled"]["labels"], pooled_hand[0])
        self.assertEqual(res["pooled"]["earlier"], pooled_hand[1])
        self.assertAlmostEqual(res["pooled"]["ppv"], pooled_hand[1] / pooled_hand[0], places=12)
        lo, hi = wilson_hand(pooled_hand[1], pooled_hand[0])
        self.assertAlmostEqual(res["pooled"]["lo"], lo, places=9)
        self.assertAlmostEqual(res["pooled"]["hi"], hi, places=9)
        for var, (n, k) in per_hand.items():
            self.assertEqual(res["per_var"][var]["labels"], n)
            self.assertEqual(res["per_var"][var]["earlier"], k)
            self.assertAlmostEqual(res["per_var"][var]["ppv"], k / n, places=12)
        self.assertEqual(res["completed_pairs"], len(t_pairs))
        self.assertEqual(res["pending_pairs"], 0)

    def hand_ppv_per_model(self, pairs_subset):
        """Hand computation per model (test side): same rule as hand_ppv. -> {model: [labels, earlier]}."""
        out = {m: [0, 0] for m in MODELS}
        for nid, var in pairs_subset:
            vals = self.distinct_preds(nid, var)
            for m in MODELS:
                row = self.results[m].loc[nid]
                err = row["error"]
                if (not pd.isna(err) and str(err) != "") or pd.isna(row[f"{var}_pred"]):
                    continue
                gt = self.gt_of.loc[nid, var]
                vv = E.numbers_in(E.get_contexts(self.gt_of.loc[nid, "note_text"], var, "tight"))
                if E.classify(gt, float(row[f"{var}_pred"]), vv, E.PRIMARY_TOL) != "TEMPORAL_ERROR":
                    continue
                out[m][0] += 1
                out[m][1] += 1 if float(row[f"{var}_pred"]) == min(vals) else 0
        return out

    def test_ppv_by_model_and_excluding_one_model(self):
        def rule(i, nid, var, vals):
            return ["earlier" if j == 0 else "latest" for j in range(len(vals))], "yes_latest"

        self.complete_all(rule)
        t_pairs = [(a, b) for (a, b) in self.pairs if self.stratum_of[(a, b)] == "T"]
        hand = self.hand_ppv_per_model(t_pairs)
        self.assertGreater(sum(v[0] for v in hand.values()), 0)
        saved = SUM.EXCL_MODEL
        SUM.EXCL_MODEL = MODELS[0]          # tam coi model dau la 'model bi bo' de kiem logic gop bo mot model
        try:
            SUM.bind(self.tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = SUM.main(["--models", *MODELS, "--split", SPLIT], data_dir=self.tmp)
        finally:
            SUM.EXCL_MODEL = saved
        out = buf.getvalue()
        self.assertIn("PPV by model", out)
        for m in MODELS:
            n, k = hand[m]
            self.assertEqual(res["per_model"][m]["labels"], n, m)
            self.assertEqual(res["per_model"][m]["earlier"], k, m)
            if n:
                self.assertAlmostEqual(res["per_model"][m]["ppv"], k / n, places=12)
            self.assertIn(m, out)
        self.assertEqual(sum(r["labels"] for r in res["per_model"].values()), res["pooled"]["labels"])
        rest = [m for m in MODELS if m != MODELS[0]]
        self.assertEqual(res["pooled_excl_1_7b"]["labels"], sum(hand[m][0] for m in rest))
        self.assertEqual(res["pooled_excl_1_7b"]["earlier"], sum(hand[m][1] for m in rest))
        self.assertIn("excl " + MODELS[0], out)
        # khi 'model bi bo' khong nam trong --models thi khong co dong gop bo
        SUM.bind(self.tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            res2 = SUM.main(["--models", *MODELS, "--split", SPLIT], data_dir=self.tmp)
        self.assertIsNone(res2["pooled_excl_1_7b"])

    def test_pending_pairs_are_not_used(self):
        def rule(i, nid, var, vals):
            return ["earlier" if j == 0 else "not_found" for j in range(len(vals))], "no"

        self.start()
        done = self.pairs[:5]
        for i in range(5):
            nid, var = self.pairs[i]
            vals = self.distinct_preds(nid, var)
            srcs, gt = rule(i, nid, var, vals)
            self.complete_pair(i, lambda k, s=srcs: s[k], gt)
        t_all = [(a, b) for (a, b) in self.pairs if self.stratum_of[(a, b)] == "T"]
        t_done = [p for p in done if self.stratum_of[p] == "T"]
        per_hand, pooled_hand = self.hand_ppv(t_done)
        SUM.bind(self.tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            res = SUM.main(["--models", *MODELS, "--split", SPLIT], data_dir=self.tmp)
        self.assertEqual(res["pending_pairs"], len(t_all) - len(t_done))
        self.assertEqual(res["completed_pairs"], len(t_done))
        self.assertEqual(res["pooled"]["labels"], pooled_hand[0])
        self.assertEqual(res["pooled"]["earlier"], pooled_hand[1])

    def test_ht_ratio_toy_numbers(self):
        r = SUM.ht_ratio([(2.0, 1), (2.0, 0), (1.0, 1)])
        self.assertAlmostEqual(r["ppv"], 3 / 5, places=12)
        self.assertAlmostEqual(r["n_eff"], 25 / 9, places=12)
        r2 = SUM.ht_ratio([(1.0, 1), (1.0, 1), (1.0, 1), (1.0, 0), (1.0, 0)])
        self.assertAlmostEqual(r2["ppv"], 0.6, places=12)
        self.assertAlmostEqual(r2["lo"], 0.2307, places=4)
        self.assertAlmostEqual(r2["hi"], 0.8824, places=4)


class TestCorrections(AdjBase):
    def correct(self, pair_no, val, new, reason="selected wrong option by mistake", field="source_choice"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ADJ.main(["--models", *MODELS, "--split", SPLIT, "--correct", "--pair", str(pair_no),
                      "--pred-value", repr(val), "--field", field, "--new", new, "--reason", reason],
                     data_dir=self.tmp, block=False)
        return buf.getvalue()

    def temporal_pair(self):
        """(0-based index, predicted value) of a stratum-T pair with a TEMPORAL_ERROR label for that value."""
        for i, (nid, var) in enumerate(self.pairs):
            if self.stratum_of[(nid, var)] != "T":
                continue
            for m in MODELS:
                row = self.results[m].loc[nid]
                err = row["error"]
                if (not pd.isna(err) and str(err) != "") or pd.isna(row[f"{var}_pred"]):
                    continue
                vv = E.numbers_in(E.get_contexts(self.gt_of.loc[nid, "note_text"], var, "tight"))
                if E.classify(self.gt_of.loc[nid, var], float(row[f"{var}_pred"]), vv, E.PRIMARY_TOL) == "TEMPORAL_ERROR":
                    return i, float(row[f"{var}_pred"])
        self.fail("no TEMPORAL_ERROR pair in fixture")

    def summary(self, *extra):
        SUM.bind(self.tmp)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = SUM.main(["--models", *MODELS, "--split", SPLIT, *extra], data_dir=self.tmp)
        return res, buf.getvalue()

    def test_correction_is_traceable_original_untouched_and_summary_uses_it(self):
        self.start()
        for i, (nid, var) in enumerate(self.pairs):
            self.complete_pair(i, "not_found", "no")
        orig_bytes = (self.tmp / ADJ.ADJ_FILE).read_bytes()
        i, val = self.temporal_pair()
        res0, out0 = self.summary()
        self.assertEqual(res0["pooled"]["earlier"], 0)
        self.assertIn("rows=0", out0)
        out = self.correct(i + 1, val, "earlier")
        self.assertIn("not_found -> earlier", out)
        self.assertNotIn(self.pairs[i][0], out)  # no note_id in stdout
        # original file byte-identical; correction row has old/new/reason/timestamp
        self.assertEqual((self.tmp / ADJ.ADJ_FILE).read_bytes(), orig_bytes)
        with open(self.tmp / ADJ.CORR_FILE, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["old_value"], r["new_value"], r["field"], r["pair_index"]), ("not_found", "earlier", "source_choice", str(i + 1)))
        self.assertEqual((r["note_id"], r["variable"]), self.pairs[i])
        self.assertTrue(r["reason"] and r["timestamp"])
        # summary: corrected is the primary analysis, reports the count, shows the uncorrected figure
        res1, out1 = self.summary()
        self.assertGreaterEqual(res1["pooled"]["earlier"], 1)
        self.assertEqual(res1["corrections"], {"rows_applied": 1, "rows_skipped": 0, "pairs_corrected": 1})
        self.assertIn("pairs corrected=1", out1)
        self.assertIn("ORIGINAL (uncorrected) pooled", out1)
        res2, out2 = self.summary("--no-corrections")
        self.assertEqual(res2["pooled"]["earlier"], 0)
        self.assertIn("NOT applied", out2)
        # a second correction chains from the current (corrected) value
        out = self.correct(i + 1, val, "latest", reason="changed my mind after rereading")
        self.assertIn("earlier -> latest", out)
        res3, _ = self.summary()
        self.assertEqual(res3["corrections"]["rows_applied"], 2)
        self.assertEqual(res3["pooled"]["earlier"], 0)

    def test_corrections_refused(self):
        self.start()
        for i, (nid, var) in enumerate(self.pairs):
            self.complete_pair(i, "not_found", "no")
        i, val = self.temporal_pair()
        for kwargs in (
            dict(pair_no=i + 1, val=val, new="not_found"),            # no change
            dict(pair_no=i + 1, val=val, new="bogus"),                # invalid code
            dict(pair_no=i + 1, val=val, new="earlier", reason=" "),  # no reason
            dict(pair_no=0, val=val, new="earlier"),                  # pair out of range
            dict(pair_no=len(self.pairs) + 1, val=val, new="earlier"),
            dict(pair_no=i + 1, val=123456.789, new="earlier"),       # value not shown for the pair
        ):
            with self.assertRaises(SystemExit):
                self.correct(**kwargs)
        self.assertFalse((self.tmp / ADJ.CORR_FILE).exists())
        # stage-2 field can be corrected too, and the old value must exist
        out = self.correct(i + 1, val, "yes_latest", field="gt_in_note_choice")
        self.assertIn("no -> yes_latest", out)

    def test_stale_old_value_rows_are_skipped_not_applied(self):
        self.start()
        for i, (nid, var) in enumerate(self.pairs):
            self.complete_pair(i, "not_found", "no")
        i, val = self.temporal_pair()
        self.correct(i + 1, val, "earlier")
        with open(self.tmp / ADJ.CORR_FILE, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["old_value"] = "latest"  # tamper: old value no longer matches
        with open(self.tmp / ADJ.CORR_FILE, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=ADJ.CORR_FIELDS)
            w.writeheader()
            w.writerows(rows)
        res, out = self.summary()
        self.assertEqual(res["corrections"], {"rows_applied": 0, "rows_skipped": 1, "pairs_corrected": 0})
        self.assertEqual(res["pooled"]["earlier"], 0)


class TestClusterBootstrap(TestSummary):
    """Inherits the fixture/helpers of TestSummary (its own tests are re-run harmlessly)."""

    def test_toy_matches_independent_computation(self):
        recs = [{"w": 1.0, "items": [("a", 1), ("b", 1)]}, {"w": 1.0, "items": [("a", 0)]},
                {"w": 1.0, "items": [("b", 0), ("a", 1), ("a", 0)]}, {"w": 1.0, "items": [("b", 1)]}]
        r = BS.cluster_bootstrap(recs, lambda m: True, B=500, seed=7)
        self.assertAlmostEqual(r["point"], 4 / 7, places=12)
        self.assertEqual((r["labels"], r["pairs_with_labels"]), (7, 4))
        # independent re-implementation, same documented RNG convention
        idx = np.random.default_rng(7).integers(0, 4, size=(500, 4))
        ys = [[1, 1], [0], [0, 1, 0], [1]]
        vals = []
        for row in idx:
            labs = [y for i in row for y in ys[i]]
            vals.append(sum(labs) / len(labs))
        self.assertAlmostEqual(r["lo"], float(np.percentile(vals, 2.5)), places=12)
        self.assertAlmostEqual(r["hi"], float(np.percentile(vals, 97.5)), places=12)
        # deterministic, and different seed gives a (generally) different interval
        self.assertEqual(r, BS.cluster_bootstrap(recs, lambda m: True, B=500, seed=7))
        # model restriction; resamples with no label are dropped and counted
        rb = BS.cluster_bootstrap(recs, lambda m: m == "b", B=500, seed=7)
        self.assertAlmostEqual(rb["point"], 2 / 3, places=12)
        self.assertEqual(rb["pairs_with_labels"], 3)
        self.assertGreaterEqual(rb["dropped"], 0)
        # all y = 1 -> degenerate CI
        r1 = BS.cluster_bootstrap([{"w": 1.0, "items": [("a", 1)]}] * 5, lambda m: True, B=200, seed=1)
        self.assertEqual((r1["point"], r1["lo"], r1["hi"]), (1.0, 1.0, 1.0))
        # no label at all
        r0 = BS.cluster_bootstrap(recs, lambda m: m == "zzz", B=50, seed=1)
        self.assertTrue(math.isnan(r0["point"]))
        # unequal weights: ratio of weighted sums
        rw = BS.cluster_bootstrap([{"w": 3.0, "items": [("a", 1)]}, {"w": 1.0, "items": [("a", 0)]}], lambda m: True, B=10, seed=1)
        self.assertAlmostEqual(rw["point"], 0.75, places=12)

    def test_latest_share_secondary_statistic(self):
        recs = [{"w": 1.0, "items": [("a", 0), ("b", 0)], "items_latest": [("a", 1), ("b", 0)]},
                {"w": 1.0, "items": [("a", 1)], "items_latest": [("a", 0)]},
                {"w": 1.0, "items": [("b", 0), ("a", 0)], "items_latest": [("b", 1), ("a", 1)]}]
        r = BS.cluster_bootstrap(recs, lambda m: True, B=200, seed=2, field="items_latest")
        self.assertAlmostEqual(r["point"], 3 / 5, places=12)
        self.assertEqual((r["labels"], r["pairs_with_labels"]), (5, 3))
        idx = np.random.default_rng(2).integers(0, 3, size=(200, 3))
        ys = [[1, 0], [0], [1, 1]]
        vals = [sum(y for i in row for y in ys[i]) / sum(len(ys[i]) for i in row) for row in idx]
        self.assertAlmostEqual(r["lo"], float(np.percentile(vals, 2.5)), places=12)
        # default field is unchanged
        r0 = BS.cluster_bootstrap(recs, lambda m: True, B=200, seed=2)
        self.assertAlmostEqual(r0["point"], 1 / 5, places=12)

    def test_point_estimates_equal_summary_and_output_is_aggregate_only(self):
        def rule(i, nid, var, vals):
            return ["earlier" if (i + j) % 2 == 0 else "latest" for j in range(len(vals))], "yes_latest"

        self.complete_all(rule)
        res, _ = TestCorrections.summary(self)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            records = BS.main(["--models", *MODELS, "--split", SPLIT, "--B", "300"], data_dir=self.tmp)
        out = buf.getvalue()
        keep_all = BS.cluster_bootstrap(records, lambda m: True, B=300, seed=BS.SEED_DEFAULT)
        self.assertAlmostEqual(keep_all["point"], res["pooled"]["ppv"], places=12)
        self.assertEqual(keep_all["labels"], res["pooled"]["labels"])
        for m in MODELS:
            r = BS.cluster_bootstrap(records, lambda x, m=m: x == m, B=300, seed=BS.SEED_DEFAULT)
            if res["per_model"][m]["labels"]:
                self.assertAlmostEqual(r["point"], res["per_model"][m]["ppv"], places=12)
                self.assertEqual(r["labels"], res["per_model"][m]["labels"])
        ex = BS.cluster_bootstrap(records, lambda m: m != BS.EXCL_MODEL, B=300, seed=BS.SEED_DEFAULT)
        if res["pooled_excl_1_7b"] is not None and res["pooled_excl_1_7b"]["labels"]:
            self.assertAlmostEqual(ex["point"], res["pooled_excl_1_7b"]["ppv"], places=12)
        self.assertIn("pooled (all)", out)
        self.assertIn("SECONDARY", out)
        n_latest = sum(y for r_ in records for _, y in r_["items_latest"])
        self.assertEqual(n_latest, res["sources"].get("latest", 0))
        self.assertIn("B=300, seed=", out)
        for nid, _ in self.pairs:
            self.assertNotIn(nid, out)
        # the corrections file is honoured (a corrected label changes the point estimate)
        i, val = TestCorrections.temporal_pair(self)
        orig = keep_all["point"]
        cur = None
        for rr in self.adj_rows():
            if (rr["note_id"], rr["variable"]) == self.pairs[i] and rr["source_choice"]:
                cur = rr["source_choice"]
        new = "latest" if cur == "earlier" else "earlier"
        TestCorrections.correct(self, i + 1, val, new)
        recs2, _ = BS.pair_records(SPLIT, MODELS)
        self.assertNotEqual(BS.cluster_bootstrap(recs2, lambda m: True, B=50, seed=1)["point"], orig)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print("PASS")
    else:
        sys.exit(1)
