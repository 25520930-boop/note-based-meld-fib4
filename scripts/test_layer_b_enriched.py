#!/usr/bin/env python3
"""Tests for scripts/sample_layer_b_enriched.py. New file. Synthetic data only.

Each test builds a temp copy of data_synth/ (dev notes duplicated 12x with suffixes, plus one held-out note
copy), runs FAKE models through run_v5_multimodel.run_model (fake chat sometimes returns another number near
the keyword, so TEMPORAL_ERROR occurs), then calls the enriched sampler on the temp dir. Module attributes are
set in code (no environment variables, no real data paths).

Run:
    nice -n 19 python3 scripts/test_layer_b_enriched.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import sample_layer_b_enriched as S  # noqa: E402

SYNTH = SCRIPTS.parent / "data_synth"
SPLIT = "dev"
DUP = 12
FAKE_MODELS = {"modelalpha:x1": 0.6, "modelbeta:x2": 0.3}  # model name -> probability of a temporal swap
MODEL_LIST = list(FAKE_MODELS)


def make_fixture(tmp: Path, dup: int = DUP):
    """Enlarged temp copy: dev notes x dup (suffixed), plus one held-out copy of each original held-out note."""
    c = pd.read_csv(SYNTH / "mimic_cohort_500.csv", dtype={"note_id": str})
    s = pd.read_csv(SYNTH / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    dev = c[c["note_id"].isin(s.loc[s["dataset_split"] == "dev", "note_id"])]
    ho = c[c["note_id"].isin(s.loc[s["dataset_split"] == "test_heldout", "note_id"])]
    parts = [dev.assign(note_id=dev["note_id"] + f"-{k}", note_text=dev["note_text"] + f"\n#{k}")
             for k in range(dup)]
    parts.append(ho.assign(note_id=ho["note_id"] + "-ho", note_text=ho["note_text"] + "\n#ho"))
    big = pd.concat(parts, ignore_index=True)
    big.to_csv(tmp / "mimic_cohort_500.csv", index=False)
    split = pd.DataFrame({"note_id": big["note_id"],
                          "dataset_split": ["test_heldout" if n.endswith("-ho") else "dev" for n in big["note_id"]]})
    split.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    return big


def make_chat(big, p_temp, seed):
    """Fake chat: returns the structured GT, or (with prob p_temp) another number near the keyword."""
    by_text = {t: row for t, row in zip(big["note_text"], big[E.ALL_VARS].to_dict("records"))}
    rng = random.Random(seed)

    def chat(model, msgs):
        note = msgs[-1]["content"].split("Clinical note:\n", 1)[1]
        row = by_text[note]
        out = {}
        for v in P.VARIABLES:
            g = row[v]
            if pd.isna(g):
                out[v] = None
                continue
            g = float(g)
            other = [x for x in E.numbers_in(E.get_contexts(note, v, "tight")) if abs(x - g) > 0.2]
            out[v] = other[0] if (other and rng.random() < p_temp) else g
        return {"message": {"content": json.dumps(out)}}

    return chat


def run_fake_models(tmp: Path, big, split=SPLIT):
    R.DATA_DIR = tmp
    E.DATA_DIR = tmp
    cohort = R.load_cohort(split, 0, False)
    for i, (m, p) in enumerate(FAKE_MODELS.items()):
        R.run_model(m, cohort, split, make_chat(big, p, seed=i + 1), lambda model: ("", "", ""))


def pair_flags(tmp: Path, models, split=SPLIT):
    """Independent recount with eval_v5 functions only (does not call the module under test).
    -> {(note_id, variable): {"gt_present", "labels": [..], "gtype", "any_pred"}} for the split."""
    cohort = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
    sp = pd.read_csv(tmp / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    cohort = cohort.merge(sp, on="note_id")
    cohort = cohort[cohort["dataset_split"] == split]
    preds = {}
    for m in models:
        f = tmp / f"v5_{m.replace(':', '_')}_{split}_ctx16384.csv"
        preds[m] = pd.read_csv(f, dtype={"note_id": str}).drop_duplicates("note_id", keep="last").set_index("note_id")
    out = {}
    for _, r in cohort.iterrows():
        nid = r["note_id"]
        for v in E.ALL_VARS:
            gt = r[v]
            ctxs = E.get_contexts(r["note_text"], v, "tight")
            vals = E.numbers_in(ctxs)
            labs, any_pred = [], False
            for m in models:
                pr = preds[m].loc[nid]
                err = pr["error"]
                if not pd.isna(gt) and not (not pd.isna(err) and str(err) != ""):
                    p = pr[f"{v}_pred"]
                    p = None if pd.isna(p) else float(p)
                    any_pred = any_pred or p is not None
                    labs.append(E.classify(gt, p, vals, E.PRIMARY_TOL))
            out[(nid, v)] = {"gt_present": not pd.isna(gt), "labels": labs,
                             "gtype": E.ground_type(gt, ctxs, vals, E.PRIMARY_TOL), "any_pred": any_pred}
    return out


def run_main(tmp: Path, *extra, split=SPLIT):
    buf = io.StringIO()
    argv = ["--models", *MODEL_LIST, "--split", split, *extra]
    with contextlib.redirect_stdout(buf):
        S.main(argv, data_dir=tmp)
    return buf.getvalue()


def parse_sizes(stdout: str):
    sizes = {}
    for line in stdout.splitlines():
        if line.startswith("stratum T"):
            sizes["T"] = int(line.split("size=")[1])
        elif line.startswith("stratum S"):
            sizes["S"] = int(line.split("size=")[1])
    return sizes


class EnrichedTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_ctx.cleanup)
        self.tmp = Path(self.tmp_ctx.name)
        self.big = make_fixture(self.tmp)
        run_fake_models(self.tmp, self.big)
        self.flags = pair_flags(self.tmp, MODEL_LIST)
        self.pool_t = sorted(k for k, f in self.flags.items()
                             if f["gt_present"] and "TEMPORAL_ERROR" in f["labels"])
        self.pool_s = sorted(k for k, f in self.flags.items() if f["gtype"] == "STALE" and f["any_pred"])
        self.out = self.tmp / f"layer_b_enriched_{SPLIT}.csv"


class TestPoolsAndDraw(EnrichedTestBase):
    def test_stratum_sizes_match_independent_count(self):
        self.assertGreaterEqual(len(self.pool_t), 20, "fixture must give >= 20 TEMPORAL pairs")
        self.assertGreaterEqual(len(self.pool_s), 10, "fixture must give >= 10 STALE pairs")
        stdout = run_main(self.tmp)
        sizes = parse_sizes(stdout)
        self.assertEqual(sizes, {"T": len(self.pool_t), "S": len(self.pool_s)})
        df = pd.read_csv(self.out, dtype={"note_id": str})
        self.assertEqual(list(df.columns), S.FIELDS)
        t = df[df["stratum"] == "T"]
        s = df[df["stratum"] == "S"]
        self.assertEqual(len(t), 20)
        self.assertEqual(len(s), 10)
        self.assertTrue((t["stratum_size"] == len(self.pool_t)).all())
        self.assertTrue((s["stratum_size"] == len(self.pool_s)).all())
        self.assertTrue(all(math.isclose(p, 20 / len(self.pool_t)) for p in t["inclusion_prob"]))
        self.assertTrue(all(math.isclose(p, 10 / len(self.pool_s)) for p in s["inclusion_prob"]))

    def test_drawn_pairs_belong_to_their_stratum(self):
        run_main(self.tmp)
        df = pd.read_csv(self.out, dtype={"note_id": str})
        for nid, var, st in zip(df["note_id"], df["variable"], df["stratum"]):
            f = self.flags[(nid, var)]
            if st == "T":
                self.assertTrue(f["gt_present"] and "TEMPORAL_ERROR" in f["labels"])
            else:
                self.assertEqual(f["gtype"], "STALE")
                self.assertTrue(f["any_pred"])
        self.assertEqual(df.duplicated(["note_id", "variable"]).sum(), 0)

    def test_reproducible_with_seed(self):
        run_main(self.tmp)
        first = self.out.read_bytes()
        self.out.unlink()
        run_main(self.tmp)
        self.assertEqual(hashlib.sha256(first).hexdigest(), hashlib.sha256(self.out.read_bytes()).hexdigest())
        # direct function check: same seed -> same draw, different seed -> different draw
        a = S.draw(self.pool_t, self.pool_s, 20, 10, seed=7)
        b = S.draw(self.pool_t, self.pool_s, 20, 10, seed=7)
        c = S.draw(self.pool_t, self.pool_s, 20, 10, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_exclusion_of_layer_b_ids(self):
        excl_notes = sorted({k[0] for k in self.pool_t})[:3]
        ids = self.tmp / "layer_b_ids_test.txt"
        ids.write_text("\n".join(excl_notes) + "\n", encoding="utf-8")
        stdout_plain = run_main(self.tmp)
        plain = parse_sizes(stdout_plain)
        self.out.unlink()
        stdout_excl = run_main(self.tmp, "--exclude-ids", str(ids))
        excl = parse_sizes(stdout_excl)
        removed_t = sum(1 for k in self.pool_t if k[0] in set(excl_notes))
        removed_s = sum(1 for k in self.pool_s if k[0] in set(excl_notes))
        self.assertGreater(removed_t, 0)
        self.assertEqual(excl["T"], plain["T"] - removed_t)
        self.assertEqual(excl["S"], plain["S"] - removed_s)
        df = pd.read_csv(self.out, dtype={"note_id": str})
        self.assertFalse(set(df["note_id"]) & set(excl_notes))
        self.assertIn(f"excluded note_ids in split (from --exclude-ids)={len(excl_notes)}", stdout_excl)

    def test_refuses_to_overwrite(self):
        run_main(self.tmp)
        before = hashlib.sha256(self.out.read_bytes()).hexdigest()
        with self.assertRaises(SystemExit):
            run_main(self.tmp)
        self.assertEqual(before, hashlib.sha256(self.out.read_bytes()).hexdigest())

    def test_g6_block_for_heldout(self):
        with self.assertRaises(SystemExit) as cm:
            run_main(self.tmp, split="test_heldout")
        self.assertIn("G6", str(cm.exception))
        self.assertFalse((self.tmp / "layer_b_enriched_test_heldout.csv").exists())

    def test_stdout_has_no_note_ids(self):
        stdout = run_main(self.tmp)
        for nid in list(self.big["note_id"])[:50]:
            self.assertNotIn(nid, stdout)
        self.assertNotIn("\n#", stdout)

    def test_draw_rejects_bad_n(self):
        with self.assertRaises(ValueError):
            S.draw(self.pool_t, self.pool_s, len(self.pool_t) + 1, 1)
        with self.assertRaises(ValueError):
            S.draw(self.pool_t, self.pool_s, 0, 1)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print("PASS")
    else:
        sys.exit(1)
