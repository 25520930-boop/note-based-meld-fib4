"""Test bootstrap_compare_v5 tren ban sao TAM cua data_synth (khong goi Ollama, khong doc du lieu that).

Fake: model 'fake:A' tra dung 100%; 'fake:B' sai ~30% o cac o (gia tri trong note = TEMPORAL, con lai = fabrication);
'fake:A2' giong het A (kiem tra diff = 0 tuyet doi).
"""
import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import eval_v5 as E  # noqa: E402
import bootstrap_compare_v5 as BC  # noqa: E402
from meld_calculator import calculate_meld_3_0  # noqa: E402

SRC = SCRIPTS.parent / "data_synth"
SPLIT = "dev_tuning"
NBOOT = 2000
SEED = 2026
TOL = E.PRIMARY_TOL
VARS = E.ALL_VARS


def corrupt(i, j):
    """~30% o (deterministic): chi dung cho o co GT."""
    return ((i * len(VARS) + j) * 37) % 100 < 30


def build_copy(tmp):
    cohort = pd.read_csv(SRC / "mimic_cohort_500.csv", dtype={"note_id": str})
    split = pd.read_csv(SRC / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    split["dataset_split"] = split["dataset_split"].replace({"dev": SPLIT})  # eval mac dinh dung 'dev_tuning'
    split["gender"] = ["F" if k % 2 == 0 else "M" for k in range(len(split))]
    base_ids = split.loc[split["dataset_split"] == SPLIT, "note_id"].tolist()
    base_c = cohort[cohort["note_id"].isin(base_ids)]
    base_s = split[split["note_id"].isin(base_ids)]
    reps = max(1, math.ceil(60 / len(base_c)))
    cs, ss = [cohort], [split]
    for k in range(1, reps):  # nhan ban de N >= 60
        c = base_c.copy()
        c["note_id"] = c["note_id"] + f"_dup{k}"
        c["note_text"] = c["note_text"].astype(str) + " dup" + "x" * k
        s = base_s.copy()
        s["note_id"] = s["note_id"] + f"_dup{k}"
        cs.append(c)
        ss.append(s)
    cohort2 = pd.concat(cs, ignore_index=True)
    split2 = pd.concat(ss, ignore_index=True)
    cohort2.to_csv(tmp / "mimic_cohort_500.csv", index=False)
    split2.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    full = cohort2.merge(split2, on="note_id")
    dev = full[full["dataset_split"] == SPLIT].sort_values("note_id").reset_index(drop=True)
    assert len(dev) >= 60, len(dev)
    return dev


def fake_value(i, j, v, row, text, corrupt_fn):
    gt = row[v]
    if pd.isna(gt):
        return None
    if not corrupt_fn(i, j):
        return float(gt)
    ctx = E.numbers_in(E.get_contexts(text, v, "tight"))
    alts = [x for x in ctx if not E.close(x, gt, TOL)]
    return float(alts[0]) if alts else float(gt) + 1000.0


def all_preds(dev, corrupt_fn):
    """preds[i][v] cho moi note (tham chieu, khong dung ham cua bootstrap)."""
    out = []
    for i, row in dev.iterrows():
        text = str(row["note_text"])
        out.append({v: fake_value(i, VARS.index(v), v, row, text, corrupt_fn) for v in VARS})
    return out


def make_fake(dev, corrupt_fn):
    key = {"Clinical note:\n" + str(t): i for i, t in enumerate(dev["note_text"])}

    def fake(model, msgs):
        i = key[msgs[-1]["content"]]
        row = dev.iloc[i]
        text = str(row["note_text"])
        out = {v: fake_value(i, VARS.index(v), v, row, text, corrupt_fn) for v in P.VARIABLES}
        return {"message": {"content": json.dumps(out)}, "prompt_eval_count": 1000, "eval_count": 50}
    return fake


def ref_meld_fib(row, pred, score, cond):
    """Cong thuc tinh tay: MELD qua frozen calculator, FIB-4 qua cong thuc truc tiep."""
    def use(v, oracle_v):
        if cond == "oracle" or (cond == "hybrid" and v == oracle_v):
            return row[v]
        return pred[v]
    if score == "meld":
        vals = [use(v, "inr") for v in ("bilirubin", "inr", "creatinine", "sodium", "albumin")]
        if any(x is None or pd.isna(x) for x in vals):
            return math.nan
        return float(calculate_meld_3_0(*[float(x) for x in vals], is_female=int(row["gender"] == "F")))
    age = row["age_at_admission"]
    ast, alt, plt = use("ast", "platelet"), use("alt", "platelet"), use("platelet", "platelet")
    if any(x is None or pd.isna(x) for x in (age, ast, alt, plt)):
        return math.nan
    if float(alt) <= 0 or float(plt) <= 0:
        return math.nan
    return float(age) * float(ast) / (float(plt) * math.sqrt(float(alt)))


def ref_tier(s, score):
    if math.isnan(s):
        return None
    if score == "meld":
        return 0 if s <= 14 else (1 if s <= 24 else 2)
    return 0 if s < 1.30 else (1 if s <= 2.67 else 2)


def ref_family(dev, preds, score, cond):
    """Tra ve (N, MAE, ty le giu tier) cua model voi preds, tren note tinh duoc cho oracle va model."""
    errs, same = [], []
    for i, row in dev.iterrows():
        o = ref_meld_fib(row, row, score, "oracle")
        p = ref_meld_fib(row, preds[i], score, cond)
        if math.isnan(o) or math.isnan(p):
            continue
        errs.append(abs(p - o))
        same.append(ref_tier(p, score) == ref_tier(o, score))
    return len(errs), float(np.mean(errs)), float(np.mean(same))


def ref_match_temporal(dev, corrupt_fn):
    """Tinh tay bang vong lap tren E.classify (ban tham chieu cho ca match va temporal)."""
    valid = match = grounded = temporal = 0
    per_var_match = {v: [0, 0] for v in VARS}
    grounded_per_var = {v: 0 for v in VARS}
    for i, row in dev.iterrows():
        text = str(row["note_text"])
        for j, v in enumerate(VARS):
            gt = row[v]
            if pd.isna(gt):
                continue
            pred = fake_value(i, j, v, row, text, corrupt_fn)
            vals = E.numbers_in(E.get_contexts(text, v, "tight"))
            lab = E.classify(gt, pred, vals, TOL)
            valid += 1
            per_var_match[v][1] += 1
            if lab == "MATCH":
                match += 1
                per_var_match[v][0] += 1
            if E.ground_type(gt, E.get_contexts(text, v, "tight"), vals, TOL) == "GROUNDED":
                grounded += 1
                grounded_per_var[v] += 1
                if lab == "TEMPORAL_ERROR":
                    temporal += 1
    return {"valid": valid, "match": match / valid, "grounded": grounded,
            "temporal": temporal / grounded if grounded else math.nan, "temporal_n": temporal,
            "per_var": {v: a / b for v, (a, b) in per_var_match.items()},
            "grounded_per_var": grounded_per_var}


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps


def main_test():
    tmp = Path(tempfile.mkdtemp())
    try:
        dev = build_copy(tmp)
        n = len(dev)
        R.DATA_DIR = tmp
        BC.DATA_DIR = tmp
        meta = lambda m: ("0.0.test", "dg", "Q4_K_M")
        cohort = R.load_cohort(SPLIT, 0, False)
        assert len(cohort) == n, (len(cohort), n)

        never = lambda i, j: False
        R.run_model("fake:A", cohort, SPLIT, make_fake(dev, never), meta)
        R.run_model("fake:A2", cohort, SPLIT, make_fake(dev, never), meta)
        R.run_model("fake:B", cohort, SPLIT, make_fake(dev, corrupt), meta)
        models = ["fake:A", "fake:B", "fake:A2"]

        # ---- G6 ----
        try:
            BC.main(["--models", "fake:A", "fake:B", "--split", "test_heldout"])
            raise AssertionError("test_heldout khong bi chan")
        except SystemExit as e:
            assert "G6" in str(e.code), e.code
        print("G6 block: OK")

        # ---- ten model / pair ----
        assert BC.resolve("B", ["fake:A", "fake:B"]) == "fake:B"
        assert BC.default_pairs(["m1", "m2", "m3"]) == [("m1", "m2"), ("m2", "m3"), ("m1", "m3")]
        assert BC.default_pairs(["m1", "m2"]) == [("m1", "m2")]

        D = BC.prepare(models, SPLIT, 16384, False)
        W = BC.make_weights(D["n"], NBOOT, SEED)
        assert D["n"] == n and D["info"]["common_N"] == n and D["info"]["dropped_N"] == 0
        assert D["info"]["errors"] == {"fake:A": 0, "fake:B": 0, "fake:A2": 0}

        # ---- ref tay ----
        pA = all_preds(dev, never)
        pB = all_preds(dev, corrupt)
        refA = ref_match_temporal(dev, never)
        refB = ref_match_temporal(dev, corrupt)
        # hand: ty le sai = so o co GT bi corrupt / so o co GT
        hand_corrupt, hand_valid = 0, 0
        for i, row in dev.iterrows():
            for j, v in enumerate(VARS):
                if pd.isna(row[v]):
                    continue
                hand_valid += 1
                hand_corrupt += int(corrupt(i, j))
        frac = hand_corrupt / hand_valid
        assert 0.2 <= frac <= 0.4, frac  # ~30%
        hand_B_match = 1 - hand_corrupt / hand_valid
        assert refB["valid"] == hand_valid == D["V"].sum()
        assert refB["temporal_n"] > 0, "fake B khong tao TEMPORAL_ERROR nao; khong kiem tra duoc nhanh temporal"

        # ---- ghep doi A (m1) -> B (m2) ----
        res = BC.compare_pair(D, W, "fake:A", "fake:B")
        m = res["match"]
        assert close(m["est1"][-1], 1.0), m["est1"][-1]                      # A pooled = 1
        assert close(m["est2"][-1], hand_B_match), (m["est2"][-1], hand_B_match)  # B pooled = tay
        for j, v in enumerate(VARS):
            assert close(m["est2"][j], refB["per_var"][v]), (v, m["est2"][j], refB["per_var"][v])
            assert close(m["est1"][j], 1.0)
        assert close(m["diff"][-1], hand_B_match - 1.0)
        assert m["hi"][-1] < 0, ("CI B-A khong am", m["lo"][-1], m["hi"][-1])  # CI loai 0, am
        assert m["lo"][-1] <= m["diff"][-1] <= m["hi"][-1]
        assert m["hi"][-1] - m["lo"][-1] > 0
        print(f"match pooled A={m['est1'][-1]:.3f} B={m['est2'][-1]:.3f} diff={m['diff'][-1]:.3f} "
              f"CI=[{m['lo'][-1]:.3f},{m['hi'][-1]:.3f}]")

        t = res["temporal"]
        assert close(t["est1"][-1], 0.0), t["est1"][-1]
        assert close(t["est2"][-1], refB["temporal"]), (t["est2"][-1], refB["temporal"])
        assert close(t["N"][-1], refB["grounded"])

        for score in ("meld", "fib4"):
            for cond in ("pure", "hybrid"):
                nB, maeB, tierB = ref_family(dev, pB, score, cond)
                nA, maeA, tierA = ref_family(dev, pA, score, cond)
                assert nA == nB, (score, cond, nA, nB)
                mae = res[f"{score}_{cond}_mae"]
                tier = res[f"{score}_{cond}_tier"]
                assert int(mae["N"][0]) == nB, (score, cond, mae["N"][0], nB)
                assert close(mae["est1"][0], maeA) and close(mae["est2"][0], maeB, 1e-9), (score, cond)
                assert close(tier["est1"][0], tierA) and close(tier["est2"][0], tierB, 1e-9), (score, cond)
                assert close(mae["est1"][0], 0.0), (score, cond)  # A dung 100%
                assert close(tier["est1"][0], 1.0)
        assert res["meld_pure_mae"]["est2"][0] > 0  # B co sai so

        # ---- giong het: diff phai bang 0 tuyet doi, CI [0,0] ----
        same = BC.compare_pair(D, W, "fake:A", "fake:A2")
        for key in ("match", "temporal", "meld_pure_mae", "meld_hybrid_tier", "fib4_pure_mae"):
            r = same[key]
            fin = np.isfinite(r["diff"])  # NaN = khong co mau so (vd temporal cua bien khong co GT grounded)
            assert fin.any(), key
            assert np.all(r["diff"][fin] == 0.0), (key, r["diff"])
            assert np.all(r["lo"][fin] == 0.0) and np.all(r["hi"][fin] == 0.0), (key, r["lo"], r["hi"])
            assert np.array_equal(np.isnan(r["diff"]), np.isnan(r["lo"])), key
        # temporal khong xac dinh (0/0) cho bien khong co GT grounded -> NaN, khong phai 0
        t_same = same["temporal"]
        for j, v in enumerate(VARS):
            if refA["grounded_per_var"][v] == 0:
                assert np.isnan(t_same["est1"][j]) and int(t_same["N"][j]) == 0, v
            else:
                assert np.isfinite(t_same["est1"][j]), v
        print("identical models: diff = 0, CI = [0, 0]: OK")

        # ---- stdout: khong co note_id / note text ----
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            BC.main(["--models", "fake:A", "fake:B", "--B", "300", "--seed", "7"])
        out = buf.getvalue()
        assert "CI excludes 0" in out and "no multiplicity correction" in out
        for nid in dev["note_id"]:
            assert str(nid) not in out, "lo note_id trong stdout"
        for txt in dev["note_text"]:
            assert str(txt)[:40] not in out, "lo note text trong stdout"
        print("stdout: khong co note_id/note text: OK")

        print("PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main_test()
