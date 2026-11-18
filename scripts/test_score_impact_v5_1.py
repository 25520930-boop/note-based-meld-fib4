"""Test score_impact_v5_1 tren BAN SAO synthetic (temp). Khong goi Ollama, khong doc du lieu that.

Ban sao: 8 note dev synthetic nhan len 48 (ten/van ban co hau to), bilirubin doi de tier da dang,
them cot gender F/M vao file split. Model gia (fake chat) qua run_v5_multimodel.run_model.
"""
import contextlib
import io
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import score_impact_v5 as S  # noqa: E402
import score_impact_v5_1 as T  # noqa: E402
from meld_calculator import calculate_meld_3_0  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data_synth"  # chi du lieu synthetic
SPLIT = "dev_tuning"
NUM_CTX = 16384
B = 200
BIL = [0.8, 1.5, 3.0, 6.0, 12.0, 25.0, 40.0]
MARK = re.compile(r"QQMARK-(\d{4})-QQ")
META = lambda m: ("0.0-test", "dg", "Q4_K_M")  # noqa: E731

# Model gia. i = chi so note (0..47) nhung qua marker trong van ban; o = gia tri GT.
MODELS = {
    "m_perfect": lambda i, o: o,
    "m_bili2": lambda i, o: {**o, "bilirubin": 2 * o["bilirubin"]},
    "m_nullpt": lambda i, o: ({**o, "platelet": None} if i % 3 == 0 else o),     # 16/48 null PLT
    "m_nullinr": lambda i, o: ({**o, "inr": None} if i % 4 == 1 else o),         # 12/48 null INR
    "m_ast2": lambda i, o: {**o, "ast": 2 * o["ast"]},                           # FIB-4 x2 -> log ratio ln2
}


def build_copy(tmp):
    coh = pd.read_csv(SRC / "mimic_cohort_500.csv", dtype={"note_id": str})
    spl = pd.read_csv(SRC / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    dev_ids = spl.loc[spl["dataset_split"] == "dev", "note_id"].tolist()
    held_ids = spl.loc[spl["dataset_split"] == "test_heldout", "note_id"].tolist()
    base = coh[coh["note_id"].isin(dev_ids)].sort_values("note_id").reset_index(drop=True)
    assert len(base) == 8, len(base)
    copies = 6
    dev = base.iloc[np.tile(np.arange(len(base)), copies)].reset_index(drop=True)
    copy_no = np.repeat(np.arange(copies), len(base))
    dev["note_id"] = [nid if k == 0 else f"{nid}_dup{k}" for nid, k in zip(dev["note_id"], copy_no)]
    dev["note_text"] = [f"{t} QQMARK-{i:04d}-QQ" for i, t in enumerate(dev["note_text"])]
    dev["bilirubin"] = [BIL[i % len(BIL)] for i in range(len(dev))]
    held = coh[coh["note_id"].isin(held_ids)].reset_index(drop=True)
    cohort_new = pd.concat([dev, held], ignore_index=True)
    labels = [SPLIT] * len(dev) + ["test_heldout"] * len(held)
    split_new = pd.DataFrame({"note_id": cohort_new["note_id"], "dataset_split": labels,
                              "gender": ["F" if i % 2 == 0 else "M" for i in range(len(cohort_new))]})
    cohort_new.to_csv(tmp / "mimic_cohort_500.csv", index=False)
    split_new.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    gt = {i: {v: float(dev.loc[i, v]) for v in P.VARIABLES} for i in range(len(dev))}
    return gt, cohort_new["note_id"].tolist(), cohort_new["note_text"].tolist()


def make_chat(mod, gt):
    def chat(model, msgs):
        i = int(MARK.search(msgs[-1]["content"]).group(1))
        out = mod(i, {v: gt[i][v] for v in P.VARIABLES})
        return {"message": {"content": json.dumps(out)}}
    return chat


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def expect_exit(fn, arg, must):
    try:
        fn(arg)
    except SystemExit as e:
        assert must in str(e), (must, str(e)[:200])
        return
    raise AssertionError(f"khong dung: {must}")


tmp = Path(tempfile.mkdtemp())
tmp2 = Path(tempfile.mkdtemp())
try:
    gt, all_ids, all_texts = build_copy(tmp)
    R.DATA_DIR = tmp
    S.DATA_DIR = tmp

    # G6 truoc tien (khong can du lieu)
    expect_exit(lambda ar: T.main(ar), ["--models", "m_perfect", "--split", "test_heldout"], "G6")

    cohort_r = R.load_cohort(SPLIT, 0, False)
    assert len(cohort_r) == 48, len(cohort_r)
    for name, mod in MODELS.items():
        quiet(R.run_model, name, cohort_r, SPLIT, make_chat(mod, gt), META)

    coh = S.load(SPLIT, False)
    frames, scored = quiet(T.collect, coh, SPLIT, NUM_CTX, list(MODELS))
    assert set(frames) == set(MODELS)
    rng = np.random.default_rng(2026)

    # Ban sao co ti le tier da dang (bilirubin)
    tiers_or = set(frames["m_perfect"]["meld"]["pure"]["to"][frames["m_perfect"]["meld"]["pure"]["oracle_ok"]])
    assert len(tiers_or) >= 2, tiers_or

    # 1. Mo hinh hoan hao: MAE 0, CI [0,0]; tier CI [1,1]
    for sc in ("meld", "fib4"):
        for cond in ("pure", "hybrid"):
            f = frames["m_perfect"][sc][cond]
            rows = np.flatnonzero(f["ok"])
            pt = T.point(f, f["ok"], sc)
            assert pt["N"] == 48 and pt["MAE"] == 0 and pt["MedAE"] == 0 and pt["tier"] == 1.0, (sc, cond)
            cis = T.boot_err(f, rows, T.draw(len(rows), B, rng), sc)
            assert cis["MAE"] == (0.0, 0.0) and cis["MedAE"] == (0.0, 0.0), cis
            assert cis["tier"] == (1.0, 1.0), cis
            if sc == "fib4":
                assert pt["n_log"] == 48 and pt["logMAE"] == 0 and cis["logMAE"] == (0.0, 0.0)
            its = T.boot_its(f, np.flatnonzero(f["oracle_ok"]), T.draw(48, B, rng))
            assert its == (1.0, 1.0), its

    # 2. TAP CHUNG: mau tay. MELD pure: nullinr bo 12 -> 36. FIB-4 pure: nullpt bo 16 -> 32.
    #    Hybrid: INR/platelet lay tu oracle -> 48.
    expect_exit_expected = {("meld", "pure"): 36, ("fib4", "pure"): 32, ("meld", "hybrid"): 48, ("fib4", "hybrid"): 48}
    for (sc, cond), n_exp in expect_exit_expected.items():
        F = {m: frames[m][sc][cond] for m in frames}
        cm = T.common_mask(F)
        assert int(cm.sum()) == n_exp, (sc, cond, int(cm.sum()), n_exp)
        for m in F:
            assert T.point(F[m], cm, sc)["N"] == n_exp

    # 3. ITS: khong tinh duoc = khong giu tier. Mau so = 48 (moi note co oracle).
    k = int(frames["m_nullinr"]["meld"]["pure"]["same"].sum())
    assert k == 36, k  # 36/48 = 75%, 12 note INR null = khong giu tier
    rows_o = np.flatnonzero(frames["m_nullinr"]["meld"]["pure"]["oracle_ok"])
    lo, hi = T.boot_its(frames["m_nullinr"]["meld"]["pure"], rows_o, T.draw(len(rows_o), B, rng))
    assert lo <= 0.75 <= hi, (lo, hi)
    assert int(frames["m_nullpt"]["fib4"]["pure"]["same"].sum()) == 32  # 32/48
    assert int(frames["m_nullinr"]["meld"]["hybrid"]["same"].sum()) == 48  # INR oracle -> khong bi mat
    assert int(frames["m_nullpt"]["fib4"]["hybrid"]["same"].sum()) == 48  # PLT oracle -> khong bi mat
    assert int(frames["m_bili2"]["meld"]["pure"]["same"].sum()) < 48  # bilirubin x2 lam doi tier mot so note

    # 4. Log-ratio: vi du tay + end-to-end (AST x2 -> FIB-4 x2 -> |log| = ln2 moi note)
    lg = T.log_abs(np.array([2.0, 4.0, 0.0, np.nan]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert abs(lg[0] - math.log(2)) < 1e-12 and abs(lg[1] - math.log(4)) < 1e-12
    assert np.isnan(lg[2]) and np.isnan(lg[3])
    assert abs(np.nanmean(lg) - math.log(8) / 2) < 1e-12
    f = frames["m_ast2"]["fib4"]["pure"]
    pt = T.point(f, f["ok"], "fib4")
    assert pt["n_log"] == 48 and abs(pt["logMAE"] - math.log(2)) < 1e-9, pt
    assert abs(pt["MedAE"] - float(np.median(np.abs(f["oracle"][f["ok"]])))) < 1e-9

    # 5. Lam tron 2 buoc. Vi du tay: nguyen lieu cho raw = 20,457 -> 1 buoc 20, 2 buoc 21.
    raw = T.meld_raw(bili=1.0, inr=2.609, cr=1.0, na=130.0, alb=3.5, female=0.0)
    assert 20.45 <= raw < 20.5, raw
    assert calculate_meld_3_0(1.0, 2.609, 1.0, 130.0, 3.5, 0) == 20
    assert T.meld_one_step_indep(raw) == 20 and T.meld_two_step(raw) == 21
    raws = np.array([20.47, 24.47, 14.46, 20.3, 20.5])
    frozen = np.array([20.0, 24.0, 14.0, 20.0, 20.0])
    rc = T.rounding_counts(raws, frozen)
    # diem doi: 20.47->21, 24.47->25, 14.46->15, 20.3 khong, 20.5->21 => 4
    # tier doi: 24->25 (1->2), 14->15 (0->1); 20->21 cung tier 1 => 2
    # half-up 1 buoc chi doi 20.5 (20 -> 21) => 1
    assert rc == {"N": 5, "score_changed": 4, "tier_changed": 2, "tiebreak_changed": 1, "indep_mismatch": 0}, rc
    # cai dat doc lap khop calculator dong bang tren du lieu pipeline
    raw_or = T.meld_raw_frame(scored["m_perfect"], "", False)
    assert T.n_diff(T.one_step_indep_arr(raw_or), scored["m_perfect"]["meld_oracle"].astype(float).to_numpy()) == 0

    # 6. An toan cot: cohort co cot bilirubin_pred -> dung
    for fn in ("mimic_cohort_500.csv", "mimic_cohort_split_500.csv"):
        shutil.copy(tmp / fn, tmp2 / fn)
    c2 = pd.read_csv(tmp2 / "mimic_cohort_500.csv", dtype={"note_id": str})
    c2["bilirubin_pred"] = 0.0
    c2.to_csv(tmp2 / "mimic_cohort_500.csv", index=False)
    S.DATA_DIR = tmp2
    expect_exit(lambda ar: T.main(ar), ["--models", "m_perfect"], "bilirubin_pred")
    S.DATA_DIR = tmp
    # merge: cot cohort 'seed' trung cot du doan -> _run -> dung
    c3 = S.load(SPLIT, False)
    c3["seed"] = 1
    try:
        T.merge_pred(c3, tmp / f"v5_m_perfect_{SPLIT}_ctx{NUM_CTX}.csv")
        raise AssertionError("merge khong bao trung cot")
    except SystemExit as e:
        assert "_run" in str(e)

    # 7. Stdout: khong co note_id, khong co van ban note; co nhan, sign test mo ta, bootstrap deterministic
    argv = ["--models", *MODELS, "--split", SPLIT, "--B", str(B), "--show-shift"]
    buf1, buf2 = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf1):
        T.main(argv)
    with contextlib.redirect_stdout(buf2):
        T.main(argv)
    out = buf1.getvalue()
    assert out == buf2.getvalue(), "bootstrap khong xac dinh (seed)"
    for nid in all_ids:
        assert nid not in out, "lo note_id ra stdout"
    assert "QQMARK" not in out and "QQ" not in out
    for txt in all_texts:
        assert txt not in out, "lo van ban note ra stdout"
    for must in ("DESCRIPTIVE", "note-only", "oracle-assisted ablation: INR / platelet from structured data",
                 "TAP CHUNG", "INTENTION-TO-SCORE", "logMAE", "lech = 0 tren", "2 buoc"):
        assert must in out, must
finally:
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(tmp2, ignore_errors=True)
print("PASS")
