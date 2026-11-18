"""Test make_figures_v5 tren data_synth (khong goi Ollama, khong doc du lieu that).

Copy cohort/split synthetic vao thu muc tam, them cot gender (split synthetic khong co), tao output
gia cho 2 model bang R.run_model voi ham chat GIA (pattern loi khac nhau), chay figure script, kiem tra
file, cot CSV, so dem va chan held-out.
"""
import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402
import prompt_v5 as P  # noqa: E402
import run_v5_multimodel as R  # noqa: E402
import make_figures_v5 as FM  # noqa: E402

SRC = R.WORKSPACE / "data_synth"
tmp = Path(tempfile.mkdtemp())
try:
    shutil.copy(SRC / "mimic_cohort_500.csv", tmp / "mimic_cohort_500.csv")
    sp = pd.read_csv(SRC / "mimic_cohort_split_500.csv", dtype={"note_id": str})
    sp["gender"] = ["F" if i % 2 == 0 else "M" for i in range(len(sp))]
    sp.to_csv(tmp / "mimic_cohort_split_500.csv", index=False)
    R.DATA_DIR = tmp
    FM.DATA_DIR = tmp

    cohort_all = pd.read_csv(tmp / "mimic_cohort_500.csv", dtype={"note_id": str})
    by_text = {str(r["note_text"]): (i, r.to_dict()) for i, (_, r) in enumerate(cohort_all.iterrows())}
    note_ids = set(cohort_all["note_id"].astype(str))
    note_texts = list(by_text)

    def lookup(content):
        hits = [(t, v) for t, v in by_text.items() if t and t in content]
        return max(hits, key=lambda kv: len(kv[0]))[1]

    def make_fake(tag):
        """1.7b: nhieu loi hon (omission, +5, so khac trong note). 14b: it loi hon."""
        calls = {"n": 0}

        def fake(model, msgs):
            calls["n"] += 1
            idx, rec = lookup(msgs[-1]["content"])
            bad = {"qwen3:1.7b": calls["n"] % 4 == 2, "qwen3:14b": calls["n"] % 3 == 0}[tag]
            if bad:
                return {"message": {"content": "not json"}, "prompt_eval_count": 3000, "eval_count": 5}
            out = {}
            for j, v in enumerate(P.VARIABLES):
                gt = rec[v]
                if pd.isna(gt):
                    out[v] = None
                    continue
                gt = float(gt)
                if tag == "qwen3:1.7b":
                    k = (idx + j) % 5
                    if k == 0:
                        out[v] = None
                    elif k == 1:
                        out[v] = gt + 5.0
                    elif k == 2:
                        nums = [float(x) for x in re.findall(r"\d+\.\d+|\d+", rec["note_text"])]
                        cands = [x for x in nums if abs(x - gt) > 0.1]
                        out[v] = cands[0] if cands else gt + 5.0
                    else:
                        out[v] = gt
                else:
                    k = (idx + j) % 9
                    if k == 0:
                        out[v] = None
                    elif k == 4:
                        out[v] = gt + 0.5
                    else:
                        out[v] = gt
            return {"message": {"content": json.dumps(out)}, "prompt_eval_count": 3000, "eval_count": 40}
        return fake

    meta = lambda m: ("0.40.2", "dg", "Q4_K_M")  # noqa: E731
    cohort = R.load_cohort("dev", 0, False)
    n_dev = len(cohort)
    assert n_dev >= 5, n_dev
    for tag in ("qwen3:1.7b", "qwen3:14b"):
        R.run_model(tag, cohort, "dev", make_fake(tag), meta)

    # Thu tu theo kich thuoc va doc tham so
    assert FM.params_b("qwen3:1.7b") == 1.7 and FM.params_b("qwen3:14b") == 14.0
    assert FM.sort_models(["qwen3:14b", "qwen3:1.7b", "qwen3:4b"]) == ["qwen3:1.7b", "qwen3:4b", "qwen3:14b"]

    # held-out: phai bi chan truoc khi ghi gi
    hold_out = tmp / "figs_heldout"
    try:
        FM.main(["--models", "qwen3:14b", "--split", "test_heldout", "--outdir", str(hold_out)])
        raise AssertionError("test_heldout khong bi chan")
    except SystemExit as e:
        assert "G6" in str(e), str(e)
    assert not hold_out.exists()

    # Chay chinh: model 8b khong co file -> SKIP, khong dung
    outdir = tmp / "figures_v5_test"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        paths = FM.main(["--models", "qwen3:14b", "qwen3:1.7b", "qwen3:8b", "--split", "dev",
                         "--outdir", str(outdir)])
    stdout = buf.getvalue()

    stems = ["F1_taxonomy_proportions", "F2_match_rate_vs_size", "F3_temporal_rate_vs_size",
             "F4_tier_shift_heatmaps"]
    csvs = ["table_taxonomy_labels.csv", "table_match_temporal_rates.csv",
            "table_score_impact.csv", "table_tier_shift.csv"]
    for s in stems:
        png, pdf = outdir / f"{s}.png", outdir / f"{s}.pdf"
        assert png.exists() and png.stat().st_size > 1000, png
        assert pdf.exists() and pdf.stat().st_size > 1000, pdf
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", png
        assert pdf.read_bytes()[:4] == b"%PDF", pdf
    for c in csvs:
        p = outdir / c
        assert p.exists(), p
        cols = pd.read_csv(p, nrows=0).columns.tolist()
        assert "note_id" not in cols and "note_text" not in cols, (c, cols)
        cells = set(pd.read_csv(p, dtype=str).values.ravel().tolist())
        assert not (cells & note_ids), c  # khong co note_id nao trong o nao
        assert not any(t[:40] in str(cells) for t in note_texts), c

    # Stdout: chi duong dan, so dong, va thong bao; khong co doan note
    for line in stdout.splitlines():
        assert re.match(r"^(wrote |split=|SKIP |WARN )", line), line
    for t in note_texts:
        assert t[:40] not in stdout
    assert stdout.count("wrote ") == len(stems) * 2 + len(csvs), stdout
    assert "SKIP qwen3:8b" in stdout

    # Dem: moi model x bien co tong nhan = n dev; MODEL_ERROR = so dong loi x 8 bien
    tax = pd.read_csv(outdir / "table_taxonomy_labels.csv")
    assert len(tax) == 2 * len(FM.E.ALL_VARS) * len(FM.E.LABELS), len(tax)
    for (m, v), g in tax.groupby(["model", "variable"]):
        assert int(g["count"].sum()) == n_dev and int(g["n_rows"].iloc[0]) == n_dev, (m, v)
    for tag in ("qwen3:1.7b", "qwen3:14b"):
        f = tmp / f"v5_{tag.replace(':', '_')}_dev_ctx{R.NUM_CTX}.csv"
        pf = R.latest_rows(pd.read_csv(f, dtype={"note_id": str}))
        n_err = int((pf["error"].fillna("") != "").sum())
        sub = tax[(tax["model"] == tag) & (tax["label"] == "MODEL_ERROR")]
        assert int(sub["count"].sum()) == n_err * len(FM.E.ALL_VARS), (tag, n_err)
        assert n_err > 0
    match = tax[tax["label"] == "MATCH"].groupby("model")["count"].sum()
    assert match["qwen3:14b"] > match["qwen3:1.7b"], match.to_dict()

    rates = pd.read_csv(outdir / "table_match_temporal_rates.csv")
    assert len(rates) == 2 * len(FM.E.ALL_VARS) * 2
    ok = rates["rate"].notna()  # mau so 0 -> NaN la dung
    assert (rates.loc[ok, "denominator"] > 0).all() or ok.sum() == 0
    assert rates.loc[ok, "ci95_low"].le(rates.loc[ok, "rate"] + 1e-12).all()
    assert rates.loc[ok, "ci95_high"].ge(rates.loc[ok, "rate"] - 1e-12).all()

    sc = pd.read_csv(outdir / "table_score_impact.csv")
    assert len(sc) == 2 * 6, len(sc)
    assert sc["coverage"].between(0, 1).all()

    sh = pd.read_csv(outdir / "table_tier_shift.csv")
    assert len(sh) > 0 and len(sh) % 9 == 0, len(sh)

    assert len(paths) == len(stems) * 2 + len(csvs)
    shutil.rmtree(tmp)
    print("PASS")
except BaseException:
    print(f"tmp kept for inspection: {tmp}")
    raise
