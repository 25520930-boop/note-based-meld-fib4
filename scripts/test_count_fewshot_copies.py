#!/usr/bin/env python3
"""Test synthetic cho count_fewshot_copies.py (dap an tinh tay):
- tap few-shot liet ke tay khop prompt_v5.FEWSHOT (moi gia tri co trong note few-shot; moi dap an nam trong tap)
- dem FABRICATION trung few-shot cung bien / bat ky bien, GT_STALE, nen MATCH trung few-shot
- giu dong cuoi moi note, bo dong loi, bo file split khac, chan held-out khi thieu co, khong in note_id."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_fewshot_copies as C  # noqa: E402
import eval_v5 as E  # noqa: E402
import prompt_v5 as P  # noqa: E402

GT = {"creatinine": 2.3, "bilirubin": 0.5, "sodium": 131, "inr": 1.0, "albumin": 2.9, "alt": 25, "ast": 27, "platelet": 222}
LINE = {"creatinine": "Creat-{}", "bilirubin": "TotBili-{}", "sodium": "Na-{}", "inr": "INR(PT)-{}",
        "albumin": "Albumin-{}", "alt": "ALT-{}", "ast": "AST-{}", "platelet": "Plt Ct-{}"}


def note(drop=(), override=None):
    vals = {**GT, **(override or {})}
    labs = " ".join(LINE[v].format(vals[v]) for v in C.VARS if v not in drop)
    return f"Brief course stable.\nDischarge labs: {labs}\nFollow up in clinic."


def test_fewshot_sets():
    text = " ".join(n for n, _ in P.FEWSHOT)
    nums = {float(x) for x in E.NUM_RE.findall(text)}
    for v, xs in C.FEWSHOT_NOTE_VALUES.items():
        assert all(float(x) in nums for x in xs), v
    same, anyv = C.fewshot_sets()
    for _, out in P.FEWSHOT:
        for v, x in out.items():
            assert x is None or float(x) in same[v], (v, x)
    assert 2.1 in same["bilirubin"] and 2.1 not in same["inr"] and 2.1 in anyv
    assert 3.8 not in same["sodium"]  # K 3.8 khong duoc tinh vao sodium


def test_counts():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ids = [f"9100000{i}-DS-1" for i in range(1, 6)]
        texts = [note(drop=["platelet"]),                                   # N1: platelet vang -> pred 88 (few-shot)
                 note(drop=["platelet"], override={"albumin": 3.0}),       # N2: albumin note 3.0, GT 2.9->3.4
                 note(drop=["inr"], override={"creatinine": 1.2}),         # N3: INR vang -> pred 2.1 (few-shot bili)
                 note(drop=["albumin"]),                                   # N4: albumin vang, dong cuoi pred null
                 note(drop=["platelet"])]                                  # N5: dong loi -> bo
        rows = []
        for i, t in enumerate(texts):
            g = dict(GT)
            if i == 1:
                g["albumin"] = 3.4
            if i == 2:
                g["creatinine"] = 1.2
            rows.append({"note_id": ids[i], "note_text": t, **g})
        pd.DataFrame(rows).to_csv(d / "mimic_cohort_500.csv", index=False)
        pd.DataFrame({"note_id": ids, "dataset_split": ["test_heldout"] * 5}).to_csv(d / "mimic_cohort_split_500.csv", index=False)

        def pred(i, **kw):
            g = {f"{v}_pred": rows[i][v] for v in C.VARS}
            g.update({f"{k}_pred": x for k, x in kw.items()})
            return {"note_id": ids[i], **g, "error": ""}

        p = [pred(0, platelet=88), pred(1, albumin=3.0, platelet=123), pred(2, inr=2.1),
             pred(3, albumin=3.9), pred(3, albumin=None), pred(4, platelet=88)]
        p[-1]["error"] = "parse_error"
        pd.DataFrame(p).to_csv(d / "v5_qwen3_4b_test_heldout_ctx16384.csv", index=False)
        pd.DataFrame([pred(0, platelet=310)]).to_csv(d / "v5_qwen3_4b_dev_tuning_ctx16384.csv", index=False)

        lines = []
        C.main(["--split", "test_heldout", "--allow-heldout"], data_dir=d, out=lines.append)
        o = "\n".join(lines)
        row = {l.split()[3]: l.split() for l in lines if l.startswith("v5   qwen3_4b")}
        # cot: file model notes bien notin stale st_fs fab fab_fs fab_any fab_fs% match m_fs%
        assert row["platelet"][4:10] == ["2", "0", "0", "2", "1", "1"], row["platelet"]
        assert row["albumin"][4:10] == ["1", "1", "0", "0", "0", "0"], row["albumin"]
        assert row["inr"][4:10] == ["1", "0", "0", "1", "0", "1"], row["inr"]
        assert row["creatinine"][4:6] == ["0", "0"] and row["creatinine"][11] == "4", row["creatinine"]
        assert row["creatinine"][12] == "25.0", row["creatinine"]  # 1/4 MATCH trung few-shot (1.2)
        assert row["platelet"][2] == "5"  # 5 note sau khi bo dong lap
        assert "FABRICATION=3 (trung few-shot cung bien 1" in o, o
        assert not any(i in o for i in ids)
        try:
            C.main(["--split", "test_heldout"], data_dir=d, out=lines.append)
            raise AssertionError("phai chan held-out khi thieu --allow-heldout")
        except SystemExit:
            pass


if __name__ == "__main__":
    test_fewshot_sets()
    test_counts()
    print("ALL PASS")
