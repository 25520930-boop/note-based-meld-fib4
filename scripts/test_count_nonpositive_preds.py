#!/usr/bin/env python3
"""Test synthetic cho count_nonpositive_preds.py: dem dung < 0 / == 0, giu dong cuoi moi note, chan held-out khi thieu co,
bo qua file split khac, khong in note_id."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_nonpositive_preds as C  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as d:
        ids = ["91000001-DS-1", "91000002-DS-1", "91000003-DS-1", "91000001-DS-1"]
        base = {f"{v}_pred": [1.0] * 4 for v in C.VARS}
        base["inr_pred"] = [0.0, 1.2, None, 1.1]       # note 1 chay lai: dong cuoi 1.1 -> khong dem 0.0
        base["ast_pred"] = [30, -5, 0, 30]              # 1 am, 1 bang 0
        pd.DataFrame({"note_id": ids, **base, "error": ["", "", "", ""]}).to_csv(
            Path(d) / "v5_qwen3_4b_test_heldout_ctx16384.csv", index=False)
        pd.DataFrame({"note_id": ids[:1], **{k: [-1.0] for k in base}}).to_csv(
            Path(d) / "v5_qwen3_4b_dev_tuning_ctx16384.csv", index=False)  # split khac: bo qua
        lines = []
        C.main(["--split", "test_heldout", "--allow-heldout"], data_dir=d, out=lines.append)
        o = "\n".join(lines)
        ast = next(l for l in lines if " ast " in f" {l} " and "qwen3_4b" in l)
        inr = next(l for l in lines if " inr " in f" {l} " and "qwen3_4b" in l)
        assert ast.split()[4:7] == ["3", "1", "1"], ast
        assert inr.split()[4:7] == ["2", "0", "0"], inr
        assert "TONG: gia tri khac null=23; < 0 = 1; == 0 = 1" in o, o
        assert "CO du doan <= 0" in o
        assert not any(i in o for i in ids)
        try:
            C.main(["--split", "test_heldout"], data_dir=d, out=lines.append)
            raise AssertionError("phai chan held-out khi thieu --allow-heldout")
        except SystemExit:
            pass
    print("ALL PASS")


if __name__ == "__main__":
    main()
