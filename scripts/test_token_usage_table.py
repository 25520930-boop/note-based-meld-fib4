#!/usr/bin/env python3
"""Test synthetic cho token_usage_table.py: tong/trung vi dung, uoc luong cache dung, bo qua file khong khop ten, khong in note_id."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_usage_table as T  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as d:
        ids = [f"{91000000 + i}-DS-1" for i in range(5)]
        pd.DataFrame({"note_id": ids, "note_text": ["SECRET"] * 5, "prompt_eval_count": [1500, 600, 700, 600, 800],
                      "eval_count": [100, 100, 120, 100, 80], "total_ms": [3.6e6] * 5,
                      "error": ["", "", "Timeout", "", ""]}).to_csv(Path(d) / "v5_qwen3_4b_test_heldout_ctx16384.csv", index=False)
        pd.DataFrame({"note_id": ids[:2], "prompt_eval_count": [5000, 4000], "eval_count": [9000, 8000],
                      "total_ms": [1000, 3000], "error": ["", ""]}).to_csv(Path(d) / "v5think_qwen3_8b_test_heldout_ctx16384.csv", index=False)
        pd.DataFrame({"note_id": ids}).to_csv(Path(d) / "mimic_cohort_500.csv", index=False)
        lines = []
        T.main(d, out=lines.append)
        o = "\n".join(lines)
        r = T.summarize(Path(d) / "v5_qwen3_4b_test_heldout_ctx16384.csv")
        assert r["in_sum"] == 4200 and r["out_sum"] == 500 and r["errors"] == 1 and r["calls"] == 5
        assert r["first"] == 1500 and r["med_rest"] == 650 and r["in_est"] == 4200 + 4 * 850
        assert abs(r["hours"] - 5.0) < 1e-9
        t = T.summarize(Path(d) / "v5think_qwen3_8b_test_heldout_ctx16384.csv")
        assert t["condition"] == "v5 thinking" and t["out_sum"] == 17000
        assert "mimic_cohort" not in o and not any(i in o for i in ids) and "SECRET" not in o
        assert len(lines) == 6, o  # tieu de + header cot + 2 dong + 2 ghi chu
    print("ALL PASS")


if __name__ == "__main__":
    main()
