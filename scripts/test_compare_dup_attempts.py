#!/usr/bin/env python3
"""Test compare_dup_attempts.py tren DU LIEU GIA trong thu muc tam. Chay: python3 scripts/test_compare_dup_attempts.py"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / "scripts"))
import prompt_v5 as P  # noqa: E402

PRED = [f"{v}_pred" for v in P.VARIABLES]


def row(nid, vals, err="", digest="d1"):
    r = {"note_id": nid, "model": "m", "digest": digest, "quant": "Q4", "ollama_version": "0.40.2",
         "prompt_version": "v5.0", "seed": 42, "num_ctx": 16384, "total_ms": 1000, "near_ctx_limit": 0, "error": err}
    r.update(dict(zip(PRED, vals)))
    return r


def run(tmp, model):
    env = dict(os.environ, MELD_DATA_DIR=str(tmp))
    p = subprocess.run([sys.executable, str(WS / "scripts/compare_dup_attempts.py"), "--models", model],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    return p.stdout


def main():
    base = [1.0, 2.5, 140, None, 3.2, 40, 35, 210]
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # A: 3 note x 2 lan giong het (thu tu xen ke nhu 2 tien trinh song song) -> IDENTICAL
        rows = [row(f"9900000{i}-DS-01", base) for i in range(3)] * 2
        pd.DataFrame(rows).to_csv(tmp / "v5_a_1_test_heldout_ctx16384.csv", index=False)
        out = run(tmp, "a:1")
        assert out.strip().endswith("IDENTICAL"), out
        assert "note_giong_het=3/3" in out and "o_khac=0/24" in out, out
        # B: 1 o khac (sodium) o note thu 2, NaN vs NaN khong tinh la khac -> DIFFERENT, sodium=1
        b2 = list(base); b2[2] = 141
        rows = [row("99000000-DS-01", base), row("99000001-DS-01", base),
                row("99000000-DS-01", base), row("99000001-DS-01", b2)]
        pd.DataFrame(rows).to_csv(tmp / "v5_b_1_test_heldout_ctx16384.csv", index=False)
        out = run(tmp, "b:1")
        assert out.strip().endswith("DIFFERENT"), out
        assert "'sodium': 1" in out and "'inr': 0" in out and "note_khac=1" in out, out
        # C: loi tam thoi bi bo qua; note chi co 1 lan xong + 1 HTTPError -> khong tinh la trung
        rows = [row("99000000-DS-01", [None] * 8, err="HTTPError"), row("99000000-DS-01", base),
                row("99000001-DS-01", base), row("99000001-DS-01", base, err="ParseError")]
        pd.DataFrame(rows).to_csv(tmp / "v5_c_1_test_heldout_ctx16384.csv", index=False)
        out = run(tmp, "c:1")
        assert "dong_loi_tam_thoi=1" in out and "note_co_>=2_lan_xong=1" in out, out
        assert "khac cot error: 1" in out and out.strip().endswith("DIFFERENT"), out
        # D: khong trung -> KHONG_CO_TRUNG; E: thieu file
        pd.DataFrame([row("99000000-DS-01", base)]).to_csv(tmp / "v5_d_1_test_heldout_ctx16384.csv", index=False)
        assert run(tmp, "d:1").strip().endswith("KHONG_CO_TRUNG")
        assert "THIEU FILE" in run(tmp, "e:1")
        # stdout khong lo id
        for m in ["a:1", "b:1", "c:1"]:
            assert not re.search(r"\d{8}-DS-\d+", run(tmp, m))
    print("ALL PASS")


if __name__ == "__main__":
    main()
