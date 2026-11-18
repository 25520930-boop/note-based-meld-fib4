#!/usr/bin/env python3
"""So sanh hai file ket qua v5 (cung model/prompt, khac lan chay: chay lai, khac num_ctx, khac ngay). File moi.

Doc 2 file CSV ket qua nam TRONG DATA_DIR (bien moi truong MELD_DATA_DIR, mac dinh data_synth/).
Ten file khong duoc chua '/' (khong doc duong dan ngoai DATA_DIR).
Lay dong moi nhat moi note_id; so sanh tren GIAO cac note_id:
  - 8 cot *_pred: giong nhau khi ca hai NaN, hoac |a-b| <= 1e-9
  - so note co it nhat 1 o khac nhau; so dong loi o moi ben
  - metadata tren giao (digest, ollama_version, prompt_version, num_ctx, seed): liet ke gia tri hai ben
Stdout chi in so tong hop va gia tri metadata (khong note_id, khong note, khong gia tri tung ca).
Exit code 0 khi so sanh xong (ke ca khac nhau). Exit code 2 khi tham so sai (ten file co '/', file khong co).
Dong cuoi: IDENTICAL hoac DIFFERENT. IDENTICAL = giao khac rong, 0 o khac, metadata giong nhau.

Chay: MELD_DATA_DIR=<thu muc> python3 scripts/compare_runs_v5.py --a <ten_file_A.csv> --b <ten_file_B.csv>
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_v5 as P  # noqa: E402  (chi lay danh sach bien)

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
TOL = 1e-9
VARS = P.VARIABLES
PRED_COLS = [f"{v}_pred" for v in VARS]
META_COLS = ["digest", "ollama_version", "prompt_version", "num_ctx", "seed"]
STR_COLS = ["note_id", "error"] + META_COLS  # doc la chuoi de giu nguyen "00123", "16384", ...


def check_name(name):
    """Chan duong dan: chi ten file don thuan nam trong DATA_DIR."""
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("ten file khong hop le (khong duoc chua '/')")
    return name


def load_latest(path):
    """-> (DataFrame chi dong moi nhat moi note_id, index note_id; so dong (moi lan thu) trong file)."""
    raw = pd.read_csv(path, dtype={c: str for c in STR_COLS})
    latest = raw.drop_duplicates("note_id", keep="last").set_index("note_id")
    return latest, len(raw)


def same_cell(x, y):
    """NaN == NaN; NaN vs so -> khac; so: |x-y| <= 1e-9."""
    if pd.isna(x) or pd.isna(y):
        return bool(pd.isna(x) and pd.isna(y))
    return abs(float(x) - float(y)) <= TOL


def is_err(series):
    return series.fillna("").astype(str).ne("")


def compare_frames(a, b, rows_a, rows_b):
    common = sorted(set(a.index) & set(b.index))
    A, B = a.loc[common], b.loc[common]
    per_var = {}
    any_diff = [False] * len(common)
    for col in PRED_COLS:
        flags = [not same_cell(x, y) for x, y in zip(A[col], B[col])]
        per_var[col] = {"identical": len(flags) - sum(flags), "different": sum(flags)}
        any_diff = [p or f for p, f in zip(any_diff, flags)]
    meta = {}
    for c in META_COLS:
        va = sorted(set(A[c].fillna("")))
        vb = sorted(set(B[c].fillna("")))
        # Gia tri rong (vd digest khong lay duoc) KHONG duoc coi la giong nhau: khong biet thi khong ket luan.
        meta[c] = {"a": va, "b": vb, "same": va == vb and "" not in va and "" not in vb}
    n = len(common)
    notes_diff = sum(any_diff)
    identical = n > 0 and notes_diff == 0 and all(m["same"] for m in meta.values())
    return {
        "rows_a": rows_a, "rows_b": rows_b,
        "notes_a": len(a), "notes_b": len(b),
        "N": n, "only_a": len(a) - n, "only_b": len(b) - n,
        "err_a": int(is_err(A["error"]).sum()), "err_b": int(is_err(B["error"]).sum()),
        "per_var": per_var, "notes_diff": notes_diff, "meta": meta,
        "verdict": "IDENTICAL" if identical else "DIFFERENT",
    }


def compare_names(a_name, b_name, data_dir=None):
    d = DATA_DIR if data_dir is None else Path(data_dir)
    a, rows_a = load_latest(d / a_name)
    b, rows_b = load_latest(d / b_name)
    return compare_frames(a, b, rows_a, rows_b)


def render(res, a_name, b_name):
    lines = [f"A: {a_name} | dong={res['rows_a']} note={res['notes_a']}",
             f"B: {b_name} | dong={res['rows_b']} note={res['notes_b']}",
             f"giao note_id: N={res['N']} | chi o A={res['only_a']} | chi o B={res['only_b']} (khong so sanh)"]
    if res["N"] == 0:
        lines.append("khong co note_id chung: khong the ket luan giong nhau")
    lines.append(f"dong loi tren giao: A={res['err_a']} B={res['err_b']}")
    lines.append(f"o giong/khac theo bien (tren N={res['N']} note, NaN==NaN, |a-b|<=1e-9):")
    for col, c in res["per_var"].items():
        lines.append(f"  {col:<18} giong={c['identical']:>5} khac={c['different']:>5}")
    lines.append(f"note co it nhat 1 o khac: {res['notes_diff']}")
    lines.append("metadata tren giao (gia tri phan biet):")
    for k, m in res["meta"].items():
        flag = "giong" if m["same"] else "KHAC"
        lines.append(f"  {k:<15} A={m['a']} B={m['b']} -> {flag}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="So sanh 2 file ket qua v5 (trong DATA_DIR).")
    ap.add_argument("--a", required=True, help="ten file A (trong DATA_DIR, khong co '/')")
    ap.add_argument("--b", required=True, help="ten file B (trong DATA_DIR, khong co '/')")
    args = ap.parse_args(argv)
    for name in (args.a, args.b):
        try:
            check_name(name)
        except ValueError as e:
            ap.error(f"{e}")
    for name in (args.a, args.b):
        if not (DATA_DIR / name).is_file():
            ap.error(f"khong tim thay file trong DATA_DIR: {name}")
    res = compare_names(args.a, args.b)
    sys.stdout.write(render(res, args.a, args.b))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
