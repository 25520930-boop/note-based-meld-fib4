"""Test thi nghiem phu thinking on/off (sample_think_subset, run_v5_think, compare_think_v5). KHONG goi Ollama.

Dung ban sao synthetic (held-out duoc nhan ban len 170 note). Ham model GIA (fake) thay cho Ollama.
Kiem tra: tai lap mau con, tu choi ghi de, G6, resume/retry, dung sau 3 loi, thinking_chars,
thinking khong bao gio xuat hien trong file, so khop tay tren ca nho, khong in note_id ra stdout.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import prompt_v5 as P
import eval_v5 as E
import eval_v5_1 as V1
import run_v5_multimodel as R
import run_v5_think as T
import sample_think_subset as S
import compare_think_v5 as C

SRC = R.WORKSPACE / "data_synth"
TMP = Path(tempfile.mkdtemp())
N_HOLDOUT = 170
MARK = "SECRETMARK"

# ---------- 1. Ban sao synthetic, nhan ban held-out len 170 ----------
cohort = pd.read_csv(SRC / "mimic_cohort_500.csv", dtype={"note_id": str})
split = pd.read_csv(SRC / "mimic_cohort_split_500.csv", dtype={"note_id": str})
ho_ids = list(split.loc[split["dataset_split"] == "test_heldout", "note_id"])
base = cohort[cohort["note_id"].isin(ho_ids)].sort_values("note_id").reset_index(drop=True)
extra_rows, extra_split = [], []
for k in range(N_HOLDOUT - len(base)):
    r = base.iloc[k % len(base)].copy()
    r["note_id"] = f"9{k:06d}"  # id gia, khong trung id that
    extra_rows.append(r)
    extra_split.append({"note_id": r["note_id"], "dataset_split": "test_heldout"})
cohort_t = pd.concat([cohort, pd.DataFrame(extra_rows)], ignore_index=True)
split_t = pd.concat([split, pd.DataFrame(extra_split)], ignore_index=True)
cohort_t.to_csv(TMP / "mimic_cohort_500.csv", index=False)
split_t.to_csv(TMP / "mimic_cohort_split_500.csv", index=False)
for mod in (S, T, R, E, C):
    mod.DATA_DIR = TMP
ho_all = cohort_t.loc[cohort_t["note_id"].isin(set(split_t.loc[split_t["dataset_split"] == "test_heldout", "note_id"]))]
assert len(ho_all) == N_HOLDOUT, len(ho_all)

# ---------- 2. Sampler ----------
out100, pool_n, n100 = S.write_subset("test_heldout", 100)
assert n100 == 100 and pool_n == N_HOLDOUT
ids100 = [ln for ln in out100.read_text().splitlines() if ln]
assert len(ids100) == 100 and len(set(ids100)) == 100 and ids100 == sorted(ids100)
assert set(ids100) <= set(ho_all["note_id"])
out100.unlink()
out100b, _, _ = S.write_subset("test_heldout", 100)
assert out100b.read_text() == "\n".join(ids100) + "\n", "subset khong tai lap"
try:
    S.write_subset("test_heldout", 100)
    raise AssertionError("phai tu choi ghi de")
except SystemExit:
    pass
try:
    with contextlib.redirect_stderr(io.StringIO()):
        S.main(["--split", "test_heldout", "--n", "50"])
    raise AssertionError("n=50 phai bi tu choi")
except SystemExit:
    pass
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    S.main(["--split", "test_heldout", "--n", "160"])  # n=160 hop le, stdout chi dem
out160 = TMP / "think_subset_test_heldout_n160.txt"
assert len(out160.read_text().splitlines()) == 160
assert "subset_n=160" in buf.getvalue() and "NHAC NHO" in buf.getvalue()
assert not any(i in buf.getvalue() for i in ids100[:5]), "stdout co note_id"
try:
    S.main(["--split", "test_heldout", "--n", "100"])  # file da ton tai -> tu choi
    raise AssertionError("phai tu choi ghi de")
except SystemExit:
    pass
SUB = out100b  # mau con dung cho cac buoc sau

# ---------- 3. Fake chat: off va on ----------
GOLD, KIDX = {}, {}
for _, r in cohort_t.iterrows():
    txt = str(r["note_text"])
    if txt not in KIDX:
        KIDX[txt] = len(KIDX)
    GOLD.setdefault(txt, {v: r[v] for v in P.VARIABLES})


def alt_value(text, var, gt):
    if pd.isna(gt):
        return None
    vals = E.numbers_in(E.get_contexts(text, var, "tight"))
    if not any(E.close(gt, x, E.PRIMARY_TOL) for x in vals):
        return None  # chi dat sai khi gia tri dung nam trong note (de thanh TEMPORAL)
    for x in vals:
        if not E.close(gt, x, E.PRIMARY_TOL):
            return x
    return None


def note_text_from(messages):
    return messages[-1]["content"].split("Clinical note:\n", 1)[1]


def make_chat(err_mod, think):
    def chat(model, messages):
        text = note_text_from(messages)
        k = KIDX[text]
        gold = GOLD[text]
        pred = {v: (None if pd.isna(gold[v]) else float(gold[v])) for v in P.VARIABLES}
        if k % err_mod == 0:  # loi TEMPORAL tren mot so note
            for v in P.VARIABLES:
                alt = alt_value(text, v, gold[v])
                if alt is not None:
                    pred[v] = alt
                    break
        resp = {"message": {"role": "assistant", "content": json.dumps(pred)},
                "prompt_eval_count": 1000 + k, "eval_count": 20 + k % 7}
        if think and k != 0:  # k == 0: khong co truong thinking -> thinking_chars = 0
            L = 30 + k
            resp["message"]["thinking"] = MARK + "r" * (L - len(MARK))
        return resp
    return chat


def think_len(k):
    return 0 if k == 0 else 30 + k


def fake_meta(model):
    return "0.40.2", "digestX", "Q4_K_M"


def load_sub(allow=True):
    ids = T.load_subset(SUB, "test_heldout")
    return T.load_cohort("test_heldout", ids, allow)


MODEL = "qwen3:8b"
cohort_sub = load_sub()
assert len(cohort_sub) == 100
off_fn = R.run_model(MODEL, cohort_sub, "test_heldout", chat_fn=make_chat(2, False), meta_fn=fake_meta)
on_fn = T.run_think(MODEL, cohort_sub, "test_heldout", chat_fn=make_chat(4, True), meta_fn=fake_meta)
assert off_fn.name == "v5_qwen3_8b_test_heldout_ctx16384.csv", off_fn.name
assert on_fn.name == "v5think_qwen3_8b_test_heldout_ctx16384.csv", on_fn.name
off_df = pd.read_csv(off_fn, dtype={"note_id": str})
on_df = pd.read_csv(on_fn, dtype={"note_id": str})
assert list(on_df.columns) == R.COLS + ["thinking_chars"], "cot file on khong dung"
assert list(off_df.columns) == R.COLS
assert len(R.latest_rows(on_df)) == 100 and len(R.latest_rows(off_df)) == 100

# thinking_chars dung do dai; khong luu noi dung
kidx_by_id = {r["note_id"]: KIDX[str(r["note_text"])] for _, r in cohort_sub.iterrows()}
for _, row in on_df.iterrows():
    assert int(row["thinking_chars"]) == think_len(kidx_by_id[row["note_id"]]), "thinking_chars sai"
for f in TMP.rglob("*"):
    if f.is_file():
        assert MARK.encode() not in f.read_bytes(), f"thinking bi ghi vao {f.name}"

# ---------- 4. Doi chieu nhan voi duong doc doc lap (eval_v5_1.label_rows) ----------
off_latest = R.latest_rows(off_df)
on_latest = R.latest_rows(on_df)
for v in E.ALL_VARS:
    ref = V1.label_rows(cohort_sub, on_latest, v, "tight", E.PRIMARY_TOL)
    ref_counts = pd.Series([lab for lab, _ in ref]).value_counts().to_dict()
    df_on = cohort_sub.merge(on_latest, on="note_id", how="inner", suffixes=("", "_run")).sort_values("note_id")
    labs, gts = C.label_arm(df_on, v)
    mine = pd.Series(labs).value_counts().to_dict()
    assert {k: int(x) for k, x in ref_counts.items()} == {k: int(x) for k, x in mine.items()}, f"nhan lech {v}"

# ---------- 5. So sanh paired: chay, khong in note_id ----------
# Sau khi chay tren mau con, so sanh phai cho ket qua; kiem stdout khong co note_id
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    C.main(["--models", MODEL, "--split", "test_heldout", "--subset", str(SUB), "--allow-heldout", "--B", "300"])
out_txt = buf.getvalue()
assert "PRE-REGISTERED SECONDARY EXPERIMENT" in out_txt and "DECISIONS 2026-10-11" in out_txt
assert "pooled-7" in out_txt
for nid in ids100:
    assert nid not in out_txt, "stdout co note_id"
assert MARK not in out_txt
assert "LengthLimit (thinking cham gioi han token) = 0/" in out_txt

# ---------- 5b. Sensitivity --exclude-length-limit: 5 note nhanh on cham gioi han -> bo o ca hai nhanh ----------
f_on = T.out_path(MODEL, "test_heldout")
orig_on = f_on.read_text()
extra = pd.read_csv(f_on, dtype={"note_id": str}).drop_duplicates("note_id", keep="last").head(5).copy()
for c_ in [c_ for c_ in extra.columns if c_.endswith("_pred")]:
    extra[c_] = None
extra["error"] = "LengthLimit"
extra.to_csv(f_on, mode="a", header=False, index=False)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    C.main(["--models", MODEL, "--split", "test_heldout", "--subset", str(SUB), "--allow-heldout", "--B", "100",
            "--exclude-length-limit"])
sens_txt = buf.getvalue()
assert "LengthLimit (thinking cham gioi han token) = 5/100" in sens_txt, sens_txt[:400]
assert "SENSITIVITY bo 5 note" in sens_txt and "con 95 note" in sens_txt
f_on.write_text(orig_on)

# so sanh tay tren nho: kiem so sanh pooled-7 temp_A = T/(M+T)
off_sub = off_latest.sort_values("note_id").reset_index(drop=True)
on_sub = on_latest.sort_values("note_id").reset_index(drop=True)
df_off = cohort_sub.merge(off_sub, on="note_id", how="inner", suffixes=("", "_run")).sort_values("note_id")
df_on = cohort_sub.merge(on_sub, on="note_id", how="inner", suffixes=("", "_run")).sort_values("note_id")
Tcnt = {"off": 0, "on": 0}
Mcnt = {"off": 0, "on": 0}
for name, d in (("off", df_off), ("on", df_on)):
    for v in C.POOL:
        labs, gts = C.label_arm(d, v)
        Tcnt[name] += int((labs == "TEMPORAL_ERROR").sum())
        Mcnt[name] += int((labs == "MATCH").sum())
assert Tcnt["off"] > 0, "fake khong tao loi temporal off"
assert Tcnt["on"] < Tcnt["off"], f"on phai it loi temporal hon off ({Tcnt})"

# ---------- 6. Hand-computed case (nho, dung ham thuan tuy) ----------
W1 = np.ones((1, 4))  # 1 mau bootstrap = toan bo -> CI = diem uoc luong
X_off = ["MATCH", "TEMPORAL_ERROR", "MODEL_ERROR", "NO_GT"]
X_on = ["MATCH", "MATCH", "TEMPORAL_ERROR", "NO_GT"]
Y_off = ["MATCH", "MATCH", "FABRICATION", "TEMPORAL_ERROR"]
Y_on = ["TEMPORAL_ERROR", "MATCH", "MATCH", "TEMPORAL_ERROR"]
gX = ["GROUNDED", "GROUNDED", "GROUNDED", "NO_GT"]
gY = ["GROUNDED", "GROUNDED", "STALE", "GROUNDED"]
ind_off = {"x": C.indicators(np.array(X_off, dtype=object), np.array(gX, dtype=object)),
           "y": C.indicators(np.array(Y_off, dtype=object), np.array(gY, dtype=object))}
ind_on = {"x": C.indicators(np.array(X_on, dtype=object), np.array(gX, dtype=object)),
          "y": C.indicators(np.array(Y_on, dtype=object), np.array(gY, dtype=object))}
# Bien x: match_G off=1/3 on=2/3 ; tempA off=1/2 on=1/3 ; tempB off=1/3 on=1/3
pm_off = C.metric_pairs(ind_off, ["x"])
pm_on = C.metric_pairs(ind_on, ["x"])
r = C.paired_metric(W1, pm_off["match_G"], pm_on["match_G"])
assert abs(r["est_off"] - 1 / 3) < 1e-12 and abs(r["est_on"] - 2 / 3) < 1e-12 and abs(r["diff"] - 1 / 3) < 1e-12
r = C.paired_metric(W1, pm_off["temp_A"], pm_on["temp_A"])
assert abs(r["est_off"] - 1 / 2) < 1e-12 and abs(r["est_on"] - 1 / 3) < 1e-12 and abs(r["diff"] + 1 / 6) < 1e-12
r = C.paired_metric(W1, pm_off["temp_B"], pm_on["temp_B"])
assert abs(r["est_off"] - 1 / 3) < 1e-12 and abs(r["est_on"] - 1 / 3) < 1e-12 and abs(r["diff"]) < 1e-12
assert abs(r["lo"]) < 1e-12 and abs(r["hi"]) < 1e-12  # W = 1 mau -> CI = diem
# Pooled (x + y): match_G off=3/6 on=3/6 ; tempA off=2/5 on=3/7 ; diff = 1/35
pm_off = C.metric_pairs(ind_off, ["x", "y"])
pm_on = C.metric_pairs(ind_on, ["x", "y"])
r = C.paired_metric(W1, pm_off["match_G"], pm_on["match_G"])
assert abs(r["est_off"] - 0.5) < 1e-12 and abs(r["est_on"] - 0.5) < 1e-12 and abs(r["diff"]) < 1e-12
r = C.paired_metric(W1, pm_off["temp_A"], pm_on["temp_A"])
assert abs(r["est_off"] - 0.4) < 1e-12 and abs(r["est_on"] - 3 / 7) < 1e-12, (r["est_off"], r["est_on"])
assert abs(r["diff"] - 1 / 35) < 1e-12
# Discordant Match tren dong GROUNDED: x gained=1 lost=0 ; y gained=0 lost=1 -> pooled 1/1
assert C.discordant(ind_off, ind_on, ["x"]) == (1, 0)
assert C.discordant(ind_off, ind_on, ["y"]) == (0, 1)
assert C.discordant(ind_off, ind_on, ["x", "y"]) == (1, 1)
# Bootstrap that: 2 mau, kiem tu dong co dinh seed
W_a = C.make_weights(4, 50, 2026)
W_b = C.make_weights(4, 50, 2026)
assert (W_a == W_b).all() and (W_a.sum(axis=1) == 4).all()
# Off va on giong het -> diff = 0, CI = [0, 0]
rr = C.paired_metric(W_a, pm_off["temp_A"], pm_off["temp_A"])
assert rr["diff"] == 0 and abs(rr["lo"]) < 1e-12 and abs(rr["hi"]) < 1e-12

# ---------- 7. Resume / retry / dung sau 3 loi lien tiep ----------
def flaky(fail_first):
    state = {"n": 0}
    good = make_chat(2, False)

    def chat(model, messages):
        state["n"] += 1
        if state["n"] <= fail_first:
            raise TimeoutError("fake timeout")
        return good(model, messages)
    return chat


f_r = R.run_model("qwen3:4b", cohort_sub, "test_heldout", chat_fn=flaky(2), meta_fn=fake_meta)
rows = pd.read_csv(f_r, dtype={"note_id": str})
assert len(rows) == 100 and (rows["error"] == "TimeoutError").sum() == 2
# chay lai: 2 note loi duoc xu ly lai, phan con lai bo qua
R.run_model("qwen3:4b", cohort_sub, "test_heldout", chat_fn=make_chat(2, False), meta_fn=fake_meta)
rows2 = R.latest_rows(pd.read_csv(f_r, dtype={"note_id": str}))
assert len(rows2) == 100 and (rows2["error"].fillna("") == "").all(), "resume v5 khong sua duoc loi tam thoi"

# dung sau 3 loi lien tiep (1.7b, think)
always_fail = flaky(10**9)
stopped = False
try:
    T.run_think("qwen3:1.7b", cohort_sub, "test_heldout", chat_fn=always_fail, meta_fn=fake_meta)
except SystemExit:
    stopped = True
assert stopped, "phai dung sau 3 loi lien tiep"
f_think17 = T.out_path("qwen3:1.7b", "test_heldout")
assert len(pd.read_csv(f_think17, dtype={"note_id": str})) == 3
# chay lai voi model tot: chi xu ly 3 note loi + phan con lai
T.run_think("qwen3:1.7b", cohort_sub, "test_heldout", chat_fn=make_chat(2, True), meta_fn=fake_meta)
lat = R.latest_rows(pd.read_csv(f_think17, dtype={"note_id": str}))
assert len(lat) == 100 and (lat["error"].fillna("") == "").all(), "resume khong hoan tat"

# loi model (ParseError) khong duoc chay lai: xong
def bad_json(model, messages):
    return {"message": {"content": "not json"}, "prompt_eval_count": 5, "eval_count": 3}
T.run_think("qwen3:14b", cohort_sub.head(3), "test_heldout", chat_fn=bad_json, meta_fn=fake_meta)
calls = {"n": 0}


def count_calls(model, messages):
    calls["n"] += 1
    return bad_json(model, messages)


T.run_think("qwen3:14b", cohort_sub.head(3), "test_heldout", chat_fn=count_calls, meta_fn=fake_meta)
assert calls["n"] == 0, "loi ParseError khong duoc chay lai"

# ---------- 7b. cham gioi han token (done_reason=length) = LengthLimit, khong chay lai ----------
def runaway(model, messages):
    calls["n"] += 1
    return {"message": {"content": "{\"creatin", "thinking": "x" * 50}, "done_reason": "length",
            "prompt_eval_count": 5, "eval_count": T.NUM_PREDICT}


calls["n"] = 0
T.run_think("qwen3:4b", cohort_sub.head(3), "test_heldout", chat_fn=runaway, meta_fn=fake_meta)
f_len = T.out_path("qwen3:4b", "test_heldout")
assert set(pd.read_csv(f_len)["error"]) == {"LengthLimit"}
T.run_think("qwen3:4b", cohort_sub.head(3), "test_heldout", chat_fn=runaway, meta_fn=fake_meta)
assert calls["n"] == 3, "LengthLimit khong duoc chay lai"
assert T.is_done("LengthLimit") and not T.is_done("ReadTimeout")

# ---------- 8. think_chat payload: giong R.http_chat, chi khac think va timeout ----------
captured = []


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class _Stub:
    def post(self, url, timeout, json):
        captured.append({"url": url, "timeout": timeout, "json": json})
        return _Resp({"message": {"content": "{}"}})


msgs = P.build_messages("NOTE X")
saved_T, saved_R = T.requests, R.requests
T.requests, R.requests = _Stub(), _Stub()
try:
    T.think_chat("qwen3:8b", msgs)
    R.http_chat("qwen3:8b", msgs)
finally:
    T.requests, R.requests = saved_T, saved_R
pt, pr = captured[0], captured[1]
assert pt["url"].endswith("/api/chat") and pt["timeout"] == T.TIMEOUT
assert pt["json"]["think"] is True and pr["json"]["think"] is False
assert pt["json"]["format"] == P.SCHEMA and pt["json"]["options"] == {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": T.NUM_PREDICT}
assert pt["json"]["messages"] == msgs
# Khac biet co chu dich: think va gioi han token (num_predict); con lai phai giong het.
a_ = {k: v for k, v in pt["json"].items() if k != "think"}
a_["options"] = {k: v for k, v in a_["options"].items() if k != "num_predict"}
b_ = {k: v for k, v in pr["json"].items() if k != "think"}
assert a_ == b_ and pt["timeout"] != pr["timeout"] and pt["timeout"] == T.TIMEOUT

# ---------- 9. G6 ----------
ids_all = T.load_subset(SUB, "test_heldout")
try:
    T.load_cohort("test_heldout", ids_all, False)
    raise AssertionError("G6: phai chan held-out")
except SystemExit:
    pass
try:
    C.main(["--models", MODEL, "--split", "test_heldout", "--subset", str(SUB)])
    raise AssertionError("G6: compare phai chan held-out")
except SystemExit:
    pass
try:
    T.main(["--models", MODEL, "--split", "test_heldout", "--subset", str(SUB)])
    raise AssertionError("G6: run_think phai chan held-out")
except SystemExit:
    pass

# subset sai ten / khac split -> tu choi
bad_name = TMP / "mau_sai_ten.txt"
bad_name.write_text(SUB.read_text())
try:
    T.load_subset(bad_name, "test_heldout")
    raise AssertionError("phai tu choi ten file")
except SystemExit:
    pass

# ---------- 10. summarize khong in note_id ----------
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    T.summarize_think(MODEL, on_fn)
s_txt = buf.getvalue()
assert "thinking_chars median/max" in s_txt and "eval_count median/max" in s_txt
for nid in ids100[:10]:
    assert nid not in s_txt
assert MARK not in s_txt

shutil.rmtree(TMP, ignore_errors=True)
print("PASS test_think_v5.py")
