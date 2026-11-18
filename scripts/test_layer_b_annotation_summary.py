"""Test layer_b_annotation_summary.py tren CSV synthetic."""
import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_b_annotation_summary as S

tmp = Path(tempfile.mkdtemp())
p = tmp / "a.csv"
rows = []


def save(nid, ts, rnd=1, **kw):
    for var in S.VARIABLES:
        v, ab, un = kw.get(var, ("1.0", 0, 0))
        rows.append(dict(note_id=nid, variable=var, value=v, absent=ab, uncertain=un,
                         annotator_round=rnd, timestamp=ts, seconds=""))


save("n1", "2026-10-13T10:00:00Z", creatinine=("1.2", 0, 1), sodium=("", 1, 0))
save("n1", "2026-10-13T11:00:00Z", creatinine=("1.2", 0, 0), sodium=("", 1, 0))      # unc 1->0
save("n2", "2026-10-13T12:00:00Z", alt=("30", 0, 0))
save("n2", "2026-10-14T09:00:00Z", alt=("35", 0, 0), inr=("", 1, 1))                  # doi gt; inr 1.0->absent + unc 0->1
save("n3", "2026-10-14T09:30:00Z", rnd=2)                                             # vong khac: bo qua
with open(p, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["note_id", "variable", "value", "absent", "uncertain", "annotator_round", "timestamp", "seconds"])
    w.writeheader()
    w.writerows(rows)

h = S.load_states(p, 1)
text = S.summarize(h)
assert "note co dong luu: 2; luu du 8 bien: 2" in text, text
assert "note luu >=2 lan: 2/2" in text, text
lines = {l.split()[0]: l.split() for l in text.splitlines() if l.strip() and l.split()[0] in S.VARIABLES + ["TONG"]}
# phan B: creatinine 1 o doi (unc 1->0); alt 1 o doi (doi gt); inr 1 o doi (co gt->absent + unc 0->1)
bsec = text.split("B. LICH SU")[1]
bl = {l.split()[0]: l.split() for l in bsec.splitlines() if l.strip() and l.split()[0] in S.VARIABLES + ["TONG"]}
assert bl["creatinine"][1] == "1" and bl["creatinine"][2] == "1", bl["creatinine"]
assert bl["alt"][1] == "1" and bl["alt"][-1] == "1", bl["alt"]
assert bl["inr"][1] == "1" and bl["inr"][3] == "1" and bl["inr"][5] == "1", bl["inr"]
assert bl["TONG"][1] == "3", bl["TONG"]
assert "ngay luu (UTC): 2026-10-13 .. 2026-10-14 (2 ngay" in text, text
# trang thai cuoi: sodium absent 2, inr absent 1 & unc 1
asec = text.split("B. LICH SU")[0]
al = {l.split()[0]: l.split() for l in asec.splitlines() if l.strip() and l.split()[0] in S.VARIABLES}
assert al["sodium"][2] == "1", al["sodium"]
assert al["inr"][2] == "1" and al["inr"][4] == "1" and al["inr"][5] == "1", al["inr"]
# khong ro ri gia tri hay note_id
assert "n1" not in text and "35" not in text.replace("2026", "")
# --out va chan note_id
out = tmp / "o.txt"
assert S.main(["--annotations", str(p), "--out", str(out)]) == 0 and out.read_text().startswith("Layer B")
assert S.main(["--annotations", str(p), "--out", str(tmp / "o.csv")]) == 2
print("PASS layer_b_annotation_summary")
