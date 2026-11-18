"""Test env_snapshot.py bang ham gia (khong goi Ollama that, khong dung --ollama, khong ghi outputs/)."""
import contextlib
import hashlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_snapshot as E


class Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def sha(b):
    return hashlib.sha256(b).hexdigest()


tmp = Path(tempfile.mkdtemp())
try:
    (tmp / "b_script.py").write_bytes(b"x = 1\n")
    (tmp / "a_script.py").write_bytes(b"y = 2\n")
    (tmp / "notes.txt").write_text("khong phai .py")

    # 1. khong --ollama: co package, SHA sap xep theo ten, khong co phan ollama
    txt = E.build_snapshot(ollama=False, scripts_dir=tmp)
    assert "pandas: " in txt and "requests: " in txt and "ollama: bo qua" in txt
    assert f"  {sha(b'y = 2' + chr(10).encode())}  a_script.py" in txt
    assert f"  {sha(b'x = 1' + chr(10).encode())}  b_script.py" in txt
    assert txt.index("a_script.py") < txt.index("b_script.py") and "notes.txt" not in txt
    assert "sha256 (2 file" in txt and "ollama:\n" not in txt

    # 2. --ollama voi ham gia: dung URL, GET, timeout 10; liet ke model + digest + quant
    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return Resp({"models": [{"name": "qwen3:4b", "digest": "abc",
                                 "details": {"quantization_level": "Q4_K_M"}}]})

    txt2 = E.build_snapshot(ollama=True, cli=lambda: "ollama version is 0.0.0", get=fake_get, scripts_dir=tmp)
    assert calls == [(E.OLLAMA_URL + "/api/tags", 10)], calls
    assert "ollama version is 0.0.0" in txt2 and "qwen3:4b | digest=abc | quant=Q4_K_M" in txt2

    # 3. Ollama khong truy cap duoc: bo qua, khong nem loi
    def dead_get(url, timeout):
        raise ConnectionError("refused")

    txt3 = E.build_snapshot(ollama=True, cli=lambda: "x", get=dead_get, scripts_dir=tmp)
    assert "ConnectionError" in txt3 and "bo qua" in txt3 and "qwen3" not in txt3

    # 4. main ghi file --out (khong --ollama), in ra stdout
    out_file = tmp / "snap" / "env_snapshot.txt"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(["--out", str(out_file)])
    assert rc == 0 and out_file.is_file()
    assert out_file.read_text(encoding="utf-8").startswith("date: ")
    assert "date: " in buf.getvalue() and "da ghi: env_snapshot.txt" in buf.getvalue()
finally:
    shutil.rmtree(tmp)
print("PASS")
