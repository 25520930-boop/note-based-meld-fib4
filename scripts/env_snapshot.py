#!/usr/bin/env python3
"""Anh chup moi truong chay: ngay, OS, Python, phien ban goi, SHA-256 cua moi scripts/*.py. File moi.

In ra stdout VA ghi outputs/env_snapshot.txt (hoac --out). Khong doc file du lieu.
Chi goi Ollama khi co --ollama: `ollama --version` va GET /api/tags (timeout 10 s). Khong co Ollama -> ghi "bo qua".
Khong dung --ollama trong test.

Chay: python3 scripts/env_snapshot.py [--ollama] [--out <file>]
"""
import argparse
import hashlib
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import requests

SCRIPTS = Path(__file__).resolve().parent
WORKSPACE = SCRIPTS.parent
DEFAULT_OUT = WORKSPACE / "outputs" / "env_snapshot.txt"
PACKAGES = ["pandas", "numpy", "scipy", "statsmodels", "matplotlib", "requests"]
OLLAMA_URL = "http://localhost:11434"


def package_lines():
    out = []
    for p in PACKAGES:
        try:
            v = metadata.version(p)
        except metadata.PackageNotFoundError:
            v = "CHUA CAI"
        out.append(f"{p}: {v}")
    return out


def ollama_cli_version():
    """Dong dau ra cua `ollama --version`; khong co CLI -> ghi chu."""
    try:
        r = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=10)
    except FileNotFoundError:
        return "ollama CLI khong co trong PATH"
    except subprocess.TimeoutExpired:
        return "ollama --version: timeout"
    text = (r.stdout + r.stderr).strip()
    return text or f"ollama --version: exit {r.returncode}, khong co dau ra"


def ollama_tag_lines(url=OLLAMA_URL, get=requests.get):
    """GET /api/tags. Khong truy cap duoc -> mot dong ghi chu (chi in ten loi, khong in URL/noi dung)."""
    try:
        r = get(url.rstrip("/") + "/api/tags", timeout=10)
        r.raise_for_status()
        models = r.json()["models"]
    except Exception as e:
        return [f"Ollama khong truy cap duoc hoac phan hoi khong hop le ({type(e).__name__}); bo qua"]
    lines = [f"so model local: {len(models)}"]
    for m in models:
        det = m.get("details") or {}
        lines.append(f"{m.get('name')} | digest={m.get('digest')} | quant={det.get('quantization_level')}")
    return lines


def sha_lines(scripts_dir=SCRIPTS):
    files = sorted(Path(scripts_dir).glob("*.py"), key=lambda p: p.name)
    return [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in files]


def build_snapshot(ollama=False, ollama_url=OLLAMA_URL, cli=ollama_cli_version, get=requests.get,
                   scripts_dir=SCRIPTS):
    lines = [f"date: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             f"platform: {platform.platform()}",
             f"python: {sys.version.replace(chr(10), ' ')}",
             "", "packages:"]
    lines += ["  " + x for x in package_lines()]
    if ollama:
        lines += ["", "ollama:", "  " + cli()]
        lines += ["  " + x for x in ollama_tag_lines(ollama_url, get)]
    else:
        lines += ["", "ollama: bo qua (chay voi --ollama de ghi)"]
    shas = sha_lines(scripts_dir)
    lines += ["", f"scripts/*.py sha256 ({len(shas)} file, sap xep theo ten):"]
    lines += ["  " + x for x in shas]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ghi anh chup moi truong (phien ban, SHA-256 scripts).")
    ap.add_argument("--ollama", action="store_true", help="them ollama --version va danh sach model local (GET)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="file ghi ra (mac dinh outputs/env_snapshot.txt)")
    a = ap.parse_args(argv)
    text = build_snapshot(ollama=a.ollama)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print(f"da ghi: {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
