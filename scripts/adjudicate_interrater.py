#!/usr/bin/env python3
"""Layer B inter-rater ADJUDICATION tool (local, 127.0.0.1 random port). New file.

Shows only the disagreement cells of the two Layer B readings. The disagreement rule is the
one in scripts/layer_b_interrater.py (imported, not copied): unit = note x variable over notes
fully annotated (8 variables) by both; a cell disagrees if exactly one reader marked it absent,
or both gave a value and |v1 - v2| > tolerance (0.1).

One page per cell: note text (keyword highlight, display only), the variable name, and two
readings labelled "Reading A" and "Reading B". Which reader produced which reading is hidden:
the mapping is a fixed pseudo-random function of the seed (--seed, default 20261107) and the cell.
The page does NOT show the reader of either reading, the structured reference value, model
predictions, or uncertain flags. Cell order is also shuffled by the seed.

Choices: A | B | neither_value (enter the number) | neither_absent | cannot_tell.
cannot_tell REQUIRES one reason code from a fixed list (radio buttons, no free text):
  ambiguous_value | unclear_latest | unreadable_text | other
The server refuses to save cannot_tell without a valid code. The reason is stored as "" for every
other choice. Rows written before the reason column existed are still read (reason = "").
Each save is appended at once and the cell is locked afterwards. Restarting resumes from the file.

Output: <DATA_DIR>/layer_b_interrater_adjudication.csv, columns
  note_id, variable, choice, value, shown_A_source, adjudicator_role, timestamp, reason
  shown_A_source (1 or 2) is the hidden mapping of Reading A (1 = first reader file, 2 = second).
  It is written for the summary only and is never shown on the page.
  reason: one of the four codes above when choice = cannot_tell; empty otherwise.
  An old file without the reason column is rewritten once (atomically, reason = "" on every
  existing row, no other change) before the first new save.

Inputs (relative paths go in the data dir):
  default: one file (layer_b_annotations.csv) holding both readers: --round1 1 (reader 1), --round2 2 (reader 2)
  or:      --file1 F1 --round1 1 --file2 F2 --round2 1 (two separate files, as layer_b_interrater.py)

Blindness: no note_id, value, or reader label is printed. Stdout shows the URL and counts only.

Launch (replace the placeholders):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/adjudicate_interrater.py --adjudicator-role <physician|annotator1|other>

G6 note: annotate_layer_b.py has no --allow-heldout mechanism, so this tool has none either.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import annotate_layer_b as AL  # noqa: E402  (frozen: import only; CSS/JS/labels/notes loader)
import layer_b_interrater as IR  # noqa: E402  (frozen: import only; disagreement definition)

ADJ_FILE = "layer_b_interrater_adjudication.csv"
FIELDS = ["note_id", "variable", "choice", "value", "shown_A_source", "adjudicator_role", "timestamp", "reason"]
CHOICES = [
    ("A", "Reading A"),
    ("B", "Reading B"),
    ("neither_value", "neither: the note gives a different value (enter it)"),
    ("neither_absent", "neither: the variable is not recorded in the note"),
    ("cannot_tell", "cannot tell from the note"),
]
CHOICE_CODES = {c for c, _ in CHOICES}
CHOICE_TEXT = dict(CHOICES)
REASONS = [
    ("ambiguous_value", "the value is vague: the note does not say which test it belongs to"),
    ("unclear_latest", "several values and it is not clear which one is the latest"),
    ("unreadable_text", "the text is cut off or garbled"),
    ("other", "other reason"),
]
REASON_CODES = {c for c, _ in REASONS}
REASON_TEXT = dict(REASONS)
ROLES = ("physician", "annotator1", "other")
DEFAULT_SEED = 20261107
DEFAULT_TOL = 0.1
ABSENT_TEXT = "not recorded in the note"
NO_VALUE_TEXT = "(no value recorded)"
ABS_KIND = "absent_present"
VAL_KIND = "value_diff"

EXTRA_CSS = """
.radios label { display: block; font-size: 14px; margin: 4px 0; }
.locked { color: #555; font-size: 14px; }
.step { font-size: 13px; color: #2d3e50; font-weight: 600; margin-bottom: 6px; }
.legend { font-size: 12px; color: #444; margin: 0 0 8px 0; }
"""
KEY_JS = r"""
(function () {
  document.addEventListener("keydown", function (ev) {
    if (ev.isComposing) return;
    var isEnter = ev.code === "Enter" || ev.code === "NumpadEnter" || ev.key === "Enter";
    if (!((ev.ctrlKey || ev.metaKey) && isEnter)) return;
    var btn = document.querySelector("form.form button.primary");
    if (!btn) return;
    ev.preventDefault();
    btn.click();
  });
})();
"""
LEGEND = '<p class="legend">Tab / Shift+Tab: move between options. Ctrl/Cmd+Enter: save.</p>'


# ---------- shared helpers (also used by the summary script) ----------

def resolve(ddir: Path, name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() else ddir / p


def load_table(ddir: Path, file1: str, round1: str, file2: str, round2: str, tol: float):
    """Pair table from layer_b_interrater.pair_table (same definition as the inter-rater report)."""
    p1, p2 = resolve(ddir, file1), resolve(ddir, file2)
    for p in (p1, p2):
        if not p.exists():
            sys.exit(f"Missing input file {p.name}")
    d1, d2 = IR.load(p1, str(round1)), IR.load(p2, str(round2))
    return IR.pair_table(d1, d2, tol)


def _digest(seed, *parts) -> bytes:
    return hashlib.sha256("|".join([str(seed), *map(str, parts)]).encode("utf-8")).digest()


def shown_a_source(seed, nid: str, var: str) -> int:
    """Hidden: which reader's value is shown as Reading A (1 or 2). Fixed by seed and cell."""
    return 1 if _digest(seed, "AB", nid, var)[0] % 2 == 0 else 2


def fmt_value(v: float) -> str:
    return format(v, "g")


def disagreement_cells(m, seed: int):
    """Cells that disagree (layer_b_interrater definition), in a seed-shuffled order."""
    cells = []
    for r in m[~m["agree"]].to_dict("records"):
        nid, var = str(r["note_id"]), str(r["variable"])
        a1, a2 = bool(r["absent_b_1"]), bool(r["absent_b_2"])
        cells.append({
            "note_id": nid,
            "variable": var,
            "kind": ABS_KIND if a1 != a2 else VAL_KIND,
            "absent": {1: a1, 2: a2},
            "value": {1: float(r["value_f_1"]), 2: float(r["value_f_2"])},
            "shown_a": shown_a_source(seed, nid, var),
        })
    cells.sort(key=lambda c: _digest(seed, "ORDER", c["note_id"], c["variable"]))
    return cells


def _reading_text(cell, src: int) -> str:
    if cell["absent"][src]:
        return ABSENT_TEXT
    v = cell["value"][src]
    return NO_VALUE_TEXT if math.isnan(v) else fmt_value(v)


def readings(cell):
    """(text of Reading A, text of Reading B). A = reader shown_a; B = the other reader."""
    a = cell["shown_a"]
    return _reading_text(cell, a), _reading_text(cell, 3 - a)


def _valid_value(raw: str):
    try:
        x = float(raw)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x >= 0 else None


# ---------- storage ----------

class AdjStore:
    """Append-only CSV. Latest row per (note_id, variable) wins. Cells are locked once saved."""

    def __init__(self, path: Path):
        self.path = path
        self.latest = {}  # (note_id, variable) -> row dict (strings)
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        with open(self.path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.latest[(row["note_id"], row["variable"])] = row

    def record(self, nid, var):
        return self.latest.get((nid, var))

    def _upgrade_header(self):
        """Old file without the reason column: rewrite once, atomically, adding reason = "" to every
        existing row. No other change. Files already in the current format are not touched."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with open(self.path, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            if "reason" in (rd.fieldnames or []):
                return
            rows = list(rd)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                out = {k: r.get(k, "") for k in FIELDS}
                out["reason"] = ""
                w.writerow(out)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def append(self, nid, var, choice, value, shown_a, role, reason=""):
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._upgrade_header()
        new_file = (not self.path.exists()) or self.path.stat().st_size == 0
        row = {"note_id": nid, "variable": var, "choice": choice, "value": value,
               "shown_A_source": str(shown_a), "adjudicator_role": role, "timestamp": ts,
               "reason": reason}
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
        self.latest[(nid, var)] = row


class AdjState:
    def __init__(self, cells, notes, store: AdjStore, role: str):
        self.cells = cells
        self.notes = notes
        self.store = store
        self.role = role
        self.lock = threading.Lock()

    def saved(self, c) -> bool:
        return self.store.record(c["note_id"], c["variable"]) is not None

    def done_count(self) -> int:
        return sum(1 for c in self.cells if self.saved(c))

    def first_undone(self) -> int:
        for i, c in enumerate(self.cells):
            if not self.saved(c):
                return i
        return len(self.cells)


# ---------- HTML ----------

def _h(x) -> str:
    return html.escape(str(x), quote=True)


def _note_panel(nid: str, text: str) -> str:
    data_json = (
        json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    return (
        '<div class="note">'
        '<label class="hl"><input type="checkbox" id="hl" checked> Highlight lab keywords</label>'
        f'<div class="noteid">note_id: {_h(nid)}</div>'
        '<pre id="note"></pre>'
        '<script type="application/json" id="note-data">' + data_json + "</script>"
        "</div>"
    )


def _panel(idx: int, app: AdjState, c, prefill=None, errors=None) -> str:
    label = AL.VAR_LABELS.get(c["variable"], c["variable"])
    ta, tb = readings(c)
    table = (
        "<table>"
        f"<tr><th>Reading A</th><td>{_h(ta)}</td></tr>"
        f"<tr><th>Reading B</th><td>{_h(tb)}</td></tr>"
        "</table>"
    )
    head = f"<div><strong>Variable: {_h(label)}</strong></div>"
    rec = app.store.record(c["note_id"], c["variable"])
    if rec is not None:
        shown = CHOICE_TEXT.get(rec["choice"], rec["choice"])
        if rec["choice"] == "neither_value":
            shown += f" ({rec['value']})"
        if rec["choice"] == "cannot_tell" and rec.get("reason"):
            shown += f" (reason: {REASON_TEXT.get(rec['reason'], rec['reason'])})"
        nxt = f'<p><a href="/?i={idx + 1}">Next</a></p>'
        return (
            '<form class="form" onsubmit="return false;">'
            '<div class="step">Saved (locked)</div>' + head + table +
            f'<p class="locked">Saved answer: {_h(shown)}</p>' + nxt + "</form>"
        )
    chosen, raw, why = prefill if prefill else ("", "", "")
    err_html = ""
    if errors:
        items = "".join(f"<li>{_h(e)}</li>" for e in errors)
        err_html = f'<div class="err"><strong>Not saved.</strong><ul>{items}</ul></div>'
    opts = []
    for code, text in CHOICES:
        checked = " checked" if chosen == code else ""
        if code == "neither_value":
            inp = (f'<input type="number" step="any" min="0" name="value" '
                   f'value="{_h(raw)}" aria-label="value">')
            opts.append(f'<label><input type="radio" name="choice" value="{code}"{checked}> {_h(text)} {inp}</label>')
        else:
            opts.append(f'<label><input type="radio" name="choice" value="{code}"{checked}> {_h(text)}</label>')
    ropts = []
    for code, text in REASONS:
        checked = " checked" if why == code else ""
        ropts.append(f'<label><input type="radio" name="reason" value="{code}"{checked}> {_h(text)}</label>')
    reason_html = (
        '<div class="step">Only if you chose "cannot tell from the note": pick one reason (required).</div>'
        '<div class="radios">' + "".join(ropts) + "</div>"
    )
    return (
        '<form class="form" method="post" action="/save">'
        + err_html +
        '<div class="step">Adjudication: which reading does the note text support?</div>'
        + LEGEND + head + table +
        f'<input type="hidden" name="idx" value="{idx}">'
        '<div class="radios">' + "".join(opts) + "</div>"
        + reason_html +
        '<div class="buttons" style="margin-top:12px"><button class="primary" type="submit">Save and next</button></div>'
        "</form>"
    )


def render_page(app: AdjState, idx: int, prefill=None, errors=None) -> str:
    n = len(app.cells)
    head = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Layer B adjudication</title>"
        f"<style>{AL.CSS}{EXTRA_CSS}</style></head><body>"
        '<header><strong>Layer B adjudication</strong>'
        f'<span class="meta">Completed {app.done_count()}/{n}</span>'
        f'<span class="meta">Item {min(idx + 1, n)} of {n}</span></header>'
    )
    if idx >= n:
        body = (
            f'<div class="wrap"><div class="note"><p>All {n} items have an answer saved.</p>'
            f'<p><a href="/?i={max(n - 1, 0)}">Back to the last item</a></p></div></div>'
        )
        return head + body + "</body></html>"
    c = app.cells[idx]
    text = app.notes.get(c["note_id"], "")
    panel = _panel(idx, app, c, prefill=prefill, errors=errors)
    back = f'<a href="/?i={idx - 1}">Back</a>' if idx > 0 else ""
    body = (
        '<div class="wrap">' + _note_panel(c["note_id"], text) +
        f'<div class="form">{panel}<p>{back}</p></div></div>'
        f"<script>{AL.JS}{KEY_JS}</script>"
    )
    return head + body + "</body></html>"


class Handler(BaseHTTPRequestHandler):
    server_version = "LayerBAdj"
    sys_version = ""

    def log_message(self, format, *args):  # never log request lines
        return

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, ctype="text/html; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "form-action 'self'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str):
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._host_ok():
            return self._send(400, b"bad host", "text/plain; charset=utf-8")
        url = urlparse(self.path)
        if url.path != "/":
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        app: AdjState = self.server.app
        q = parse_qs(url.query)
        with app.lock:
            n = len(app.cells)
            if "i" in q:
                try:
                    idx = int(q["i"][0])
                except ValueError:
                    idx = 0
                idx = min(max(idx, 0), n)
            else:
                idx = app.first_undone()
            page = render_page(app, idx)
        return self._send(200, page.encode("utf-8"))

    def do_POST(self):
        if not self._host_ok():
            return self._send(400, b"bad host", "text/plain; charset=utf-8")
        if urlparse(self.path).path != "/save":
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > AL.MAX_BODY:
            return self._send(413, b"too large", "text/plain; charset=utf-8")
        raw = self.rfile.read(length).decode("utf-8", "replace")
        form = {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}
        app: AdjState = self.server.app
        with app.lock:
            n = len(app.cells)
            try:
                idx = int(form.get("idx", ""))
            except ValueError:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            if not 0 <= idx < n:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            if form.get("action", "save") != "save":
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            c = app.cells[idx]
            if app.saved(c):
                page = render_page(app, idx, errors=["This item is already saved (locked)."])
                return self._send(409, page.encode("utf-8"))
            choice = form.get("choice", "")
            raw_val = form.get("value", "").strip()
            raw_reason = form.get("reason", "").strip()
            errors = []
            if choice not in CHOICE_CODES:
                errors.append("Choose one option.")
            value = ""
            if choice == "neither_value":
                x = _valid_value(raw_val)
                if x is None:
                    errors.append("Enter a valid non-negative number for the 'neither' value.")
                else:
                    value = repr(x)
            reason = ""
            if choice == "cannot_tell":
                if raw_reason in REASON_CODES:
                    reason = raw_reason
                else:
                    errors.append("For 'cannot tell from the note', choose one reason.")
            if errors:
                page = render_page(app, idx, prefill=(choice, raw_val, raw_reason if choice == "cannot_tell" else ""),
                                   errors=errors)
                return self._send(400, page.encode("utf-8"))
            app.store.append(c["note_id"], c["variable"], choice, value, c["shown_a"], app.role, reason)
            return self._redirect(f"/?i={idx + 1}")


def main(argv=None, data_dir=None, block=True):
    ap = argparse.ArgumentParser(description="Layer B inter-rater adjudication (local, 127.0.0.1 only).")
    ap.add_argument("--file", default=AL.DEFAULT_OUT,
                    help="one file with both readers (used when --file1/--file2 are not given)")
    ap.add_argument("--file1", default=None)
    ap.add_argument("--round1", default="1", help="annotator_round of reader 1 (default 1)")
    ap.add_argument("--file2", default=None)
    ap.add_argument("--round2", default="2", help="annotator_round of reader 2 (default 2; use 1 with --file2 if its own file is round 1)")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOL)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--adjudicator-role", required=True, choices=ROLES)
    ap.add_argument("--out", default=ADJ_FILE, help="output CSV (relative: data dir)")
    a = ap.parse_args(argv)

    ddir = AL.resolve_data_dir(data_dir)
    file1 = a.file1 or a.file
    file2 = a.file2 or a.file
    m = load_table(ddir, file1, a.round1, file2, a.round2, a.tolerance)
    cells = disagreement_cells(m, a.seed)

    _, notes = AL.load_notes(ddir)
    missing = sum(1 for c in cells if c["note_id"] not in notes)
    if missing:
        sys.exit(f"{missing} disagreement note(s) not found in the notes file; stop.")
    for c in cells:
        c["text"] = notes[c["note_id"]]

    store = AdjStore(resolve(ddir, a.out))
    app = AdjState(cells, {c["note_id"]: c["text"] for c in cells}, store, a.adjudicator_role)
    kinds = Counter(c["kind"] for c in cells)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.app = app
    port = server.server_address[1]
    print(f"Layer B interrater adjudication: http://127.0.0.1:{port}/")
    print(f"Disagreement cells: {len(cells)} (absent vs present: {kinds[ABS_KIND]}; "
          f"both present, value differs: {kinds[VAL_KIND]}). Completed: {app.done_count()}/{len(cells)}. "
          f"Adjudicator role: {a.adjudicator_role}.")
    print("Stop with Ctrl-C.")
    sys.stdout.flush()
    if not block:
        return server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return server


if __name__ == "__main__":
    main()
