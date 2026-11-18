#!/usr/bin/env python3
"""Local-only manual annotation tool for Layer B (text-supported ground truth).

The annotator reads one discharge note at a time and records, for each of 8
lab variables, the most recent numeric value documented in the note text, or
marks the variable as absent. Optional per-variable "uncertain" flag.

Blindness: the notes file is loaded with usecols=["note_id", "note_text"]
only. No ground-truth lab column and no model prediction file is ever read.
The page never pre-fills a value, never ranks or suggests a value. The only
aids are neutral: click-to-fill (click a number in the note to copy it into the
focused field, nothing else changes), keyboard shortcuts, and a keyword
highlight that is display-only.

Launch (replace the placeholders; the data dir is the directory holding
mimic_cohort_500.csv):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/annotate_layer_b.py --ids <IDS_FILE> --round 1 [--out layer_b_annotations.csv]

Round 2 (intra-rater re-annotation, days later): same command with --round 2.
Round-1 answers are never shown in round 2. Note order in round 2 is shuffled
with a fixed seed.

Timing: the browser measures seconds from page load to a successful save and
sends it as a hidden field. It is written to the trailing column "seconds" of the
output CSV (empty when not measured). Files created before this column existed
keep their 7-column header; timing is then not written to them (see startup note).

Server binds to 127.0.0.1 on a random free port. Stdout shows only the URL
and counts; note text and entered values are never printed. On Ctrl-C it prints
the median seconds per note for this session (aggregate only).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
import os
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

VARIABLES = ["creatinine", "bilirubin", "sodium", "inr", "albumin", "ast", "alt", "platelet"]
VAR_LABELS = {
    "creatinine": "Creatinine",
    "bilirubin": "Bilirubin (total)",
    "sodium": "Sodium",
    "inr": "INR",
    "albumin": "Albumin",
    "ast": "AST",
    "alt": "ALT",
    "platelet": "Platelet count",
}
NOTES_FILE = "mimic_cohort_500.csv"
DEFAULT_OUT = "layer_b_annotations.csv"
FIELDS = ["note_id", "variable", "value", "absent", "uncertain", "annotator_round", "timestamp"]
TIMING_FIELD = "seconds"  # appended at the END of the schema; FIELDS itself is unchanged for readers
WRITE_FIELDS = FIELDS + [TIMING_FIELD]
SECONDS_RE = re.compile(r"\d{1,6}(?:\.\d{1,3})?")
ROUND2_SEED = 20261011  # fixed seed for round-2 note order (round 1 keeps list order)
MAX_BODY = 64 * 1024
FILL_HINT = "chon o truoc"

# Client-side highlight of lab keywords (display only, never stored).
HIGHLIGHT_JS_REGEX = (
    r"\b(creat\w*|cr|bilirubin|(?:t|tot)\.?\s?bili\w*|bili|sodium|na|inr|albumin|alb|ast|alt"
    r"|sgot|sgpt|platelets?|plt)\b"
)

CSS = r"""
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 0; color: #222; background: #fafafa; }
header { padding: 10px 16px; background: #2d3e50; color: #fff; display: flex; gap: 24px; align-items: baseline; }
header .meta { opacity: 0.85; font-size: 14px; }
.wrap { display: flex; gap: 16px; padding: 16px; align-items: flex-start; }
.note { flex: 1 1 55%; background: #fff; border: 1px solid #ddd; border-radius: 4px; padding: 10px; }
.note pre { white-space: pre-wrap; word-wrap: break-word; font-family: Menlo, Consolas, monospace; font-size: 13px; line-height: 1.4; margin: 8px 0 0 0; max-height: 80vh; overflow-y: auto; }
.note mark { background: #ffe68a; padding: 0 1px; }
.note .num { cursor: pointer; border-radius: 2px; padding: 1px 3px; margin: 0 -3px; }
.note .num:hover { background: #e6eefb; outline: 1px solid #9db7e8; }
.form { flex: 1 1 40%; background: #fff; border: 1px solid #ddd; border-radius: 4px; padding: 10px 14px; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 6px 4px; border-bottom: 1px solid #eee; font-size: 14px; }
th { font-weight: 600; width: 36%; }
input[type=number] { width: 120px; padding: 4px; font-size: 14px; }
.buttons { margin-top: 14px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
button { padding: 8px 14px; font-size: 14px; cursor: pointer; }
button.primary { background: #2d6cdf; color: #fff; border: none; border-radius: 3px; }
button.secondary { background: #eee; border: 1px solid #bbb; border-radius: 3px; }
.err { background: #fdecea; border: 1px solid #e0a19b; color: #7a1f17; padding: 8px 12px; border-radius: 3px; }
.err ul { margin: 4px 0 0 18px; padding: 0; }
.noteid { font-size: 12px; color: #666; }
.hl { font-size: 13px; color: #444; }
.legend { font-size: 12px; color: #444; margin: 0 0 8px 0; }
.hint { font-size: 13px; color: #7a1f17; }
"""

JS = r"""
(function () {
  var data = JSON.parse(document.getElementById("note-data").textContent);
  var pre = document.getElementById("note");
  var box = document.getElementById("hl");
  var re = new RegExp("%s", "gi");
  function render() {
    pre.textContent = "";
    if (!box.checked) { pre.textContent = data; return; }
    re.lastIndex = 0;
    var last = 0, m;
    while ((m = re.exec(data)) !== null) {
      if (m.index > last) pre.appendChild(document.createTextNode(data.slice(last, m.index)));
      var mark = document.createElement("mark");
      mark.textContent = m[0];
      pre.appendChild(mark);
      last = m.index + m[0].length;
    }
    if (last < data.length) pre.appendChild(document.createTextNode(data.slice(last)));
  }
  box.addEventListener("change", render);
  render();
})();
""" % HIGHLIGHT_JS_REGEX.replace("\\", "\\\\")

# Entry page script (annotate tool only). Built client-side from the JSON note block with
# createElement/textContent only (no innerHTML). Every number token gets the same class and style.
# Number spans are NOT focusable (no tabindex), so Tab order is only the form fields.
ENTRY_JS_TEMPLATE = r"""
(function () {
  var KW_SOURCE = __KW_SOURCE__;
  var NUM_RE = /\d+(?:\.\d+)?/g;
  var NUM_BEFORE = /[A-Za-z0-9_.,]/;
  var data = JSON.parse(document.getElementById("note-data").textContent);
  var pre = document.getElementById("note");
  var box = document.getElementById("hl");
  var hint = document.getElementById("fill-hint");
  var form = document.getElementById("entry-form");
  var saveBtn = document.getElementById("save-btn");
  var elapsedField = document.getElementById("elapsed");
  var prevField = document.getElementById("t-prev");
  var kwRe = new RegExp(KW_SOURCE, "gi");
  var t0 = performance.now() - (parseFloat(prevField.value) || 0) * 1000;

  function numberSpans(text) {
    var out = [], m;
    NUM_RE.lastIndex = 0;
    while ((m = NUM_RE.exec(text)) !== null) {
      var s = m.index, e = s + m[0].length;
      var before = s > 0 ? text.charAt(s - 1) : "";
      if (NUM_BEFORE.test(before)) continue;
      out.push({ s: s, e: e, kind: "num" });
    }
    return out;
  }

  function keywordSpans(text) {
    var out = [], m;
    kwRe.lastIndex = 0;
    while ((m = kwRe.exec(text)) !== null) {
      if (m[0].length === 0) { kwRe.lastIndex++; continue; }
      out.push({ s: m.index, e: m.index + m[0].length, kind: "kw" });
    }
    return out;
  }

  function render() {
    var spans = numberSpans(data);
    if (box.checked) spans = spans.concat(keywordSpans(data));
    spans.sort(function (a, b) {
      if (a.s !== b.s) return a.s - b.s;
      if (a.kind === b.kind) return 0;
      return a.kind === "kw" ? -1 : 1;
    });
    while (pre.firstChild) pre.removeChild(pre.firstChild);
    var last = 0;
    spans.forEach(function (sp) {
      if (sp.s < last) return;
      if (sp.s > last) pre.appendChild(document.createTextNode(data.slice(last, sp.s)));
      var el = document.createElement(sp.kind === "kw" ? "mark" : "span");
      if (sp.kind === "num") el.className = "num";
      el.textContent = data.slice(sp.s, sp.e);
      pre.appendChild(el);
      last = sp.e;
    });
    if (last < data.length) pre.appendChild(document.createTextNode(data.slice(last)));
  }

  function showHint(on) { hint.textContent = on ? "__FILL_HINT__" : ""; }

  function focusedValueField() {
    var el = document.activeElement;
    if (el && el.tagName === "INPUT" && el.type === "number" && /^v_[a-z]+$/.test(el.name || "")) return el;
    return null;
  }

  function focusedVar() {
    var el = document.activeElement;
    var m = /^[vau]_([a-z]+)$/.exec((el && el.getAttribute && el.getAttribute("name")) || "");
    return m ? m[1] : null;
  }

  // Keep focus in the value field when a number is clicked (mousedown would otherwise move focus).
  pre.addEventListener("mousedown", function (ev) {
    var t = ev.target;
    if (t && t.classList && t.classList.contains("num")) ev.preventDefault();
  });
  // Nho o gia tri duoc chon gan nhat: bam truot vao chu trong note khong lam mat o dich.
  var lastField = null;
  pre.addEventListener("click", function (ev) {
    var t = ev.target;
    var isNum = t && t.classList && t.classList.contains("num");
    var field = focusedValueField() || lastField;
    if (!isNum) {
      // Bam vao chu (khong boi den): tra focus ve o vua chon de phim tat van dung.
      var sel = window.getSelection ? window.getSelection() : null;
      if (field && (!sel || sel.isCollapsed)) field.focus();
      return;
    }
    if (!field) { showHint(true); return; }
    field.value = t.textContent;
    field.focus();
    showHint(false);
  });

  form.addEventListener("focusin", function (ev) {
    showHint(false);
    var el = ev.target;
    if (el && el.tagName === "INPUT" && el.type === "number" && /^v_[a-z]+$/.test(el.name || "")) lastField = el;
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.isComposing) return;
    var isEnter = ev.code === "Enter" || ev.code === "NumpadEnter" || ev.key === "Enter";
    if ((ev.ctrlKey || ev.metaKey) && isEnter) {
      ev.preventDefault();
      saveBtn.click();
      return;
    }
    if (ev.altKey && !ev.ctrlKey && !ev.metaKey && (ev.code === "KeyA" || ev.code === "KeyU")) {
      ev.preventDefault();
      var v = focusedVar();
      if (!v) { showHint(true); return; }
      var cb = document.getElementById((ev.code === "KeyA" ? "a_" : "u_") + v);
      if (cb) cb.checked = !cb.checked;
    }
  });

  form.addEventListener("submit", function () {
    elapsedField.value = ((performance.now() - t0) / 1000).toFixed(1);
  });

  box.addEventListener("change", render);
  render();
})();
"""


def _entry_js() -> str:
    return ENTRY_JS_TEMPLATE.replace("__KW_SOURCE__", json.dumps(HIGHLIGHT_JS_REGEX)).replace(
        "__FILL_HINT__", FILL_HINT
    )


ENTRY_JS = _entry_js()


def resolve_data_dir(data_dir=None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("MELD_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "data_synth"


def load_notes(data_dir: Path):
    """Return (ordered note_ids, {note_id: note_text}). Only the two allowed columns are read."""
    df = pd.read_csv(
        data_dir / NOTES_FILE,
        usecols=["note_id", "note_text"],
        dtype=str,
        keep_default_na=False,
    )
    order, notes = [], {}
    for nid, txt in zip(df["note_id"], df["note_text"]):
        if nid in notes:
            continue
        notes[nid] = txt
        order.append(nid)
    return order, notes


def read_ids(path: Path):
    seen, ids = set(), []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            nid = line.strip()
            if nid and nid not in seen:
                seen.add(nid)
                ids.append(nid)
    return ids


def build_order(ids, round_no: int):
    order = list(ids)
    if round_no == 2:
        random.Random(ROUND2_SEED).shuffle(order)
    return order


def parse_form(form: dict):
    """Validate the 8-variable form. Returns (entries, errors). Error text never includes entered values."""
    entries, errors = {}, []
    for var in VARIABLES:
        label = VAR_LABELS[var]
        raw = form.get("v_" + var, "").strip()
        absent = ("a_" + var) in form
        uncertain = ("u_" + var) in form
        if absent and raw:
            errors.append(f"{label}: enter a number or tick absent, not both")
            continue
        if absent:
            entries[var] = {"value": "", "absent": True, "uncertain": uncertain}
            continue
        if not raw:
            errors.append(f"{label}: enter a number or tick absent")
            continue
        try:
            x = float(raw)
        except ValueError:
            x = None
        if x is None or not math.isfinite(x) or x < 0:
            errors.append(f"{label}: not a valid non-negative number")
            continue
        entries[var] = {"value": repr(x), "absent": False, "uncertain": uncertain}
    return entries, errors


def parse_seconds(raw) -> str:
    """Timing is optional and never blocks a save: returns a clean "12.3" string or "" if absent/invalid."""
    raw = (raw or "").strip()
    return raw if SECONDS_RE.fullmatch(raw) else ""


def _existing_header(path: Path):
    """Header of an existing non-empty CSV, or None (new or empty file)."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), None) or None


class AnswerStore:
    """Append-only CSV. Keeps the latest row per (note_id, variable) for this round only.

    An existing file keeps its own header (a file created before the timing column existed
    stays 7 columns and gets no timing); a new file gets WRITE_FIELDS.
    """

    def __init__(self, path: Path, round_no: int):
        self.path = path
        self.round = round_no
        self.latest = {}  # (note_id, variable) -> {"value", "absent", "uncertain"}
        self.done = set()  # note_ids with all 8 variables saved in this round
        header = _existing_header(path)
        self.fields = list(header) if header else list(WRITE_FIELDS)
        self.has_seconds = TIMING_FIELD in self.fields
        self.legacy = header is not None and not self.has_seconds
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        with open(self.path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("annotator_round") != str(self.round):
                    continue  # other round: never loaded into this session
                var = row.get("variable")
                if var not in VARIABLES:
                    continue
                self.latest[(row["note_id"], var)] = {
                    "value": row.get("value", ""),
                    "absent": row.get("absent") == "1",
                    "uncertain": row.get("uncertain") == "1",
                }
        self._recompute_done()

    def _recompute_done(self):
        by_note = {}
        for nid, var in self.latest:
            by_note.setdefault(nid, set()).add(var)
        full = set(VARIABLES)
        self.done = {nid for nid, vs in by_note.items() if full <= vs}

    def answers_for(self, nid):
        return {var: self.latest.get((nid, var)) for var in VARIABLES}

    def append(self, nid: str, entries: dict, seconds: str = ""):
        new_file = (not self.path.exists()) or self.path.stat().st_size == 0
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.fields, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            for var in VARIABLES:
                e = entries[var]
                row = {
                    "note_id": nid,
                    "variable": var,
                    "value": e["value"],
                    "absent": "1" if e["absent"] else "0",
                    "uncertain": "1" if e["uncertain"] else "0",
                    "annotator_round": str(self.round),
                    "timestamp": ts,
                }
                if self.has_seconds:
                    row[TIMING_FIELD] = seconds
                writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
        for var in VARIABLES:
            self.latest[(nid, var)] = dict(entries[var])
        self._recompute_done()


class AppState:
    def __init__(self, order, notes, store: AnswerStore, round_no: int):
        self.order = order
        self.order_set = set(order)
        self.notes = notes
        self.store = store
        self.round = round_no
        self.lock = threading.Lock()
        self.timing = {}  # note_id -> seconds of the latest successful save this session (aggregate only)

    def done_count(self) -> int:
        return len(self.store.done & self.order_set)

    def first_undone(self) -> int:
        for i, nid in enumerate(self.order):
            if nid not in self.store.done:
                return i
        return len(self.order)


def timing_lines(app: AppState) -> list:
    """Aggregate timing for the exit message. Median only; no note ids, no per-note values."""
    vals = sorted(app.timing.values())
    n = len(vals)
    if n == 0:
        return []
    med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    if app.store.legacy:
        tail = "not saved: output file has no seconds column"
    else:
        tail = "saved in the seconds column"
    return [f"Median seconds per note (this session, n={n}): {med:.1f} ({tail})."]


def _checked(flag: bool) -> str:
    return " checked" if flag else ""


def _t_prev(values) -> str:
    """Seconds already spent on this note before a validation error re-render (keeps the clock running)."""
    if values is None:
        return "0"
    return parse_seconds(values.get("elapsed", "")) or "0"


def render_page(app: AppState, idx: int, values=None, errors=None) -> str:
    n = len(app.order)
    esc = html.escape
    head = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Layer B annotation</title>"
        f"<style>{CSS}</style></head><body>"
        f'<header><strong>Layer B annotation, round {app.round}</strong>'
        f'<span class="meta">Progress {app.done_count()}/{n}</span>'
        f'<span class="meta">Note {min(idx + 1, n)} of {n}</span></header>'
    )
    if idx >= n:
        body = (
            f'<div class="wrap"><div class="note"><p>All {n} notes have answers saved '
            f"in round {app.round}.</p>"
            f'<p><a href="/?i={max(n - 1, 0)}">Back to the last note</a></p></div></div>'
        )
        return head + body + "</body></html>"

    nid = app.order[idx]
    text = app.notes[nid]
    answers = app.store.answers_for(nid) if values is None else None

    rows = []
    for var in VARIABLES:
        label = esc(VAR_LABELS[var], quote=True)
        if values is not None:
            v = values.get("v_" + var, "")
            a = ("a_" + var) in values
            u = ("u_" + var) in values
        else:
            ans = answers[var]
            if ans is None:
                v, a, u = "", False, False
            else:
                v = ans["value"]
                a = ans["absent"]
                u = ans["uncertain"]
        rows.append(
            "<tr>"
            f'<th><label for="v_{var}">{label}</label></th>'
            f'<td><input type="number" step="any" min="0" id="v_{var}" name="v_{var}" '
            f'value="{esc(v, quote=True)}"></td>'
            f'<td><label><input type="checkbox" id="a_{var}" name="a_{var}" aria-label="{label} absent"'
            f'{_checked(a)}> absent</label></td>'
            f'<td><label><input type="checkbox" id="u_{var}" name="u_{var}" aria-label="{label} uncertain"'
            f'{_checked(u)}> uncertain</label></td>'
            "</tr>"
        )

    err_html = ""
    if errors:
        items = "".join(f"<li>{esc(e)}</li>" for e in errors)
        err_html = f'<div class="err"><strong>Not saved.</strong><ul>{items}</ul></div>'

    # Note text goes in a JSON script block; '<', '>', '&' escaped so it cannot break out.
    data_json = (
        json.dumps(text)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    back_disabled = " disabled" if idx == 0 else ""
    legend = (
        '<p class="legend">Tab / Shift+Tab: move between fields. Alt+A: absent. Alt+U: uncertain. '
        "Ctrl/Cmd+Enter: save and next. Click a number in the note to copy it into the focused field.</p>"
    )
    body = (
        '<div class="wrap">'
        '<div class="note">'
        '<label class="hl"><input type="checkbox" id="hl" checked> Highlight lab keywords</label>'
        f'<div class="noteid">note_id: {esc(nid)}</div>'
        '<pre id="note"></pre>'
        '<script type="application/json" id="note-data">' + data_json + "</script>"
        "</div>"
        '<form id="entry-form" class="form" method="post" action="/save">'
        f"{err_html}"
        f"{legend}"
        f'<input type="hidden" name="idx" value="{idx}">'
        '<input type="hidden" id="elapsed" name="elapsed" value="">'
        f'<input type="hidden" id="t-prev" value="{_t_prev(values)}">'
        "<table>" + "".join(rows) + "</table>"
        '<div class="buttons">'
        '<button id="save-btn" class="primary" type="submit" name="action" value="save">Save &amp; next</button>'
        f'<button class="secondary" type="submit" name="action" value="back" formnovalidate{back_disabled}>Back</button>'
        '<span id="fill-hint" class="hint" role="status" aria-live="polite"></span>'
        "</div>"
        "</form></div>"
        f"<script>{ENTRY_JS}</script>"
    )
    return head + body + "</body></html>"


class Handler(BaseHTTPRequestHandler):
    server_version = "LayerB"
    sys_version = ""

    def log_message(self, format, *args):  # never log request lines (could be noisy, keep stdout clean)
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
        app: AppState = self.server.app
        q = parse_qs(url.query)
        with app.lock:
            n = len(app.order)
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
        if length < 0 or length > MAX_BODY:
            return self._send(413, b"too large", "text/plain; charset=utf-8")
        raw = self.rfile.read(length).decode("utf-8", "replace")
        form = {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}
        app: AppState = self.server.app
        with app.lock:
            n = len(app.order)
            try:
                idx = int(form.get("idx", ""))
            except ValueError:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            if not 0 <= idx < n:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            action = form.get("action")
            if action == "back":
                return self._redirect(f"/?i={max(idx - 1, 0)}")
            if action != "save":
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            entries, errors = parse_form(form)
            if errors:
                page = render_page(app, idx, values=form, errors=errors)
                return self._send(400, page.encode("utf-8"))
            nid = app.order[idx]
            secs = parse_seconds(form.get("elapsed", ""))
            app.store.append(nid, entries, seconds=secs)
            if secs:
                app.timing[nid] = float(secs)
            return self._redirect(f"/?i={idx + 1}")


def main(argv=None, data_dir=None, block=True):
    ap = argparse.ArgumentParser(description="Local Layer B annotation tool (127.0.0.1 only).")
    ap.add_argument("--ids", required=True, help="text file, one note_id per line")
    ap.add_argument("--round", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out", default=DEFAULT_OUT, help="output CSV (relative paths go in the data dir)")
    args = ap.parse_args(argv)

    ddir = resolve_data_dir(data_dir)
    _, notes = load_notes(ddir)
    ids = read_ids(Path(args.ids))
    present = [i for i in ids if i in notes]
    missing = len(ids) - len(present)
    order = build_order(present, args.round)

    out = Path(args.out)
    if not out.is_absolute():
        out = ddir / out
    store = AnswerStore(out, args.round)
    app = AppState(order, notes, store, args.round)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.app = app
    port = server.server_address[1]
    print(f"Layer B annotator, round {args.round}: http://127.0.0.1:{port}/")
    print(
        f"Notes in list: {len(order)} (ids not found in notes file: {missing}). "
        f"Already saved this round: {app.done_count()}/{len(order)}."
    )
    if store.legacy:
        print("Output file has no seconds column (created before timing was added): timing is not saved to it.")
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
        for line in timing_lines(app):
            print(line)
        sys.stdout.flush()
    return server


if __name__ == "__main__":
    main()
