#!/usr/bin/env python3
"""Layer B stage-2 adjudication for the enriched sample. New file.

Run ONLY after the blind stage-1 annotation of the enriched notes is complete (the enriched
sample is written by scripts/sample_layer_b_enriched.py). Local tool, 127.0.0.1 random port.
Reuses scripts/annotate_layer_b.py by import (CSS, JS highlight, VAR_LABELS, MAX_BODY); that file is not modified.

Per note x variable (one page per pair), two steps:
  Step 1 (blind): note text, variable name and the DISTINCT predicted values of the models for that pair.
      The page does not show which model produced a value and does not show the structured GT value.
      For each distinct value choose one source code:
        latest        = "latest value in note"
        earlier       = "earlier value in note (different time point)"
        other_test    = "value of a different test"
        not_found     = "not found in note"
        other_unclear = "other/unclear"
      Optional flags only (fixed codes, no free text): unit_or_format, ambiguous_time, section_unclear.
      Saved immediately (append). Locked after saving.
  Step 2: only after step 1 is saved for this pair, the structured GT value is shown and the annotator
      answers "is the structured GT value written in the note?": yes_latest / yes_earlier / no.
      Saved immediately (rows for the pair are re-written with this choice). Locked after saving.

Output: <DATA_DIR>/layer_b_adjudication.csv, columns
  note_id, variable, pred_value, source_choice, gt_in_note_choice, flags, timestamp
  Stage-1 rows have gt_in_note_choice empty; stage-2 rows repeat the source and carry the GT choice.
  Latest row per (note_id, variable, pred_value) wins on load (resumable).

G6: --split test_heldout requires --allow-heldout.

Launch (replace the placeholders; <DATA_DIR> holds the cohort, v5 results, enriched file):
    MELD_DATA_DIR=<DATA_DIR> python3 scripts/adjudicate_layer_b.py --models <MODEL_1> <MODEL_2> --split <SPLIT> [--allow-heldout]

Stdout: the URL and counts only (no note text, no values, no model names).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_v5 as E  # noqa: E402  (frozen: import only)
import annotate_layer_b as AL  # noqa: E402  (frozen for this task: import only, reuse CSS/JS/labels)
import sample_layer_b_enriched as SE  # noqa: E402  (new file: reuse result loading and predicted values)

WORKSPACE = SCRIPTS.parent
DATA_DIR = Path(os.environ.get("MELD_DATA_DIR", str(WORKSPACE / "data_synth"))).expanduser()
HELDOUT = "test_heldout"
ADJ_FILE = "layer_b_adjudication.csv"
FIELDS = ["note_id", "variable", "pred_value", "source_choice", "gt_in_note_choice", "flags", "timestamp"]
# Corrections: separate append-only file; the original adjudication file is never rewritten.
CORR_FILE = "layer_b_adjudication_corrections.csv"
CORR_FIELDS = ["pair_index", "note_id", "variable", "pred_value", "field", "old_value", "new_value", "reason", "timestamp"]
CORR_FIELD_MAP = {"source_choice": "source", "gt_in_note_choice": "gt"}  # CSV field -> AdjStore key

SOURCE_CHOICES = [
    ("latest", "latest value in note"),
    ("earlier", "earlier value in note (different time point)"),
    ("other_test", "value of a different test"),
    ("not_found", "not found in note"),
    ("other_unclear", "other/unclear"),
]
GT_CHOICES = [
    ("yes_latest", "yes, the latest value in the note"),
    ("yes_earlier", "yes, an earlier value in the note (different time point)"),
    ("no", "no"),
]
FLAG_CHOICES = [
    ("unit_or_format", "unit or format unclear"),
    ("ambiguous_time", "time point unclear"),
    ("section_unclear", "note section unclear"),
]
SOURCE_CODES = {c for c, _ in SOURCE_CHOICES}
GT_CODES = {c for c, _ in GT_CHOICES}
FLAG_CODES = {c for c, _ in FLAG_CHOICES}

EXTRA_CSS = """
.radios label { display: block; font-size: 14px; margin: 2px 0; }
.locked { color: #555; font-size: 14px; }
.step { font-size: 13px; color: #2d3e50; font-weight: 600; margin-bottom: 6px; }
.legend { font-size: 12px; color: #444; margin: 0 0 8px 0; }
"""

# Keyboard aid for the unlocked step forms: Ctrl/Cmd+Enter clicks the step's primary button.
# Click-to-fill and Alt+A/Alt+U are not offered here (this page has radios and flags, no value fields).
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
LEGEND = (
    '<p class="legend">Tab / Shift+Tab: move between options. Ctrl/Cmd+Enter: save this step.</p>'
)


def bind(data_dir=None):
    global DATA_DIR
    if data_dir is not None:
        DATA_DIR = Path(data_dir)
    E.DATA_DIR = DATA_DIR
    SE.bind(DATA_DIR)


def canon(pred_str):
    """Canonical key for a predicted value: repr of the float (\"3\" and \"3.0\" map to the same key)."""
    return repr(float(pred_str))


def load_pairs(enriched_file, cohort, models_rows):
    """Unique (note_id, variable) pairs of the enriched file, in sorted order.

    Pairs without a GT value or without any valid predicted value are skipped (counted).
    """
    enr = pd.read_csv(enriched_file, dtype={"note_id": str, "variable": str})
    keys = sorted({(str(a).strip(), str(b).strip()) for a, b in zip(enr["note_id"], enr["variable"])})
    by_id = {str(r["note_id"]): r for r in cohort.to_dict("records")}
    pairs, skipped = [], {"no_note": 0, "no_gt": 0, "no_predicted_value": 0}
    for nid, var in keys:
        r = by_id.get(nid)
        if r is None:
            skipped["no_note"] += 1
            continue
        gt = r.get(var)
        if gt is None or pd.isna(gt):
            skipped["no_gt"] += 1
            continue
        vals = SE.predicted_values(models_rows, nid, var)
        if not vals:
            skipped["no_predicted_value"] += 1
            continue
        pairs.append({"note_id": nid, "variable": var, "values": vals, "keys": [repr(v) for v in vals],
                      "gt": float(gt), "text": "" if pd.isna(r["note_text"]) else str(r["note_text"])})
    return pairs, skipped


class AdjStore:
    """Append-only CSV. Latest row per (note_id, variable, pred_value) wins."""

    def __init__(self, path: Path, corrections=None):
        """corrections: path of the corrections CSV to apply on top of the original rows (None = original only)."""
        self.path = path
        self.latest = {}  # (note_id, variable) -> {pred_key: {"source", "gt", "flags"}}
        self.corrections_path = corrections
        self.n_corrections = 0  # rows applied
        self.n_corrections_skipped = 0  # rows whose old_value did not match the current value
        self.corrected_pairs = set()  # (note_id, variable)
        self._load()
        if corrections is not None:
            self._apply_corrections(Path(corrections))

    def _apply_corrections(self, cpath):
        if not cpath.exists():
            return
        with open(cpath, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    key = canon(row["pred_value"])
                    attr = CORR_FIELD_MAP[row["field"]]
                except (TypeError, ValueError, KeyError):
                    self.n_corrections_skipped += 1
                    continue
                cell = self.latest.get((row["note_id"], row["variable"]), {}).get(key)
                if cell is None or cell[attr] != row["old_value"]:
                    self.n_corrections_skipped += 1
                    continue
                cell[attr] = row["new_value"]
                self.n_corrections += 1
                self.corrected_pairs.add((row["note_id"], row["variable"]))

    def _load(self):
        if not self.path.exists():
            return
        with open(self.path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    key = canon(row["pred_value"])
                except (TypeError, ValueError):
                    continue
                self.latest.setdefault((row["note_id"], row["variable"]), {})[key] = {
                    "source": row.get("source_choice", "") or "",
                    "gt": row.get("gt_in_note_choice", "") or "",
                    "flags": row.get("flags", "") or "",
                }

    def record(self, nid, var):
        return self.latest.get((nid, var), {})

    def stage1_saved(self, nid, var, keys):
        d = self.record(nid, var)
        return all(k in d and d[k]["source"] for k in keys)

    def stage2_saved(self, nid, var, keys):
        d = self.record(nid, var)
        return all(k in d and d[k]["gt"] for k in keys)

    def append(self, nid, var, rows):
        """rows: list of (pred_key, source, gt, flags). Written and fsynced before returning."""
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        new_file = (not self.path.exists()) or self.path.stat().st_size == 0
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            for key, src, gt, flags in rows:
                w.writerow({"note_id": nid, "variable": var, "pred_value": key, "source_choice": src,
                            "gt_in_note_choice": gt, "flags": flags, "timestamp": ts})
            fh.flush()
            os.fsync(fh.fileno())
        bucket = self.latest.setdefault((nid, var), {})
        for key, src, gt, flags in rows:
            bucket[key] = {"source": src, "gt": gt, "flags": flags}


def append_correction(store: "AdjStore", pairs, pair_no, pred_value, field, new_value, reason, corr_path: Path):
    """Append one traceable correction. `store` must be loaded WITH corrections (current effective values).

    pair_no is the 1-based number shown in the UI ("Pair k of n"). Returns (variable, old, new).
    Refuses: unknown pair/predicted value, unsaved step, invalid code, no change, empty reason.
    Prints nothing with note_id; the row written does contain note_id (file stays in the data dir).
    """
    if field not in CORR_FIELD_MAP:
        raise ValueError(f"field must be one of {sorted(CORR_FIELD_MAP)}")
    codes = SOURCE_CODES if field == "source_choice" else GT_CODES
    if new_value not in codes:
        raise ValueError(f"invalid code for {field}: {new_value!r}; allowed {sorted(codes)}")
    reason = (reason or "").strip()
    if len(reason) < 5:
        raise ValueError("reason is required (>=5 characters)")
    if not 1 <= pair_no <= len(pairs):
        raise ValueError(f"pair number must be 1..{len(pairs)}")
    p = pairs[pair_no - 1]
    key = canon(pred_value)
    if key not in p["keys"]:
        raise ValueError("predicted value is not one of the values shown for this pair")
    cell = store.record(p["note_id"], p["variable"]).get(key)
    attr = CORR_FIELD_MAP[field]
    if cell is None or not cell[attr]:
        raise ValueError(f"{field} has not been saved for this pair/value; nothing to correct")
    old = cell[attr]
    if old == new_value:
        raise ValueError("new value equals the current value; nothing to correct")
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_file = (not corr_path.exists()) or corr_path.stat().st_size == 0
    with open(corr_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CORR_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({"pair_index": pair_no, "note_id": p["note_id"], "variable": p["variable"], "pred_value": key,
                    "field": field, "old_value": old, "new_value": new_value, "reason": reason, "timestamp": ts})
        fh.flush()
        os.fsync(fh.fileno())
    cell[attr] = new_value  # keep the in-memory effective store consistent
    return p["variable"], old, new_value


class AdjState:
    def __init__(self, pairs, store: AdjStore):
        self.pairs = pairs
        self.store = store
        self.lock = threading.Lock()

    def s1(self, p):
        return self.store.stage1_saved(p["note_id"], p["variable"], p["keys"])

    def s2(self, p):
        return self.store.stage2_saved(p["note_id"], p["variable"], p["keys"])

    def done_count(self):
        return sum(1 for p in self.pairs if self.s2(p))

    def first_undone(self):
        for i, p in enumerate(self.pairs):
            if not self.s2(p):
                return i
        return len(self.pairs)


def _h(x):
    return html.escape(str(x), quote=True)


def _note_panel(p):
    data_json = (
        json.dumps(p["text"])
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return (
        '<div class="note">'
        '<label class="hl"><input type="checkbox" id="hl" checked> Highlight lab keywords</label>'
        f'<div class="noteid">note_id: {_h(p["note_id"])}</div>'
        '<pre id="note"></pre>'
        '<script type="application/json" id="note-data">' + data_json + "</script>"
        "</div>"
    )


def _stage1_panel(idx, p, locked, store_rec, prefill=None, errors=None):
    esc_err = ""
    if errors:
        items = "".join(f"<li>{_h(e)}</li>" for e in errors)
        esc_err = f'<div class="err"><strong>Not saved.</strong><ul>{items}</ul></div>'
    label = AL.VAR_LABELS.get(p["variable"], p["variable"])
    rows = []
    for k, key in enumerate(p["keys"]):
        if locked:
            src = store_rec.get(key, {}).get("source", "")
            shown = dict(SOURCE_CHOICES).get(src, src)
            rows.append(f"<tr><th>Predicted value {k + 1}: {_h(key)}</th><td class=\"locked\">{_h(shown)}</td></tr>")
            continue
        chosen = prefill[k] if prefill else ""
        radios = "".join(
            f'<label><input type="radio" name="src_{k}" value="{c}"{" checked" if chosen == c else ""}'
            f'{" disabled" if locked else ""}> {_h(t)}</label>'
            for c, t in SOURCE_CHOICES
        )
        rows.append(f'<tr><th>Predicted value {k + 1}: {_h(key)}</th><td class="radios">{radios}</td></tr>')
    if locked:
        flags_text = sorted(
            {f for v in store_rec.values() for f in (v.get("flags", "") or "").split(";") if f}
        )
        flags_html = "; ".join(_h(dict(FLAG_CHOICES).get(f, f)) for f in flags_text) or "none"
        flags_block = f'<p class="locked">Flags saved: {flags_html}</p>'
        s2_done = all(store_rec.get(k, {}).get("gt") for k in p["keys"])
        nxt = (
            '<p class="locked">Step 1 locked. Step 2 is already saved for this pair.</p>'
            if s2_done
            else f'<p><a href="/?i={idx}&amp;stage=2">Go to step 2</a></p>'
        )
        return (
            '<form class="form" onsubmit="return false;">'
            f'<div class="step">Step 1 of 2 (saved, locked)</div>'
            f"<div><strong>Variable: {_h(label)}</strong></div>"
            "<p>Predicted values for this variable.</p>"
            "<table>" + "".join(rows) + "</table>" + flags_block + nxt + "</form>"
        )
    flag_prefill = set(prefill[-1]) if prefill else set()
    flag_html = "".join(
        f'<label><input type="checkbox" name="flag_{c}"{" checked" if c in flag_prefill else ""}> {_h(t)}</label>'
        for c, t in FLAG_CHOICES
    )
    return (
        '<form class="form" method="post" action="/stage1">'
        f"{esc_err}"
        '<div class="step">Step 1 of 2 (blind: the structured value is not shown yet)</div>'
        f"{LEGEND}"
        f'<input type="hidden" name="idx" value="{idx}">'
        f"<div><strong>Variable: {_h(label)}</strong></div>"
        "<p>For each predicted value, choose where it comes from in the note.</p>"
        "<table>" + "".join(rows) + "</table>"
        '<p><strong>Optional flags</strong></p><div class="radios">' + flag_html + "</div>"
        '<div class="buttons"><button class="primary" type="submit">Save and go to step 2</button></div>'
        "</form>"
    )


def _stage2_panel(idx, p, locked, store_rec, errors=None):
    esc_err = ""
    if errors:
        items = "".join(f"<li>{_h(e)}</li>" for e in errors)
        esc_err = f'<div class="err"><strong>Not saved.</strong><ul>{items}</ul></div>'
    gt_repr = repr(p["gt"])
    head = (
        '<div class="step">Step 2 of 2</div>'
        f"<p>Structured reference value for this variable: <strong>{_h(gt_repr)}</strong></p>"
        "<p>Is this structured value written in the note?</p>"
    )
    if locked:
        any_rec = next(iter(store_rec.values()), {})
        shown = dict(GT_CHOICES).get(any_rec.get("gt", ""), "")
        return (
            '<form class="form" onsubmit="return false;">' + head +
            f'<p class="locked">Saved answer (locked): {_h(shown)}</p>'
            f'<p><a href="/?i={idx + 1}">Next note</a></p></form>'
        )
    radios = "".join(
        f'<label><input type="radio" name="gt_choice" value="{c}"> {_h(t)}</label>' for c, t in GT_CHOICES
    )
    return (
        '<form class="form" method="post" action="/stage2">' + esc_err + LEGEND + head +
        f'<input type="hidden" name="idx" value="{idx}"><div class="radios">{radios}</div>'
        '<div class="buttons"><button class="primary" type="submit">Save and next note</button>'
        f'<a href="/?i={idx}&amp;stage=1">Back to step 1 (read-only)</a></div></form>'
    )


def render_page(app: AdjState, idx: int, stage=None, prefill=None, errors=None) -> str:
    n = len(app.pairs)
    head = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Layer B adjudication</title>"
        f"<style>{AL.CSS}{EXTRA_CSS}</style></head><body>"
        '<header><strong>Layer B adjudication (stage 2)</strong>'
        f'<span class="meta">Completed {app.done_count()}/{n}</span>'
        f'<span class="meta">Pair {min(idx + 1, n)} of {n}</span></header>'
    )
    if idx >= n:
        body = (
            f'<div class="wrap"><div class="note"><p>All {n} pairs have both steps saved.</p>'
            f'<p><a href="/?i={max(n - 1, 0)}">Back to the last pair</a></p></div></div>'
        )
        return head + body + "</body></html>"

    p = app.pairs[idx]
    s1 = app.s1(p)
    s2 = app.s2(p)
    rec = app.store.record(p["note_id"], p["variable"])
    if stage not in ("1", "2"):
        stage = "2" if (s1 and not s2) else "1"
    show_stage2 = stage == "2" and s1
    if show_stage2:
        panel = _stage2_panel(idx, p, locked=s2, store_rec=rec, errors=errors)
    else:
        panel = _stage1_panel(idx, p, locked=s1, store_rec=rec, prefill=prefill, errors=errors)
    back = f'<a href="/?i={idx - 1}">Back</a>' if idx > 0 else ""
    body = (
        '<div class="wrap">' + _note_panel(p) +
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
            n = len(app.pairs)
            if "i" in q:
                try:
                    idx = int(q["i"][0])
                except ValueError:
                    idx = 0
                idx = min(max(idx, 0), n)
            else:
                idx = app.first_undone()
            stage = q.get("stage", [None])[0]
            page = render_page(app, idx, stage=stage)
        return self._send(200, page.encode("utf-8"))

    def do_POST(self):
        if not self._host_ok():
            return self._send(400, b"bad host", "text/plain; charset=utf-8")
        path = urlparse(self.path).path
        if path not in ("/stage1", "/stage2"):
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
            n = len(app.pairs)
            try:
                idx = int(form.get("idx", ""))
            except ValueError:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            if not 0 <= idx < n:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            p = app.pairs[idx]
            nid, var, keys = p["note_id"], p["variable"], p["keys"]
            if path == "/stage1":
                if app.s1(p):
                    page = render_page(app, idx, stage="1", errors=["Step 1 is already saved for this pair (locked)."])
                    return self._send(409, page.encode("utf-8"))
                choices, errors = [], []
                for k in range(len(keys)):
                    src = form.get(f"src_{k}", "")
                    if src not in SOURCE_CODES:
                        errors.append(f"Predicted value {k + 1}: choose one source")
                    choices.append(src)
                flags = [c for c in sorted(FLAG_CODES) if ("flag_" + c) in form]
                if errors:
                    page = render_page(app, idx, stage="1", prefill=choices + [flags], errors=errors)
                    return self._send(400, page.encode("utf-8"))
                flag_str = ";".join(flags)
                app.store.append(nid, var, [(key, choices[k], "", flag_str) for k, key in enumerate(keys)])
                return self._redirect(f"/?i={idx}&stage=2")

            # /stage2
            if not app.s1(p):
                return self._send(409, b"step 1 not saved for this pair", "text/plain; charset=utf-8")
            if app.s2(p):
                return self._send(409, b"step 2 already saved (locked)", "text/plain; charset=utf-8")
            gt = form.get("gt_choice", "")
            if gt not in GT_CODES:
                page = render_page(app, idx, stage="2", errors=["Choose yes_latest, yes_earlier or no"])
                return self._send(400, page.encode("utf-8"))
            rec = app.store.record(nid, var)
            app.store.append(nid, var, [(key, rec[key]["source"], gt, rec[key]["flags"]) for key in keys])
            return self._redirect(f"/?i={idx + 1}")


def main(argv=None, data_dir=None, block=True):
    ap = argparse.ArgumentParser(description="Layer B stage-2 adjudication (local, 127.0.0.1 only).")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="dev_tuning")
    ap.add_argument("--num-ctx", type=int, default=SE.NUM_CTX)
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--enriched", default=None, help="default <data dir>/layer_b_enriched_<split>.csv")
    ap.add_argument("--out", default=ADJ_FILE, help="output CSV (relative: data dir)")
    ap.add_argument("--corrections", default=CORR_FILE, help="corrections CSV (relative: data dir)")
    ap.add_argument("--correct", action="store_true",
                    help="append ONE traceable correction instead of starting the server (needs --pair, --pred-value, --field, --new, --reason)")
    ap.add_argument("--pair", type=int, help="1-based pair number as shown in the UI (Pair k of n)")
    ap.add_argument("--pred-value", help="predicted value of the pair to correct, e.g. 4.8")
    ap.add_argument("--field", choices=sorted(CORR_FIELD_MAP), default="source_choice")
    ap.add_argument("--new", help="new code")
    ap.add_argument("--reason", help="why (required)")
    a = ap.parse_args(argv)
    bind(data_dir)

    if a.split == HELDOUT and not a.allow_heldout:
        sys.exit("G6: test_heldout is blocked. Freeze v5 first, then add --allow-heldout.")
    enr = Path(a.enriched) if a.enriched else SE.enriched_path(a.split)
    if not enr.is_absolute():
        enr = DATA_DIR / enr
    if not enr.exists():
        sys.exit(f"Missing enriched file {enr.name}; run scripts/sample_layer_b_enriched.py first.")
    out = Path(a.out)
    if not out.is_absolute():
        out = DATA_DIR / out

    cohort = E.load(a.split, a.allow_heldout)
    models_rows = {m: SE.load_model_rows(m, a.split, a.num_ctx) for m in a.models}
    pairs, skipped = load_pairs(enr, cohort, models_rows)
    corr = Path(a.corrections)
    if not corr.is_absolute():
        corr = DATA_DIR / corr
    if a.correct:
        for name in ("pair", "pred_value", "new", "reason"):
            if getattr(a, name) in (None, ""):
                sys.exit(f"--correct needs --{name.replace('_', '-')}")
        cstore = AdjStore(out, corrections=corr)
        try:
            var, old, new = append_correction(cstore, pairs, a.pair, a.pred_value, a.field, a.new, a.reason, corr)
        except ValueError as e:
            sys.exit(f"Correction refused: {e}")
        print(f"Correction saved: pair {a.pair} of {len(pairs)} ({var}), {a.field}: {old} -> {a.new}. "
              f"Original file untouched; corrections file: {corr.name}")
        return None
    store = AdjStore(out)
    app = AdjState(pairs, store)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.app = app
    port = server.server_address[1]
    print(f"Layer B adjudication: http://127.0.0.1:{port}/")
    print(f"Pairs: {len(pairs)} (skipped: {skipped}). Completed: {app.done_count()}/{len(pairs)}.")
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
