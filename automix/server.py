#!/usr/bin/env python3
"""
Local web UI for automix: load two songs, see their structure, build a transition by hand (or let the
planner suggest one), render a preview, and log your verdict for tuning.

    python server.py            # then open http://127.0.0.1:8765
    python server.py --port 9000 --log my_feedback.jsonl

Standard library only (plus what automix.py already needs). Everything stays on this machine.
"""
import argparse
import json
import os
import tempfile
import threading
import time
import uuid
import webbrowser
from urllib.parse import unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf

import automix as am
from songmap import plan_transition, fold_to, PLANNER_VERSION

HERE = os.path.dirname(os.path.abspath(__file__))
SR = am.SR
WORK = tempfile.mkdtemp(prefix="automix_ui_")
LOCK = threading.Lock()          # analysis and rendering are CPU heavy; one at a time
LOG_PATH = os.path.join(os.getcwd(), "feedback.jsonl")

STATE = {"A": None, "B": None, "last": None}     # slot -> dict(name, y, S);  last = last rendered attempt

CAMELOT_NOTE = "Camelot key (estimated)"


def peaks(y, n=1600):
    m = np.abs(y).max(axis=0)
    step = max(1, len(m) // n)
    m = m[: (len(m) // step) * step].reshape(-1, step).max(axis=1)
    return [round(float(v), 3) for v in m], step / SR


def slot_json(slot):
    d = STATE[slot]
    S = d["y"], d["S"]
    y, S = S
    pk, pk_dt = peaks(y)
    info = am.song_summary(S)
    info.pop("map", None)                # the exact map is for the log, the page doesn't need it
    return dict(
        slot=slot, name=d["name"], summary=info, peaks=pk, peak_dt=pk_dt,
        downbeats=[round(float(t), 3) for t in S.downbeats],
        energy=info["energy_db_per_bar"], key=S.key, bpm=info["bpm_start"],
        bpm_end=info["bpm_end"], dur=round(float(y.shape[1] / SR), 2),
    )


def plan_json(p):
    d = am.plan_dict(p)
    d["description"] = p.describe()
    d["reasons"] = p.reasons
    d["natural"] = bool(p.natural)
    d["volume_ui"] = p.volume
    return d


def build_force(s):
    """UI settings -> planner force dict. Only keys the UI sent are forced."""
    f = {}
    if s.get("leave_at") is not None:
        f["exit_t"] = float(s["leave_at"])
    if s.get("enter_at") is not None:
        f["entry_t"] = float(s["enter_at"])
    vol = s.get("volume")
    bars = s.get("bars")
    if vol in ("cut", "cut_pause") or bars == 0:
        f["volume"] = vol if vol == "cut_pause" else "cut"
        f["bars"] = 0
        if vol == "cut_pause":
            f["pause_beats"] = int(s.get("pause_beats", 2))
        if s.get("leave_at") is None and s.get("enter_at") is None:
            f["natural"] = True              # no points chosen: A plays out, B starts from its beginning
    else:
        if bars:
            f["bars"] = int(bars)
        if vol and vol != "auto":
            f["volume"] = vol
    if s.get("eq") and s["eq"] != "auto":
        f["eq"] = s["eq"]
    if s.get("effect") and s["effect"] != "auto":
        f["effect"] = s["effect"]
    return f


def both_loaded():
    return STATE["A"] is not None and STATE["B"] is not None


def do_upload(slot, filename, data):
    ext = os.path.splitext(filename)[1] or ".audio"
    path = os.path.join(WORK, f"{slot}_{uuid.uuid4().hex[:8]}{ext}")
    with open(path, "wb") as f:
        f.write(data)
    try:
        y = am.load(path)
        S = am.analyse_track(y, slot)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    STATE[slot] = dict(name=filename, y=y, S=S)
    STATE["last"] = None
    return slot_json(slot)


def gapless_plan(A, B, why=""):
    return dict(leave_a_s=round(float(A.t1), 2), enter_b_s=round(float(B.t0), 2), bars=0, overlap_s=0.0,
                beat_matched=True, volume="gapless", eq="none", effect="none", natural_cut=True, tempo_gap=0.0,
                tempo_a=0.0, tempo_b_folded=0.0, cost=0.0, cost_terms={}, gapless=True,
                description="gapless join: they already flow into each other (%s)" % why, reasons=["gapless"])


def do_plan(body):
    A, B = STATE["A"]["S"], STATE["B"]["S"]
    e = float(body.get("eagerness", 0.5))
    auto = plan_transition(A, B, e, 0.10, {})
    out = dict(auto=plan_json(auto))
    ya, yb = STATE["A"]["y"], STATE["B"]["y"]
    tA = A.tempo_at(A.t1 - 15)
    tB = fold_to(B.tempo_at(B.t0 + 15), tA)
    try:
        flows, why = am.detect_seamless(ya, yb, tA, tB)
        if not flows:
            flows2, why2 = am.detect_soft_flow(A, B, ya, yb)
            if flows2:
                flows, why = True, why2
    except Exception as ex:           # analysis helper must never block the UI
        flows, why = False, str(ex)
    out["gapless"] = dict(flows=bool(flows), why=str(why))
    STATE["flows"] = bool(flows)
    if flows:      # the planner's pick is simply to join them
        out["auto"] = gapless_plan(A, B, why)
    return out


def do_render(body):
    A, B = STATE["A"]["S"], STATE["B"]["S"]
    ya, yb = STATE["A"]["y"], STATE["B"]["y"]
    s = body.get("settings", {})
    e = float(body.get("eagerness", 0.5))
    span = float(body.get("preview_s", 12))
    stretch = body.get("stretch", "auto")
    force = build_force(s)
    t0 = time.time()
    auto = plan_transition(A, B, e, 0.10, {})
    auto_pd = gapless_plan(A, B) if STATE.get("flows") else am.plan_dict(auto)
    warnings = []
    normalise = bool(s.get("normalise", True))
    if s.get("volume") == "gapless":
        out = am.join_trimmed(ya, yb, A, B)        # silence at the ends is not part of a gapless join
        meta = dict(overlap_start=A.t1, overlap_len=0.0)
        plan = None
        rendered = dict(gapless=True)
    else:
        try:
            plan = plan_transition(A, B, e, 0.10, force)
        except SystemExit as ex:
            raise ValueError(str(ex))
        out, meta = am.render_plan(ya, yb, plan, A, B, 4, 4, stretch, 3.0, False, normalise)
        if meta.get("gain_db"):
            warnings.append(f"B was turned down {abs(meta['gain_db']):.1f} dB to match A's level, easing back to normal over 16 s.")
        rendered = am.plan_dict(plan)
        if not plan.sync and plan.volume != "cut":
            warnings.append(f"Tempos are {plan.gap:.0%} apart (after folding), too far to beat-match, so nothing is time-stretched.")
    start = max(0.0, meta["overlap_start"] - span)
    end = meta["overlap_start"] + meta["overlap_len"] + span
    s0, s1 = int(start * SR), min(out.shape[1], int(end * SR))
    clip = out[:, s0:s1]
    pk = float(np.abs(clip).max())
    if pk > 1.0:
        clip = clip / pk
    rid = uuid.uuid4().hex[:10]
    fn = f"preview_{rid}.wav"
    sf.write(os.path.join(WORK, fn), clip.T, SR, subtype="PCM_16")
    if plan is not None:
        rendered["gain_db"] = meta.get("gain_db", 0.0)
    STATE["last"] = dict(force=force, settings=s, eagerness=e, auto=auto, auto_pd=auto_pd, plan=plan,
                         rendered=rendered, stretch=stretch)
    res = dict(url=f"/audio/{fn}", duration=round(clip.shape[1] / SR, 2),
               transition_at=round(meta["overlap_start"] - start, 2),
               transition_len=round(float(meta["overlap_len"]), 2),
               render_s=round(time.time() - t0, 1), warnings=warnings,
               plan=plan_json(plan) if plan else None,
               auto=auto_pd if auto_pd.get("gapless") else plan_json(auto))
    return res


def do_log(body):
    last = STATE["last"]
    if last is None:
        raise ValueError("Render a transition first, then log your verdict on it.")
    A, B = STATE["A"], STATE["B"]
    rec = dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"), planner_version=PLANNER_VERSION, verdict=body.get("verdict"),
        note=body.get("note") or None,
        source="ui", eagerness=last["eagerness"], max_gap=0.10, stretch=last["stretch"],
        user_settings=last["settings"], user_forced=last["force"],
        auto_plan=last["auto_pd"],
        rendered_plan=last["rendered"],
        A=dict(file=A["name"], **am.song_summary(A["S"])), B=dict(file=B["name"], **am.song_summary(B["S"])),
    )
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return dict(count=log_count())


def log_count():
    try:
        with open(LOG_PATH) as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


class Handler(BaseHTTPRequestHandler):
    server_version = "automix-ui"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "ui.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._send(200, dict(A=slot_json("A") if STATE["A"] else None,
                                        B=slot_json("B") if STATE["B"] else None, log_count=log_count()))
        if path == "/api/log":
            try:
                with open(LOG_PATH, "rb") as f:
                    data = f.read()
            except OSError:
                data = b""
            return self._send(200, data, "application/x-ndjson",
                              {"Content-Disposition": 'attachment; filename="automix_feedback.jsonl"'})
        if path.startswith("/audio/"):
            fn = os.path.basename(path)
            full = os.path.join(WORK, fn)
            if fn.startswith("preview_") and os.path.isfile(full):
                with open(full, "rb") as f:
                    return self._send(200, f.read(), "audio/wav")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n)
            path = self.path.split("?")[0]
            if path.startswith("/api/upload/"):
                slot = path.rsplit("/", 1)[1]
                if slot not in ("A", "B"):
                    raise ValueError("slot must be A or B")
                name = os.path.basename(unquote(self.headers.get("X-Filename", "track")))
                with LOCK:
                    return self._send(200, do_upload(slot, name, raw))
            body = json.loads(raw or b"{}")
            if path in ("/api/plan", "/api/render") and not both_loaded():
                raise ValueError("Load both songs first.")
            with LOCK:
                if path == "/api/plan":
                    return self._send(200, do_plan(body))
                if path == "/api/render":
                    return self._send(200, do_render(body))
                if path == "/api/log":
                    return self._send(200, do_log(body))
            self._send(404, {"error": "not found"})
        except ValueError as ex:
            self._send(400, {"error": str(ex)})
        except SystemExit as ex:
            self._send(400, {"error": str(ex)})
        except Exception as ex:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": f"{type(ex).__name__}: {ex}"})


def main():
    global LOG_PATH
    p = argparse.ArgumentParser(description="automix web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log", default=LOG_PATH, help="where verdicts are appended (JSON lines)")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    LOG_PATH = os.path.abspath(args.log)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"automix UI on {url}   (log: {LOG_PATH})   Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
