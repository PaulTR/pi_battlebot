"""Offline live audience HUD web viewer (`LiveHudWebServer`).

Serves a zero-dependency dark-mode dashboard over Python's stdlib
`http.server.ThreadingHTTPServer` so developers teaching or recording a Gemini
Live robotics demo can view the live 640x480 Visual Grounding HUD MJPEG stream,
robot pose, active skill, Gemini spoken transcripts, and send operator redirects
or an emergency stop from any browser on the local network.

Zero external pip dependencies and zero external CDN/font URLs.
"""

from __future__ import annotations

import collections
import contextlib
import json
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

DEFAULT_MAX_EVENTS = 40
MAX_COMMAND_BODY_BYTES = 1024
MJPEG_BOUNDARY = "frame"

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pc-radio Live Audience HUD</title>
<style>
  :root {
    --bg: #0a0e14;
    --panel: #121822;
    --panel-alt: #182130;
    --border: #243145;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #ef4444;
    --red-hover: #dc2626;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
  }
  .app {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 14px 18px;
    gap: 14px;
    max-width: 1480px;
    margin: 0 auto;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.02em;
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--muted);
    box-shadow: 0 0 0 3px rgba(139, 155, 180, 0.2);
  }
  .dot.live {
    background: var(--green);
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.7);
  }
  .dot.offline {
    background: var(--red);
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.6);
  }
  .badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .badge {
    font-family: var(--mono);
    font-size: 12px;
    padding: 4px 9px;
    border-radius: 999px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .badge strong { color: var(--text); font-weight: 600; }
  .badge.on { border-color: rgba(56, 189, 248, 0.5); color: var(--accent); }
  .badge.cal-ok { border-color: rgba(52, 211, 153, 0.5); color: var(--green); }

  main {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(320px, 1fr);
    gap: 14px;
    flex: 1;
    min-height: 0;
  }
  @media (max-width: 960px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .stage-card {
    justify-content: center;
    padding: 12px;
  }
  .stage-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    background: #05080d;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .stage-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    position: relative;
    z-index: 2;
  }
  .stage-placeholder {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 13px;
    z-index: 1;
  }
  .stage-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }

  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
  }
  .goal-text {
    font-size: 15px;
    line-height: 1.4;
    color: var(--text);
    word-break: break-word;
  }
  .status-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .metric-val {
    font-family: var(--mono);
    font-size: 16px;
    font-weight: 700;
    color: var(--accent);
    word-break: break-word;
  }
  .metric-sub {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }
  .metric-val.skill { color: var(--amber); }

  .feed-card {
    flex: 1;
    min-height: 220px;
    max-height: 420px;
  }
  .feed-list {
    flex: 1;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding-right: 4px;
    font-size: 13px;
  }
  .event-row {
    display: flex;
    align-items: baseline;
    gap: 7px;
    padding: 6px 8px;
    border-radius: 6px;
    background: var(--panel-alt);
    border-left: 3px solid var(--border);
    line-height: 1.35;
  }
  .event-row.kind-gemini { border-left-color: var(--accent); }
  .event-row.kind-skill { border-left-color: var(--amber); }
  .event-row.kind-operator { border-left-color: var(--green); }
  .event-row.kind-system { border-left-color: var(--muted); }
  .ev-time {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    flex-shrink: 0;
  }
  .ev-tag {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(255, 255, 255, 0.06);
    flex-shrink: 0;
  }
  .kind-gemini .ev-tag { color: var(--accent); }
  .kind-skill .ev-tag { color: var(--amber); }
  .kind-operator .ev-tag { color: var(--green); }
  .kind-system .ev-tag { color: var(--muted); }
  .ev-text {
    color: var(--text);
    word-break: break-word;
  }

  .controls-card { gap: 10px; }
  .cmd-form {
    display: flex;
    gap: 8px;
  }
  .cmd-form input {
    flex: 1;
    min-width: 0;
    padding: 9px 11px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    outline: none;
  }
  .cmd-form input:focus { border-color: var(--accent); }
  .btn-send {
    padding: 9px 16px;
    border-radius: 7px;
    border: none;
    background: var(--accent);
    color: #06121d;
    font-weight: 700;
    font-size: 14px;
    cursor: pointer;
  }
  .btn-send:hover { filter: brightness(1.08); }
  .btn-estop {
    width: 100%;
    padding: 12px 16px;
    border-radius: 8px;
    border: 2px solid #f87171;
    background: var(--red);
    color: #ffffff;
    font-weight: 800;
    font-size: 16px;
    letter-spacing: 0.08em;
    cursor: pointer;
    text-transform: uppercase;
  }
  .btn-estop:hover { background: var(--red-hover); }
  .btn-estop:active { transform: translateY(1px); }
  .cmd-status {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    min-height: 15px;
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span id="conn-dot" class="dot"></span>
      <span>pc-radio Live HUD</span>
    </div>
    <div class="badges">
      <span class="badge">model: <strong id="b-model">--</strong></span>
      <span class="badge">thinking: <strong id="b-thinking">--</strong></span>
      <span class="badge">mode: <strong id="b-mode">--</strong></span>
      <span id="b-warp-wrap" class="badge">warp: <strong id="b-warp">OFF</strong></span>
      <span id="b-cal-wrap" class="badge">cal: <strong id="b-cal">NO</strong></span>
    </div>
  </header>

  <main>
    <section class="card stage-card">
      <div class="card-title">
        <span>Visual Grounding HUD (640x480)</span>
        <span id="frame-meta">waiting for frame</span>
      </div>
      <div class="stage-wrap">
        <div class="stage-placeholder">Waiting for live HUD stream...</div>
        <img id="hud-img" src="/stream.mjpg" alt="Live 640x480 Visual Grounding HUD">
      </div>
      <div class="stage-footer">
        <span>Stream: /stream.mjpg</span>
        <span id="uptime-meta">uptime: 0s</span>
      </div>
    </section>

    <aside class="sidebar">
      <section class="card">
        <div class="card-title"><span>Mission Goal</span></div>
        <div id="goal-text" class="goal-text">--</div>
      </section>

      <div class="status-grid">
        <section class="card">
          <div class="card-title"><span>Robot Pose</span></div>
          <div id="pose-pos" class="metric-val">--</div>
          <div id="pose-hdg" class="metric-sub">hdg: --</div>
        </section>
        <section class="card">
          <div class="card-title"><span>Active Skill</span></div>
          <div id="active-skill" class="metric-val skill">IDLE</div>
          <div id="skill-sub" class="metric-sub">ready</div>
        </section>
      </div>

      <section class="card feed-card">
        <div class="card-title">
          <span>Gemini Transcript &amp; Skill Feed</span>
          <span id="event-count">0 events</span>
        </div>
        <div id="feed-list" class="feed-list"></div>
      </section>

      <section class="card controls-card">
        <div class="card-title"><span>Operator Controls</span></div>
        <form id="cmd-form" class="cmd-form" autocomplete="off">
          <input id="cmd-input" type="text" maxlength="500" placeholder="Redirect Gemini (e.g. drive to center, tighter circle)...">
          <button type="submit" class="btn-send">Send</button>
        </form>
        <button id="btn-estop" type="button" class="btn-estop">E-STOP</button>
        <div id="cmd-status" class="cmd-status"></div>
      </section>
    </aside>
  </main>
</div>
<script>
(function() {
  const elDot = document.getElementById("conn-dot");
  const elModel = document.getElementById("b-model");
  const elThinking = document.getElementById("b-thinking");
  const elMode = document.getElementById("b-mode");
  const elWarp = document.getElementById("b-warp");
  const elWarpWrap = document.getElementById("b-warp-wrap");
  const elCal = document.getElementById("b-cal");
  const elCalWrap = document.getElementById("b-cal-wrap");
  const elFrameMeta = document.getElementById("frame-meta");
  const elUptime = document.getElementById("uptime-meta");
  const elGoal = document.getElementById("goal-text");
  const elPosePos = document.getElementById("pose-pos");
  const elPoseHdg = document.getElementById("pose-hdg");
  const elSkill = document.getElementById("active-skill");
  const elSkillSub = document.getElementById("skill-sub");
  const elFeed = document.getElementById("feed-list");
  const elEventCount = document.getElementById("event-count");
  const elForm = document.getElementById("cmd-form");
  const elInput = document.getElementById("cmd-input");
  const elEstop = document.getElementById("btn-estop");
  const elStatus = document.getElementById("cmd-status");

  let lastEventKey = "";

  function fmtPos(pos) {
    if (Array.isArray(pos) && pos.length >= 2) {
      const x = Number(pos[0]);
      const y = Number(pos[1]);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        return "(" + x.toFixed(2) + ", " + y.toFixed(2) + ")";
      }
    }
    return "--";
  }

  function renderEvents(events) {
    if (!Array.isArray(events)) return;
    const key = events.length > 0
      ? events.length + ":" + events[events.length - 1].seq
      : "0";
    if (key === lastEventKey) return;
    lastEventKey = key;

    const nearBottom = (elFeed.scrollHeight - elFeed.scrollTop - elFeed.clientHeight) < 36;
    elFeed.textContent = "";
    for (const ev of events) {
      const row = document.createElement("div");
      const kind = String(ev.kind || "system").toLowerCase();
      row.className = "event-row kind-" + kind;

      const t = document.createElement("span");
      t.className = "ev-time";
      t.textContent = ev.time || "";

      const tag = document.createElement("span");
      tag.className = "ev-tag";
      tag.textContent = kind;

      const txt = document.createElement("span");
      txt.className = "ev-text";
      txt.textContent = ev.text || "";

      row.appendChild(t);
      row.appendChild(tag);
      row.appendChild(txt);
      elFeed.appendChild(row);
    }
    elEventCount.textContent = events.length + (events.length === 1 ? " event" : " events");
    if (nearBottom) {
      elFeed.scrollTop = elFeed.scrollHeight;
    }
  }

  async function pollState() {
    try {
      const resp = await fetch("/state.json", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const st = await resp.json();
      elDot.className = "dot live";
      elModel.textContent = st.model || "--";
      elThinking.textContent = st.thinking_level || "--";
      elMode.textContent = st.mode || "--";
      const warpOn = Boolean(st.warp_enabled);
      elWarp.textContent = warpOn ? "ON" : "OFF";
      elWarpWrap.className = warpOn ? "badge on" : "badge";
      const calOk = Boolean(st.calibrated);
      elCal.textContent = calOk ? "OK" : "NO";
      elCalWrap.className = calOk ? "badge cal-ok" : "badge";

      elGoal.textContent = st.goal || "(no goal set)";
      elPosePos.textContent = fmtPos(st.robot_pos);
      if (typeof st.heading_deg === "number" && Number.isFinite(st.heading_deg)) {
        const sign = st.heading_deg >= 0 ? "+" : "";
        elPoseHdg.textContent = "hdg: " + sign + st.heading_deg.toFixed(1) + "\u00b0";
      } else {
        elPoseHdg.textContent = "hdg: --";
      }
      const skill = st.active_skill || "IDLE";
      elSkill.textContent = skill;
      elSkillSub.textContent = skill === "IDLE" ? "ready" : "executing";

      if (st.has_frame) {
        elFrameMeta.textContent = "frame #" + (st.frame_seq || 0);
      } else {
        elFrameMeta.textContent = "waiting for frame";
      }
      if (typeof st.uptime_s === "number") {
        elUptime.textContent = "uptime: " + Math.floor(st.uptime_s) + "s";
      }
      renderEvents(st.events);
    } catch (_err) {
      elDot.className = "dot offline";
    }
  }

  async function sendCommand(text) {
    const clean = String(text || "").trim();
    if (!clean) return;
    try {
      const resp = await fetch("/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean })
      });
      const data = await resp.json();
      if (resp.ok && data.ok) {
        elStatus.textContent = "Sent: " + clean;
        pollState();
      } else {
        elStatus.textContent = "Error: " + (data.error || resp.status);
      }
    } catch (err) {
      elStatus.textContent = "Send failed: " + err;
    }
  }

  elForm.addEventListener("submit", function(ev) {
    ev.preventDefault();
    const val = elInput.value.trim();
    if (!val) return;
    elInput.value = "";
    sendCommand(val);
  });

  elEstop.addEventListener("click", function() {
    sendCommand("stop");
  });

  pollState();
  setInterval(pollState, 400);
})();
</script>
</body>
</html>
"""


class _HudHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer configured for fast, non-blocking shutdown."""

    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        hud_owner: LiveHudWebServer,
    ) -> None:
        self.hud_owner = hud_owner
        super().__init__(server_address, handler_cls)


class _HudRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the Live Audience HUD viewer."""

    protocol_version = "HTTP/1.1"
    server: _HudHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr access logs so live CLI demos stay clean.
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str | None,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        if content_type is not None:
            self.send_header("Content-Type", content_type)
        if status != HTTPStatus.NO_CONTENT:
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body and status != HTTPStatus.NO_CONTENT:
            self.wfile.write(body)
        self.wfile.flush()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        owner = self.server.hud_owner
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._send_bytes(
                HTTPStatus.OK,
                _INDEX_HTML.encode("utf-8"),
                "text/html; charset=utf-8",
            )
            return

        if path == "/frame.jpg":
            frame = owner._get_latest_frame()
            if frame is None:
                self._send_bytes(HTTPStatus.NO_CONTENT, b"", None)
            else:
                self._send_bytes(HTTPStatus.OK, frame, "image/jpeg")
            return

        if path == "/state.json":
            self._send_json(HTTPStatus.OK, owner._snapshot_state())
            return

        if path == "/stream.mjpg":
            self._serve_mjpeg_stream(owner)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        owner = self.server.hud_owner
        path = urlparse(self.path).path
        if path != "/command":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "missing Content-Length"},
            )
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "invalid Content-Length"},
            )
            return
        if content_length < 0 or content_length > MAX_COMMAND_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": f"payload exceeds {MAX_COMMAND_BODY_BYTES} bytes"},
            )
            return

        body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "invalid JSON body"},
            )
            return

        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "expected JSON object with string field 'text'"},
            )
            return

        text = data["text"].strip()
        if not text:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "command text must not be empty"},
            )
            return

        owner.add_event("operator", text)
        callback = owner._on_operator_command
        if callback is not None:
            try:
                callback(text)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": str(exc)},
                )
                return

        self._send_json(HTTPStatus.OK, {"ok": True, "text": text})

    def _serve_mjpeg_stream(self, owner: LiveHudWebServer) -> None:
        sock: socket.socket | None = self.connection if isinstance(self.connection, socket.socket) else None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cur_thread = threading.current_thread()
        owner._register_stream_client(cur_thread, sock)
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
            )
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()

            last_seq = 0
            while not owner._stop_event.is_set():
                frame, seq = owner._wait_for_frame(last_seq, timeout_s=0.25)
                if owner._stop_event.is_set():
                    break
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                header = (
                    f"--{MJPEG_BOUNDARY}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(frame)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(header)
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.close_connection = True
            owner._unregister_stream_client(cur_thread)


class LiveHudWebServer:
    """Thread-safe local HTTP server presenting a live Gemini Live audience HUD."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        *,
        goal: str = "",
        model: str = "",
        thinking_level: str = "",
        on_operator_command: Callable[[str], None] | None = None,
    ) -> None:
        self._host = host
        self._requested_port = int(port)
        self._port = int(port)
        self._on_operator_command = on_operator_command

        self._started_at: float = time.time()
        self._state_lock = threading.Lock()
        self._state: dict[str, Any] = {
            "goal": goal,
            "model": model,
            "thinking_level": thinking_level,
            "mode": "",
            "active_skill": "IDLE",
            "robot_pos": None,
            "heading_deg": None,
            "calibrated": False,
            "warp_enabled": False,
        }
        self._events: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=DEFAULT_MAX_EVENTS
        )
        self._event_seq = 0

        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._frame_updated_at: float | None = None

        self._stop_event = threading.Event()
        self._stream_lock = threading.Lock()
        self._stream_clients: dict[threading.Thread, socket.socket | None] = {}

        self._server_lock = threading.Lock()
        self._httpd: _HudHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}"

    @property
    def is_running(self) -> bool:
        return self._httpd is not None and not self._stop_event.is_set()

    def __enter__(self) -> LiveHudWebServer:
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.stop()

    def start(self) -> str:
        """Start the background HTTP server thread and return the bound URL."""
        with self._server_lock:
            if self._httpd is not None:
                return self.url

            self._stop_event.clear()
            self._started_at = time.time()
            httpd = _HudHTTPServer(
                (self._host, self._requested_port),
                _HudRequestHandler,
                self,
            )
            self._port = int(httpd.server_address[1])
            self._httpd = httpd
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.05},
                name=f"live-hud-http-{self._port}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return self.url

    def stop(self) -> None:
        """Stop the HTTP server cleanly (<0.5s) and unblock any open MJPEG streams."""
        with self._server_lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None

        if httpd is None:
            return

        # 1. Signal all active MJPEG stream loops to wake and exit cleanly.
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()

        # 2. Stop accepting new HTTP requests.
        with contextlib.suppress(Exception):
            httpd.shutdown()
        with contextlib.suppress(Exception):
            httpd.server_close()

        # 3. Give active MJPEG handler threads a brief window to finish and send FIN,
        #    then shut down any remaining stalled sockets so nothing hangs.
        deadline = time.monotonic() + 0.15
        while time.monotonic() < deadline:
            with self._stream_lock:
                if not self._stream_clients:
                    break
            time.sleep(0.01)

        with self._stream_lock:
            remaining = list(self._stream_clients.items())
        for _t, sock in remaining:
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
        for t, _sock in remaining:
            if t.is_alive():
                t.join(timeout=0.1)

        if thread is not None and thread.is_alive():
            thread.join(timeout=0.3)

    def update_frame(self, jpeg_bytes: bytes) -> None:
        """Store the latest 640x480 HUD JPEG and notify active MJPEG stream clients."""
        if not jpeg_bytes:
            return
        data = bytes(jpeg_bytes)
        with self._frame_cond:
            self._latest_jpeg = data
            self._frame_seq += 1
            self._frame_updated_at = time.time()
            self._frame_cond.notify_all()

    def update_state(self, **fields: Any) -> None:
        """Update dashboard telemetry fields (goal, active_skill, robot_pos, etc.)."""
        if not fields:
            return
        with self._state_lock:
            self._state.update(fields)

    def add_event(self, kind: str, text: str) -> None:
        """Append a timestamped event to the bounded 40-entry ring buffer."""
        with self._state_lock:
            self._event_seq += 1
            now = time.time()
            self._events.append(
                {
                    "seq": self._event_seq,
                    "ts": now,
                    "time": time.strftime("%H:%M:%S", time.localtime(now)),
                    "kind": str(kind),
                    "text": str(text),
                }
            )

    def _get_latest_frame(self) -> bytes | None:
        with self._frame_cond:
            return self._latest_jpeg

    def _wait_for_frame(
        self, last_seq: int, *, timeout_s: float = 0.25
    ) -> tuple[bytes | None, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout_s)
            return self._latest_jpeg, self._frame_seq

    def _snapshot_state(self) -> dict[str, Any]:
        with self._frame_cond:
            has_frame = self._latest_jpeg is not None
            frame_seq = self._frame_seq
            frame_updated_at = self._frame_updated_at
        with self._state_lock:
            snapshot = dict(self._state)
            snapshot["events"] = list(self._events)
        snapshot["has_frame"] = has_frame
        snapshot["frame_seq"] = frame_seq
        snapshot["frame_updated_at"] = frame_updated_at
        snapshot["uptime_s"] = max(0.0, time.time() - self._started_at)
        return snapshot

    def _register_stream_client(
        self, thread: threading.Thread, sock: socket.socket | None
    ) -> None:
        with self._stream_lock:
            self._stream_clients[thread] = sock

    def _unregister_stream_client(self, thread: threading.Thread) -> None:
        with self._stream_lock:
            self._stream_clients.pop(thread, None)


__all__ = [
    "DEFAULT_MAX_EVENTS",
    "LiveHudWebServer",
    "MAX_COMMAND_BODY_BYTES",
    "MJPEG_BOUNDARY",
]
