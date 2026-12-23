"""Tests for Live Audience HUD web viewer and 24 kHz Gemini Live audio output."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from pc_radio.frontends.audio_out import (
    DEFAULT_QUEUE_MAXSIZE,
    LiveAudioPlayer,
    detect_audio_player_cmd,
)
from pc_radio.frontends.web_hud import (
    DEFAULT_MAX_EVENTS,
    MAX_COMMAND_BODY_BYTES,
    LiveHudWebServer,
)


def _http_get(url: str, *, timeout: float = 3.0) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, dict(resp.headers.items()), resp.read()


def _http_post_json(
    url: str, payload: dict[str, Any], *, timeout: float = 3.0
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# LiveHudWebServer tests
# ---------------------------------------------------------------------------


def test_hud_index_html_offline_and_wires_endpoints() -> None:
    srv = LiveHudWebServer(
        host="127.0.0.1",
        port=0,
        goal="Orbit the pylon",
        model="gemini-live-1",
        thinking_level="minimal",
    )
    url = srv.start()
    try:
        assert srv.port > 0
        assert url == f"http://127.0.0.1:{srv.port}"
        assert srv.url == url
        assert srv.is_running is True

        status, headers, body = _http_get(f"{url}/")
        html = body.decode("utf-8")
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        assert "/stream.mjpg" in html
        assert "/state.json" in html
        assert "/command" in html
        assert "E-STOP" in html
        # Strictly offline: zero external HTTP(S) CDN/font URLs
        assert "http://" not in html.lower()
        assert "https://" not in html.lower()
    finally:
        srv.stop()
    assert srv.is_running is False


def test_hud_frame_jpg_before_and_after_update() -> None:
    fake_jpeg_1 = b"\xff\xd8\xff\xe0MOCK_HUD_FRAME_1\xff\xd9"
    fake_jpeg_2 = b"\xff\xd8\xff\xe0MOCK_HUD_FRAME_2_LONGER\xff\xd9"

    with LiveHudWebServer(host="127.0.0.1", port=0) as srv:
        # Before any frame is pushed: 204 No Content
        status_empty, _hdrs, body_empty = _http_get(f"{srv.url}/frame.jpg")
        assert status_empty == 204
        assert body_empty == b""

        srv.update_frame(fake_jpeg_1)
        status1, hdrs1, body1 = _http_get(f"{srv.url}/frame.jpg")
        assert status1 == 200
        assert hdrs1.get("Content-Type") == "image/jpeg"
        assert body1 == fake_jpeg_1

        srv.update_frame(fake_jpeg_2)
        status2, _hdrs2, body2 = _http_get(f"{srv.url}/frame.jpg")
        assert status2 == 200
        assert body2 == fake_jpeg_2


def test_hud_state_json_fields_and_bounded_event_ring_buffer() -> None:
    with LiveHudWebServer(
        host="127.0.0.1",
        port=0,
        goal="Drive to center",
        model="gemini-live-1",
        thinking_level="low",
    ) as srv:
        srv.update_state(
            active_skill="drive_to",
            robot_pos=[0.42, 0.61],
            heading_deg=-35.5,
            calibrated=True,
            warp_enabled=True,
            mode="Mode2(NON_BLOCKING)",
        )
        # Push more than DEFAULT_MAX_EVENTS (40) events to confirm ring-buffer cap
        total_events = DEFAULT_MAX_EVENTS + 15
        for i in range(total_events):
            kind = ("gemini", "skill", "operator", "system")[i % 4]
            srv.add_event(kind, f"event-{i}")

        status, hdrs, body = _http_get(f"{srv.url}/state.json")
        assert status == 200
        assert "application/json" in hdrs.get("Content-Type", "")
        state = json.loads(body.decode("utf-8"))

        assert state["goal"] == "Drive to center"
        assert state["model"] == "gemini-live-1"
        assert state["thinking_level"] == "low"
        assert state["active_skill"] == "drive_to"
        assert state["robot_pos"] == [0.42, 0.61]
        assert state["heading_deg"] == pytest.approx(-35.5)
        assert state["calibrated"] is True
        assert state["warp_enabled"] is True
        assert state["mode"] == "Mode2(NON_BLOCKING)"
        assert state["has_frame"] is False

        events = state["events"]
        assert len(events) == DEFAULT_MAX_EVENTS
        assert events[0]["text"] == f"event-{total_events - DEFAULT_MAX_EVENTS}"
        assert events[-1]["text"] == f"event-{total_events - 1}"
        assert events[-1]["kind"] in {"gemini", "skill", "operator", "system"}
        assert isinstance(events[-1]["ts"], float)
        assert isinstance(events[-1]["time"], str)


def test_hud_post_command_invokes_callback_and_enforces_limits() -> None:
    received: list[str] = []

    with LiveHudWebServer(
        host="127.0.0.1",
        port=0,
        goal="Explore arena",
        on_operator_command=received.append,
    ) as srv:
        status, resp = _http_post_json(f"{srv.url}/command", {"text": "  tighter circle  "})
        assert status == 200
        assert resp["ok"] is True
        assert received == ["tighter circle"]

        # E-STOP command payload
        status_stop, resp_stop = _http_post_json(f"{srv.url}/command", {"text": "stop"})
        assert status_stop == 200
        assert resp_stop["ok"] is True
        assert received == ["tighter circle", "stop"]

        # Recorded as operator events in /state.json
        _, _, body = _http_get(f"{srv.url}/state.json")
        events = json.loads(body.decode("utf-8"))["events"]
        assert [(e["kind"], e["text"]) for e in events] == [
            ("operator", "tighter circle"),
            ("operator", "stop"),
        ]

        # Reject oversized payload (> 1 KB)
        oversized = json.dumps({"text": "x" * (MAX_COMMAND_BODY_BYTES + 32)}).encode("utf-8")
        req_big = urllib.request.Request(
            f"{srv.url}/command",
            data=oversized,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_big:
            urllib.request.urlopen(req_big, timeout=3.0)
        assert exc_big.value.code == 413
        exc_big.value.close()

        # Reject empty command text
        req_empty = urllib.request.Request(
            f"{srv.url}/command",
            data=json.dumps({"text": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_empty:
            urllib.request.urlopen(req_empty, timeout=3.0)
        assert exc_empty.value.code == 400
        exc_empty.value.close()


def test_hud_mjpeg_stream_pushes_frames_and_unblocks_on_stop() -> None:
    frame_a = b"\xff\xd8\xff\xe0STREAM_FRAME_A\xff\xd9"
    frame_b = b"\xff\xd8\xff\xe0STREAM_FRAME_B\xff\xd9"

    srv = LiveHudWebServer(host="127.0.0.1", port=0)
    url = srv.start()
    srv.update_frame(frame_a)

    collected = bytearray()
    stream_done = threading.Event()
    headers_seen: dict[str, str] = {}
    stream_error: list[BaseException] = []

    def _reader() -> None:
        try:
            with urllib.request.urlopen(f"{url}/stream.mjpg", timeout=5.0) as resp:
                headers_seen.update(resp.headers.items())
                while True:
                    chunk = resp.read1(1024)
                    if not chunk:
                        break
                    collected.extend(chunk)
        except BaseException as exc:  # pragma: no cover - asserted empty below
            stream_error.append(exc)
        finally:
            stream_done.set()

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        # Wait until first frame arrives, then push a second frame
        deadline = time.monotonic() + 2.0
        while frame_a not in collected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert frame_a in collected

        srv.update_frame(frame_b)
        deadline = time.monotonic() + 2.0
        while frame_b not in collected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert frame_b in collected

        # stop() must finish cleanly in <0.5s and unblock the open MJPEG client
        t0 = time.monotonic()
        srv.stop()
        stop_elapsed = time.monotonic() - t0
        assert stop_elapsed < 0.5, f"stop() took too long: {stop_elapsed:.3f}s"
    finally:
        srv.stop()

    assert stream_done.wait(timeout=1.5), "MJPEG client did not close cleanly on stop()"
    assert not stream_error
    assert "multipart/x-mixed-replace" in headers_seen.get("Content-Type", "")
    assert "boundary=frame" in headers_seen.get("Content-Type", "")
    assert b"--frame\r\n" in collected
    assert b"Content-Type: image/jpeg\r\n" in collected
    assert frame_a in collected
    assert frame_b in collected


def test_hud_bind_all_interfaces_and_unknown_routes() -> None:
    with LiveHudWebServer(host="0.0.0.0", port=0) as srv:
        assert srv.port > 0
        assert srv.url == f"http://0.0.0.0:{srv.port}"
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/does-not-exist", timeout=3.0)
        assert exc_404.value.code == 404
        exc_404.value.close()


# ---------------------------------------------------------------------------
# LiveAudioPlayer tests
# ---------------------------------------------------------------------------


def test_audio_player_mock_subprocess_playback_interrupt_and_stop() -> None:
    mock_cmd = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
    player = LiveAudioPlayer(sample_rate=24000, enabled=True, player_cmd=mock_cmd)
    assert player.available is True
    assert player.is_active is False
    assert player.bytes_played == 0
    assert player.interrupts == 0
    assert player.backend_name == Path(sys.executable).name

    assert player.start() is True
    try:
        assert player.is_active is True

        chunk = b"\x00\x01" * 100  # 200 bytes
        player.enqueue(chunk)

        deadline = time.monotonic() + 2.0
        while player.bytes_played < len(chunk) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert player.bytes_played == len(chunk)

        # Enqueue several chunks then immediately interrupt (barge-in flush)
        for _ in range(10):
            player.enqueue(chunk)
        player.interrupt()
        assert player.interrupts == 1
        assert player._queue.empty()

        # Player should restart pipe cleanly and continue playing fresh chunks
        played_after_interrupt = player.bytes_played
        fresh_chunk = b"\x02\x03" * 100
        player.enqueue(fresh_chunk)

        deadline = time.monotonic() + 2.0
        while (
            player.bytes_played < played_after_interrupt + len(fresh_chunk)
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert player.bytes_played >= played_after_interrupt + len(fresh_chunk)
    finally:
        player.stop()

    assert player.is_active is False


def test_audio_player_interrupt_flushes_queued_chunks_before_delivery(
    tmp_path: Path,
) -> None:
    """Verify interrupt() drops queued PCM chunks when the audio pipe is backed up."""
    # Subprocess waits before reading so queued chunks accumulate, then dumps what it got.
    marker_file = tmp_path / "played.bin"
    script = (
        "import sys, time\n"
        "time.sleep(0.15)\n"
        "data = sys.stdin.buffer.read()\n"
        f"open({str(marker_file)!r}, 'ab').write(data)\n"
    )
    player = LiveAudioPlayer(
        sample_rate=24000,
        enabled=True,
        player_cmd=[sys.executable, "-c", script],
    )
    assert player.start() is True
    try:
        # Fill past DEFAULT_QUEUE_MAXSIZE so drop-oldest also exercises cleanly
        big_chunk = b"\xaa\xbb" * 100
        for _ in range(DEFAULT_QUEUE_MAXSIZE + 8):
            player.enqueue(big_chunk)
        player.interrupt()
        assert player.interrupts == 1
        assert player._queue.empty()
    finally:
        player.stop()


def test_audio_player_graceful_noop_when_disabled_or_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Explicitly disabled (even when player_cmd is provided)
    disabled = LiveAudioPlayer(
        enabled=False,
        player_cmd=[sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
    )
    assert disabled.available is False
    assert disabled.backend_name == "disabled"
    assert disabled.start() is False
    assert disabled.is_active is False
    disabled.enqueue(b"\x00\x01" * 50)
    disabled.interrupt()
    disabled.stop()
    assert disabled.bytes_played == 0
    assert disabled.interrupts == 0

    # 2) No player binary found on PATH
    monkeypatch.setattr("pc_radio.frontends.audio_out.shutil.which", lambda _name: None)
    assert detect_audio_player_cmd(24000) is None

    missing = LiveAudioPlayer(enabled=True, player_cmd=None)
    assert missing.available is False
    assert missing.backend_name == "none"
    assert missing.start() is False
    assert missing.is_active is False
    missing.enqueue(b"\x00\x01" * 50)
    missing.interrupt()
    missing.stop()
    assert missing.bytes_played == 0

    # 3) Explicit non-existent binary degrades gracefully on start()
    bad_bin = LiveAudioPlayer(enabled=True, player_cmd=["nonexistent_audio_player_binary_xyz"])
    assert bad_bin.start() is False
    assert bad_bin.available is False
    assert bad_bin.is_active is False
    bad_bin.enqueue(b"\x00\x01" * 50)
    bad_bin.stop()
    assert bad_bin.bytes_played == 0


def test_detect_audio_player_cmd_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Prefers aplay when available
    monkeypatch.setattr(
        "pc_radio.frontends.audio_out.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("aplay", "paplay", "play") else None,
    )
    detected = detect_audio_player_cmd(24000)
    assert detected == (
        "aplay",
        ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1"],
    )

    # 2) Falls back to paplay
    monkeypatch.setattr(
        "pc_radio.frontends.audio_out.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("paplay", "play") else None,
    )
    detected = detect_audio_player_cmd(24000)
    assert detected == (
        "paplay",
        ["paplay", "--raw", "--format=s16le", "--rate=24000", "--channels=1"],
    )

    # 3) Falls back to SoX play
    monkeypatch.setattr(
        "pc_radio.frontends.audio_out.shutil.which",
        lambda name: f"/usr/bin/{name}" if name == "play" else None,
    )
    detected = detect_audio_player_cmd(24000)
    assert detected == (
        "play",
        ["play", "-q", "-t", "raw", "-e", "signed-integer", "-b", "16", "-r", "24000", "-c", "1", "-"],
    )
