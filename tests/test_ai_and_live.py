"""Unit & integration tests for persistent camera parsing, daemon set_drive/sequence, Tier 2 AI & Tier 3 Live."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pc_radio.backends.mock import MockBackend
from pc_radio.core.config import default_malenki_hv_config
from pc_radio.core.env import load_dotenv
from pc_radio.frontends.ai_driver import (
    DriveDecision,
    resolve_ai_thinking_level,
    run_fast_ai_driver,
)
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.camera import SnapResult, extract_jpegs_from_buffer
from pc_radio.frontends.daemon import RadioDaemonServer, send_daemon_command
from pc_radio.frontends.live_driver import build_live_tool_declarations, run_live_ai_driver


@pytest.fixture()
def short_sock() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="pcr-ai-") as d:
        yield Path(d) / "d.sock"


def test_extract_jpegs_handles_partial_chunks_and_multiple_frames() -> None:
    buf = bytearray(b"junk\xff\xd8FRAME1\xff\xd9\xff\xd8FR")
    frames1 = extract_jpegs_from_buffer(buf)
    assert frames1 == [b"\xff\xd8FRAME1\xff\xd9"]
    assert buf == bytearray(b"\xff\xd8FR")

    buf.extend(b"AME2\xff\xd9trailing\xff")
    frames2 = extract_jpegs_from_buffer(buf)
    assert frames2 == [b"\xff\xd8FRAME2\xff\xd9"]
    # Keeps lone trailing 0xFF in case SOI spans next chunk
    assert buf == bytearray(b"\xff")


class _FakeWarmCamera:
    def __init__(self) -> None:
        self.is_running = True
        self.stopped = False
        self.jpeg = b"\xff\xd8\xff\xe0WARMJPEG\xff\xd9"

    def get_latest_jpeg(
        self, *, wait_fresh: bool = False, min_new_frames: int = 1, timeout_s: float = 2.0
    ) -> bytes:
        return self.jpeg

    def save_snapshot(
        self,
        out_path: str | Path,
        *,
        wait_fresh: bool = True,
        min_new_frames: int = 1,
        timeout_s: float = 2.0,
    ) -> SnapResult:
        p = Path(out_path)
        p.write_bytes(self.jpeg)
        return SnapResult(path=p.resolve(), size_bytes=len(self.jpeg), elapsed_ms=4.2, source="warm_camera")

    def stop(self) -> None:
        self.is_running = False
        self.stopped = True


def test_daemon_warm_snap_set_drive_watchdog_and_sequence(
    tmp_path: Path, short_sock: Path
) -> None:
    cfg = default_malenki_hv_config()
    mock = MockBackend(cfg.ppm)
    controller = CombatRobotController(config=cfg, backend=mock, install_signal_handlers=False)
    fake_cam = _FakeWarmCamera()

    daemon = RadioDaemonServer(
        controller=controller,
        socket_path=short_sock,
        arm_drive_on_start=True,
        max_move_s=0.5,
        max_sequence_s=1.0,
        settle_s=0.01,
        camera=fake_cam,  # type: ignore[arg-type]
    )
    daemon.start()
    try:
        # 1) Warm camera snap RPC
        out = tmp_path / "warm.jpg"
        snap_resp = send_daemon_command({"cmd": "snap", "path": str(out)}, socket_path=short_sock)
        assert snap_resp["ok"] is True
        assert snap_resp["source"] == "warm_camera"
        assert out.read_bytes() == fake_cam.jpeg

        # 2) Continuous set_drive with automatic hold_s watchdog expiry
        sd_resp = send_daemon_command(
            {"cmd": "set_drive", "throttle": 0.9, "steering": 0.5, "hold_s": 0.10},
            socket_path=short_sock,
        )
        assert sd_resp["ok"] is True
        time.sleep(0.05)
        assert mock.last_frame is not None
        assert mock.last_frame.channels_us[1] > 1800

        # After hold_s expires, watchdog auto-zeroes drive to (1500, 1500)
        time.sleep(0.14)
        assert mock.last_frame.channels_us[:2] == (1500, 1500)

        # 3) Chained sequence of curved arcs
        seq_resp = send_daemon_command(
            {
                "cmd": "sequence",
                "moves": [
                    {"throttle": 0.8, "steering": 0.4, "seconds": 0.05},
                    {"throttle": 0.8, "steering": -0.4, "seconds": 0.05},
                ],
            },
            socket_path=short_sock,
        )
        assert seq_resp["ok"] is True
        assert seq_resp["executed"]["segments_completed"] == 2
        time.sleep(0.05)
        assert mock.last_frame.channels_us[:2] == (1500, 1500)
    finally:
        daemon.stop()
        assert fake_cam.stopped is True


def test_load_dotenv_does_not_override_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_PC_RADIO_KEY=from_file\nTEST_PC_RADIO_KEEP=ignored\n", encoding="utf-8")
    monkeypatch.delenv("TEST_PC_RADIO_KEY", raising=False)
    monkeypatch.setenv("TEST_PC_RADIO_KEEP", "already_set")

    load_dotenv(env_file)
    assert Path(env_file).exists()
    import os

    assert os.environ["TEST_PC_RADIO_KEY"] == "from_file"
    assert os.environ["TEST_PC_RADIO_KEEP"] == "already_set"


def test_fast_ai_driver_pipelined_loop_and_clean_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()
    sent_commands: list[dict[str, Any]] = []
    api_calls: list[dict[str, Any]] = []

    canned = [
        json.dumps(
            {
                "throttle": 0.85,
                "steering": 0.45,
                "duration_s": 0.7,
                "phase": "orbiting",
                "note": "curving right around hexapod",
                "done": False,
            }
        ),
        json.dumps(
            {
                "throttle": 0.0,
                "steering": 0.0,
                "duration_s": 0.2,
                "phase": "done",
                "note": "completed full circle",
                "done": True,
            }
        ),
    ]

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            api_calls.append(kwargs)
            return SimpleNamespace(output_text=canned.pop(0))

    class _FakeClient:
        interactions = _FakeInteractions()

    def _fake_send(payload: dict[str, Any]) -> dict[str, Any]:
        sent_commands.append(payload)
        if payload["cmd"] == "status":
            return {"ok": True, "state": "ARMED", "camera_ready": True}
        return {"ok": True}

    decisions = run_fast_ai_driver(
        goal="Orbit blue hexapod",
        config=cfg,
        model="gemini-helium",
        max_steps=5,
        continuous=True,
        client_factory=lambda _k: _FakeClient(),
        frame_provider=lambda: b"\xff\xd8FAKE\xff\xd9",
        command_sender=_fake_send,
    )

    assert len(decisions) == 2
    assert decisions[0] == DriveDecision(0.85, 0.45, 0.28, "orbiting", "curving right around hexapod", False)
    assert decisions[1].done is True
    assert api_calls[0]["store"] is False
    assert api_calls[0]["model"] == "gemini-helium"
    assert api_calls[0]["generation_config"] == {"thinking_level": "minimal"}
    assert api_calls[0]["input"][1]["type"] == "image"
    assert api_calls[0]["response_format"]["mime_type"] == "application/json"

    assert resolve_ai_thinking_level("gemini-helium", "minimal") == "minimal"
    assert resolve_ai_thinking_level("gemini-4-neon", "minimal") == "low"
    assert resolve_ai_thinking_level("gemini-4-carbon", "minimal") == "low"

    # Sent bounded continuous set_drive on step 1 (clamped to safe AI duration cap) and zeroed on exit
    set_drives = [c for c in sent_commands if c["cmd"] == "set_drive"]
    assert set_drives[0]["throttle"] == pytest.approx(0.85)
    assert set_drives[0]["steering"] == pytest.approx(0.45)
    assert set_drives[0]["hold_s"] <= 0.28
    assert set_drives[-1]["throttle"] == 0.0
    assert set_drives[-1]["steering"] == 0.0


def test_live_driver_tool_declarations_and_mock_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()

    # Create lightweight stub types module so this test runs even without google-genai installed
    class _StubObj:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    fake_types = SimpleNamespace(
        FunctionDeclaration=_StubObj,
        Tool=_StubObj,
        LiveConnectConfig=_StubObj,
        ThinkingConfig=_StubObj,
        AudioTranscriptionConfig=_StubObj,
        ProactivityConfig=_StubObj,
        ContextWindowCompressionConfig=_StubObj,
        SlidingWindow=_StubObj,
        Blob=_StubObj,
        FunctionResponse=_StubObj,
    )

    tools = build_live_tool_declarations(fake_types)
    decls = tools[0].function_declarations
    assert [d.name for d in decls] == ["set_drive", "stop_robot", "task_complete"]
    assert all(d.behavior == "NON_BLOCKING" for d in decls)

    sent_realtime: list[dict[str, Any]] = []
    sent_tool_resps: list[Any] = []
    robot_cmds: list[dict[str, Any]] = []

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def send_realtime_input(self, **kwargs: Any) -> None:
            sent_realtime.append(kwargs)

        async def send_tool_response(self, *, function_responses: list[Any]) -> None:
            sent_tool_resps.extend(function_responses)

        async def receive(self) -> Any:
            yield SimpleNamespace(
                go_away=None,
                server_content=SimpleNamespace(
                    output_transcription=SimpleNamespace(text="Turning right around hexapod")
                ),
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(
                            id="fc-1",
                            name="set_drive",
                            args={"throttle": 0.8, "steering": 0.5, "hold_seconds": 0.9, "note": "arc"},
                        )
                    ]
                ),
            )
            yield SimpleNamespace(
                go_away=None,
                server_content=None,
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(
                            id="fc-2",
                            name="task_complete",
                            args={"summary": "Finished circle"},
                        )
                    ]
                ),
            )

    class _FakeLive:
        def connect(self, *, model: str, config: Any) -> _FakeSession:
            assert model == "gemini-live-1"
            assert config.response_modalities == ["AUDIO"]
            return _FakeSession()

    class _FakeClient:
        aio = SimpleNamespace(live=_FakeLive())

    import sys

    fake_genai_pkg = SimpleNamespace(Client=lambda **_kw: _FakeClient(), types=fake_types)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake_genai_pkg))
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    def _fake_send(payload: dict[str, Any]) -> dict[str, Any]:
        robot_cmds.append(payload)
        if payload["cmd"] == "status":
            return {"ok": True, "state": "ARMED", "camera_ready": True}
        return {"ok": True}

    stats = run_live_ai_driver(
        goal="Orbit hexapod",
        config=cfg,
        video_fps=2.0,
        max_duration_s=5.0,
        client_factory=lambda _k: _FakeClient(),
        frame_provider=lambda: b"\xff\xd8LIVE\xff\xd9",
        command_sender=_fake_send,
    )

    assert stats["completed"] is True
    assert stats["tool_calls"] == 2
    assert any("video" in item for item in sent_realtime)
    assert any(c.get("cmd") == "set_drive" and c.get("throttle") == pytest.approx(0.80) for c in robot_cmds)
    assert robot_cmds[-1] == {"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1}
    assert len(sent_tool_resps) == 2
    assert sent_tool_resps[0].response["scheduling"] == "SILENT"
