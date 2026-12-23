"""Unit & integration tests for camera framing, daemon skills/RPCs, and redesigned Gemini Live 1 pilot."""

from __future__ import annotations

import asyncio
import base64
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
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.camera import RawFrame, SnapResult, extract_jpegs_from_buffer
from pc_radio.frontends.daemon import RadioDaemonServer, send_daemon_command
from pc_radio.frontends.cli import build_parser
from pc_radio.frontends.live_driver import (
    _run_live_session_async,
    build_live_system_instruction,
    build_live_tool_declarations,
    run_live_ai_driver,
)


@pytest.fixture()
def short_sock() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="pcr-live-") as d:
        yield Path(d) / "d.sock"


def test_extract_jpegs_handles_partial_chunks_and_multiple_frames() -> None:
    buf = bytearray(b"junk\xff\xd8FRAME1\xff\xd9\xff\xd8FR")
    frames1 = extract_jpegs_from_buffer(buf)
    assert frames1 == [b"\xff\xd8FRAME1\xff\xd9"]
    assert buf == bytearray(b"\xff\xd8FR")

    buf.extend(b"AME2\xff\xd9trailing\xff")
    frames2 = extract_jpegs_from_buffer(buf)
    assert frames2 == [b"\xff\xd8FRAME2\xff\xd9"]
    assert buf == bytearray(b"\xff")


class _FakeWarmCamera:
    def __init__(self) -> None:
        self.is_running = True
        self.stopped = False
        self.backend_name = "mock"
        self.negotiated_mode = "640x480 mock@30fps"
        self.measured_fps = 30.0
        self.seq = 1
        self.jpeg = b"\xff\xd8\xff\xe0WARMJPEG\xff\xd9"

    def get_latest_frame(
        self,
        *,
        wait_fresh: bool = False,
        min_new_frames: int = 1,
        min_timestamp_s: float = 0.0,
        timeout_s: float = 2.0,
    ) -> RawFrame:
        self.seq += 1
        return RawFrame(
            timestamp_s=time.monotonic(),
            seq=self.seq,
            width=640,
            height=480,
            bgr=None,
            jpeg=self.jpeg,
            backend="mock",
        )

    def wait_until_settled(
        self, *, min_after_ts: float, **_kwargs: Any
    ) -> tuple[RawFrame, float]:
        return self.get_latest_frame(wait_fresh=True), 0.02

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
        return SnapResult(
            path=p.resolve(),
            size_bytes=len(self.jpeg),
            elapsed_ms=4.2,
            source="warm_camera_mock",
            frame_age_ms=5.0,
        )

    def stop(self) -> None:
        self.is_running = False
        self.stopped = True


def test_daemon_warm_snap_set_drive_pulse_and_skill_rpcs(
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
        # 1) Warm camera snap RPC & status telemetry
        out = tmp_path / "warm.jpg"
        snap_resp = send_daemon_command({"cmd": "snap", "path": str(out)}, socket_path=short_sock)
        assert snap_resp["ok"] is True
        assert out.read_bytes() == fake_cam.jpeg

        st = send_daemon_command({"cmd": "status"}, socket_path=short_sock)
        assert st["ok"] is True
        assert "tx_stats" in st
        assert st["camera_backend"] == "mock"

        # 2) Continuous set_drive with automatic 5ms watchdog expiry
        sd_resp = send_daemon_command(
            {"cmd": "set_drive", "throttle": 0.9, "steering": 0.5, "hold_s": 0.08},
            socket_path=short_sock,
        )
        assert sd_resp["ok"] is True
        time.sleep(0.04)
        assert mock.last_frame is not None and mock.last_frame.channels_us[1] > 1800
        time.sleep(0.10)
        assert mock.last_frame.channels_us[:2] == (1500, 1500)

        # 3) Exact frame-counted pulse RPC
        pulse_resp = send_daemon_command(
            {"cmd": "pulse", "throttle": 0.0, "steering": 0.85, "n_frames": 3},
            socket_path=short_sock,
        )
        assert pulse_resp["ok"] is True
        assert pulse_resp["executed"]["n_frames"] == 3
        time.sleep(0.04)
        assert mock.last_frame.channels_us[:2] == (1500, 1500)

        # 4) Open-loop turn_by skill via daemon `run_skill` RPC (works even without valid JPEG decode)
        skill_resp = send_daemon_command(
            {"cmd": "run_skill", "skill": "turn_by", "args": {"delta_deg": 45}},
            socket_path=short_sock,
        )
        assert skill_resp["ok"] is True
        assert skill_resp["result"]["status"] == "reached"
        assert skill_resp["result"]["pulses_used"] == 1

        # 5) Non-blocking cancel_skill RPC keeps drive ARMED (does not latch ESTOP)
        cancel_resp = send_daemon_command({"cmd": "cancel_skill"}, socket_path=short_sock)
        assert cancel_resp["ok"] is True
        assert cancel_resp["state"] == "ARMED"

        # 6) Gemini-seeded locate_robot / seed_robot RPC updates tracker & skill engine cleanly
        seed_resp = send_daemon_command(
            {"cmd": "seed_robot", "x": 0.42, "y": 0.71, "heading_deg": -15.0},
            socket_path=short_sock,
        )
        assert seed_resp["ok"] is True
        assert seed_resp["result"]["status"] == "reached"
        assert seed_resp["result"]["heading_source"] == "gemini_seeded"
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
    import os

    assert os.environ["TEST_PC_RADIO_KEY"] == "from_file"
    assert os.environ["TEST_PC_RADIO_KEEP"] == "already_set"


def _make_fake_genai_types() -> Any:
    class _StubObj:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    return SimpleNamespace(
        FunctionDeclaration=_StubObj,
        Tool=_StubObj,
        LiveConnectConfig=_StubObj,
        ThinkingConfig=_StubObj,
        AudioTranscriptionConfig=_StubObj,
        ProactivityConfig=_StubObj,
        ContextWindowCompressionConfig=_StubObj,
        SlidingWindow=_StubObj,
        SessionResumptionConfig=_StubObj,
        RealtimeInputConfig=_StubObj,
        MediaResolution=SimpleNamespace(MEDIA_RESOLUTION_MEDIUM="MEDIA_RESOLUTION_MEDIUM"),
        Blob=_StubObj,
        FunctionResponse=_StubObj,
    )


def test_live_tool_declarations_mode1_blocking_vs_mode2_non_blocking() -> None:
    fake_types = _make_fake_genai_types()

    # Mode 1 (minimal): motion skills & task_complete are BLOCKING; stop_robot & locate_robot are NON_BLOCKING
    decls_m1 = build_live_tool_declarations(fake_types, thinking_level="minimal")[0].function_declarations
    names = [d.name for d in decls_m1]
    assert names == [
        "drive_to",
        "follow_waypoints",
        "turn_to_heading",
        "turn_by",
        "move_relative",
        "locate_robot",
        "stop_robot",
        "task_complete",
    ]
    by_name_m1 = {d.name: d.behavior for d in decls_m1}
    assert by_name_m1["drive_to"] == "BLOCKING"
    assert by_name_m1["follow_waypoints"] == "BLOCKING"
    assert by_name_m1["locate_robot"] == "NON_BLOCKING"
    assert by_name_m1["stop_robot"] == "NON_BLOCKING"

    # Mode 2 (default medium / low): ALL tools MUST be NON_BLOCKING
    decls_m2 = build_live_tool_declarations(fake_types)[0].function_declarations
    assert all(d.behavior == "NON_BLOCKING" for d in decls_m2)

    # Pure-Gemini teaching mode exposes ONLY open-loop primitives
    decls_pure = build_live_tool_declarations(fake_types, pure_gemini=True)[0].function_declarations
    assert [d.name for d in decls_pure] == ["turn_by", "move_relative", "stop_robot", "task_complete"]

    # CLI flags & prompt checks
    parsed = build_parser().parse_args(
        ["live-drive", "--goal", "Circle obstacle", "--hud-server", "--hud-port", "8085", "--audio-out", "--pure-gemini"]
    )
    assert parsed.thinking == "medium"
    assert parsed.hud_server is True
    assert parsed.hud_port == 8085
    assert parsed.audio_out is True
    assert parsed.pure_gemini is True
    prompt = build_live_system_instruction("Circle obstacle")
    assert "backtrack" in prompt.lower()
    assert "locate_robot" in prompt
    assert "BOT:LOST" in prompt
    assert "move_relative" in prompt
    pure_prompt = build_live_system_instruction("Circle obstacle", pure_gemini=True)
    assert "PURE-GEMINI" in pure_prompt
    assert "backtrack" in pure_prompt.lower()


def test_live_driver_protocol_phase_locked_handoff_cancellation_and_operator_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()
    fake_types = _make_fake_genai_types()

    captured_configs: list[Any] = []
    sent_realtime: list[dict[str, Any]] = []
    sent_tool_resps: list[Any] = []
    robot_cmds: list[dict[str, Any]] = []
    skill_started = asyncio.Event()

    class _FakeSession:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def send_realtime_input(self, **kwargs: Any) -> None:
            sent_realtime.append(kwargs)

        async def send_tool_response(self, *, function_responses: list[Any]) -> None:
            sent_tool_resps.extend(function_responses)

        async def receive(self) -> Any:
            if self._idx == 0:
                # 1) Save resumption handle + drain 24kHz audio PCM bytes + call drive_to
                yield SimpleNamespace(
                    session_resumption_update=SimpleNamespace(resumable=True, new_handle="handle-abc"),
                    go_away=None,
                    tool_call_cancellation=None,
                    server_content=SimpleNamespace(
                        interaction_status="IN_PROGRESS",
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x00" * 640))]
                        ),
                        output_transcription=SimpleNamespace(text="Driving to waypoint."),
                    ),
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-1",
                                name="drive_to",
                                args={"x": 0.72, "y": 0.65},
                            )
                        ]
                    ),
                )
                await asyncio.sleep(0.06)

                # 2) Server issues a skill that gets canceled via tool_call_cancellation (must NOT double-respond!)
                yield SimpleNamespace(
                    session_resumption_update=None,
                    go_away=None,
                    tool_call_cancellation=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-cancel",
                                name="follow_waypoints",
                                args={"waypoints": [{"x": 0.7, "y": 0.3}]},
                            )
                        ]
                    ),
                )
                await asyncio.sleep(0.02)
                yield SimpleNamespace(
                    session_resumption_update=None,
                    go_away=None,
                    tool_call_cancellation=SimpleNamespace(ids=["fc-cancel"]),
                    server_content=None,
                    tool_call=None,
                )
                await asyncio.sleep(0.05)

                # 3) Server triggers GoAway -> client must reconnect using handle-abc!
                yield SimpleNamespace(
                    session_resumption_update=None,
                    go_away=SimpleNamespace(time_left="5s"),
                    tool_call_cancellation=None,
                    server_content=None,
                    tool_call=None,
                )
            else:
                # Reconnected session: start slow skill, let operator preempt with top-level scheduling="SILENT"!
                yield SimpleNamespace(
                    session_resumption_update=None,
                    go_away=None,
                    tool_call_cancellation=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-preempt",
                                name="drive_to",
                                args={"x": 0.25, "y": 0.25},
                            )
                        ]
                    ),
                )
                await asyncio.sleep(0.12)
                yield SimpleNamespace(
                    session_resumption_update=None,
                    go_away=None,
                    tool_call_cancellation=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="fc-done",
                                name="task_complete",
                                args={"summary": "Mission accomplished"},
                            )
                        ]
                    ),
                )

    session_idx = [0]

    class _FakeLive:
        def connect(self, *, model: str, config: Any) -> _FakeSession:
            assert model == "gemini-live-1"
            captured_configs.append(config)
            idx = session_idx[0]
            session_idx[0] += 1
            return _FakeSession(idx)

    class _FakeClient:
        aio = SimpleNamespace(live=_FakeLive())

    import sys

    fake_genai_pkg = SimpleNamespace(Client=lambda **_kw: _FakeClient(), types=fake_types)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake_genai_pkg))
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    raw_b64 = base64.b64encode(b"\xff\xd8LIVE\xff\xd9").decode("ascii")

    def _fake_send(payload: dict[str, Any]) -> dict[str, Any]:
        robot_cmds.append(payload)
        cmd = payload["cmd"]
        if cmd == "status":
            return {"ok": True, "state": "ARMED", "camera_ready": True}
        if cmd == "calibrate":
            return {"ok": True, "summary": "CAL OK", "kinematics": {"omega_cw_deg_s": 500.0}}
        if cmd == "observe":
            return {
                "ok": True,
                "jpeg_b64": raw_b64,
                "observation": {"robot_detected": True, "robot_pos": [0.5, 0.5], "heading_deg": 0.0},
                "hud_state": {"skill_status": "IDLE", "waypoints": [], "keepout_circles": []},
                "frame_age_ms": 25.0,
            }
        if cmd == "run_skill":
            if payload["skill"] in ("follow_waypoints",) or payload["args"].get("x") == 0.25:
                time.sleep(0.08)
            return {
                "ok": True,
                "result": {
                    "status": "reached",
                    "robot_pos": [0.72, 0.65],
                    "heading_deg": 0.0,
                    "pulses_used": 3,
                    "detail": "ok",
                },
            }
        return {"ok": True}

    op_q: asyncio.Queue[str] = asyncio.Queue()

    async def _run() -> dict[str, Any]:
        async def _inject_op() -> None:
            # Wait until second session starts fc-preempt
            for _ in range(80):
                if any(
                    c.get("cmd") == "run_skill" and c.get("args", {}).get("x") == 0.25
                    for c in robot_cmds
                ):
                    await op_q.put("reverse direction")
                    return
                await asyncio.sleep(0.01)

        injector = asyncio.create_task(_inject_op())
        try:
            return await _run_live_session_async(
                goal="Test mission",
                config=cfg,
                video_fps=1.0,
                max_duration_s=5.0,
                thinking_level="minimal",
                calibrate=True,
                enable_hud=False,
                client_factory=lambda _k: _FakeClient(),
                command_sender=_fake_send,
                operator_queue=op_q,
            )
        finally:
            injector.cancel()

    stats = asyncio.run(_run())

    # Verify LiveConnectConfig invariants & GoAway SessionResumption
    assert len(captured_configs) == 2
    assert captured_configs[0].response_modalities == ["AUDIO"]
    assert captured_configs[0].proactivity.proactive_video is False
    assert captured_configs[0].media_resolution == "MEDIA_RESOLUTION_MEDIUM"
    assert captured_configs[0].realtime_input_config.turn_coverage == "TURN_INCLUDES_ALL_INPUT"
    assert captured_configs[1].session_resumption.handle == "handle-abc"

    # Verify stats & audio draining
    assert stats["completed"] is True
    assert stats["calibrated"] is True
    assert stats["reconnects"] == 1
    assert stats["tool_cancellations"] == 1
    assert stats["audio_bytes_drained"] == 640

    # Verify fc-cancel was NEVER double-responded to!
    resp_ids = [r.id for r in sent_tool_resps]
    assert "fc-1" in resp_ids
    assert "fc-cancel" not in resp_ids
    assert "fc-preempt" in resp_ids
    assert "fc-done" in resp_ids

    # Verify operator preemption used TOP-LEVEL FunctionResponse.scheduling == "SILENT" (NOT inside response dict!)
    preempt_fr = next(r for r in sent_tool_resps if r.id == "fc-preempt")
    assert preempt_fr.scheduling == "SILENT"
    assert "scheduling" not in preempt_fr.response
    assert preempt_fr.response["status"] == "preempted_by_operator"

    # Verify operator instruction was delivered cleanly and ZERO periodic telemetry spam occurred
    text_msgs = [m["text"] for m in sent_realtime if "text" in m]
    assert any("Operator instruction: reverse direction" in t for t in text_msgs)
    assert not any("[TELEMETRY]" in t for t in text_msgs)


def test_live_driver_mode2_low_thinking_omits_scheduling_and_anti_thrash_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()
    fake_types = _make_fake_genai_types()
    sent_tool_resps: list[Any] = []

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def send_realtime_input(self, **_kwargs: Any) -> None:
            return None

        async def send_tool_response(self, *, function_responses: list[Any]) -> None:
            sent_tool_resps.extend(function_responses)

        async def receive(self) -> Any:
            yield SimpleNamespace(
                session_resumption_update=None,
                go_away=None,
                tool_call_cancellation=None,
                server_content=SimpleNamespace(interaction_status="IN_PROGRESS"),
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(id="m2-1", name="drive_to", args={"x": 0.70, "y": 0.60})
                    ]
                ),
            )
            await asyncio.sleep(0.02)
            # Duplicate nearly-identical target within <0.8s MUST trigger busy_in_progress!
            yield SimpleNamespace(
                session_resumption_update=None,
                go_away=None,
                tool_call_cancellation=None,
                server_content=None,
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(id="m2-dup", name="drive_to", args={"x": 0.72, "y": 0.61})
                    ]
                ),
            )
            await asyncio.sleep(0.10)
            yield SimpleNamespace(
                session_resumption_update=None,
                go_away=None,
                tool_call_cancellation=None,
                server_content=SimpleNamespace(interaction_status="IDLE"),
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(id="m2-done", name="task_complete", args={"summary": "ok"})
                    ]
                ),
            )

    class _FakeLive:
        def connect(self, *, model: str, config: Any) -> _FakeSession:
            assert config.thinking_config.thinking_level == "medium"
            return _FakeSession()

    class _FakeClient:
        aio = SimpleNamespace(live=_FakeLive())

    import sys

    fake_genai_pkg = SimpleNamespace(Client=lambda **_kw: _FakeClient(), types=fake_types)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake_genai_pkg))
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    def _fake_send(payload: dict[str, Any]) -> dict[str, Any]:
        if payload["cmd"] == "status":
            return {"ok": True, "state": "ARMED", "camera_ready": False}
        if payload["cmd"] == "run_skill":
            time.sleep(0.08)
            return {"ok": True, "result": {"status": "reached", "robot_pos": [0.7, 0.6], "pulses_used": 2}}
        return {"ok": True}

    stats = run_live_ai_driver(
        goal="Drive to point",
        config=cfg,
        calibrate=False,
        enable_hud=False,
        hud_server=True,
        hud_port=0,
        audio_out=False,
        client_factory=lambda _k: _FakeClient(),
        frame_provider=lambda: b"\xff\xd8LIVE\xff\xd9",
        command_sender=_fake_send,
    )
    assert stats["completed"] is True
    dup_resp = next(r for r in sent_tool_resps if r.id == "m2-dup")
    assert dup_resp.response["status"] == "busy_in_progress"
    assert all(not hasattr(r, "scheduling") for r in sent_tool_resps)
