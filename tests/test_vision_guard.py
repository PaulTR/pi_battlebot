"""Unit & integration tests for ArenaTracker and DriveGuardrail error detection & correction."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest

from pc_radio.core.config import default_malenki_hv_config
from pc_radio.frontends.ai_driver import run_fast_ai_driver
from pc_radio.frontends.live_driver import run_live_ai_driver
from pc_radio.frontends.vision_guard import (
    TRACK_H,
    TRACK_W,
    ArenaObservation,
    ArenaTracker,
    DriveGuardrail,
    StartupCalibration,
    compass_label,
    run_startup_calibration,
    wrap_angle_deg,
)


def _render_synthetic_arena(
    *,
    robot_pos: tuple[float, float] | None = (0.50, 0.72),
    heading_deg: float = 0.0,
    include_yellow_tape: bool = True,
    obstacle_pos: tuple[float, float] | None = (0.50, 0.35),
    stray_hexapod_brass: bool = True,
) -> bytes:
    """Build an 80x60 synthetic RGB24 frame matching grey carpet + black bot + yellow tape + blue hexapod."""
    w, h = TRACK_W, TRACK_H
    buf = bytearray([110, 110, 108] * (w * h))

    def paint_disk(cx_n: float, cy_n: float, r_px: float, rgb: tuple[int, int, int]) -> None:
        cx, cy = cx_n * w, cy_n * h
        r2 = r_px * r_px
        for y in range(max(0, int(cy - r_px - 1)), min(h, int(cy + r_px + 2))):
            for x in range(max(0, int(cx - r_px - 1)), min(w, int(cx + r_px + 2))):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                    i = (y * w + x) * 3
                    buf[i : i + 3] = bytes(rgb)

    if obstacle_pos is not None:
        paint_disk(obstacle_pos[0], obstacle_pos[1], 14.0, (55, 115, 185))
        if stray_hexapod_brass:
            # Small 4-pixel brass reflection inside the blue hexapod (must NOT fool yellow tracker!)
            paint_disk(obstacle_pos[0] + 0.02, obstacle_pos[1] + 0.02, 1.5, (185, 155, 70))

    if robot_pos is not None:
        rx, ry = robot_pos
        paint_disk(rx, ry, 9.0, (22, 22, 24))
        if include_yellow_tape:
            rad = math.radians(heading_deg)
            tx = rx + 0.055 * math.cos(rad)
            ty = ry + 0.075 * math.sin(rad)
            paint_disk(tx, ty, 3.5, (240, 220, 40))

    return bytes(buf)


def test_arena_tracker_localizes_robot_heading_and_blue_obstacle() -> None:
    tracker = ArenaTracker(marker_color="yellow")
    for expected_deg in (0.0, 90.0, -90.0, 180.0, -45.0):
        rgb = _render_synthetic_arena(robot_pos=(0.45, 0.70), heading_deg=expected_deg)
        obs = tracker.observe_rgb(rgb)
        assert obs.robot_detected is True
        assert obs.marker_detected is True
        assert obs.obstacle_detected is True
        assert obs.robot_x == pytest.approx(0.45, abs=0.05)
        assert obs.robot_y == pytest.approx(0.70, abs=0.05)
        assert obs.obstacle_x == pytest.approx(0.50, abs=0.05)
        assert obs.obstacle_y == pytest.approx(0.35, abs=0.05)
        assert obs.heading_deg is not None
        assert abs(wrap_angle_deg(obs.heading_deg - expected_deg)) < 20.0

    assert compass_label(0.0) == "RIGHT"
    assert compass_label(90.0) == "DOWN"
    assert compass_label(-90.0) == "UP"
    assert compass_label(180.0) == "LEFT"


def test_robot_behind_hexapod_does_not_hijack_hexapod_servos_for_heading() -> None:
    """Regression: robot at (0.57, 0.13) facing RIGHT above hexapod at (0.58, 0.38) must keep RIGHT heading."""
    tracker = ArenaTracker(marker_color="yellow")
    # Render robot above hexapod facing RIGHT (0°), with extra dark servos inside hexapod!
    rgb = bytearray(_render_synthetic_arena(robot_pos=(0.57, 0.13), heading_deg=0.0, obstacle_pos=(0.58, 0.36)))
    w, h = TRACK_W, TRACK_H
    # Paint dark black servo housing on the top edge of the blue hexapod (y ~ 0.28)
    for y in range(int(0.24 * h), int(0.32 * h)):
        for x in range(int(0.50 * w), int(0.66 * w)):
            i = (y * w + x) * 3
            rgb[i : i + 3] = bytes((18, 18, 20))

    obs = tracker.observe_rgb(bytes(rgb))
    assert obs.robot_detected is True
    assert obs.marker_detected is True
    assert obs.robot_y is not None and obs.robot_y < 0.20  # Must stay on robot (0.13), NOT hexapod (0.28)!
    assert obs.heading_deg is not None
    assert abs(wrap_angle_deg(obs.heading_deg - 0.0)) < 25.0  # Must stay ~RIGHT, NOT fake -90° UP!

    # Also verify steering invalidates stale inferred heading when marker temporarily disappears
    guard = DriveGuardrail()
    guard.observe(obs)
    cmd = guard.filter_command(throttle=0.0, steering=-0.85, duration_s=0.16)
    guard.record_executed(cmd)
    assert guard.inferred_heading_deg is None


def test_edge_guard_intercepts_outward_drive_and_turns_toward_center() -> None:
    guard = DriveGuardrail(max_throttle=0.75, max_steering=0.50, max_hold_s=0.50)

    # Robot near RIGHT edge (x=0.89, y=0.50) pointing UP-RIGHT (-30° -> outward).
    # Shortest turn back toward center (0.50, 0.50 -> 180°) is COUNTER-CLOCKWISE (-).
    obs_edge = ArenaObservation(
        robot_detected=True,
        robot_x=0.89,
        robot_y=0.50,
        marker_detected=True,
        heading_deg=-30.0,
    )
    guard.observe(obs_edge)
    cmd = guard.filter_command(throttle=0.8, steering=0.2, duration_s=0.5)
    assert cmd.overridden is True
    assert "EDGE_GUARD" in cmd.flags
    assert cmd.throttle == 0.0
    assert cmd.steering < 0.0  # Turns CCW back toward center!

    # If robot is right on the hard edge (x=0.95) pointing straight outward (0°), it backs up first
    obs_hard = ArenaObservation(
        robot_detected=True,
        robot_x=0.95,
        robot_y=0.50,
        marker_detected=True,
        heading_deg=0.0,
    )
    guard.observe(obs_hard)
    cmd_rev = guard.filter_command(throttle=0.7, steering=0.0, duration_s=0.4)
    assert cmd_rev.overridden is True
    assert "AUTO_REVERSE" in cmd_rev.flags
    assert cmd_rev.throttle < 0.0

    # If robot near RIGHT edge is already pointing INWARD (180° = LEFT), allow inward forward drive!
    obs_inward = ArenaObservation(
        robot_detected=True,
        robot_x=0.89,
        robot_y=0.50,
        marker_detected=True,
        heading_deg=180.0,
    )
    guard.observe(obs_inward)
    cmd_ok = guard.filter_command(throttle=0.6, steering=0.0, duration_s=0.35)
    assert cmd_ok.overridden is False
    assert cmd_ok.throttle > 0.0


def test_obstacle_guard_blocks_head_on_collision() -> None:
    guard = DriveGuardrail()
    # Robot right below blue hexapod pointing straight UP (-90°) into it
    obs = ArenaObservation(
        robot_detected=True,
        robot_x=0.50,
        robot_y=0.50,
        marker_detected=True,
        heading_deg=-90.0,
        obstacle_detected=True,
        obstacle_x=0.50,
        obstacle_y=0.35,
        obstacle_radius=0.11,
    )
    guard.observe(obs)
    cmd = guard.filter_command(throttle=0.7, steering=0.0, duration_s=0.4)
    assert cmd.overridden is True
    assert "OBSTACLE_GUARD" in cmd.flags
    assert cmd.throttle <= 0.0


def test_forward_bump_stall_triggers_automatic_reverse_backoff() -> None:
    guard = DriveGuardrail()
    # Robot near hexapod leg (dist=0.25, obs_radius=0.15 -> within obs_radius+0.18!)
    obs_near = ArenaObservation(
        robot_detected=True,
        robot_x=0.75,
        robot_y=0.45,
        marker_detected=True,
        heading_deg=-120.0,
        obstacle_detected=True,
        obstacle_x=0.52,
        obstacle_y=0.35,
        obstacle_radius=0.15,
    )
    guard.observe(obs_near)
    fwd = guard.filter_command(throttle=0.85, steering=0.0, duration_s=0.18)
    guard.record_executed(fwd)

    # Robot didn't move (wedged against hexapod leg!) -> must flag OBSTACLE_BUMP, not "push harder"!
    rep = guard.observe(obs_near)
    assert "OBSTACLE_BUMP" in rep.errors
    assert "BACK UP" in rep.advisory

    # If AI STILL tries to push forward, BUMP_GUARD overrides to reverse (-0.85) automatically!
    backoff = guard.filter_command(throttle=0.85, steering=0.0, duration_s=0.18)
    assert backoff.overridden is True
    assert "BUMP_GUARD" in backoff.flags
    assert backoff.throttle < 0.0


def test_overshoot_damping_veer_auto_trim_wrong_way_and_stall() -> None:
    guard = DriveGuardrail()

    # 1) OVERSHOT_TURN -> duration_scale automatically shortened (keeps carpet breakaway torque!)
    guard.observe(ArenaObservation(robot_detected=True, robot_x=0.50, robot_y=0.70, heading_deg=0.0))
    cmd1 = guard.filter_command(throttle=0.0, steering=0.85, duration_s=0.18)
    guard.record_executed(cmd1)
    rep1 = guard.observe(
        ArenaObservation(robot_detected=True, robot_x=0.50, robot_y=0.70, heading_deg=95.0)
    )
    assert "OVERSHOT_TURN" in rep1.errors
    assert guard.duration_scale < 1.0

    # 2) VEER_DRIFT during straight forward drive -> learns negative steering_trim to counter CW drift
    cmd2 = guard.filter_command(throttle=0.80, steering=0.0, duration_s=0.20)
    guard.record_executed(cmd2)
    rep2 = guard.observe(
        ArenaObservation(robot_detected=True, robot_x=0.50, robot_y=0.62, heading_deg=125.0)
    )
    assert "VEER_DRIFT" in rep2.errors
    assert guard.steering_trim < 0.0
    # Next straight command automatically receives counter-steering trim!
    cmd_trimmed = guard.filter_command(throttle=0.80, steering=0.0, duration_s=0.20)
    assert cmd_trimmed.steering == pytest.approx(guard.steering_trim, abs=0.01)

    # 3) WRONG_TURN_DIRECTION alert when spot-turn rotates opposite to commanded sign
    guard.steering_trim = 0.0
    cmd3 = guard.filter_command(throttle=0.0, steering=0.85, duration_s=0.15)
    guard.record_executed(cmd3)
    rep3 = guard.observe(
        ArenaObservation(robot_detected=True, robot_x=0.50, robot_y=0.62, heading_deg=95.0)
    )
    assert "WRONG_TURN_DIRECTION" in rep3.errors

    # 4) STALLED detector gently nudges duration_scale back up & advises firmer torque on weak turns
    dur_before = guard.duration_scale
    cmd4 = guard.filter_command(throttle=0.0, steering=0.45, duration_s=0.16)
    guard.record_executed(cmd4)
    rep4 = guard.observe(
        ArenaObservation(robot_detected=True, robot_x=0.50, robot_y=0.62, heading_deg=96.0)
    )
    assert "STALLED" in rep4.errors
    assert guard.duration_scale > dur_before
    assert "0.85" in rep4.advisory


def test_off_frame_backtrack_then_target_lost_stops_safely() -> None:
    guard = DriveGuardrail(max_lost_frames=4)
    # Robot visible at right side, drives forward (+0.85) and rolls out of frame
    guard.observe(ArenaObservation(robot_detected=True, robot_x=0.78, robot_y=0.70, heading_deg=5.0))
    fwd = guard.filter_command(throttle=0.85, steering=0.0, duration_s=0.25)
    guard.record_executed(fwd)

    # Lost frame #1 -> triggers OFF_FRAME_BACKTRACK with inverse (reverse) suggestion
    rep1 = guard.observe(ArenaObservation(robot_detected=False))
    assert "OFF_FRAME_BACKTRACK" in rep1.errors
    assert "TARGET_LOST" not in rep1.errors
    assert "do NOT set done=true" in guard.format_telemetry_for_prompt()

    # If AI tries to keep driving forward off-frame, guardrail overrides with reverse backtrack!
    bt_cmd = guard.filter_command(throttle=0.80, steering=0.0, duration_s=0.20)
    assert bt_cmd.overridden is True
    assert "OFF_FRAME_BACKTRACK" in bt_cmd.flags
    assert bt_cmd.throttle < 0.0

    # If AI itself chooses a valid reverse backtrack, guardrail allows it cleanly
    ai_bt = guard.filter_command(throttle=-0.80, steering=0.0, duration_s=0.20)
    assert ai_bt.overridden is False
    assert ai_bt.throttle == pytest.approx(-0.80)

    # Also verify telemetry includes explicit CW/CCW orbit guidance angles when obstacle is visible!
    guard_orbit = DriveGuardrail()
    guard_orbit.observe(
        ArenaObservation(
            robot_detected=True,
            robot_x=0.50,
            robot_y=0.72,
            marker_detected=True,
            heading_deg=0.0,
            obstacle_detected=True,
            obstacle_x=0.50,
            obstacle_y=0.38,
            obstacle_radius=0.14,
        )
    )
    telem = guard_orbit.format_telemetry_for_prompt()
    assert "Orbit guidance:" in telem
    assert "CCW circle around obstacle aim RIGHT (+0°, ALIGNED within ±30° -> DRIVE FORWARD NOW" in telem
    assert "CW circle aim LEFT (+180°" in telem

    # After 3 failed backtrack frames (lost_frames == max_lost_frames == 4) -> TARGET_LOST stops safely!
    guard.observe(ArenaObservation(robot_detected=False))
    guard.observe(ArenaObservation(robot_detected=False))
    rep4 = guard.observe(ArenaObservation(robot_detected=False))
    assert "TARGET_LOST" in rep4.errors
    stop_cmd = guard.filter_command(throttle=-0.80, steering=0.0, duration_s=0.20)
    assert stop_cmd.overridden is True
    assert stop_cmd.throttle == 0.0
    assert stop_cmd.steering == 0.0


def test_ai_driver_end_to_end_guardrail_overrides_runaway_edge_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()
    sent_commands: list[dict[str, Any]] = []
    prompts_seen: list[str] = []

    class _FakeTracker(ArenaTracker):
        def observe_jpeg(self, _jpeg: bytes) -> ArenaObservation:
            # Robot is sitting right against the RIGHT edge facing outward!
            return ArenaObservation(
                robot_detected=True,
                robot_x=0.95,
                robot_y=0.50,
                marker_detected=True,
                heading_deg=0.0,
                obstacle_detected=True,
                obstacle_x=0.50,
                obstacle_y=0.35,
                obstacle_radius=0.10,
            )

    canned = [
        json.dumps(
            {
                "throttle": 1.0,
                "steering": 0.0,
                "duration_s": 1.0,
                "phase": "charging_off_edge",
                "note": "bad runaway command",
                "done": False,
            }
        ),
        json.dumps(
            {
                "throttle": 0.0,
                "steering": 0.0,
                "duration_s": 0.2,
                "phase": "done",
                "note": "stopped",
                "done": True,
            }
        ),
    ]

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            prompts_seen.append(kwargs["input"][0]["text"])
            return SimpleNamespace(output_text=canned.pop(0))

    class _FakeClient:
        interactions = _FakeInteractions()

    def _fake_send(payload: dict[str, Any]) -> dict[str, Any]:
        sent_commands.append(payload)
        if payload["cmd"] == "status":
            return {"ok": True, "state": "ARMED", "camera_ready": True}
        return {"ok": True}

    run_fast_ai_driver(
        goal="Stay in frame",
        config=cfg,
        max_steps=4,
        continuous=False,
        calibrate=False,
        client_factory=lambda _k: _FakeClient(),
        frame_provider=lambda: b"\xff\xd8FAKE\xff\xd9",
        command_sender=_fake_send,
        tracker=_FakeTracker(),
    )

    # Telemetry was injected into Gemini's prompt
    assert "MEASURED TELEMETRY" in prompts_seen[0]
    assert "DANGER_EDGE" in prompts_seen[0]

    # Guardrail intercepted the runaway throttle=+1.0 command and reversed safely instead!
    moves = [c for c in sent_commands if c["cmd"] == "move"]
    assert len(moves) == 1
    assert moves[0]["throttle"] < 0.0
    assert moves[0]["seconds"] <= 0.30


def test_startup_calibration_measures_turns_straight_drift_and_tunes_guardrail() -> None:
    # Sequence of synthetic observations before/after:
    # 0) initial: (0.45, 0.72), hdg=0° (RIGHT)
    # 1) after CW 0.16s -> stalled (+3°), triggers automatic 0.22s retry!
    # 2) after CW 0.22s -> rotated +66° CW (hdg=+66°)
    # 3) after CCW 0.22s -> rotated -60° CCW (hdg=+6°)
    # 4) after straight forward 0.20s -> moved 0.14 right with +18° CW drift (hdg=+24°)
    obs_seq = iter(
        [
            ArenaObservation(
                robot_detected=True,
                robot_x=0.45,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=0.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
            ArenaObservation(
                robot_detected=True,
                robot_x=0.45,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=3.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
            ArenaObservation(
                robot_detected=True,
                robot_x=0.45,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=69.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
            ArenaObservation(
                robot_detected=True,
                robot_x=0.45,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=9.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
            ArenaObservation(
                robot_detected=True,
                robot_x=0.59,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=27.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
            # 5) after opposite return pulse (-0.85, 0.20s) -> back near start (0.46, 0.72)
            ArenaObservation(
                robot_detected=True,
                robot_x=0.46,
                robot_y=0.72,
                marker_detected=True,
                heading_deg=12.0,
                obstacle_detected=True,
                obstacle_x=0.55,
                obstacle_y=0.35,
                obstacle_radius=0.14,
            ),
        ]
    )

    class _SeqTracker(ArenaTracker):
        def observe_jpeg(self, _jpeg: bytes) -> ArenaObservation:
            return next(obs_seq)

    moves: list[dict[str, Any]] = []

    def _send(payload: dict[str, Any]) -> dict[str, Any]:
        moves.append(payload)
        return {"ok": True}

    cal = run_startup_calibration(
        _SeqTracker(),
        lambda: b"\xff\xd8CAL\xff\xd9",
        _send,
        verbose=False,
    )
    assert isinstance(cal, StartupCalibration)
    assert cal.pulses_run == 5  # 0.16s CW stall + 0.22s CW retry + 0.22s CCW + 0.20s out + 0.20s return
    assert abs(moves[-2]["throttle"]) > 0.0
    assert moves[-1]["throttle"] == pytest.approx(-moves[-2]["throttle"])
    assert moves[-1]["seconds"] == pytest.approx(moves[-2]["seconds"])
    assert cal.cw_deg_per_s == pytest.approx(300.0, abs=2.0)
    assert cal.ccw_deg_per_s == pytest.approx(272.7, abs=2.0)
    assert cal.drive_dist_per_s == pytest.approx(0.70, abs=0.05)
    assert cal.straight_drift_deg == pytest.approx(18.0, abs=0.5)
    assert cal.steering_sign_inverted is False
    assert "STARTUP CALIBRATION" in cal.format_for_prompt()

    guard = DriveGuardrail()
    guard.apply_calibration(cal)
    assert guard.calibration is cal
    # Equivalent forward drift = straight_drift_deg * straight_dir_sign; trim opposes forward drift!
    assert (guard.steering_trim * (cal.straight_drift_deg * cal.straight_dir_sign)) < 0.0
    assert 0.15 <= guard.max_turn_s <= 0.30
    assert 0.20 <= guard.max_hold_s <= 0.36


def test_startup_calibration_reverses_when_facing_edge() -> None:
    obs_seq = iter(
        [
            # Facing straight into the right edge (x=0.86, heading=0°)
            ArenaObservation(robot_detected=True, robot_x=0.86, robot_y=0.55, heading_deg=0.0),
            ArenaObservation(robot_detected=True, robot_x=0.86, robot_y=0.55, heading_deg=45.0),
            ArenaObservation(robot_detected=True, robot_x=0.86, robot_y=0.55, heading_deg=0.0),
            ArenaObservation(robot_detected=True, robot_x=0.72, robot_y=0.55, heading_deg=0.0),
            ArenaObservation(robot_detected=True, robot_x=0.85, robot_y=0.55, heading_deg=0.0),
        ]
    )

    class _EdgeTracker(ArenaTracker):
        def observe_jpeg(self, _jpeg: bytes) -> ArenaObservation:
            return next(obs_seq)

    moves: list[dict[str, Any]] = []
    cal = run_startup_calibration(
        _EdgeTracker(),
        lambda: b"\xff\xd8CAL\xff\xd9",
        lambda p: (moves.append(p) or {"ok": True}),
        verbose=False,
    )
    assert cal is not None
    # Pulse 3 chooses REVERSE (-0.85) away from the right edge, then Pulse 4 returns FORWARD (+0.85)!
    assert moves[-2]["throttle"] < 0.0
    assert moves[-1]["throttle"] > 0.0


def test_live_driver_injects_startup_calibration_into_system_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    cfg = default_malenki_hv_config()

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

    obs_seq = [
        ArenaObservation(robot_detected=True, robot_x=0.45, robot_y=0.72, heading_deg=0.0),
        ArenaObservation(robot_detected=True, robot_x=0.45, robot_y=0.72, heading_deg=50.0),
        ArenaObservation(robot_detected=True, robot_x=0.45, robot_y=0.72, heading_deg=0.0),
        ArenaObservation(robot_detected=True, robot_x=0.58, robot_y=0.72, heading_deg=0.0),
        ArenaObservation(robot_detected=True, robot_x=0.46, robot_y=0.72, heading_deg=0.0),
    ]
    idx = [0]

    class _CalTracker(ArenaTracker):
        def observe_jpeg(self, _jpeg: bytes) -> ArenaObservation:
            i = min(idx[0], len(obs_seq) - 1)
            idx[0] += 1
            return obs_seq[i]

    captured_config: list[Any] = []

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def send_realtime_input(self, **_kwargs: Any) -> None:
            return None

        async def send_tool_response(self, *, function_responses: list[Any]) -> None:
            return None

        async def receive(self) -> Any:
            yield SimpleNamespace(
                go_away=None,
                server_content=None,
                tool_call=SimpleNamespace(
                    function_calls=[
                        SimpleNamespace(
                            id="fc-1",
                            name="task_complete",
                            args={"summary": "Calibrated live test done"},
                        )
                    ]
                ),
            )

    class _FakeLive:
        def connect(self, *, model: str, config: Any) -> _FakeSession:
            captured_config.append(config)
            return _FakeSession()

    class _FakeClient:
        aio = SimpleNamespace(live=_FakeLive())

    import sys

    fake_genai_pkg = SimpleNamespace(Client=lambda **_kw: _FakeClient(), types=fake_types)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake_genai_pkg))
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    stats = run_live_ai_driver(
        goal="Orbit hexapod",
        config=cfg,
        max_duration_s=5.0,
        calibrate=True,
        client_factory=lambda _k: _FakeClient(),
        frame_provider=lambda: b"\xff\xd8LIVE\xff\xd9",
        command_sender=lambda p: {"ok": True, "state": "ARMED", "camera_ready": True},
        tracker=_CalTracker(),
    )
    assert stats["calibrated"] is True
    assert stats["completed"] is True
    assert "STARTUP CALIBRATION" in captured_config[0].system_instruction
    assert "Turn CW" in captured_config[0].system_instruction

