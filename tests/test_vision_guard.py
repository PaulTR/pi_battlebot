"""Unit & integration tests for ArenaTracker and DriveGuardrail error detection & correction."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest

from pc_radio.core.config import default_malenki_hv_config
from pc_radio.frontends.ai_driver import run_fast_ai_driver
from pc_radio.frontends.vision_guard import (
    TRACK_H,
    TRACK_W,
    ArenaObservation,
    ArenaTracker,
    DriveGuardrail,
    compass_label,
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
