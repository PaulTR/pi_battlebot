"""Unit tests for isotropic 4:3 ArenaTracker v2, CarpetKinematics, and 4-pulse calibration."""

from __future__ import annotations

import math

import pytest

from pc_radio.frontends.camera import RawFrame
from pc_radio.frontends.vision_guard import (
    DEFAULT_ASPECT,
    TRACK_H,
    TRACK_W,
    ArenaObservation,
    ArenaTracker,
    CarpetKinematics,
    RobotSeed,
    detect_motion_centroid_rgb,
    iso_angle_deg,
    iso_dist,
    run_startup_calibration,
    wrap_angle_deg,
)


def _make_scene_rgb(
    *,
    width: int = TRACK_W,
    height: int = TRACK_H,
    bg: tuple[int, int, int] = (145, 145, 145),
    robot_center: tuple[float, float] | None = (0.50, 0.70),
    heading_deg: float = 0.0,
    marker_color_rgb: tuple[int, int, int] | None = (235, 220, 40),
    obstacle_center: tuple[float, float] | None = (0.55, 0.40),
    obstacle_radius: float = 0.11,
) -> bytes:
    """Render a synthetic 4:3 RGB frame with grey carpet, dark chassis, front tape, and optional blue obstacle."""
    buf = bytearray(width * height * 3)
    aspect = height / width
    for i in range(width * height):
        buf[i * 3] = bg[0]
        buf[i * 3 + 1] = bg[1]
        buf[i * 3 + 2] = bg[2]

    def paint_disk(cx: float, cy: float, r_iso: float, rgb: tuple[int, int, int]) -> None:
        cx_px = cx * width
        cy_px = cy * height
        r_px = r_iso * width
        x0 = max(0, int(cx_px - r_px - 1))
        x1 = min(width, int(cx_px + r_px + 2))
        y0 = max(0, int(cy_px - r_px - 1))
        y1 = min(height, int(cy_px + r_px + 2))
        for py in range(y0, y1):
            for px in range(x0, x1):
                if math.hypot(px + 0.5 - cx_px, py + 0.5 - cy_px) <= r_px:
                    idx = (py * width + px) * 3
                    buf[idx : idx + 3] = bytes(rgb)

    # Optional blue obstacle with dark inner electronics (realistic hexapod test!)
    if obstacle_center is not None:
        ox, oy = obstacle_center
        paint_disk(ox, oy, obstacle_radius, (35, 105, 215))
        paint_disk(ox, oy, obstacle_radius * 0.45, (20, 22, 24))

    # Black combat robot chassis + bright front tape offset isotropically along heading_deg
    if robot_center is not None:
        rx, ry = robot_center
        paint_disk(rx, ry, 0.045, (18, 18, 20))
        if marker_color_rgb is not None:
            rad = math.radians(heading_deg)
            mx = rx + 0.042 * math.cos(rad)
            my = ry + (0.042 * math.sin(rad)) / aspect
            paint_disk(mx, my, 0.018, marker_color_rgb)

    return bytes(buf)


def _paint_disk_into(
    buf: bytearray,
    cx: float,
    cy: float,
    r_iso: float,
    rgb: tuple[int, int, int],
    *,
    width: int = TRACK_W,
    height: int = TRACK_H,
) -> None:
    cx_px = cx * width
    cy_px = cy * height
    r_px = r_iso * width
    x0 = max(0, int(cx_px - r_px - 1))
    x1 = min(width, int(cx_px + r_px + 2))
    y0 = max(0, int(cy_px - r_px - 1))
    y1 = min(height, int(cy_px + r_px + 2))
    for py in range(y0, y1):
        for px in range(x0, x1):
            if math.hypot(px + 0.5 - cx_px, py + 0.5 - cy_px) <= r_px:
                idx = (py * width + px) * 3
                buf[idx : idx + 3] = bytes(rgb)


def test_isotropic_4_3_heading_eliminates_diagonal_skew() -> None:
    """A physical 45° diagonal on a 4:3 frame MUST read ~45° (not 53.1° from naive normalized atan2)."""
    # Physical +45° in 4:3 space means dy_norm = dx_norm / 0.75
    assert iso_angle_deg(0.10, 0.10 / DEFAULT_ASPECT, DEFAULT_ASPECT) == pytest.approx(45.0, abs=0.1)
    assert iso_dist(0.5, 0.5, 0.5, 0.5 + 0.10 / DEFAULT_ASPECT, DEFAULT_ASPECT) == pytest.approx(0.10, abs=1e-4)

    tracker = ArenaTracker(marker_color="yellow")
    for expected in (0.0, 45.0, 90.0, 135.0, -45.0, -90.0, -135.0):
        rgb = _make_scene_rgb(robot_center=(0.50, 0.55), heading_deg=expected, obstacle_center=None)
        obs = tracker.observe_rgb(rgb)
        assert obs.robot_detected is True
        assert obs.marker_detected is True
        assert obs.heading_source == "front_marker"
        assert obs.heading_deg is not None
        assert abs(wrap_angle_deg(obs.heading_deg - expected)) <= 5.0


def test_tracker_keeps_lock_at_extreme_edge_and_next_to_keepout_obstacle() -> None:
    # 1) Extreme left edge (x=0.04): NO 2-px crop -> robot & marker still detected!
    rgb_edge = _make_scene_rgb(robot_center=(0.04, 0.50), heading_deg=0.0, obstacle_center=None)
    obs_edge = ArenaTracker(marker_color="yellow").observe_rgb(rgb_edge)
    assert obs_edge.robot_detected is True
    assert obs_edge.marker_detected is True
    assert obs_edge.robot_x is not None and obs_edge.robot_x < 0.08
    assert obs_edge.heading_deg is not None and abs(obs_edge.heading_deg) <= 12.0

    # 2) Close pass right next to ANY obstacle defined via Gemini keepout_circles: robot & tape stay locked!
    rgb_close = _make_scene_rgb(
        robot_center=(0.72, 0.40),
        heading_deg=-90.0,
        obstacle_center=(0.55, 0.40),
        obstacle_radius=0.10,
    )
    obs_close = ArenaTracker(
        marker_color="yellow", keepout_circles=[(0.55, 0.40, 0.11)]
    ).observe_rgb(rgb_close)
    assert obs_close.robot_detected is True
    assert obs_close.marker_detected is True
    assert obs_close.heading_deg is not None
    assert abs(wrap_angle_deg(obs_close.heading_deg - (-90.0))) <= 10.0

    # 3) Default tracker is 100% obstacle-color-agnostic (no hardcoded color detector)
    obs_plain = ArenaTracker(marker_color="yellow").observe_rgb(rgb_close)
    assert obs_plain.obstacle_detected is False
    assert obs_plain.robot_detected is True
    assert obs_plain.marker_detected is True


def test_carpet_kinematics_quantization_trim_and_guarded_ema() -> None:
    kin = CarpetKinematics(
        t_d_turn=0.06,
        t_d_drive=0.06,
        omega_cw_deg_s=500.0,
        omega_ccw_deg_s=500.0,
        v_fwd_per_s=1.0,
        v_rev_per_s=1.0,
        straight_trim=0.06,
    )

    # Steering trim flips sign properly between forward (+1) and reverse (-1)
    assert kin.trim_for_drive(+1.0) == pytest.approx(+0.06)
    assert kin.trim_for_drive(-1.0) == pytest.approx(-0.06)

    # 50° error at alpha=0.80 -> 40° / 500 = 0.08s + 0.06s dead-time = 0.14s = 7 exact 20ms frames
    ste, n_frames = kin.turn_frames_for_error(50.0, alpha=0.80)
    assert ste == pytest.approx(0.85)
    assert n_frames == 7

    # Guarded EMA rejects propagated headings, clipped pulses, tiny noise, and wrong sign
    old_cw = kin.omega_cw_deg_s
    assert kin.update_turn_ema(+1.0, 0.16, 40.0, heading_source="propagated") is False
    assert kin.update_turn_ema(+1.0, 0.16, 40.0, heading_source="front_marker", clipped=True) is False
    assert kin.update_turn_ema(+1.0, 0.16, 8.0, heading_source="front_marker") is False
    assert kin.update_turn_ema(+1.0, 0.16, -40.0, heading_source="front_marker") is False
    assert kin.omega_cw_deg_s == old_cw

    # Valid front_marker measurement updates cleanly
    assert kin.update_turn_ema(+1.0, 0.16, 60.0, heading_source="front_marker") is True
    assert kin.omega_cw_deg_s > old_cw


def test_4_pulse_startup_calibration_populates_kinematics_and_returns_to_start() -> None:
    pose = {"x": 0.45, "y": 0.72, "hdg": 0.0}
    pulses: list[tuple[float, float, int]] = []

    def obs_fn() -> ArenaObservation:
        return ArenaObservation(
            robot_detected=True,
            robot_x=round(pose["x"], 4),
            robot_y=round(pose["y"], 4),
            marker_detected=True,
            heading_deg=round(pose["hdg"], 1),
            heading_source="front_marker",
            aspect_ratio=DEFAULT_ASPECT,
        )

    def pulse_fn(thr: float, ste: float, n_frames: int) -> tuple[ArenaObservation, float]:
        pulses.append((thr, ste, n_frames))
        dur = n_frames * 0.02
        active = max(0.0, dur - 0.06)
        if abs(ste) > 0.3:
            sign = 1.0 if ste > 0 else -1.0
            pose["hdg"] = wrap_angle_deg(pose["hdg"] + sign * 550.0 * active)
        elif abs(thr) > 0.3:
            sign = 1.0 if thr > 0 else -1.0
            rad = math.radians(pose["hdg"])
            dist = 1.1 * active * sign
            pose["x"] += dist * math.cos(rad)
            pose["y"] += (dist * math.sin(rad)) / DEFAULT_ASPECT
        return obs_fn(), 0.14

    kin = CarpetKinematics()
    cal = run_startup_calibration(obs_fn, pulse_fn, kinematics=kin, verbose=False)
    assert cal is not None
    assert cal.pulses_run == 4  # CW, CCW, straight out, straight back
    assert pulses[0][1] > 0 and pulses[1][1] < 0
    assert pulses[2][0] == -pulses[3][0]  # opposite return pulse!
    assert abs(pose["x"] - 0.45) < 0.03
    assert abs(pose["hdg"] - 0.0) < 5.0
    assert kin.calibrated is True
    assert kin.omega_cw_deg_s == pytest.approx(550.0, abs=15.0)
    assert kin.v_fwd_per_s == pytest.approx(1.1, abs=0.1)


def _make_hexapod_hijack_scene_rgb(
    *,
    robot_center: tuple[float, float] | None = (0.85, 0.45),
    marker_color_rgb: tuple[int, int, int] | None = None,
    hexapod_center: tuple[float, float] = (0.60, 0.39),
    include_bronze_spec: bool = True,
    bg: tuple[int, int, int] = (145, 145, 145),
) -> bytes:
    """Render a huge dark hexapod (+ optional bronze/yellow bracket) and a smaller combat robot."""
    buf = bytearray(
        _make_scene_rgb(
            bg=bg,
            robot_center=robot_center,
            heading_deg=-90.0,
            marker_color_rgb=marker_color_rgb,
            obstacle_center=None,
        )
    )
    hx, hy = hexapod_center
    # Huge stationary dark hexapod electronics/chassis (much larger than the combat robot!)
    _paint_disk_into(buf, hx, hy, 0.105, (20, 22, 26))
    if include_bronze_spec:
        # Stray bronze/yellow leg bracket highlight right on the hexapod
        _paint_disk_into(buf, hx + 0.02, hy, 0.014, (220, 195, 38))
    return bytes(buf)


def test_hexapod_hijack_blocked_by_keepout_or_temporal_continuity() -> None:
    """Regression test: hidden front tape must NEVER jump onto a huge stationary hexapod + bronze spec."""
    scene = _make_hexapod_hijack_scene_rgb(
        robot_center=(0.85, 0.45),
        marker_color_rgb=None,
        hexapod_center=(0.60, 0.39),
        include_bronze_spec=True,
    )

    # 1) Active Gemini keepout circle alone blocks both hexapod dark blob and bronze/yellow highlight
    tracker_ko = ArenaTracker(marker_color="yellow")
    tracker_ko.set_keepouts([(0.60, 0.39, 0.14)])
    obs_ko = tracker_ko.observe_rgb(scene)
    assert obs_ko.robot_detected is True
    assert obs_ko.marker_detected is False
    assert obs_ko.robot_x is not None and obs_ko.robot_y is not None
    assert iso_dist(obs_ko.robot_x, obs_ko.robot_y, 0.85, 0.45, DEFAULT_ASPECT) < 0.025
    assert iso_dist(obs_ko.robot_x, obs_ko.robot_y, 0.60, 0.39, DEFAULT_ASPECT) > 0.20

    # One-shot keepouts argument on observe_rgb works identically
    tracker_oneshot = ArenaTracker(marker_color="yellow")
    obs_os = tracker_oneshot.observe_rgb(scene, keepouts=[(0.60, 0.39, 0.14)])
    assert obs_os.robot_detected is True
    assert obs_os.robot_x is not None and obs_os.robot_y is not None
    assert iso_dist(obs_os.robot_x, obs_os.robot_y, 0.85, 0.45, DEFAULT_ASPECT) < 0.025

    # 2) Temporal continuity (last_robot_pos) alone stays locked on real robot even with NO keepouts!
    tracker_tc = ArenaTracker(marker_color="yellow")
    tracker_tc.last_robot_pos = (0.82, 0.48)
    obs_tc = tracker_tc.observe_rgb(scene)
    assert obs_tc.robot_detected is True
    assert obs_tc.marker_detected is False
    assert obs_tc.robot_x is not None and obs_tc.robot_y is not None
    assert iso_dist(obs_tc.robot_x, obs_tc.robot_y, 0.85, 0.45, DEFAULT_ASPECT) < 0.025
    assert iso_dist(obs_tc.robot_x, obs_tc.robot_y, 0.60, 0.39, DEFAULT_ASPECT) > 0.20

    # 3) Explicit Gemini RobotSeed works identically and clear_seed() resets anchor cleanly
    tracker_seed = ArenaTracker(marker_color="none")
    seed = tracker_seed.set_robot_seed(0.82, 0.48, heading_deg=-90.0, timestamp_s=12.5)
    assert isinstance(seed, RobotSeed)
    assert seed == RobotSeed(x=0.82, y=0.48, heading_deg=-90.0, timestamp_s=12.5)
    obs_seed = tracker_seed.observe_rgb(scene)
    assert obs_seed.robot_detected is True
    assert obs_seed.robot_x is not None and obs_seed.robot_y is not None
    assert iso_dist(obs_seed.robot_x, obs_seed.robot_y, 0.85, 0.45, DEFAULT_ASPECT) < 0.025
    tracker_seed.clear_seed()
    assert tracker_seed.robot_seed is None
    assert tracker_seed.last_robot_pos is None

    # 4) Off-frame jump rejection: robot leaves frame from (0.95, 0.46) -> refuses jump >0.32 onto hexapod!
    scene_off = _make_hexapod_hijack_scene_rgb(
        robot_center=None,
        hexapod_center=(0.60, 0.39),
        include_bronze_spec=False,
    )
    tracker_off = ArenaTracker(marker_color="yellow")
    tracker_off.last_robot_pos = (0.95, 0.46)
    obs_off = tracker_off.observe_rgb(scene_off)
    assert obs_off.robot_detected is False


def _shift_exposure_rgb(
    rgb: bytes, *, gain: float = 1.0, offset: int = 0
) -> bytes:
    """Apply a realistic camera auto-exposure shift (`p' = clamp(p * gain + offset)`) to every pixel."""
    return bytes(max(0, min(255, int(round(v * gain + offset)))) for v in rgb)


def test_zero_tape_motion_delta_tracks_moved_robot_past_huge_hexapod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-tape motion detection isolates newly occupied robot centroid while ignoring stationary hexapod."""
    before_rgb = _make_hexapod_hijack_scene_rgb(
        robot_center=(0.80, 0.55),
        marker_color_rgb=None,
        hexapod_center=(0.55, 0.42),
        include_bronze_spec=True,
        bg=(145, 145, 145),
    )
    after_raw = _make_hexapod_hijack_scene_rgb(
        robot_center=(0.86, 0.40),
        marker_color_rgb=None,
        hexapod_center=(0.55, 0.42),
        include_bronze_spec=True,
        bg=(145, 145, 145),
    )
    after_rgb = _shift_exposure_rgb(after_raw, offset=+20)  # +20 auto-exposure brightness shift!

    # 1) Large step with auto-exposure shift -> finds NEW pose (0.86, 0.40), NOT old pose or hexapod
    res = detect_motion_centroid_rgb(before_rgb, after_rgb, TRACK_W, TRACK_H)
    assert res is not None
    nx, ny, score = res
    assert score >= 0.5
    assert iso_dist(nx, ny, 0.86, 0.40, DEFAULT_ASPECT) < 0.025
    assert iso_dist(nx, ny, 0.80, 0.55, DEFAULT_ASPECT) > 0.08
    assert iso_dist(nx, ny, 0.55, 0.42, DEFAULT_ASPECT) > 0.25

    # 2) Small overlapping step (0.035 shift) -> foreground refinement still centers cleanly on new pose
    after_small = _make_hexapod_hijack_scene_rgb(
        robot_center=(0.835, 0.55),
        marker_color_rgb=None,
        hexapod_center=(0.55, 0.42),
        include_bronze_spec=True,
    )
    res_small = detect_motion_centroid_rgb(before_rgb, after_small, TRACK_W, TRACK_H)
    assert res_small is not None
    sx, sy, s_score = res_small
    assert s_score > 0.2
    assert iso_dist(sx, sy, 0.835, 0.55, DEFAULT_ASPECT) < 0.025

    # 3) Pure auto-exposure shifts (additive AND multiplicative gain) with NO motion -> returns None
    assert (
        detect_motion_centroid_rgb(
            before_rgb, _shift_exposure_rgb(before_rgb, offset=+28), TRACK_W, TRACK_H
        )
        is None
    )
    assert (
        detect_motion_centroid_rgb(
            before_rgb, _shift_exposure_rgb(before_rgb, gain=1.18), TRACK_W, TRACK_H
        )
        is None
    )

    # 4) Keepout masks out motion occurring inside an obstacle (e.g. twitching hexapod)
    hex_twitch = _make_hexapod_hijack_scene_rgb(
        robot_center=(0.80, 0.55),
        marker_color_rgb=None,
        hexapod_center=(0.58, 0.42),
        include_bronze_spec=True,
    )
    assert (
        detect_motion_centroid_rgb(
            before_rgb,
            hex_twitch,
            TRACK_W,
            TRACK_H,
            keepouts=[(0.56, 0.42, 0.16)],
        )
        is None
    )

    # 5) ArenaTracker.observe_motion_delta pure-Python JPEG fallback updates last_robot_pos
    import pc_radio.frontends.vision_guard as vg

    fake_map = {b"BEFORE": before_rgb, b"AFTER": after_rgb}
    monkeypatch.setattr(vg, "decode_jpeg_to_rgb", lambda raw, w=TRACK_W, h=TRACK_H: fake_map[raw])
    tracker = ArenaTracker(marker_color="none")
    f1 = RawFrame(timestamp_s=1.0, seq=1, width=TRACK_W, height=TRACK_H, bgr=None, jpeg=b"BEFORE")
    f2 = RawFrame(timestamp_s=1.2, seq=2, width=TRACK_W, height=TRACK_H, bgr=None, jpeg=b"AFTER")
    delta = tracker.observe_motion_delta(f1, f2, keepouts=[(0.55, 0.42, 0.14)])
    assert delta is not None
    assert iso_dist(delta[0], delta[1], 0.86, 0.40, DEFAULT_ASPECT) < 0.025
    assert tracker.last_robot_pos == (delta[0], delta[1])
