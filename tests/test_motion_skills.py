"""Unit tests for closed-loop MotionSkillEngine skills, keepouts, safe backoff, and HUD rendering."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pc_radio.frontends.hud import render_hud_jpeg
from pc_radio.frontends.motion_skills import (
    KeepoutCircle,
    MotionSkillEngine,
    segment_hits_keepout,
)
from pc_radio.frontends.vision_guard import (
    DEFAULT_ASPECT,
    TRACK_H,
    TRACK_W,
    ArenaObservation,
    ArenaTracker,
    CarpetKinematics,
    iso_dist,
    wrap_angle_deg,
)


class _SimCarpetBot:
    """Deterministic 2D isotropic carpet physics simulator for fast motion skill testing."""

    def __init__(
        self,
        *,
        x: float = 0.50,
        y: float = 0.70,
        hdg: float = 0.0,
        marker_visible: bool = True,
        robot_visible: bool = True,
        omega_cw: float = 520.0,
        omega_ccw: float = 520.0,
        v_fwd: float = 1.15,
        v_rev: float = 1.15,
        stall_forward_at_y_below: float | None = None,
        stall_first_turn: bool = False,
        aspect: float = DEFAULT_ASPECT,
    ) -> None:
        self.x = x
        self.y = y
        self.hdg = hdg
        self.marker_visible = marker_visible
        self.robot_visible = robot_visible
        self.omega_cw = omega_cw
        self.omega_ccw = omega_ccw
        self.v_fwd = v_fwd
        self.v_rev = v_rev
        self.stall_forward_at_y_below = stall_forward_at_y_below
        self.stall_first_turn = stall_first_turn
        self.aspect = aspect
        self.now_s = 100.0
        self.pulses: list[tuple[float, float, int]] = []
        self.canceled = False

    def clock(self) -> float:
        return self.now_s

    def observe(self) -> ArenaObservation:
        if not self.robot_visible:
            return ArenaObservation(robot_detected=False, aspect_ratio=self.aspect)
        return ArenaObservation(
            robot_detected=True,
            robot_x=round(self.x, 4),
            robot_y=round(self.y, 4),
            marker_detected=self.marker_visible,
            heading_deg=round(self.hdg, 1) if self.marker_visible else None,
            heading_source="front_marker" if self.marker_visible else "none",
            aspect_ratio=self.aspect,
        )

    def pulse(self, thr: float, ste: float, n_frames: int) -> tuple[ArenaObservation, float]:
        self.pulses.append((thr, ste, n_frames))
        dur = n_frames * 0.02
        self.now_s += dur + 0.14  # pulse + visual MAD settle
        active = max(0.0, dur - 0.06)

        if abs(thr) < 0.2 and abs(ste) >= 0.4:
            if self.stall_first_turn and len(self.pulses) == 1:
                return self.observe(), 0.14
            omega = self.omega_cw if ste > 0 else self.omega_ccw
            sign = 1.0 if ste > 0 else -1.0
            self.hdg = wrap_angle_deg(self.hdg + sign * omega * active)
        elif abs(thr) >= 0.3:
            sign = 1.0 if thr > 0 else -1.0
            v = self.v_fwd if sign > 0 else self.v_rev
            step_iso = v * active * sign
            # Gentle rolling steering trim
            self.hdg = wrap_angle_deg(self.hdg + ste * 160.0 * active)
            rad = math.radians(self.hdg)
            nx = self.x + step_iso * math.cos(rad)
            ny = self.y + (step_iso * math.sin(rad)) / self.aspect
            # Simulate physical bump/stall obstacle wall if configured
            if (
                self.stall_forward_at_y_below is not None
                and sign > 0
                and ny < self.stall_forward_at_y_below
            ):
                return self.observe(), 0.14
            self.x, self.y = nx, ny
            if not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
                self.robot_visible = False
        return self.observe(), 0.14

    def cancel(self) -> None:
        self.canceled = True


def test_turn_to_heading_converges_and_handles_stiction_and_missing_marker() -> None:
    sim = _SimCarpetBot(hdg=0.0, stall_first_turn=True)
    eng = MotionSkillEngine(
        sim.observe,
        sim.pulse,
        sim.cancel,
        kinematics=CarpetKinematics(omega_cw_deg_s=520.0, omega_ccw_deg_s=520.0),
        clock_fn=sim.clock,
    )
    res = eng.turn_to_heading(90.0, tolerance_deg=12.0)
    assert res.status == "reached"
    assert res.pulses_used <= 4
    assert res.heading_deg is not None
    assert abs(wrap_angle_deg(res.heading_deg - 90.0)) <= 12.0

    # Refuses blind turn_to_heading when marker is missing
    blind = _SimCarpetBot(hdg=0.0, marker_visible=False)
    blind_eng = MotionSkillEngine(blind.observe, blind.pulse, blind.cancel, clock_fn=blind.clock)
    res_blind = blind_eng.turn_to_heading(90.0)
    assert res_blind.status == "heading_unknown"
    assert len(blind.pulses) == 0


def test_turn_by_works_both_closed_loop_and_markerless_open_loop() -> None:
    sim = _SimCarpetBot(hdg=10.0, marker_visible=False)
    eng = MotionSkillEngine(sim.observe, sim.pulse, sim.cancel, clock_fn=sim.clock)
    res = eng.turn_by(-90.0)
    assert res.status == "reached"
    assert res.pulses_used == 1
    assert abs(wrap_angle_deg(sim.hdg - (-80.0))) <= 18.0


def test_drive_to_reaches_target_and_final_heading_and_supports_markerless_bootstrap() -> None:
    sim = _SimCarpetBot(x=0.30, y=0.72, hdg=0.0)
    eng = MotionSkillEngine(sim.observe, sim.pulse, sim.cancel, clock_fn=sim.clock)
    res = eng.drive_to(0.68, 0.35, arrival_radius=0.06, final_heading_deg=-90.0)
    assert res.status == "reached"
    assert iso_dist(sim.x, sim.y, 0.68, 0.35, DEFAULT_ASPECT) <= 0.065
    assert abs(wrap_angle_deg(sim.hdg - (-90.0))) <= 12.0

    # Markerless drive_to bootstraps heading from 1 probe and still reaches target!
    sim_ml = _SimCarpetBot(x=0.35, y=0.65, hdg=-45.0, marker_visible=False)
    eng_ml = MotionSkillEngine(sim_ml.observe, sim_ml.pulse, sim_ml.cancel, clock_fn=sim_ml.clock)
    res_ml = eng_ml.drive_to(0.65, 0.35, arrival_radius=0.07)
    assert res_ml.status == "reached"
    assert iso_dist(sim_ml.x, sim_ml.y, 0.65, 0.35, DEFAULT_ASPECT) <= 0.075


def test_keepout_blocks_direct_path_and_safe_backoff_protects_frame_edge() -> None:
    # 1) Direct path through keepout circle returns `blocked` BEFORE driving into it
    ko = KeepoutCircle(x=0.50, y=0.50, radius=0.14)
    assert segment_hits_keepout(0.25, 0.50, 0.75, 0.50, ko) is True
    assert segment_hits_keepout(0.25, 0.20, 0.75, 0.20, ko) is False

    sim = _SimCarpetBot(x=0.30, y=0.50, hdg=0.0)
    eng = MotionSkillEngine(sim.observe, sim.pulse, sim.cancel, clock_fn=sim.clock)
    res_ko = eng.drive_to(0.75, 0.50, keepout_circles=[ko])
    assert res_ko.status == "blocked"
    assert sim.x < 0.36  # stopped cleanly outside keepout!

    # 2) Stall against unmapped obstacle in open space -> safely backs off
    sim_bump = _SimCarpetBot(x=0.50, y=0.55, hdg=-90.0, stall_forward_at_y_below=0.54)
    eng_bump = MotionSkillEngine(sim_bump.observe, sim_bump.pulse, sim_bump.cancel, clock_fn=sim_bump.clock)
    res_bump = eng_bump.drive_to(0.50, 0.25)
    assert res_bump.status == "blocked"
    assert "backed off" in res_bump.detail
    assert sim_bump.y > 0.58  # reversed safely away!

    # 3) Stall with robot's back against bottom edge (y=0.90, heading=-90° UP) -> MUST NOT back off edge!
    sim_edge = _SimCarpetBot(x=0.50, y=0.90, hdg=-90.0, stall_forward_at_y_below=0.89)
    eng_edge = MotionSkillEngine(sim_edge.observe, sim_edge.pulse, sim_edge.cancel, clock_fn=sim_edge.clock)
    res_edge = eng_edge.drive_to(0.50, 0.30)
    assert res_edge.status == "blocked"
    assert "skipped" in res_edge.detail
    assert sim_edge.y <= 0.91  # stayed safely inside frame!

    # 4) allow_contact=True allows pushing contact without failing as blocked
    sim_push = _SimCarpetBot(x=0.50, y=0.55, hdg=-90.0, stall_forward_at_y_below=0.54)
    eng_push = MotionSkillEngine(sim_push.observe, sim_push.pulse, sim_push.cancel, clock_fn=sim_push.clock)
    res_push = eng_push.drive_to(0.50, 0.25, allow_contact=True)
    assert res_push.status == "reached"


def test_follow_waypoints_loop_wall_cap_and_atomic_preemption() -> None:
    # 1) Full 4-waypoint box around a keepout center (y=0.76/0.24 clears r=0.12+0.05=0.17 isotropically!)
    sim = _SimCarpetBot(x=0.28, y=0.76, hdg=0.0)
    eng = MotionSkillEngine(sim.observe, sim.pulse, sim.cancel, clock_fn=sim.clock)
    wps = [
        {"x": 0.74, "y": 0.76},
        {"x": 0.74, "y": 0.24},
        {"x": 0.28, "y": 0.24},
        {"x": 0.28, "y": 0.76},
        {"x": 0.50, "y": 0.50},  # 5th waypoint MUST be capped to 4!
    ]
    res = eng.follow_waypoints(
        wps,
        waypoint_radius=0.07,
        keepout_circles=[{"x": 0.51, "y": 0.50, "radius": 0.12}],
        total_timeout_s=8.0,
    )
    assert res.waypoints_total == 4
    assert res.status in ("reached", "partial_timeout")
    assert res.waypoints_completed >= 2
    assert res.elapsed_s <= 8.5

    # 2) Mid-run cancel returns `preempted` cleanly
    sim2 = _SimCarpetBot(x=0.25, y=0.75, hdg=0.0)
    eng2 = MotionSkillEngine(sim2.observe, sim2.pulse, sim2.cancel, clock_fn=sim2.clock)
    orig_pulse = sim2.pulse

    def canceling_pulse(thr: float, ste: float, n_frames: int) -> tuple[ArenaObservation, float]:
        out = orig_pulse(thr, ste, n_frames)
        if len(sim2.pulses) == 2:
            eng2.cancel()
        return out

    eng2._pulse_fn = canceling_pulse
    res_cancel = eng2.follow_waypoints([{"x": 0.80, "y": 0.75}, {"x": 0.80, "y": 0.25}])
    assert res_cancel.status == "preempted"
    assert sim2.canceled is True


def test_move_relative_off_frame_open_loop_backtrack_and_hud_fallback(tmp_path: Path) -> None:
    sim = _SimCarpetBot(x=0.50, y=0.50, hdg=0.0, robot_visible=False)
    eng = MotionSkillEngine(sim.observe, sim.pulse, sim.cancel, clock_fn=sim.clock)
    res = eng.move_relative(-0.15)
    assert res.status == "reached"
    assert res.pulses_used == 1
    assert sim.pulses[0][0] < 0  # reversed cleanly!

    # target_lost result includes exact signed backtrack suggestion for Gemini
    sim_lost = _SimCarpetBot(x=0.50, y=0.50, hdg=0.0, robot_visible=False)
    eng_lost = MotionSkillEngine(sim_lost.observe, sim_lost.pulse, sim_lost.cancel, clock_fn=sim_lost.clock)
    res_lost = eng_lost.drive_to(0.7, 0.5)
    assert res_lost.status == "target_lost"
    assert "move_relative(distance=-" in res_lost.detail

    # HUD render returns valid bytes and writes atomic save_path even on hosts without cv2/PIL
    out_hud = tmp_path / "hud.jpg"
    raw = b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"
    rendered = render_hud_jpeg(
        raw,
        {"robot_detected": True, "robot_pos": [0.5, 0.5], "heading_deg": 45.0},
        waypoints=[(0.7, 0.3)],
        keepout_circles=[(0.5, 0.5, 0.14)],
        skill_status="DRIVE",
        frame_age_ms=32.0,
        save_path=out_hud,
    )
    assert len(rendered) > 0
    assert out_hud.read_bytes() == rendered


def test_segment_hits_keepout_uses_tighter_0035_default_margin() -> None:
    ko = KeepoutCircle(x=0.50, y=0.50, radius=0.14)
    # Clearance = 0.042 > 0.035 (would have been pinched off by old 0.05 margin!) -> clear
    y_clear = 0.50 + (0.14 + 0.042) / DEFAULT_ASPECT
    assert segment_hits_keepout(0.25, y_clear, 0.75, y_clear, ko) is False
    # Clearance = 0.025 < 0.035 -> still blocked
    y_hit = 0.50 + (0.14 + 0.025) / DEFAULT_ASPECT
    assert segment_hits_keepout(0.25, y_hit, 0.75, y_hit, ko) is True


def test_seed_robot_sets_gemini_seeded_heading_and_invokes_callbacks() -> None:
    sim = _SimCarpetBot(x=0.84, y=0.50, hdg=-90.0, marker_visible=False)
    seeds: list[tuple[float, float, float | None]] = []
    keepout_pushes: list[tuple[tuple[float, float, float], ...]] = []

    eng = MotionSkillEngine(
        sim.observe,
        sim.pulse,
        sim.cancel,
        clock_fn=sim.clock,
        seed_callback=lambda x, y, h: seeds.append((x, y, h)),
        set_keepouts_callback=lambda kos: keepout_pushes.append(tuple(kos)),
    )

    # 1) seed_robot records gemini_seeded heading and fires seed_callback
    res_seed = eng.seed_robot(0.84, 0.50, heading_deg=-90.0)
    assert res_seed.status == "reached"
    assert res_seed.heading_deg == pytest.approx(-90.0, abs=0.1)
    assert res_seed.heading_source == "gemini_seeded"
    assert res_seed.robot_pos == (0.84, 0.5)
    assert seeds == [(0.84, 0.5, -90.0)]

    # 2) Even after a 2.0s VLM round-trip pause, markerless drive_to uses the seed without blind probing
    #    and pushes keepout_circles automatically to set_keepouts_callback!
    sim.now_s += 2.0
    res_drive = eng.drive_to(
        0.84,
        0.24,
        arrival_radius=0.06,
        keepout_circles=[{"x": 0.55, "y": 0.42, "radius": 0.14}],
    )
    assert res_drive.status == "reached"
    assert res_drive.heading_source == "motion_inferred"
    assert iso_dist(sim.x, sim.y, 0.84, 0.24, DEFAULT_ASPECT) <= 0.065
    assert keepout_pushes == [((0.55, 0.42, 0.14),)]


def test_markerless_follow_waypoints_runs_smoothly_with_tracker_anti_hijack() -> None:
    """End-to-end zero-tape multi-waypoint test with live ArenaTracker + huge stationary hexapod."""
    sim = _SimCarpetBot(x=0.80, y=0.72, hdg=-90.0, marker_visible=False)
    tracker = ArenaTracker(marker_color="none")

    def render_frame() -> bytes:
        buf = bytearray(TRACK_W * TRACK_H * 3)
        for i in range(TRACK_W * TRACK_H):
            buf[i * 3 : i * 3 + 3] = b"\x91\x91\x91"

        def disk(cx: float, cy: float, r_iso: float, rgb: tuple[int, int, int]) -> None:
            cx_px, cy_px, r_px = cx * TRACK_W, cy * TRACK_H, r_iso * TRACK_W
            for py in range(max(0, int(cy_px - r_px - 1)), min(TRACK_H, int(cy_px + r_px + 2))):
                for px in range(max(0, int(cx_px - r_px - 1)), min(TRACK_W, int(cx_px + r_px + 2))):
                    if math.hypot(px + 0.5 - cx_px, py + 0.5 - cy_px) <= r_px:
                        idx = (py * TRACK_W + px) * 3
                        buf[idx : idx + 3] = bytes(rgb)

        # Huge stationary dark hexapod in arena center
        disk(0.52, 0.48, 0.105, (20, 22, 26))
        # Smaller markerless combat robot
        disk(sim.x, sim.y, 0.045, (18, 18, 20))
        return bytes(buf)

    def observe_via_tracker() -> ArenaObservation:
        return tracker.observe_rgb(render_frame(), TRACK_W, TRACK_H)

    def pulse_via_tracker(thr: float, ste: float, n_frames: int) -> tuple[ArenaObservation, float]:
        _, settle = sim.pulse(thr, ste, n_frames)
        return observe_via_tracker(), settle

    eng = MotionSkillEngine(
        observe_via_tracker,
        pulse_via_tracker,
        sim.cancel,
        clock_fn=sim.clock,
        seed_callback=tracker.set_robot_seed,
        set_keepouts_callback=tracker.set_keepouts,
    )

    # Seed with slightly rough heading (-75° vs true -90°); motion-inferred heading refines automatically!
    seed_res = eng.seed_robot(0.80, 0.72, heading_deg=-75.0)
    assert seed_res.status == "reached"
    assert seed_res.heading_source == "gemini_seeded"

    res = eng.follow_waypoints(
        [
            {"x": 0.80, "y": 0.18},
            {"x": 0.24, "y": 0.18},
            {"x": 0.24, "y": 0.76},
        ],
        waypoint_radius=0.07,
        keepout_circles=[{"x": 0.52, "y": 0.48, "radius": 0.13}],
        total_timeout_s=8.0,
    )
    assert tracker.keepout_circles == ((0.52, 0.48, 0.13),)
    assert res.waypoints_total == 3
    assert res.waypoints_completed >= 2
    assert res.status in ("reached", "partial_timeout")
    assert res.robot_pos is not None
    # Never hijacked onto the stationary hexapod!
    assert iso_dist(res.robot_pos[0], res.robot_pos[1], 0.52, 0.48, DEFAULT_ASPECT) > 0.16

    # Unseeded markerless follow_waypoints bootstraps heading on WP1 and carries it across WP2!
    sim_unseeded = _SimCarpetBot(x=0.30, y=0.76, hdg=0.0, marker_visible=False)
    eng_unseeded = MotionSkillEngine(
        sim_unseeded.observe,
        sim_unseeded.pulse,
        sim_unseeded.cancel,
        clock_fn=sim_unseeded.clock,
    )
    res_u = eng_unseeded.follow_waypoints(
        [{"x": 0.76, "y": 0.76}, {"x": 0.76, "y": 0.24}],
        waypoint_radius=0.07,
        keepout_circles=[{"x": 0.52, "y": 0.50, "radius": 0.11}],
        total_timeout_s=8.0,
    )
    assert res_u.status == "reached"
    assert res_u.waypoints_completed == 2
    assert res_u.heading_source == "motion_inferred"
