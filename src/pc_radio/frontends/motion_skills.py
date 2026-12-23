"""Task-agnostic local closed-loop motion skills for high-stiction carpet combat robots.

Hosted inside `pc-radio daemon` at zero-copy camera latency and exact 20 ms frame-counted PPM
pulses, so cloud VLMs (`gemini-live-1`, `agy`, or `pc-radio skill` CLI) issue high-level spatial
intent instead of raw open-loop PWM pulses.

Six general-purpose skills:
  1. `drive_to`         - ALIGN <-> APPROACH -> FINAL_ALIGN with Schmitt hysteresis & keepouts
  2. `follow_waypoints` - <=4 waypoints under a hard <=8.0s wall-clock cap
  3. `turn_to_heading`  - Pulsed closed-loop spot-turn with undershoot bias & stiction kicks
  4. `turn_by`          - Closed-loop relative turn (calibrated open-loop fallback if untracked)
  5. `move_relative`    - Closed-loop axis move (calibrated open-loop fallback if off-frame)
  6. `stop_robot`       - Immediate atomic cancel & zero drive
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pc_radio.frontends.vision_guard import (
    DEFAULT_ASPECT,
    ArenaObservation,
    CarpetKinematics,
    HeadingSource,
    compass_label,
    iso_angle_deg,
    iso_dist,
    iso_step_norm,
    wrap_angle_deg,
)

SkillStatus = Literal[
    "reached",
    "partial_timeout",
    "blocked",
    "edge_limit",
    "preempted",
    "target_lost",
    "heading_unknown",
    "stalled",
    "error",
]

SAFE_BOX_MIN = 0.07
SAFE_BOX_MAX = 0.93
TARGET_CLAMP_MIN = 0.08
TARGET_CLAMP_MAX = 0.92
MAX_WAYPOINTS_HARD = 4
MAX_WAYPOINTS_TIMEOUT_S = 8.0
MAX_PROPAGATE_AGE_S = 0.8
MAX_PROPAGATE_PULSES = 2
MAX_INFERRED_AGE_S = 6.0
MAX_SEED_AGE_S = 15.0


@dataclass(frozen=True)
class KeepoutCircle:
    """Isotropic circular obstacle keepout centered at normalized `(x, y)` with width-unit `radius`."""

    x: float
    y: float
    radius: float


def parse_keepouts(raw: Sequence[Any] | None) -> list[KeepoutCircle]:
    """Normalize dicts, 3-tuples, or KeepoutCircle instances into `list[KeepoutCircle]`."""
    if not raw:
        return []
    out: list[KeepoutCircle] = []
    for item in raw:
        if isinstance(item, KeepoutCircle):
            out.append(item)
        elif isinstance(item, dict):
            try:
                out.append(
                    KeepoutCircle(
                        x=float(item["x"]),
                        y=float(item["y"]),
                        radius=max(0.02, min(0.45, float(item.get("radius", 0.12)))),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            try:
                out.append(
                    KeepoutCircle(
                        x=float(item[0]),
                        y=float(item[1]),
                        radius=max(0.02, min(0.45, float(item[2]))),
                    )
                )
            except (TypeError, ValueError):
                continue
    return out


def point_in_safe_box(
    x: float, y: float, low: float = SAFE_BOX_MIN, high: float = SAFE_BOX_MAX
) -> bool:
    """Return True if normalized `(x, y)` lies safely inside the camera frame boundary."""
    return low <= x <= high and low <= y <= high


def segment_hits_keepout(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    keepout: KeepoutCircle,
    *,
    aspect: float = DEFAULT_ASPECT,
    extra_margin: float = 0.035,
) -> bool:
    """Check if the isotropic segment `(x1,y1)->(x2,y2)` violates `keepout` + `extra_margin`.

    If the robot starts already slightly inside the safety halo, strictly escaping outward is
    permitted so it can back away rather than locking in place.
    """
    r_eff = keepout.radius + extra_margin
    ax, ay = x1, y1 * aspect
    bx, by = x2, y2 * aspect
    cx, cy = keepout.x, keepout.y * aspect

    d_start = math.hypot(ax - cx, ay - cy)
    d_end = math.hypot(bx - cx, by - cy)

    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return d_start < r_eff

    t = max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq))
    px = ax + t * dx
    py = ay + t * dy
    d_min = math.hypot(px - cx, py - cy)

    if d_start < r_eff:
        # Allow strict escape moves that increase clearance without cutting deeper into the keepout
        if d_end > d_start + 0.015 and d_min >= d_start - 0.01:
            return False
        return True
    return d_min < r_eff


@dataclass(frozen=True)
class SkillResult:
    """Compact structured outcome returned by every local motion skill."""

    status: SkillStatus
    robot_pos: tuple[float, float] | None = None
    heading_deg: float | None = None
    heading_source: HeadingSource = "none"
    waypoints_completed: int = 0
    waypoints_total: int = 0
    pulses_used: int = 0
    elapsed_s: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "robot_pos": (
                [round(self.robot_pos[0], 4), round(self.robot_pos[1], 4)]
                if self.robot_pos is not None
                else None
            ),
            "heading_deg": round(self.heading_deg, 1) if self.heading_deg is not None else None,
            "heading_compass": compass_label(self.heading_deg),
            "heading_source": self.heading_source,
            "waypoints_completed": self.waypoints_completed,
            "waypoints_total": self.waypoints_total,
            "pulses_used": self.pulses_used,
            "elapsed_s": round(self.elapsed_s, 3),
            "detail": self.detail,
        }


class MotionSkillEngine:
    """Closed-loop motion skill executor with atomic preemption and online carpet kinematics."""

    def __init__(
        self,
        observe_fn: Callable[[], ArenaObservation | None],
        pulse_and_settle_fn: Callable[[float, float, int], tuple[ArenaObservation | None, float]],
        cancel_pulse_fn: Callable[[], None],
        *,
        kinematics: CarpetKinematics | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        seed_callback: Callable[[float, float, float | None], None] | None = None,
        set_keepouts_callback: Callable[[Sequence[tuple[float, float, float]]], None] | None = None,
    ) -> None:
        self._observe_fn = observe_fn
        self._pulse_fn = pulse_and_settle_fn
        self._cancel_pulse_fn = cancel_pulse_fn
        self.kinematics = kinematics or CarpetKinematics()
        self._clock = clock_fn
        self._seed_callback = seed_callback
        self._set_keepouts_callback = set_keepouts_callback

        self._cancel_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_skill = "IDLE"
        self._active_waypoints: list[tuple[float, float]] = []
        self._active_keepouts: list[tuple[float, float, float]] = []

        # Heading persistence (seeded, motion-inferred, or bounded dead-reckoned propagation)
        self._last_heading: float | None = None
        self._last_heading_source: HeadingSource = "none"
        self._last_heading_ts: float = 0.0
        self._propagated_pulses: int = 0
        self._last_drive_sign: float = 1.0  # +1 forward, -1 reverse
        self._last_drive_dist: float = 0.18

    def cancel(self) -> None:
        """Atomically cancel any running skill and immediately stop hardware pulses."""
        self._cancel_event.set()
        self._cancel_pulse_fn()

    def hud_state(self) -> dict[str, Any]:
        """Snapshot of currently active skill/waypoints/keepouts for the client HUD."""
        with self._state_lock:
            return {
                "skill_status": self._active_skill,
                "waypoints": [list(pt) for pt in self._active_waypoints],
                "keepout_circles": [list(k) for k in self._active_keepouts],
            }

    def _set_active(
        self,
        name: str,
        *,
        waypoints: Sequence[tuple[float, float]] = (),
        keepouts: Sequence[KeepoutCircle] = (),
    ) -> None:
        with self._state_lock:
            self._active_skill = name
            self._active_waypoints = [(round(x, 4), round(y, 4)) for x, y in waypoints]
            self._active_keepouts = [
                (round(k.x, 4), round(k.y, 4), round(k.radius, 4)) for k in keepouts
            ]

    def _clear_active(self) -> None:
        with self._state_lock:
            self._active_skill = "IDLE"
            self._active_waypoints = []
            self._active_keepouts = []

    def _push_keepouts(self, keepouts: Sequence[KeepoutCircle]) -> None:
        if self._set_keepouts_callback is not None and keepouts:
            self._set_keepouts_callback(
                tuple((round(k.x, 4), round(k.y, 4), round(k.radius, 4)) for k in keepouts)
            )

    def _resolve_heading(
        self, obs: ArenaObservation | None
    ) -> tuple[float | None, HeadingSource]:
        """Return `(heading_deg, heading_source)` with bounded seeded/inferred/propagated persistence."""
        if obs is None or not obs.robot_detected:
            return None, "none"
        now = self._clock()
        if obs.heading_deg is not None and obs.heading_source in (
            "front_marker",
            "motion_inferred",
        ):
            self._last_heading = wrap_angle_deg(obs.heading_deg)
            self._last_heading_source = obs.heading_source
            self._last_heading_ts = now
            self._propagated_pulses = 0
            return round(self._last_heading, 1), obs.heading_source
        if self._last_heading is not None:
            age = max(0.0, now - self._last_heading_ts)
            if (
                self._last_heading_source == "gemini_seeded"
                and self._propagated_pulses == 0
                and age <= MAX_SEED_AGE_S
            ):
                return round(self._last_heading, 1), "gemini_seeded"
            if (
                self._last_heading_source == "motion_inferred"
                and self._propagated_pulses == 0
                and age <= MAX_INFERRED_AGE_S
            ):
                return round(self._last_heading, 1), "motion_inferred"
            if age <= MAX_PROPAGATE_AGE_S and self._propagated_pulses <= MAX_PROPAGATE_PULSES:
                return round(self._last_heading, 1), "propagated"
        return None, "none"

    def _record_inferred_heading(self, heading_deg: float) -> None:
        self._last_heading = round(wrap_angle_deg(heading_deg), 1)
        self._last_heading_source = "motion_inferred"
        self._last_heading_ts = self._clock()
        self._propagated_pulses = 0

    def seed_robot(
        self,
        x: float,
        y: float,
        heading_deg: float | None = None,
    ) -> SkillResult:
        """Seed expected robot pose/heading (e.g. from Gemini VLM) into both tracker and skill engine."""
        t0 = self._clock()
        sx = round(max(0.0, min(1.0, float(x))), 4)
        sy = round(max(0.0, min(1.0, float(y))), 4)
        wrapped_hdg = (
            round(wrap_angle_deg(float(heading_deg)), 1)
            if heading_deg is not None
            else None
        )
        if wrapped_hdg is not None:
            self._last_heading = wrapped_hdg
            self._last_heading_source = "gemini_seeded"
            self._last_heading_ts = t0
            self._propagated_pulses = 0
        if self._seed_callback is not None:
            self._seed_callback(sx, sy, wrapped_hdg)

        obs = self._observe_fn()
        if (
            obs is not None
            and obs.robot_detected
            and obs.robot_x is not None
            and obs.robot_y is not None
        ):
            pos: tuple[float, float] = (obs.robot_x, obs.robot_y)
            obs_note = f"; tracker locked at ({obs.robot_x:.2f},{obs.robot_y:.2f})"
        else:
            pos = (sx, sy)
            obs_note = "; tracker seed stored"

        if wrapped_hdg is not None:
            res_hdg: float | None = wrapped_hdg
            res_src: HeadingSource = "gemini_seeded"
            hdg_note = f" hdg={wrapped_hdg:+.1f}° ({compass_label(wrapped_hdg)})"
        else:
            res_hdg, res_src = self._resolve_heading(obs)
            hdg_note = ""

        return SkillResult(
            status="reached",
            robot_pos=pos,
            heading_deg=res_hdg,
            heading_source=res_src,
            pulses_used=0,
            elapsed_s=max(0.0, self._clock() - t0),
            detail=f"seeded robot at ({sx:.2f},{sy:.2f}){hdg_note}{obs_note}",
        )

    def _do_pulse(
        self, throttle: float, steering: float, n_frames: int
    ) -> tuple[ArenaObservation | None, bool]:
        """Execute one exact frame-counted pulse if not canceled; returns `(obs, canceled)`."""
        if self._cancel_event.is_set():
            return None, True
        obs, _ = self._pulse_fn(throttle, steering, n_frames)
        if abs(throttle) >= 0.3:
            self._last_drive_sign = 1.0 if throttle > 0 else -1.0
            active_s = max(0.04, n_frames * self.kinematics.frame_s - self.kinematics.t_d_drive)
            v = self.kinematics.v_fwd_per_s if throttle > 0 else self.kinematics.v_rev_per_s
            self._last_drive_dist = round(max(0.14, min(0.28, v * active_s)), 2)
        if self._last_heading is not None and abs(steering) >= 0.35:
            pred = self.kinematics.predict_turn_deg(
                steering, n_frames * self.kinematics.frame_s
            )
            self._last_heading = wrap_angle_deg(self._last_heading + pred)
            self._last_heading_source = "propagated"
            self._last_heading_ts = self._clock()
            self._propagated_pulses += 1
        if self._cancel_event.is_set():
            return obs, True
        return obs, False

    def _backtrack_hint(self) -> str:
        back_dist = round(-self._last_drive_sign * max(0.15, self._last_drive_dist), 2)
        return (
            f"backtrack immediately with move_relative(distance={back_dist:+.2f}) "
            "to return into camera view"
        )

    def _result_from_obs(
        self,
        status: SkillStatus,
        obs: ArenaObservation | None,
        *,
        heading_override: tuple[float | None, HeadingSource] | None = None,
        waypoints_completed: int = 0,
        waypoints_total: int = 0,
        pulses_used: int = 0,
        t0: float,
        detail: str = "",
    ) -> SkillResult:
        if status == "target_lost" and "move_relative" not in detail:
            prefix = f"{detail}; " if detail else "robot lost from camera view; "
            detail = f"{prefix}{self._backtrack_hint()}"
        pos = (
            (obs.robot_x, obs.robot_y)
            if (obs is not None and obs.robot_detected and obs.robot_x is not None and obs.robot_y is not None)
            else None
        )
        if heading_override is not None:
            hdg, src = heading_override
        else:
            hdg, src = self._resolve_heading(obs)
        return SkillResult(
            status=status,
            robot_pos=pos,
            heading_deg=hdg,
            heading_source=src,
            waypoints_completed=waypoints_completed,
            waypoints_total=waypoints_total,
            pulses_used=pulses_used,
            elapsed_s=max(0.0, self._clock() - t0),
            detail=detail,
        )

    def stop_robot(self, reason: str = "stopped") -> SkillResult:
        t0 = self._clock()
        self.cancel()
        self._clear_active()
        obs = self._observe_fn()
        return self._result_from_obs(
            "preempted", obs, pulses_used=0, t0=t0, detail=reason
        )

    # ------------------------------------------------------------------ #
    # Skill 1: turn_to_heading                                           #
    # ------------------------------------------------------------------ #
    def turn_to_heading(
        self,
        target_deg: float,
        *,
        tolerance_deg: float = 12.0,
        max_pulses: int = 8,
        timeout_s: float = 4.0,
        _nested: bool = False,
    ) -> SkillResult:
        t0 = self._clock()
        target = wrap_angle_deg(float(target_deg))
        tol = max(4.0, min(45.0, float(tolerance_deg)))
        if not _nested:
            self._cancel_event.clear()
            self._set_active(f"TURN({target:+.0f})")

        pulses = 0
        try:
            obs = self._observe_fn()
            if obs is None or not obs.robot_detected:
                return self._result_from_obs(
                    "target_lost", obs, pulses_used=0, t0=t0, detail="robot not detected"
                )
            hdg, hdg_src = self._resolve_heading(obs)
            if hdg is None:
                return self._result_from_obs(
                    "heading_unknown",
                    obs,
                    pulses_used=0,
                    t0=t0,
                    detail="heading unknown (front marker not visible); refusing blind turn_to_heading",
                )

            prev_err: float | None = None
            stiction_bump = 0
            stalls = 0

            while pulses < max_pulses and (self._clock() - t0) < timeout_s:
                if self._cancel_event.is_set():
                    return self._result_from_obs(
                        "preempted", obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                err = wrap_angle_deg(target - hdg)
                if abs(err) <= tol:
                    return self._result_from_obs(
                        "reached",
                        obs,
                        heading_override=(hdg, hdg_src),
                        pulses_used=pulses,
                        t0=t0,
                        detail=f"heading within {abs(err):.1f}° of {target:+.0f}°",
                    )

                alpha = 0.78 if abs(err) < 40.0 else 0.85
                if prev_err is not None and (prev_err * err < 0.0):
                    # Zero-crossing damping prevents CW<->CCW ping-pong
                    alpha *= 0.72

                ste, n_frames = self.kinematics.turn_frames_for_error(
                    err, alpha=alpha, extra_frames=stiction_bump
                )
                clipped = (
                    n_frames == self.kinematics.min_turn_frames
                    or n_frames == self.kinematics.max_turn_frames
                )
                prev_hdg = hdg
                next_obs, canceled = self._do_pulse(0.0, ste, n_frames)
                pulses += 1
                if canceled:
                    return self._result_from_obs(
                        "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                if next_obs is None or not next_obs.robot_detected:
                    return self._result_from_obs(
                        "target_lost",
                        next_obs,
                        pulses_used=pulses,
                        t0=t0,
                        detail="robot lost during turn",
                    )
                obs = next_obs
                new_hdg, new_src = self._resolve_heading(obs)
                if new_hdg is None:
                    return self._result_from_obs(
                        "heading_unknown",
                        obs,
                        pulses_used=pulses,
                        t0=t0,
                        detail="heading lost during turn",
                    )

                delta = wrap_angle_deg(new_hdg - prev_hdg)
                self.kinematics.update_turn_ema(
                    1.0 if ste > 0 else -1.0,
                    n_frames * self.kinematics.frame_s,
                    delta,
                    heading_source=new_src,
                    clipped=clipped,
                )

                if abs(delta) < 4.0:
                    stalls += 1
                    stiction_bump = min(4, stiction_bump + 1)
                    if stalls >= 3:
                        return self._result_from_obs(
                            "stalled",
                            obs,
                            heading_override=(new_hdg, new_src),
                            pulses_used=pulses,
                            t0=t0,
                            detail="spot-turn stalled 3x on carpet",
                        )
                else:
                    stalls = 0
                    stiction_bump = 0

                prev_err = err
                hdg, hdg_src = new_hdg, new_src

            final_err = wrap_angle_deg(target - hdg)
            if abs(final_err) <= tol:
                return self._result_from_obs(
                    "reached",
                    obs,
                    heading_override=(hdg, hdg_src),
                    pulses_used=pulses,
                    t0=t0,
                    detail=f"heading within {abs(final_err):.1f}°",
                )
            return self._result_from_obs(
                "partial_timeout",
                obs,
                heading_override=(hdg, hdg_src),
                pulses_used=pulses,
                t0=t0,
                detail=f"ended {final_err:+.0f}° from {target:+.0f}°",
            )
        finally:
            if not _nested:
                self._clear_active()

    # ------------------------------------------------------------------ #
    # Skill 2: turn_by (closed-loop when tracked, open-loop fallback!)   #
    # ------------------------------------------------------------------ #
    def turn_by(
        self,
        delta_deg: float,
        *,
        tolerance_deg: float = 12.0,
        max_pulses: int = 8,
        timeout_s: float = 4.0,
    ) -> SkillResult:
        t0 = self._clock()
        delta = max(-180.0, min(180.0, float(delta_deg)))
        self._cancel_event.clear()
        self._set_active(f"TURN_BY({delta:+.0f})")
        try:
            obs = self._observe_fn()
            hdg, _ = self._resolve_heading(obs)
            if obs is not None and obs.robot_detected and hdg is not None:
                target = wrap_angle_deg(hdg + delta)
                return self.turn_to_heading(
                    target,
                    tolerance_deg=tolerance_deg,
                    max_pulses=max_pulses,
                    timeout_s=timeout_s,
                    _nested=True,
                )

            # Calibrated open-loop fallback (works with --marker-color none or hidden tape!)
            if abs(delta) < 5.0:
                return self._result_from_obs(
                    "reached", obs, pulses_used=0, t0=t0, detail="negligible turn_by"
                )
            chunks = (delta / 2.0, delta / 2.0) if abs(delta) > 105.0 else (delta,)
            pulses = 0
            for chunk in chunks:
                ste, n_frames = self.kinematics.turn_frames_for_error(chunk, alpha=0.95)
                next_obs, canceled = self._do_pulse(0.0, ste, n_frames)
                pulses += 1
                if canceled:
                    return self._result_from_obs(
                        "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                obs = next_obs
            return self._result_from_obs(
                "reached",
                obs,
                pulses_used=pulses,
                t0=t0,
                detail=f"open-loop calibrated turn_by {delta:+.0f}° (heading untracked)",
            )
        finally:
            self._clear_active()

    # ------------------------------------------------------------------ #
    # Skill 3: move_relative (closed-loop tracked / open-loop untracked) #
    # ------------------------------------------------------------------ #
    def move_relative(
        self,
        distance: float,
        *,
        allow_contact: bool = False,
        max_pulses: int = 8,
        timeout_s: float = 4.5,
    ) -> SkillResult:
        t0 = self._clock()
        dist_req = max(-0.45, min(0.45, float(distance)))
        reverse = dist_req < 0.0
        target_mag = abs(dist_req)
        self._cancel_event.clear()
        self._set_active(f"MOVE_REL({dist_req:+.2f})")

        pulses = 0
        try:
            obs = self._observe_fn()
            if target_mag < 0.015:
                return self._result_from_obs(
                    "reached", obs, pulses_used=0, t0=t0, detail="negligible move_relative"
                )

            thr = -self.kinematics.u_drive if reverse else self.kinematics.u_drive
            trim = self.kinematics.trim_for_drive(thr)

            # Untracked / off-frame calibrated open-loop fallback (doubles as backtrack!)
            if obs is None or not obs.robot_detected or obs.robot_x is None or obs.robot_y is None:
                n_frames = self.kinematics.drive_frames_for_dist(
                    target_mag, reverse=reverse, alpha=0.95
                )
                next_obs, canceled = self._do_pulse(thr, trim, n_frames)
                pulses += 1
                if canceled:
                    return self._result_from_obs(
                        "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                return self._result_from_obs(
                    "reached",
                    next_obs,
                    pulses_used=pulses,
                    t0=t0,
                    detail=f"open-loop calibrated move_relative {dist_req:+.2f}",
                )

            start_x, start_y = obs.robot_x, obs.robot_y
            aspect = obs.aspect_ratio
            stalls = 0
            stiction_bump = 0

            while pulses < max_pulses and (self._clock() - t0) < timeout_s:
                if self._cancel_event.is_set():
                    return self._result_from_obs(
                        "preempted", obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                assert obs.robot_x is not None and obs.robot_y is not None
                traveled = iso_dist(start_x, start_y, obs.robot_x, obs.robot_y, aspect)
                remaining = target_mag - traveled
                if remaining <= 0.025:
                    return self._result_from_obs(
                        "reached",
                        obs,
                        pulses_used=pulses,
                        t0=t0,
                        detail=f"moved {traveled:.2f} (target {target_mag:.2f})",
                    )

                step_mag = min(remaining, 0.16)
                hdg, _ = self._resolve_heading(obs)
                if hdg is not None:
                    move_angle = wrap_angle_deg(hdg + 180.0) if reverse else hdg
                    px, py = iso_step_norm(obs.robot_x, obs.robot_y, move_angle, step_mag, aspect)
                    cur_margin = obs.min_edge_margin or 0.0
                    pred_margin = min(px, 1.0 - px, py, 1.0 - py)
                    if not point_in_safe_box(px, py) and pred_margin < cur_margin:
                        return self._result_from_obs(
                            "edge_limit",
                            obs,
                            pulses_used=pulses,
                            t0=t0,
                            detail=f"stopped before frame edge (pred=({px:.2f},{py:.2f}))",
                        )

                n_frames = self.kinematics.drive_frames_for_dist(
                    step_mag, reverse=reverse, alpha=0.85, extra_frames=stiction_bump
                )
                clipped = (
                    n_frames == self.kinematics.min_drive_frames
                    or n_frames == self.kinematics.max_drive_frames
                )
                prev_x, prev_y = obs.robot_x, obs.robot_y
                prev_hdg = hdg
                next_obs, canceled = self._do_pulse(thr, trim, n_frames)
                pulses += 1
                if canceled:
                    return self._result_from_obs(
                        "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                if next_obs is None or not next_obs.robot_detected or next_obs.robot_x is None or next_obs.robot_y is None:
                    return self._result_from_obs(
                        "target_lost",
                        next_obs,
                        pulses_used=pulses,
                        t0=t0,
                        detail="robot left frame during move_relative",
                    )
                step_moved = iso_dist(prev_x, prev_y, next_obs.robot_x, next_obs.robot_y, aspect)
                new_hdg, new_src = self._resolve_heading(next_obs)
                if new_src != "front_marker" and step_moved >= 0.022:
                    actual_dir = iso_angle_deg(
                        next_obs.robot_x - prev_x, next_obs.robot_y - prev_y, aspect
                    )
                    inferred = round(
                        wrap_angle_deg(actual_dir + 180.0) if reverse else actual_dir, 1
                    )
                    self._record_inferred_heading(inferred)
                    new_hdg, new_src = inferred, "motion_inferred"
                drift = (
                    wrap_angle_deg(new_hdg - prev_hdg)
                    if (prev_hdg is not None and new_hdg is not None)
                    else None
                )
                self.kinematics.update_drive_ema(
                    -1.0 if reverse else 1.0,
                    n_frames * self.kinematics.frame_s,
                    step_moved,
                    drift,
                    heading_source=new_src,
                    clipped=clipped,
                )
                obs = next_obs

                if step_moved < 0.012:
                    stalls += 1
                    stiction_bump = min(4, stiction_bump + 2)
                    if stalls >= 2:
                        if allow_contact:
                            return self._result_from_obs(
                                "reached",
                                obs,
                                pulses_used=pulses,
                                t0=t0,
                                detail="stopped on allowed contact",
                            )
                        return self._result_from_obs(
                            "stalled",
                            obs,
                            pulses_used=pulses,
                            t0=t0,
                            detail="stalled during move_relative",
                        )
                else:
                    stalls = 0
                    stiction_bump = 0

            return self._result_from_obs(
                "partial_timeout",
                obs,
                pulses_used=pulses,
                t0=t0,
                detail="move_relative timed out before reaching full distance",
            )
        finally:
            self._clear_active()

    # ------------------------------------------------------------------ #
    # Skill 4: drive_to (ALIGN <-> APPROACH -> FINAL_ALIGN + keepouts)   #
    # ------------------------------------------------------------------ #
    def drive_to(
        self,
        x: float,
        y: float,
        *,
        arrival_radius: float = 0.06,
        final_heading_deg: float | None = None,
        reverse: bool = False,
        keepout_circles: Sequence[Any] = (),
        allow_contact: bool = False,
        max_pulses: int = 16,
        timeout_s: float = 7.5,
        _nested: bool = False,
    ) -> SkillResult:
        t0 = self._clock()
        tx = max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(x)))
        ty = max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(y)))
        arr_r = max(0.03, min(0.20, float(arrival_radius)))
        keepouts = parse_keepouts(keepout_circles)

        if not _nested:
            self._cancel_event.clear()
            self._set_active(
                f"DRIVE({tx:.2f},{ty:.2f})",
                waypoints=[(tx, ty)],
                keepouts=keepouts,
            )
            self._push_keepouts(keepouts)

        pulses = 0
        try:
            obs = self._observe_fn()
            if obs is None or not obs.robot_detected or obs.robot_x is None or obs.robot_y is None:
                return self._result_from_obs(
                    "target_lost", obs, pulses_used=0, t0=t0, detail="robot not detected"
                )
            aspect = obs.aspect_ratio

            # Markerless heading bootstrap: 1 short safe probe to infer heading from displacement!
            hdg, hdg_src = self._resolve_heading(obs)
            if (
                hdg is None
                and _nested
                and self._last_heading is not None
                and (self._clock() - self._last_heading_ts) <= MAX_PROPAGATE_AGE_S
            ):
                hdg, hdg_src = round(self._last_heading, 1), "propagated"
            if hdg is None:
                for probe_frames in (6, 8):
                    if (obs.min_edge_margin or 0.0) < 0.14:
                        break
                    px0, py0 = obs.robot_x, obs.robot_y
                    next_obs, canceled = self._do_pulse(
                        self.kinematics.u_drive,
                        self.kinematics.trim_for_drive(1.0),
                        probe_frames,
                    )
                    pulses += 1
                    if canceled:
                        return self._result_from_obs(
                            "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                        )
                    if next_obs is None or not next_obs.robot_detected or next_obs.robot_x is None or next_obs.robot_y is None:
                        return self._result_from_obs(
                            "target_lost", next_obs, pulses_used=pulses, t0=t0, detail="lost during heading probe"
                        )
                    obs = next_obs
                    hdg, hdg_src = self._resolve_heading(obs)
                    if hdg is not None:
                        break
                    probe_d = iso_dist(px0, py0, obs.robot_x, obs.robot_y, aspect)
                    if probe_d >= 0.02:
                        inferred = round(
                            iso_angle_deg(obs.robot_x - px0, obs.robot_y - py0, aspect), 1
                        )
                        self._record_inferred_heading(inferred)
                        hdg, hdg_src = inferred, "motion_inferred"
                        break
                if hdg is None:
                    return self._result_from_obs(
                        "heading_unknown",
                        obs,
                        pulses_used=pulses,
                        t0=t0,
                        detail="unable to determine heading (no marker and bootstrap probe did not move)",
                    )

            align_enter_deg = 24.0
            align_exit_deg = 14.0
            state = "APPROACH"
            best_dist = iso_dist(obs.robot_x, obs.robot_y, tx, ty, aspect)
            prev_turn_err: float | None = None
            diverge_count = 0
            stall_count = 0
            stiction_bump = 0
            backoff_used = False

            while pulses < max_pulses and (self._clock() - t0) < timeout_s:
                if self._cancel_event.is_set():
                    return self._result_from_obs(
                        "preempted", obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                assert obs.robot_x is not None and obs.robot_y is not None
                dist = iso_dist(obs.robot_x, obs.robot_y, tx, ty, aspect)
                if dist <= arr_r:
                    if final_heading_deg is not None and hdg is not None:
                        rem_s = max(0.6, timeout_s - (self._clock() - t0))
                        turn_res = self.turn_to_heading(
                            final_heading_deg,
                            tolerance_deg=12.0,
                            max_pulses=4,
                            timeout_s=rem_s,
                            _nested=True,
                        )
                        pulses += turn_res.pulses_used
                        if turn_res.status == "preempted":
                            return self._result_from_obs(
                                "preempted",
                                self._observe_fn() or obs,
                                pulses_used=pulses,
                                t0=t0,
                                detail="canceled during final_heading alignment",
                            )
                        return SkillResult(
                            status="reached",
                            robot_pos=turn_res.robot_pos or (obs.robot_x, obs.robot_y),
                            heading_deg=turn_res.heading_deg,
                            heading_source=turn_res.heading_source,
                            pulses_used=pulses,
                            elapsed_s=max(0.0, self._clock() - t0),
                            detail=f"reached ({tx:.2f},{ty:.2f}) dist={dist:.3f}; final_align={turn_res.status}",
                        )
                    return self._result_from_obs(
                        "reached",
                        obs,
                        heading_override=(hdg, hdg_src),
                        pulses_used=pulses,
                        t0=t0,
                        detail=f"reached ({tx:.2f},{ty:.2f}) dist={dist:.3f}",
                    )

                bearing = iso_angle_deg(tx - obs.robot_x, ty - obs.robot_y, aspect)
                desired_hdg = wrap_angle_deg(bearing + 180.0) if reverse else bearing
                hdg_err = wrap_angle_deg(desired_hdg - hdg)

                # Schmitt trigger hysteresis between ALIGN and APPROACH
                if state == "APPROACH" and abs(hdg_err) > align_enter_deg:
                    state = "ALIGN"
                    prev_turn_err = None
                    stiction_bump = 0
                elif state == "ALIGN" and abs(hdg_err) <= align_exit_deg:
                    state = "APPROACH"
                    prev_turn_err = None
                    stiction_bump = 0

                if state == "ALIGN":
                    alpha = 0.78 if abs(hdg_err) < 40.0 else 0.85
                    if prev_turn_err is not None and (prev_turn_err * hdg_err < 0.0):
                        alpha *= 0.72
                    ste, n_frames = self.kinematics.turn_frames_for_error(
                        hdg_err, alpha=alpha, extra_frames=stiction_bump
                    )
                    clipped = (
                        n_frames == self.kinematics.min_turn_frames
                        or n_frames == self.kinematics.max_turn_frames
                    )
                    prev_hdg = hdg
                    next_obs, canceled = self._do_pulse(0.0, ste, n_frames)
                    pulses += 1
                    if canceled:
                        return self._result_from_obs(
                            "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                        )
                    if next_obs is None or not next_obs.robot_detected or next_obs.robot_x is None or next_obs.robot_y is None:
                        return self._result_from_obs(
                            "target_lost", next_obs, pulses_used=pulses, t0=t0, detail="robot lost during align"
                        )
                    obs = next_obs
                    new_hdg, new_src = self._resolve_heading(obs)
                    if new_hdg is None:
                        # If running markerless, propagate heading across the spot-turn
                        pred_delta = self.kinematics.predict_turn_deg(
                            ste, n_frames * self.kinematics.frame_s
                        )
                        new_hdg = wrap_angle_deg(prev_hdg + pred_delta)
                        new_src = "propagated"
                        self._last_heading = new_hdg
                        self._last_heading_source = "propagated"
                        self._last_heading_ts = self._clock()
                    else:
                        delta = wrap_angle_deg(new_hdg - prev_hdg)
                        self.kinematics.update_turn_ema(
                            1.0 if ste > 0 else -1.0,
                            n_frames * self.kinematics.frame_s,
                            delta,
                            heading_source=new_src,
                            clipped=clipped,
                        )
                        if abs(delta) < 4.0:
                            stall_count += 1
                            stiction_bump = min(4, stiction_bump + 1)
                            if stall_count >= 3:
                                return self._result_from_obs(
                                    "stalled",
                                    obs,
                                    heading_override=(new_hdg, new_src),
                                    pulses_used=pulses,
                                    t0=t0,
                                    detail="stalled while aligning toward target",
                                )
                        else:
                            stall_count = 0
                            stiction_bump = 0
                    prev_turn_err = hdg_err
                    hdg, hdg_src = new_hdg, new_src
                    continue

                # APPROACH state: verify safe-box + keepouts BEFORE moving
                step_iso = min(dist, 0.18)
                px, py = iso_step_norm(obs.robot_x, obs.robot_y, bearing, step_iso, aspect)
                cur_margin = obs.min_edge_margin or 0.0
                pred_margin = min(px, 1.0 - px, py, 1.0 - py)
                if not point_in_safe_box(px, py) and pred_margin < cur_margin:
                    return self._result_from_obs(
                        "edge_limit",
                        obs,
                        heading_override=(hdg, hdg_src),
                        pulses_used=pulses,
                        t0=t0,
                        detail=f"target step ({px:.2f},{py:.2f}) would breach safe camera boundary",
                    )
                for ko in keepouts:
                    if segment_hits_keepout(
                        obs.robot_x, obs.robot_y, px, py, ko, aspect=aspect
                    ):
                        return self._result_from_obs(
                            "blocked",
                            obs,
                            heading_override=(hdg, hdg_src),
                            pulses_used=pulses,
                            t0=t0,
                            detail=(
                                f"direct path to ({tx:.2f},{ty:.2f}) intersects keepout "
                                f"at ({ko.x:.2f},{ko.y:.2f}) r={ko.radius:.2f}; pick intermediate waypoint"
                            ),
                        )

                thr = -self.kinematics.u_drive if reverse else self.kinematics.u_drive
                # Safe rolling trim: keep |ste| <= 0.20 so inner wheel stays >= 0.60 above stiction!
                corr = max(-0.14, min(0.14, hdg_err * 0.007))
                ste = round(
                    max(-0.20, min(0.20, self.kinematics.trim_for_drive(thr) + corr)), 3
                )
                n_frames = self.kinematics.drive_frames_for_dist(
                    step_iso, reverse=reverse, alpha=0.85, extra_frames=stiction_bump
                )
                clipped = (
                    n_frames == self.kinematics.min_drive_frames
                    or n_frames == self.kinematics.max_drive_frames
                )

                prev_x, prev_y = obs.robot_x, obs.robot_y
                prev_hdg = hdg
                next_obs, canceled = self._do_pulse(thr, ste, n_frames)
                pulses += 1
                if canceled:
                    return self._result_from_obs(
                        "preempted", next_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                    )
                if next_obs is None or not next_obs.robot_detected or next_obs.robot_x is None or next_obs.robot_y is None:
                    return self._result_from_obs(
                        "target_lost", next_obs, pulses_used=pulses, t0=t0, detail="robot left camera view"
                    )
                obs = next_obs
                moved = iso_dist(prev_x, prev_y, obs.robot_x, obs.robot_y, aspect)
                new_hdg, new_src = self._resolve_heading(obs)
                if new_src != "front_marker":
                    if moved >= 0.022:
                        actual_dir = iso_angle_deg(
                            obs.robot_x - prev_x, obs.robot_y - prev_y, aspect
                        )
                        inferred = round(
                            wrap_angle_deg(actual_dir + 180.0) if reverse else actual_dir, 1
                        )
                        self._record_inferred_heading(inferred)
                        new_hdg, new_src = inferred, "motion_inferred"
                    elif new_hdg is None:
                        new_hdg, new_src = prev_hdg, "propagated"

                drift = (
                    wrap_angle_deg(new_hdg - prev_hdg)
                    if (new_hdg is not None and abs(corr) < 0.05)
                    else None
                )
                self.kinematics.update_drive_ema(
                    -1.0 if reverse else 1.0,
                    n_frames * self.kinematics.frame_s,
                    moved,
                    drift,
                    heading_source=new_src,
                    clipped=clipped,
                )
                hdg, hdg_src = new_hdg, new_src

                # Stall detection + safe-checked auto-backoff
                if moved < 0.015:
                    stall_count += 1
                    if stall_count == 1:
                        stiction_bump = 2
                    else:
                        if allow_contact:
                            return self._result_from_obs(
                                "reached",
                                obs,
                                heading_override=(hdg, hdg_src),
                                pulses_used=pulses,
                                t0=t0,
                                detail="stopped on allowed contact",
                            )
                        if not backoff_used:
                            backoff_used = True
                            back_angle = wrap_angle_deg(bearing + 180.0)
                            bx, by = iso_step_norm(
                                obs.robot_x, obs.robot_y, back_angle, 0.12, aspect
                            )
                            back_safe = point_in_safe_box(bx, by) and not any(
                                segment_hits_keepout(
                                    obs.robot_x, obs.robot_y, bx, by, ko, aspect=aspect
                                )
                                for ko in keepouts
                            )
                            if back_safe:
                                back_obs, back_canceled = self._do_pulse(
                                    -thr, self.kinematics.trim_for_drive(-thr), 8
                                )
                                pulses += 1
                                if back_canceled:
                                    return self._result_from_obs(
                                        "preempted", back_obs or obs, pulses_used=pulses, t0=t0, detail="canceled"
                                    )
                                if back_obs is not None:
                                    obs = back_obs
                                return self._result_from_obs(
                                    "blocked",
                                    obs,
                                    pulses_used=pulses,
                                    t0=t0,
                                    detail="stalled against obstacle; safely backed off",
                                )
                            return self._result_from_obs(
                                "blocked",
                                obs,
                                heading_override=(hdg, hdg_src),
                                pulses_used=pulses,
                                t0=t0,
                                detail="stalled; auto-backoff skipped to protect frame/keepout boundary",
                            )
                        return self._result_from_obs(
                            "stalled",
                            obs,
                            heading_override=(hdg, hdg_src),
                            pulses_used=pulses,
                            t0=t0,
                            detail="stalled repeatedly on carpet",
                        )
                else:
                    stall_count = 0
                    stiction_bump = 0

                # Divergence guard
                new_dist = iso_dist(obs.robot_x, obs.robot_y, tx, ty, aspect)
                if new_dist < best_dist - 0.01:
                    best_dist = new_dist
                    diverge_count = 0
                elif new_dist > best_dist + 0.05:
                    diverge_count += 1
                    state = "ALIGN"
                    if diverge_count >= 3:
                        return self._result_from_obs(
                            "partial_timeout",
                            obs,
                            heading_override=(hdg, hdg_src),
                            pulses_used=pulses,
                            t0=t0,
                            detail="diverged from target; returning control to planner",
                        )

            return self._result_from_obs(
                "partial_timeout",
                obs,
                heading_override=(hdg, hdg_src),
                pulses_used=pulses,
                t0=t0,
                detail=f"timed out at dist={iso_dist(obs.robot_x or 0.5, obs.robot_y or 0.5, tx, ty, aspect):.3f}",
            )
        finally:
            if not _nested:
                self._clear_active()

    # ------------------------------------------------------------------ #
    # Skill 5: follow_waypoints (hard <=4 waypoints & <=8.0s wall cap!)  #
    # ------------------------------------------------------------------ #
    def follow_waypoints(
        self,
        waypoints: Sequence[Any],
        *,
        waypoint_radius: float = 0.07,
        keepout_circles: Sequence[Any] = (),
        max_waypoints: int = MAX_WAYPOINTS_HARD,
        total_timeout_s: float = MAX_WAYPOINTS_TIMEOUT_S,
    ) -> SkillResult:
        t0 = self._clock()
        cap_n = max(1, min(MAX_WAYPOINTS_HARD, int(max_waypoints)))
        cap_timeout = max(1.0, min(MAX_WAYPOINTS_TIMEOUT_S, float(total_timeout_s)))
        keepouts = parse_keepouts(keepout_circles)

        parsed_wps: list[tuple[float, float]] = []
        for wp in list(waypoints)[:cap_n]:
            if isinstance(wp, dict) and "x" in wp and "y" in wp:
                parsed_wps.append(
                    (
                        max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(wp["x"]))),
                        max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(wp["y"]))),
                    )
                )
            elif isinstance(wp, (tuple, list)) and len(wp) >= 2:
                parsed_wps.append(
                    (
                        max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(wp[0]))),
                        max(TARGET_CLAMP_MIN, min(TARGET_CLAMP_MAX, float(wp[1]))),
                    )
                )

        if not parsed_wps:
            return self._result_from_obs(
                "error", self._observe_fn(), t0=t0, detail="no valid waypoints provided"
            )

        self._cancel_event.clear()
        self._push_keepouts(keepouts)
        total_wps = len(parsed_wps)
        completed = 0
        total_pulses = 0
        last_res: SkillResult | None = None

        try:
            for idx, (wx, wy) in enumerate(parsed_wps):
                remaining_s = cap_timeout - (self._clock() - t0)
                if remaining_s <= 0.15:
                    obs = self._observe_fn()
                    return self._result_from_obs(
                        "partial_timeout",
                        obs,
                        waypoints_completed=completed,
                        waypoints_total=total_wps,
                        pulses_used=total_pulses,
                        t0=t0,
                        detail=f"wall-clock cap ({cap_timeout:.1f}s) reached after {completed}/{total_wps} waypoints",
                    )
                if self._cancel_event.is_set():
                    obs = self._observe_fn()
                    return self._result_from_obs(
                        "preempted",
                        obs,
                        waypoints_completed=completed,
                        waypoints_total=total_wps,
                        pulses_used=total_pulses,
                        t0=t0,
                        detail=f"canceled after {completed}/{total_wps} waypoints",
                    )

                self._set_active(
                    f"WP {idx + 1}/{total_wps}",
                    waypoints=parsed_wps[idx:],
                    keepouts=keepouts,
                )
                res = self.drive_to(
                    wx,
                    wy,
                    arrival_radius=waypoint_radius,
                    keepout_circles=keepouts,
                    timeout_s=remaining_s,
                    _nested=True,
                )
                total_pulses += res.pulses_used
                last_res = res
                if res.status == "reached":
                    completed += 1
                else:
                    return SkillResult(
                        status=res.status,
                        robot_pos=res.robot_pos,
                        heading_deg=res.heading_deg,
                        heading_source=res.heading_source,
                        waypoints_completed=completed,
                        waypoints_total=total_wps,
                        pulses_used=total_pulses,
                        elapsed_s=max(0.0, self._clock() - t0),
                        detail=f"wp {idx + 1}/{total_wps}: {res.detail}",
                    )

            assert last_res is not None
            return SkillResult(
                status="reached",
                robot_pos=last_res.robot_pos,
                heading_deg=last_res.heading_deg,
                heading_source=last_res.heading_source,
                waypoints_completed=completed,
                waypoints_total=total_wps,
                pulses_used=total_pulses,
                elapsed_s=max(0.0, self._clock() - t0),
                detail=f"completed {completed}/{total_wps} waypoints",
            )
        finally:
            self._clear_active()
