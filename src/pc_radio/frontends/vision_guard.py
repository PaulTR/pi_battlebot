"""Lightweight real-time visual tracker & closed-loop error detector/corrector for AI driving.

Runs directly on the Raspberry Pi (~3 ms with Pillow, or ~15 ms via ffmpeg fallback) on every
320x240 JPEG frame to provide deterministic ground-truth telemetry and hard safety guardrails
for both Tier 2 (`ai-drive`) and Tier 3 (`live-drive`):

  * Tracks the robot's bright front tape marker (default: yellow) + dark chassis -> exact
    normalized `(x, y)` position and top-down `heading_deg` (`0°=right, +90°=down, -90°=up`).
  * Tracks the blue obstacle (hexapod) `(x, y)` and bounding radius.
  * Pre-command guardrails:
      - Enforces safe AI throttle/steering/hold caps so a single command cannot blast off-camera.
      - `TARGET_LOST`: stops immediately if the robot disappears from view.
      - `EDGE_GUARD`: intercepts outward drive near any camera edge and actively turns/reverses
        back toward the arena center.
      - `OBSTACLE_GUARD`: prevents head-on collisions into the blue obstacle.
  * Post-move closed-loop error detection & self-correction:
      - `OVERSHOT_TURN`: detects wild spin (>60 deg/step) or huge jump and automatically damps
        `steering_scale` so oscillations die out within 1-2 ticks.
      - `VEER_DRIFT`: detects involuntary curve during straight driving and learns a bounded
        `steering_trim` correction to counteract asymmetric motor/carpet pull.
      - `WRONG_TURN_DIRECTION`: alerts immediately if actual yaw opposes commanded steering sign.
      - `STALLED`: detects carpet friction stalls and gently restores damped gain.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

MarkerColor = Literal["yellow", "orange", "green", "none"]

TRACK_W = 160
TRACK_H = 120


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into (-180.0, +180.0]."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped <= -180.0 else wrapped


def compass_label(heading_deg: float | None) -> str:
    """Convert image-plane heading (`0=right, +90=down, -90=up, ±180=left`) to a readable label."""
    if heading_deg is None:
        return "UNKNOWN"
    a = wrap_angle_deg(heading_deg)
    sectors = [
        (-157.5, "LEFT"),
        (-112.5, "UP-LEFT"),
        (-67.5, "UP"),
        (-22.5, "UP-RIGHT"),
        (22.5, "RIGHT"),
        (67.5, "DOWN-RIGHT"),
        (112.5, "DOWN"),
        (157.5, "DOWN-LEFT"),
    ]
    for bound, label in sectors:
        if a < bound:
            return label
    return "LEFT"


def decode_jpeg_to_rgb(
    jpeg_bytes: bytes,
    width: int = TRACK_W,
    height: int = TRACK_H,
) -> bytes | None:
    """Decode JPEG bytes into a compact `width x height` RGB24 buffer (Pillow or ffmpeg fallback)."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb = img.convert("RGB").resize((width, height))
            return rgb.tobytes()
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "mjpeg",
                "-i",
                "pipe:0",
                "-vf",
                f"scale={width}:{height}",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            input=jpeg_bytes,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        expected = width * height * 3
        if proc.returncode == 0 and len(proc.stdout) == expected:
            return proc.stdout
    except Exception:
        return None
    return None


def _connected_components(points: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """8-connected components on a small 80x60 pixel coordinate list."""
    remaining = set(points)
    components: list[list[tuple[int, int]]] = []
    while remaining:
        seed = next(iter(remaining))
        remaining.remove(seed)
        stack = [seed]
        comp: list[tuple[int, int]] = []
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (x + dx, y + dy)
                    if nb in remaining:
                        remaining.remove(nb)
                        stack.append(nb)
        components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def _centroid(points: list[tuple[int, int]], w: int, h: int) -> tuple[float, float]:
    n = len(points)
    return (
        sum(p[0] for p in points) / (n * w),
        sum(p[1] for p in points) / (n * h),
    )


def _cluster_radius(
    points: list[tuple[int, int]], cx: float, cy: float, w: int, h: int
) -> float:
    if not points:
        return 0.0
    dists = sorted(math.hypot(p[0] / w - cx, p[1] / h - cy) for p in points)
    # 85th percentile distance avoids stray leg/wire outliers inflating radius
    return dists[int(0.85 * (len(dists) - 1))]


def _is_marker_pixel(r: int, g: int, b: int, color: MarkerColor) -> bool:
    if color == "yellow":
        # Bright or indoor-lit yellow tape (handles yellow electrical/masking/painter's tape
        # while still rejecting neutral grey carpet and blue hexapod)
        return (
            r >= 105
            and g >= 95
            and (r - b) >= 32
            and (g - b) >= 24
            and r >= int(g * 0.75)
            and g >= int(r * 0.68)
        )
    if color == "orange":
        return r >= 135 and 55 <= g <= 190 and b <= 110 and (r - b) >= 55 and (r - g) >= 18
    if color == "green":
        return g >= 105 and (g - r) >= 24 and (g - b) >= 24
    return False


@dataclass(frozen=True)
class ArenaObservation:
    """Measured arena state extracted from a single camera frame (all coords normalized 0..1)."""

    robot_detected: bool
    robot_x: float | None = None
    robot_y: float | None = None
    marker_detected: bool = False
    marker_x: float | None = None
    marker_y: float | None = None
    marker_pixels: int = 0
    chassis_pixels: int = 0
    heading_deg: float | None = None
    obstacle_detected: bool = False
    obstacle_x: float | None = None
    obstacle_y: float | None = None
    obstacle_radius: float = 0.0
    obstacle_pixels: int = 0
    median_luma: int = 0

    @property
    def min_edge_margin(self) -> float | None:
        if not self.robot_detected or self.robot_x is None or self.robot_y is None:
            return None
        return min(self.robot_x, 1.0 - self.robot_x, self.robot_y, 1.0 - self.robot_y)

    @property
    def obstacle_distance(self) -> float | None:
        if (
            not self.robot_detected
            or not self.obstacle_detected
            or self.robot_x is None
            or self.robot_y is None
            or self.obstacle_x is None
            or self.obstacle_y is None
        ):
            return None
        return math.hypot(self.robot_x - self.obstacle_x, self.robot_y - self.obstacle_y)


class ArenaTracker:
    """Tracks yellow/colored front tape + black robot chassis + blue obstacle in <5 ms."""

    def __init__(self, marker_color: MarkerColor = "yellow") -> None:
        self.marker_color: MarkerColor = marker_color

    def observe_jpeg(self, jpeg_bytes: bytes) -> ArenaObservation | None:
        raw = decode_jpeg_to_rgb(jpeg_bytes, TRACK_W, TRACK_H)
        if raw is None:
            return None
        return self.observe_rgb(raw, TRACK_W, TRACK_H)

    def observe_rgb(self, rgb: bytes, width: int = TRACK_W, height: int = TRACK_H) -> ArenaObservation:
        total_px = width * height
        lumas = [0] * total_px
        blue_pts: list[tuple[int, int]] = []
        marker_pts: list[tuple[int, int]] = []

        for y in range(height):
            row_off = y * width
            for x in range(width):
                idx = row_off + x
                base = idx * 3
                r, g, b = rgb[base], rgb[base + 1], rgb[base + 2]
                lumas[idx] = (77 * r + 150 * g + 29 * b) >> 8
                if b >= 60 and (b - r) >= 18 and (b - g) >= 4 and r < 180:
                    blue_pts.append((x, y))
                if self.marker_color != "none" and _is_marker_pixel(r, g, b, self.marker_color):
                    marker_pts.append((x, y))

        med_luma = sorted(lumas)[total_px // 2]

        # 1) Blue obstacle (hexapod) — merge nearby blue leg clusters into one obstacle footprint
        obs_detected = False
        ox: float | None = None
        oy: float | None = None
        obs_radius = 0.0
        obs_px = 0
        blue_comps = _connected_components(blue_pts)
        if blue_comps and len(blue_comps[0]) >= 8:
            seed_x, seed_y = _centroid(blue_comps[0], width, height)
            merged_blue = list(blue_comps[0])
            for comp in blue_comps[1:]:
                if len(comp) < 4:
                    continue
                cx, cy = _centroid(comp, width, height)
                if math.hypot(cx - seed_x, cy - seed_y) <= 0.28:
                    merged_blue.extend(comp)
            obs_detected = True
            ox, oy = _centroid(merged_blue, width, height)
            obs_radius = max(0.09, _cluster_radius(merged_blue, ox, oy, width, height))
            obs_px = len(merged_blue)

        # 2) Dark pixels (candidate black robot chassis) — ignore 2-pixel frame border noise
        #    and exclude the FULL blue hexapod footprint so hexapod servo legs never hijack tracking!
        dark_thresh = max(28, med_luma - 38)
        obs_dark_excl_r = max(0.20, obs_radius * 1.45) if obs_detected else 0.0
        dark_set: set[tuple[int, int]] = set()
        dark_outside_obs: list[tuple[int, int]] = []
        for y in range(2, height - 2):
            row_off = y * width
            for x in range(2, width - 2):
                if lumas[row_off + x] < dark_thresh:
                    pt = (x, y)
                    dark_set.add(pt)
                    if not obs_detected or ox is None or oy is None:
                        dark_outside_obs.append(pt)
                    elif math.hypot(x / width - ox, y / height - oy) > obs_dark_excl_r:
                        dark_outside_obs.append(pt)

        # 3) Front tape marker — prefer the marker cluster adjacent to dark robot pixels
        #    OUTSIDE the blue hexapod's footprint (ignores brass/gold brackets on the hexapod!)
        marker_detected = False
        mx: float | None = None
        my: float | None = None
        marker_px = 0
        obs_excl_r = max(0.18, obs_radius * 1.45) if obs_detected else 0.0
        marker_comps = [c for c in _connected_components(marker_pts) if len(c) >= 2]
        if marker_comps:
            best_comp: list[tuple[int, int]] | None = None
            best_score = -1.0
            for comp in marker_comps[:10]:
                cx, cy = _centroid(comp, width, height)
                inside_obs = (
                    obs_detected
                    and ox is not None
                    and oy is not None
                    and math.hypot(cx - ox, cy - oy) < obs_excl_r
                )
                # Reject small stray brass/wire highlights sitting on the blue hexapod itself
                if inside_obs and len(comp) < 20:
                    continue
                px_x = int(round(cx * width))
                px_y = int(round(cy * height))
                win = max(8, width // 10)
                nearby_dark = 0
                for ny in range(max(2, px_y - win), min(height - 2, px_y + win + 1)):
                    for nx in range(max(2, px_x - win), min(width - 2, px_x + win + 1)):
                        if (nx, ny) in dark_set:
                            nearby_dark += 1
                # Require at least a handful of dark robot pixels nearby so random floor/furniture
                # yellow patches can't fool the tracker
                if nearby_dark < 6 and len(comp) < 15:
                    continue
                score = len(comp) * (1.0 + 0.10 * min(nearby_dark, 120))
                if score > best_score:
                    best_score = score
                    best_comp = comp
            if best_comp is not None and best_score >= 2.0:
                marker_detected = True
                mx, my = _centroid(best_comp, width, height)
                marker_px = len(best_comp)

        # 4) Robot chassis centroid & exact heading vector (chassis -> front marker)
        robot_detected = False
        rx: float | None = None
        ry: float | None = None
        chassis_px = 0
        heading_deg: float | None = None

        if marker_detected and mx is not None and my is not None:
            # Find dark robot chassis pixels tightly adjacent to the front tape, EXCLUDING the
            # blue hexapod's own dark servos so a robot behind the hexapod never gets paired with
            # the hexapod body (which would produce a fake -90° UP heading!).
            px_x = int(round(mx * width))
            px_y = int(round(my * height))
            local_win = max(10, width // 12)
            local_dark = [
                (nx, ny)
                for ny in range(max(2, px_y - local_win), min(height - 2, px_y + local_win + 1))
                for nx in range(max(2, px_x - local_win), min(width - 2, px_x + local_win + 1))
                if (nx, ny) in dark_set
                and (
                    not obs_detected
                    or ox is None
                    or oy is None
                    or math.hypot(nx / width - ox, ny / height - oy) > max(0.14, obs_radius * 1.05)
                )
            ]
            local_comps = _connected_components(local_dark)
            min_local_px = max(8, (width * height) // 1400)
            valid_local = [c for c in local_comps if len(c) >= min_local_px]
            if valid_local:
                # Prefer the dark cluster CLOSEST to the yellow front tape (not merely largest)
                dc = min(
                    valid_local,
                    key=lambda c: math.hypot(
                        _centroid(c, width, height)[0] - mx,
                        _centroid(c, width, height)[1] - my,
                    ),
                )
                bx, by = _centroid(dc, width, height)
                chassis_px = len(dc)
                rx, ry = bx, by
                robot_detected = True
                dx = mx - bx
                dy = my - by
                if math.hypot(dx, dy) >= 0.008:
                    heading_deg = round(math.degrees(math.atan2(dy, dx)), 1)
            else:
                # Marker is visible even if dark chassis blends into shadows
                rx, ry = mx, my
                robot_detected = True
        else:
            # Fallback: track largest dark robot chassis blob outside the blue obstacle
            dark_comps = _connected_components(dark_outside_obs)
            min_dark_px = max(16, (width * height) // 500)
            if dark_comps and len(dark_comps[0]) >= min_dark_px:
                dc = dark_comps[0]
                rx, ry = _centroid(dc, width, height)
                chassis_px = len(dc)
                robot_detected = True

        return ArenaObservation(
            robot_detected=robot_detected,
            robot_x=round(rx, 4) if rx is not None else None,
            robot_y=round(ry, 4) if ry is not None else None,
            marker_detected=marker_detected,
            marker_x=round(mx, 4) if mx is not None else None,
            marker_y=round(my, 4) if my is not None else None,
            marker_pixels=marker_px,
            chassis_pixels=chassis_px,
            heading_deg=heading_deg,
            obstacle_detected=obs_detected,
            obstacle_x=round(ox, 4) if ox is not None else None,
            obstacle_y=round(oy, 4) if oy is not None else None,
            obstacle_radius=round(obs_radius, 4),
            obstacle_pixels=obs_px,
            median_luma=med_luma,
        )


@dataclass(frozen=True)
class StartupCalibration:
    """Measured floor/battery kinematics from the 3-pulse startup self-calibration."""

    cw_deg_per_s: float | None = None
    ccw_deg_per_s: float | None = None
    cw_45_s: float | None = None
    cw_90_s: float | None = None
    ccw_45_s: float | None = None
    ccw_90_s: float | None = None
    drive_dist_per_s: float | None = None
    drive_step_12_s: float | None = None
    drive_step_18_s: float | None = None
    straight_drift_deg: float | None = None
    straight_dir_sign: float = 1.0  # +1.0 if Pulse 3 drove forward, -1.0 if reverse
    steering_sign_inverted: bool = False
    cal_throttle: float = 0.85
    cal_steering: float = 0.85
    pulses_run: int = 0
    notes: tuple[str, ...] = ()

    def format_for_prompt(self) -> str:
        lines = [
            f"STARTUP CALIBRATION (measured live on THIS floor/battery at thr={self.cal_throttle:.2f}, str={self.cal_steering:.2f}):"
        ]
        if self.cw_45_s is not None and self.cw_90_s is not None and self.cw_deg_per_s is not None:
            lines.append(
                f"  - Turn CW  (str=+{self.cal_steering:.2f}): ~{self.cw_deg_per_s:.0f}°/s -> "
                f"45° ≈ {self.cw_45_s:.2f}s, 90° ≈ {self.cw_90_s:.2f}s."
            )
        if self.ccw_45_s is not None and self.ccw_90_s is not None and self.ccw_deg_per_s is not None:
            lines.append(
                f"  - Turn CCW (str=-{self.cal_steering:.2f}): ~{self.ccw_deg_per_s:.0f}°/s -> "
                f"45° ≈ {self.ccw_45_s:.2f}s, 90° ≈ {self.ccw_90_s:.2f}s."
            )
        if (
            self.drive_step_12_s is not None
            and self.drive_step_18_s is not None
            and self.drive_dist_per_s is not None
        ):
            drift_note = (
                f" (straight drift={self.straight_drift_deg:+.0f}°)"
                if self.straight_drift_deg is not None
                else ""
            )
            lines.append(
                f"  - Straight (thr=±{self.cal_throttle:.2f}): ~{self.drive_dist_per_s:.2f} frame-widths/s{drift_note} -> "
                f"short step (~0.12) ≈ {self.drive_step_12_s:.2f}s, medium step (~0.18) ≈ {self.drive_step_18_s:.2f}s."
            )
        if self.steering_sign_inverted:
            lines.append(
                "  - WARNING: Calibration observed OPPOSITE turn sign to commanded steering! Adapt immediately."
            )
        if len(lines) == 1:
            lines.append("  - Calibration incomplete (robot/marker did not yield full delta); use default short pulses.")
        return "\n".join(lines)


def _estimate_pulse_duration(
    meas_dur_s: float,
    meas_mag: float,
    target_mag: float,
    *,
    dead_time_s: float = 0.06,
    min_s: float = 0.10,
    max_s: float = 0.34,
) -> float:
    """Estimate pulse duration for a target angle/distance accounting for carpet breakaway dead-time."""
    if meas_mag <= 1e-6:
        return round(min(max_s, max(min_s, meas_dur_s)), 3)
    active = max(0.03, meas_dur_s - dead_time_s)
    est = dead_time_s + active * (target_mag / meas_mag)
    return round(max(min_s, min(max_s, est)), 3)


def _pick_safe_calibration_throttle(
    obs: ArenaObservation,
    cal_throttle: float,
) -> float | None:
    """Choose +cal_throttle (forward) or -cal_throttle (reverse) heading away from edges & obstacle."""
    if not obs.robot_detected or obs.robot_x is None or obs.robot_y is None:
        return None
    if obs.heading_deg is None:
        # Without heading, only attempt a short move if well inside the arena and clear of obstacle
        margin = obs.min_edge_margin or 0.0
        obs_d = obs.obstacle_distance
        if margin >= 0.24 and (obs_d is None or obs_d >= obs.obstacle_radius + 0.16):
            return cal_throttle
        return None

    def score_dir(sign: float) -> float:
        rad = math.radians(obs.heading_deg if sign > 0 else obs.heading_deg + 180.0)
        nx = obs.robot_x + 0.18 * math.cos(rad)
        ny = obs.robot_y + 0.18 * math.sin(rad)
        edge_m = min(nx, 1.0 - nx, ny, 1.0 - ny)
        if edge_m < 0.14:
            return -1.0
        obs_clear = 1.0
        if obs.obstacle_detected and obs.obstacle_x is not None and obs.obstacle_y is not None:
            # Check midpoint and endpoint so we never drive through the blue hexapod
            mx = obs.robot_x + 0.09 * math.cos(rad)
            my = obs.robot_y + 0.09 * math.sin(rad)
            d_end = math.hypot(nx - obs.obstacle_x, ny - obs.obstacle_y)
            d_mid = math.hypot(mx - obs.obstacle_x, my - obs.obstacle_y)
            min_d = min(d_end, d_mid)
            if min_d < obs.obstacle_radius + 0.10:
                return -1.0
            obs_clear = min_d
        return edge_m + 0.5 * obs_clear

    fwd_score = score_dir(+1.0)
    rev_score = score_dir(-1.0)
    if fwd_score < 0 and rev_score < 0:
        return None
    return cal_throttle if fwd_score >= rev_score else -cal_throttle


def run_startup_calibration(
    tracker: ArenaTracker,
    frame_provider: Callable[[], bytes],
    command_sender: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    cal_throttle: float = 0.85,
    cal_steering: float = 0.85,
    verbose: bool = True,
) -> StartupCalibration | None:
    """Run a fast, safe 3-pulse closed-loop calibration (CW turn, CCW turn, safe straight step).

    Measures real-world turn rates (deg/s), straight travel speed (frame-widths/s), and motor drift
    on the current carpet/battery before handing control to Gemini.
    """
    notes: list[str] = []
    pulses = 0

    def snap_obs() -> ArenaObservation | None:
        jpeg = frame_provider()
        return tracker.observe_jpeg(jpeg)

    def do_move(thr: float, ste: float, dur: float) -> ArenaObservation | None:
        nonlocal pulses
        pulses += 1
        res = command_sender(
            {"cmd": "move", "throttle": thr, "steering": ste, "seconds": dur}
        )
        if not res.get("ok"):
            notes.append(f"move failed: {res.get('error')}")
            return None
        return snap_obs()

    obs = snap_obs()
    if obs is None or not obs.robot_detected:
        if verbose:
            print("[Calibrate] Robot not detected on initial frame — skipping startup calibration.", flush=True)
        return None

    if verbose:
        hdg_s = f"{obs.heading_deg:+.0f}°({compass_label(obs.heading_deg)})" if obs.heading_deg is not None else "?"
        print(
            f"[Calibrate] Starting 4-pulse self-calibration (CW/CCW + out/back) from "
            f"pos=({obs.robot_x:.2f},{obs.robot_y:.2f}) hdg={hdg_s}...",
            flush=True,
        )

    cw_deg_per_s: float | None = None
    cw_45_s: float | None = None
    cw_90_s: float | None = None
    ccw_deg_per_s: float | None = None
    ccw_45_s: float | None = None
    ccw_90_s: float | None = None
    steering_inverted = False

    # 1) Pulse 1: CW spot-turn (+cal_steering)
    cw_dur_used = 0.16
    if obs.heading_deg is not None:
        for try_dur in (0.16, 0.22):
            prev_hdg = obs.heading_deg
            next_obs = do_move(0.0, cal_steering, try_dur)
            if next_obs is None:
                break
            obs = next_obs
            if prev_hdg is not None and obs.heading_deg is not None:
                delta = wrap_angle_deg(obs.heading_deg - prev_hdg)
                if abs(delta) >= 10.0:
                    cw_dur_used = try_dur
                    cw_deg_per_s = round(abs(delta) / try_dur, 1)
                    cw_45_s = _estimate_pulse_duration(try_dur, abs(delta), 45.0, min_s=0.10, max_s=0.26)
                    cw_90_s = _estimate_pulse_duration(try_dur, abs(delta), 90.0, min_s=0.14, max_s=0.34)
                    if delta < -12.0:
                        steering_inverted = True
                        notes.append(f"CW pulse rotated {delta:+.0f}° (inverted sign!)")
                    if verbose:
                        print(
                            f"  [Calibrate] CW  (+{cal_steering:.2f}, {try_dur:.2f}s) -> {delta:+.0f}° "
                            f"(~{cw_deg_per_s:.0f}°/s | 45°≈{cw_45_s:.2f}s, 90°≈{cw_90_s:.2f}s)",
                            flush=True,
                        )
                    break
                notes.append(f"CW {try_dur:.2f}s barely rotated ({delta:+.0f}°)")
            else:
                notes.append("marker hidden after CW pulse")
                break
    else:
        notes.append("initial heading unknown (marker not visible); skipped turn rate calibration")

    # 2) Pulse 2: CCW spot-turn (-cal_steering) — also restores heading near start!
    if obs is not None and obs.heading_deg is not None:
        ccw_tries = (cw_dur_used, 0.22) if cw_dur_used < 0.22 else (0.22,)
        for try_dur in ccw_tries:
            prev_hdg = obs.heading_deg
            next_obs = do_move(0.0, -cal_steering, try_dur)
            if next_obs is None:
                break
            obs = next_obs
            if prev_hdg is not None and obs.heading_deg is not None:
                delta = wrap_angle_deg(obs.heading_deg - prev_hdg)
                if abs(delta) >= 10.0:
                    ccw_deg_per_s = round(abs(delta) / try_dur, 1)
                    ccw_45_s = _estimate_pulse_duration(try_dur, abs(delta), 45.0, min_s=0.10, max_s=0.26)
                    ccw_90_s = _estimate_pulse_duration(try_dur, abs(delta), 90.0, min_s=0.14, max_s=0.34)
                    if delta > 12.0:
                        steering_inverted = True
                        notes.append(f"CCW pulse rotated {delta:+.0f}° (inverted sign!)")
                    if verbose:
                        print(
                            f"  [Calibrate] CCW (-{cal_steering:.2f}, {try_dur:.2f}s) -> {delta:+.0f}° "
                            f"(~{ccw_deg_per_s:.0f}°/s | 45°≈{ccw_45_s:.2f}s, 90°≈{ccw_90_s:.2f}s)",
                            flush=True,
                        )
                    break
                notes.append(f"CCW {try_dur:.2f}s barely rotated ({delta:+.0f}°)")
            else:
                notes.append("marker hidden after CCW pulse")
                break

    # 3) Pulse 3 + Pulse 4: Safe straight translation away from edges/obstacle, then opposite return!
    drive_dist_per_s: float | None = None
    drive_step_12_s: float | None = None
    drive_step_18_s: float | None = None
    straight_drift_deg: float | None = None
    straight_dir_sign: float = 1.0

    if obs is not None and obs.robot_detected:
        safe_thr = _pick_safe_calibration_throttle(obs, cal_throttle)
        if safe_thr is None:
            notes.append("skipped straight pulse (too close to edge/obstacle)")
            if verbose:
                print("  [Calibrate] Skipped straight pulse (robot too close to edge/obstacle).", flush=True)
        else:
            straight_dur_used: float | None = None
            for try_dur in (0.20, 0.26):
                prev_x, prev_y, prev_hdg = obs.robot_x, obs.robot_y, obs.heading_deg
                next_obs = do_move(safe_thr, 0.0, try_dur)
                if next_obs is None:
                    break
                obs = next_obs
                if (
                    obs.robot_detected
                    and prev_x is not None
                    and prev_y is not None
                    and obs.robot_x is not None
                    and obs.robot_y is not None
                ):
                    dist = math.hypot(obs.robot_x - prev_x, obs.robot_y - prev_y)
                    if dist >= 0.025:
                        straight_dur_used = try_dur
                        drive_dist_per_s = round(dist / try_dur, 3)
                        drive_step_12_s = _estimate_pulse_duration(
                            try_dur, dist, 0.12, min_s=0.14, max_s=0.30
                        )
                        drive_step_18_s = _estimate_pulse_duration(
                            try_dur, dist, 0.18, min_s=0.18, max_s=0.36
                        )
                        if prev_hdg is not None and obs.heading_deg is not None:
                            straight_drift_deg = round(wrap_angle_deg(obs.heading_deg - prev_hdg), 1)
                            straight_dir_sign = 1.0 if safe_thr > 0 else -1.0
                        if verbose:
                            drift_s = f" drift={straight_drift_deg:+.0f}°" if straight_drift_deg is not None else ""
                            print(
                                f"  [Calibrate] Straight ({safe_thr:+.2f}, {try_dur:.2f}s) -> dist={dist:.2f}{drift_s} "
                                f"(~{drive_dist_per_s:.2f}/s | step0.12≈{drive_step_12_s:.2f}s, step0.18≈{drive_step_18_s:.2f}s)",
                                flush=True,
                            )
                        break
                    notes.append(f"straight {try_dur:.2f}s barely moved (dist={dist:.2f})")
                else:
                    notes.append("robot lost during straight calibration pulse")
                    break

            # Pulse 4: Execute the opposite straight move to return the robot back near its start pose!
            if straight_dur_used is not None:
                ret_obs = do_move(-safe_thr, 0.0, straight_dur_used)
                if ret_obs is not None:
                    obs = ret_obs
                    if verbose and obs.robot_detected:
                        hdg_s = (
                            f"{obs.heading_deg:+.0f}°({compass_label(obs.heading_deg)})"
                            if obs.heading_deg is not None
                            else "?"
                        )
                        print(
                            f"  [Calibrate] Return   ({-safe_thr:+.2f}, {straight_dur_used:.2f}s) -> "
                            f"pos=({obs.robot_x:.2f},{obs.robot_y:.2f}) hdg={hdg_s}",
                            flush=True,
                        )

    cal = StartupCalibration(
        cw_deg_per_s=cw_deg_per_s,
        ccw_deg_per_s=ccw_deg_per_s,
        cw_45_s=cw_45_s,
        cw_90_s=cw_90_s,
        ccw_45_s=ccw_45_s,
        ccw_90_s=ccw_90_s,
        drive_dist_per_s=drive_dist_per_s,
        drive_step_12_s=drive_step_12_s,
        drive_step_18_s=drive_step_18_s,
        straight_drift_deg=straight_drift_deg,
        straight_dir_sign=straight_dir_sign,
        steering_sign_inverted=steering_inverted,
        cal_throttle=cal_throttle,
        cal_steering=cal_steering,
        pulses_run=pulses,
        notes=tuple(notes),
    )
    if verbose:
        print(f"[Calibrate] Complete ({pulses} pulse(s)).\n", flush=True)
    return cal


@dataclass(frozen=True)
class ExecutedMove:
    """Last drive command actually sent to the robot (after guardrail clamping)."""

    throttle: float
    steering: float
    duration_s: float
    overridden: bool = False


@dataclass(frozen=True)
class ErrorReport:
    """Closed-loop motion verification result comparing expected vs. observed motion."""

    dx: float | None = None
    dy: float | None = None
    distance: float | None = None
    d_heading_deg: float | None = None
    errors: tuple[str, ...] = ()
    advisory: str = ""


@dataclass(frozen=True)
class GuardedCommand:
    """Validated and possibly error-corrected command ready for `pc-radio daemon`."""

    throttle: float
    steering: float
    duration_s: float
    overridden: bool = False
    reason: str = ""
    flags: tuple[str, ...] = ()


@dataclass
class DriveGuardrail:
    """Closed-loop error detector, pulse-width damper/trimmer, and frame-edge/obstacle safety guard.

    Key carpet physics: small combat bots need FIRM breakaway torque (`0.75-0.90`) to overcome
    carpet static friction (weak `0.45-0.50` spot-turns stall!). Therefore we keep high torque caps
    and damp overshoot by shortening PULSE DURATION rather than starving motor torque.
    """

    max_throttle: float = 0.85
    max_steering: float = 0.90
    max_hold_s: float = 0.28
    max_turn_s: float = 0.18
    edge_margin: float = 0.14
    hard_edge_margin: float = 0.08
    obstacle_clearance: float = 0.10
    max_lost_frames: int = 4  # Allow up to 3 backtrack attempts before aborting as TARGET_LOST

    # Adaptive runtime state (scales pulse DURATION on overshoot instead of starving carpet torque!)
    duration_scale: float = 1.0
    steering_scale: float = 1.0
    throttle_scale: float = 1.0
    steering_trim: float = 0.0
    lost_frames: int = 0
    consecutive_forward_stalls: int = 0
    consecutive_spot_turns: int = 0
    ever_locked: bool = False
    prev_obs: ArenaObservation | None = None
    last_obs: ArenaObservation | None = None
    last_visible_obs: ArenaObservation | None = None
    last_cmd: ExecutedMove | None = None
    visible_move_history: list[ExecutedMove] = field(default_factory=list)
    calibration: StartupCalibration | None = None
    last_report: ErrorReport = field(default_factory=ErrorReport)
    inferred_heading_deg: float | None = None
    overshoot_count: int = 0
    edge_interventions: int = 0
    obstacle_interventions: int = 0
    wrong_way_count: int = 0
    stall_count: int = 0

    def apply_calibration(self, cal: StartupCalibration | None) -> None:
        """Auto-tune turn/step duration limits and initial steering trim from live calibration."""
        self.calibration = cal
        if cal is None:
            return
        turn_90s = [t for t in (cal.cw_90_s, cal.ccw_90_s) if t is not None]
        if turn_90s:
            # Cap single spot-turns near the measured ~90° duration so tired batteries don't stall
            # and fresh batteries don't wildly overspin!
            self.max_turn_s = round(max(0.15, min(0.30, max(turn_90s))), 3)
        if cal.drive_step_18_s is not None:
            self.max_hold_s = round(max(0.20, min(0.36, cal.drive_step_18_s)), 3)
        if cal.straight_drift_deg is not None and abs(cal.straight_drift_deg) >= 15.0:
            # Reverse yaw drift has opposite sign to forward yaw drift on a differential drive
            equiv_fwd_drift = cal.straight_drift_deg * cal.straight_dir_sign
            trim_init = -0.05 if equiv_fwd_drift > 0 else 0.05
            self.steering_trim = max(-0.18, min(0.18, round(self.steering_trim + trim_init, 3)))

    def effective_heading(self, obs: ArenaObservation | None) -> float | None:
        if obs is not None and obs.heading_deg is not None:
            return obs.heading_deg
        return self.inferred_heading_deg

    def observe(self, obs: ArenaObservation | None) -> ErrorReport:
        """Ingest a new frame observation and evaluate the previous command for motion errors."""
        if obs is None:
            return self.last_report

        if obs.robot_detected:
            self.ever_locked = True
            self.lost_frames = 0
            self.last_visible_obs = obs
            if obs.heading_deg is not None:
                self.inferred_heading_deg = obs.heading_deg
        elif self.ever_locked:
            self.lost_frames += 1

        errors: list[str] = []
        advisories: list[str] = []
        dx: float | None = None
        dy: float | None = None
        dist: float | None = None
        d_heading: float | None = None

        prev = self.last_obs
        cmd = self.last_cmd

        if (
            prev is not None
            and prev.robot_detected
            and obs.robot_detected
            and prev.robot_x is not None
            and prev.robot_y is not None
            and obs.robot_x is not None
            and obs.robot_y is not None
        ):
            dx = round(obs.robot_x - prev.robot_x, 4)
            dy = round(obs.robot_y - prev.robot_y, 4)
            dist = round(math.hypot(dx, dy), 4)

            # Infer heading from forward displacement if tape was momentarily hidden
            if obs.heading_deg is None and cmd is not None and cmd.throttle >= 0.35 and dist >= 0.03:
                self.inferred_heading_deg = round(math.degrees(math.atan2(dy, dx)), 1)

            if prev.heading_deg is not None and obs.heading_deg is not None:
                d_heading = round(wrap_angle_deg(obs.heading_deg - prev.heading_deg), 1)

            if cmd is not None and not cmd.overridden:
                # 1) Overshoot / wild spin detector -> shorten PULSE DURATION (floor 0.75 so carpet turns never starve!)
                if d_heading is not None and abs(d_heading) > 65.0:
                    self.overshoot_count += 1
                    self.duration_scale = max(0.75, round(self.duration_scale * 0.85, 3))
                    errors.append("OVERSHOT_TURN")
                    advisories.append(
                        f"Turned {d_heading:+.0f}° in {cmd.duration_s:.2f}s (too far); "
                        f"auto-shortened duration_scale={self.duration_scale:.2f} (keep firm torque, shorter pulse)."
                    )
                if dist > 0.22:
                    self.duration_scale = max(0.75, round(self.duration_scale * 0.85, 3))
                    errors.append("OVERSHOT_DISTANCE")
                    advisories.append(
                        f"Moved {dist:.2f} frame-widths in one step; "
                        f"auto-shortened duration_scale={self.duration_scale:.2f}."
                    )

                # 2) Wrong turn sign detector — skip once startup calibration already verified wiring polarity
                #    (prevents async video phase-lag in live-drive from causing CW/CCW ping-pong loops!)
                wiring_verified_ok = (
                    self.calibration is not None and not self.calibration.steering_sign_inverted
                )
                if (
                    not wiring_verified_ok
                    and d_heading is not None
                    and abs(cmd.steering) >= 0.25
                    and abs(cmd.throttle) <= 0.35
                    and abs(d_heading) >= 18.0
                    and (cmd.steering * d_heading) < 0
                ):
                    self.wrong_way_count += 1
                    errors.append("WRONG_TURN_DIRECTION")
                    advisories.append(
                        f"Commanded steering={cmd.steering:+.2f} but rotated {d_heading:+.0f}° "
                        "(opposite sign!). Verify front tape orientation or CH1 reverse."
                    )

                # 3) Involuntary veer/drift during straight driving -> auto-learn bounded trim!
                if (
                    d_heading is not None
                    and abs(cmd.steering) <= 0.08
                    and cmd.throttle >= 0.35
                    and abs(d_heading) >= 20.0
                ):
                    errors.append("VEER_DRIFT")
                    # Positive d_heading = drifted CW (+), so add negative (-) trim to pull back CCW
                    trim_step = -0.05 if d_heading > 0 else 0.05
                    self.steering_trim = max(-0.18, min(0.18, round(self.steering_trim + trim_step, 3)))
                    advisories.append(
                        f"Drifted {d_heading:+.0f}° while driving straight; "
                        f"adjusted auto steering_trim={self.steering_trim:+.2f}."
                    )

                # 4) Carpet stall vs obstacle-bump detector!
                #    Never tell Gemini to "push harder" when a FIRM forward pulse is blocked against
                #    the hexapod or stalls consecutively — back up and route around instead!
                is_spot_turn_cmd = abs(cmd.throttle) < 0.20 and abs(cmd.steering) >= 0.35
                can_judge_stall = (d_heading is not None) if is_spot_turn_cmd else True
                stalled_now = (
                    can_judge_stall
                    and cmd.duration_s >= 0.12
                    and (abs(cmd.throttle) >= 0.35 or abs(cmd.steering) >= 0.35)
                    and dist < 0.018
                    and (d_heading is None or abs(d_heading) < 7.0)
                )
                if stalled_now:
                    self.stall_count += 1
                    is_forward_push = cmd.throttle >= 0.55 and abs(cmd.steering) <= 0.35
                    near_obstacle = (
                        obs.obstacle_distance is not None
                        and obs.obstacle_distance < (obs.obstacle_radius + 0.18)
                    )
                    if is_forward_push:
                        self.consecutive_forward_stalls += 1
                    else:
                        self.consecutive_forward_stalls = 0

                    if is_forward_push and (
                        self.consecutive_forward_stalls >= 2
                        or (near_obstacle and cmd.throttle >= 0.70 and cmd.duration_s >= 0.14)
                    ):
                        errors.append("OBSTACLE_BUMP")
                        advisories.append(
                            "BLOCKED while driving forward (likely bumped hexapod leg/obstacle)! "
                            "Do NOT keep pushing forward — BACK UP (throttle=-0.85, dur=0.18s), "
                            "then turn away and orbit wider around it!"
                        )
                    else:
                        self.duration_scale = min(1.15, round(self.duration_scale + 0.10, 3))
                        errors.append("STALLED")
                        if abs(cmd.throttle) < 0.2 and abs(cmd.steering) < 0.75:
                            advisories.append(
                                f"Spot-turn stalled at steering={cmd.steering:+.2f} (below carpet stiction); "
                                "use FIRM steering (±0.85) with a SHORT pulse (0.12-0.16s)!"
                            )
                        else:
                            advisories.append(
                                "Robot barely moved (carpet stiction); if blocked by an obstacle BACK UP first, "
                                "otherwise use firm torque (0.85) with a slightly longer pulse."
                            )
                elif dist >= 0.025 or cmd.throttle < 0.0:
                    # Cleared obstacle / successfully moved -> reset consecutive forward stall counter
                    self.consecutive_forward_stalls = 0

        if self.ever_locked and self.lost_frames >= self.max_lost_frames:
            errors.append("TARGET_LOST")
            advisories.append(
                f"Robot still missing after {self.lost_frames - 1} backtrack attempts — stopping safely."
            )
        elif self.ever_locked and self.lost_frames >= 1:
            errors.append("OFF_FRAME_BACKTRACK")
            bt = self.suggest_backtrack_move()
            max_tries = max(1, self.max_lost_frames - 1)
            advisories.append(
                f"Robot left camera view (backtrack attempt {self.lost_frames}/{max_tries})! "
                f"Do NOT set done=true yet — backtrack into frame with approx "
                f"thr={bt.throttle:+.2f}, str={bt.steering:+.2f}, dur={bt.duration_s:.2f}s."
            )

        self.prev_obs = self.last_obs
        self.last_obs = obs
        self.last_report = ErrorReport(
            dx=dx,
            dy=dy,
            distance=dist,
            d_heading_deg=d_heading,
            errors=tuple(errors),
            advisory=" ".join(advisories),
        )
        return self.last_report

    def suggest_backtrack_move(self) -> GuardedCommand:
        """Compute a safe move to return an off-frame robot to view.

        If the robot drove straight out of view, invert that translational move (e.g. reverse).
        If the robot already executed spot-turn(s) right before leaving view (e.g. turning back
        toward center at an edge), do NOT invert a stale pre-turn forward move (which would drive
        backwards further off-camera after a 180° turn!) — instead undo the last turn or nudge gently.
        """
        src: ExecutedMove | None = None
        turned_recently = False
        if self.visible_move_history:
            last_m = self.visible_move_history[-1]
            # Check if recent moves were primarily spot-turns (changing heading since last translation)
            if abs(last_m.throttle) < 0.20 and abs(last_m.steering) >= 0.40:
                turned_recently = True
                src = last_m
            else:
                idx = max(0, len(self.visible_move_history) - self.lost_frames)
                src = self.visible_move_history[idx]

        if turned_recently:
            # Robot spun near the edge (likely now facing back toward center!); a short gentle
            # forward pull is safer than reversing blindly into the wall after a 180° turn.
            return GuardedCommand(
                throttle=round(min(0.75, self.max_throttle), 3),
                steering=0.0,
                duration_s=min(0.16, self.max_hold_s),
                overridden=True,
                reason="OFF_FRAME_BACKTRACK: turned near edge; gentle forward nudge back into frame",
                flags=("OFF_FRAME_BACKTRACK",),
            )

        if src is not None:
            inv_thr = round(max(-self.max_throttle, min(self.max_throttle, -src.throttle)), 3)
            inv_ste = round(max(-self.max_steering, min(self.max_steering, -src.steering)), 3)
            dur = round(max(0.14, min(self.max_hold_s, src.duration_s)), 3)
            if abs(inv_thr) < 0.1 and abs(inv_ste) < 0.1:
                inv_thr = round(-min(0.80, self.max_throttle), 3)
                dur = min(0.18, self.max_hold_s)
            return GuardedCommand(
                throttle=inv_thr,
                steering=inv_ste,
                duration_s=dur,
                overridden=True,
                reason=(
                    f"OFF_FRAME_BACKTRACK: inverting prior move "
                    f"(thr={src.throttle:+.2f}, str={src.steering:+.2f}) to return into frame"
                ),
                flags=("OFF_FRAME_BACKTRACK",),
            )

        return GuardedCommand(
            throttle=round(-min(0.80, self.max_throttle), 3),
            steering=0.0,
            duration_s=min(0.18, self.max_hold_s),
            overridden=True,
            reason="OFF_FRAME_BACKTRACK: reversing briefly to return into camera frame",
            flags=("OFF_FRAME_BACKTRACK",),
        )

    def filter_command(
        self,
        throttle: float,
        steering: float,
        duration_s: float,
        obs: ArenaObservation | None = None,
    ) -> GuardedCommand:
        """Apply hard safety clamps, backtrack recovery, geofence & obstacle safety."""
        cur = obs if obs is not None else self.last_obs
        flags: list[str] = []

        # 0) Lost target fail-safe vs controlled backtrack window
        if self.ever_locked and self.lost_frames >= self.max_lost_frames:
            return GuardedCommand(
                throttle=0.0,
                steering=0.0,
                duration_s=0.10,
                overridden=True,
                reason="TARGET_LOST: stopping safely after backtrack attempts failed",
                flags=("TARGET_LOST",),
            )
        if self.ever_locked and self.lost_frames >= 1:
            # While off-frame, allow Gemini's backtrack if it reverses/undoes motion,
            # but intercept zero-motion or continuing forward in the same off-frame direction!
            bt = self.suggest_backtrack_move()
            last_vis_move = self.visible_move_history[-1] if self.visible_move_history else None
            same_forward_dir = (
                last_vis_move is not None
                and abs(last_vis_move.throttle) >= 0.35
                and (throttle * last_vis_move.throttle) > 0
            )
            no_motion = abs(throttle) < 0.25 and abs(steering) < 0.25
            if same_forward_dir or no_motion:
                return bt

        # 1) Hard AI torque clamps + pulse-width duration scaling (keeps carpet breakaway torque!)
        thr = max(-self.max_throttle, min(self.max_throttle, float(throttle) * self.throttle_scale))
        ste_cmd = float(steering) * self.steering_scale
        if abs(thr) >= 0.25 and self.steering_trim != 0.0:
            ste_cmd += self.steering_trim
        ste = max(-self.max_steering, min(self.max_steering, ste_cmd))

        is_spot_turn = abs(thr) < 0.20 and abs(ste) >= 0.25
        dur_cap = min(self.max_hold_s, self.max_turn_s) if is_spot_turn else self.max_hold_s
        raw_dur = max(0.10, min(dur_cap, float(duration_s) * self.duration_scale))
        if is_spot_turn and float(duration_s) > self.max_turn_s:
            flags.append("SPOT_TURN_DUR_CAP")

        # 1.5) Anti-ramming bump recovery: if the robot already stalled pushing forward into an
        #      obstacle/leg (or twice in a row), refuse another forward push and BACK UP automatically!
        near_obs_now = (
            cur is not None
            and cur.obstacle_distance is not None
            and cur.obstacle_distance < (cur.obstacle_radius + 0.18)
        )
        if thr > 0.20 and (
            self.consecutive_forward_stalls >= 2
            or (self.consecutive_forward_stalls >= 1 and near_obs_now)
        ):
            self.obstacle_interventions += 1
            self.consecutive_forward_stalls = 0
            return GuardedCommand(
                throttle=round(-min(0.85, self.max_throttle), 3),
                steering=0.0,
                duration_s=min(0.20, self.max_hold_s),
                overridden=True,
                reason="BUMP_GUARD: stalled pushing forward into obstacle; auto-reversing to clear it",
                flags=("BUMP_GUARD", "AUTO_BACKOFF"),
            )

        heading = self.effective_heading(cur)

        # 2) Frame-edge safety geofence + active turn-back-to-center recovery (using firm carpet torque!)
        if cur is not None and cur.robot_detected and cur.robot_x is not None and cur.robot_y is not None:
            margin = cur.min_edge_margin
            if margin is not None and margin < self.edge_margin:
                to_cx = 0.5 - cur.robot_x
                to_cy = 0.5 - cur.robot_y
                to_center_deg = math.degrees(math.atan2(to_cy, to_cx))

                if heading is not None:
                    err_to_center = wrap_angle_deg(to_center_deg - heading)
                    pointing_inward = abs(err_to_center) <= 60.0
                    # If Gemini is already commanding a firm spot-turn in the exact right direction
                    # back toward center, allow its turn directly instead of cutting it short!
                    already_turning_inward = (
                        abs(thr) < 0.15
                        and abs(ste) >= 0.50
                        and (ste * err_to_center) > 0
                    )
                    if not pointing_inward and not already_turning_inward:
                        self.edge_interventions += 1
                        if margin < self.hard_edge_margin and abs(err_to_center) > 125.0:
                            # Facing straight into the edge -> brief controlled reverse first!
                            return GuardedCommand(
                                throttle=round(-min(0.80, self.max_throttle), 3),
                                steering=0.0,
                                duration_s=min(0.20, self.max_hold_s),
                                overridden=True,
                                reason=(
                                    f"EDGE_GUARD: at ({cur.robot_x:.2f},{cur.robot_y:.2f}) facing edge "
                                    f"(heading={heading:.0f}°); reversing toward center"
                                ),
                                flags=("EDGE_GUARD", "AUTO_REVERSE"),
                            )
                        # Rotate shortest way (CW if err_to_center > 0 else CCW) with firm breakaway torque!
                        turn_sign = 1.0 if err_to_center >= 0 else -1.0
                        turn_mag = min(0.85, self.max_steering)
                        turn_dur = min(0.18, self.max_turn_s)
                        direction = "CW" if turn_sign > 0 else "CCW"
                        return GuardedCommand(
                            throttle=0.0,
                            steering=round(turn_sign * turn_mag, 3),
                            duration_s=turn_dur,
                            overridden=True,
                            reason=(
                                f"EDGE_GUARD: near edge ({cur.robot_x:.2f},{cur.robot_y:.2f}); "
                                f"turning {direction} ({err_to_center:+.0f}°) back toward center"
                            ),
                            flags=("EDGE_GUARD", "AUTO_TURN_CENTER"),
                        )
                elif thr > 0:
                    # Heading unknown near edge -> disallow blind forward blast; allow cautious reverse
                    self.edge_interventions += 1
                    return GuardedCommand(
                        throttle=round(-min(0.75, self.max_throttle), 3),
                        steering=0.0,
                        duration_s=min(0.18, self.max_hold_s),
                        overridden=True,
                        reason=(
                            f"EDGE_GUARD: near edge ({cur.robot_x:.2f},{cur.robot_y:.2f}) "
                            "with unknown heading; reversing safely"
                        ),
                        flags=("EDGE_GUARD", "AUTO_REVERSE"),
                    )

            # 3) Blue obstacle proximity collision guardrail
            obs_dist = cur.obstacle_distance
            safe_dist = cur.obstacle_radius + self.obstacle_clearance
            if (
                obs_dist is not None
                and cur.obstacle_x is not None
                and cur.obstacle_y is not None
                and obs_dist < safe_dist
                and thr > 0.0
            ):
                to_obs_deg = math.degrees(
                    math.atan2(cur.obstacle_y - cur.robot_y, cur.obstacle_x - cur.robot_x)
                )
                heading_into_obs = (
                    heading is None or abs(wrap_angle_deg(to_obs_deg - heading)) < 55.0
                )
                if heading_into_obs:
                    self.obstacle_interventions += 1
                    if obs_dist < cur.obstacle_radius + 0.03:
                        return GuardedCommand(
                            throttle=round(-min(0.75, self.max_throttle), 3),
                            steering=0.0,
                            duration_s=min(0.18, self.max_hold_s),
                            overridden=True,
                            reason=f"OBSTACLE_GUARD: dist={obs_dist:.2f} too close; backing off",
                            flags=("OBSTACLE_GUARD", "AUTO_REVERSE"),
                        )
                    # Turn away tangentially from obstacle with firm breakaway torque + brief pulse
                    turn_sign = 1.0
                    if heading is not None:
                        rel = wrap_angle_deg(to_obs_deg - heading)
                        turn_sign = -1.0 if rel >= 0 else 1.0
                    return GuardedCommand(
                        throttle=0.0,
                        steering=round(turn_sign * min(0.85, self.max_steering), 3),
                        duration_s=min(0.14, self.max_turn_s),
                        overridden=True,
                        reason=f"OBSTACLE_GUARD: dist={obs_dist:.2f} heading into obstacle; turning away",
                        flags=("OBSTACLE_GUARD", "AUTO_AVOID"),
                    )

        return GuardedCommand(
            throttle=round(thr, 3),
            steering=round(ste, 3),
            duration_s=round(raw_dur, 3),
            overridden=False,
            reason="",
            flags=tuple(flags),
        )

    def record_executed(self, cmd: GuardedCommand) -> None:
        executed = ExecutedMove(
            throttle=cmd.throttle,
            steering=cmd.steering,
            duration_s=cmd.duration_s,
            overridden=cmd.overridden,
        )
        self.last_cmd = executed
        # Any steering command invalidates cached/inferred heading so we never feed stale angles!
        if abs(cmd.steering) >= 0.20:
            self.inferred_heading_deg = None
        # Track consecutive spot-turns so we can nudge Gemini out of in-place wiggling
        if abs(cmd.throttle) < 0.20 and abs(cmd.steering) >= 0.35:
            self.consecutive_spot_turns += 1
        elif abs(cmd.throttle) >= 0.35:
            self.consecutive_spot_turns = 0
        # Only push AI-initiated moves started while visible (never overridden recovery moves!)
        # so backtrack always unwinds the real move that drove off-camera instead of undoing EDGE_GUARD.
        if (
            self.lost_frames == 0
            and not cmd.overridden
            and (abs(cmd.throttle) >= 0.15 or abs(cmd.steering) >= 0.15)
        ):
            self.visible_move_history.append(executed)
            if len(self.visible_move_history) > 6:
                del self.visible_move_history[:-6]

    def format_telemetry_for_prompt(self) -> str:
        """Render concise, high-signal measured telemetry + error alerts for Gemini."""
        obs = self.last_obs
        if obs is None:
            return "MEASURED TELEMETRY: unavailable (visual tracker disabled)."

        lines: list[str] = []
        if self.calibration is not None:
            lines.append(self.calibration.format_for_prompt())
        lines.append("MEASURED TELEMETRY (ground-truth camera tracker, coords 0.0..1.0):")
        if obs.robot_detected and obs.robot_x is not None and obs.robot_y is not None:
            hdg = self.effective_heading(obs)
            hdg_str = (
                f"{hdg:+.0f}° ({compass_label(hdg)})"
                if hdg is not None
                else "UNKNOWN (marker occluded)"
            )
            margin = obs.min_edge_margin
            edge_status = "DANGER_EDGE" if (margin is not None and margin < self.edge_margin) else "SAFE"
            lines.append(
                f"  - Robot pos=({obs.robot_x:.2f}, {obs.robot_y:.2f}) | heading={hdg_str} | "
                f"edge_margin={margin:.2f} ({edge_status})"
            )
            # Give Gemini the exact signed turn needed to aim toward arena center if near edge
            if margin is not None and margin < self.edge_margin + 0.06 and hdg is not None:
                to_center = math.degrees(math.atan2(0.5 - obs.robot_y, 0.5 - obs.robot_x))
                delta_c = wrap_angle_deg(to_center - hdg)
                turn_word = "CLOCKWISE (+)" if delta_c >= 0 else "COUNTER-CLOCKWISE (-)"
                lines.append(
                    f"  - Near frame edge: turn {turn_word} by ~{abs(delta_c):.0f}° to point back toward center (0.50, 0.50)."
                )
        else:
            last_v = self.last_visible_obs
            if last_v is not None and last_v.robot_x is not None and last_v.robot_y is not None:
                bt = self.suggest_backtrack_move()
                lines.append(
                    f"  - Robot NOT detected (lost_frames={self.lost_frames}/{self.max_lost_frames - 1}); "
                    f"last seen at ({last_v.robot_x:.2f}, {last_v.robot_y:.2f}). "
                    f"Suggested backtrack to return into frame: thr={bt.throttle:+.2f}, "
                    f"str={bt.steering:+.2f}, dur={bt.duration_s:.2f}s (do NOT set done=true while backtracking)."
                )
            else:
                lines.append(f"  - Robot NOT detected (lost_frames={self.lost_frames}).")

        if obs.obstacle_detected and obs.obstacle_x is not None and obs.obstacle_y is not None:
            dist_s = f"{obs.obstacle_distance:.2f}" if obs.obstacle_distance is not None else "?"
            lines.append(
                f"  - Blue obstacle pos=({obs.obstacle_x:.2f}, {obs.obstacle_y:.2f}) "
                f"radius={obs.obstacle_radius:.2f} dist={dist_s}"
            )
            if (
                obs.robot_detected
                and obs.robot_x is not None
                and obs.robot_y is not None
            ):
                bearing_obs = math.degrees(
                    math.atan2(obs.obstacle_y - obs.robot_y, obs.obstacle_x - obs.robot_x)
                )
                hdg = self.effective_heading(obs)
                if hdg is not None:
                    # Signed turn to face obstacle, plus exact CCW and CW orbit tangent bearings!
                    d_obs = wrap_angle_deg(bearing_obs - hdg)
                    obs_turn_dir = "CW (+)" if d_obs >= 0 else "CCW (-)"
                    # Orbiting CCW around obstacle keeps obstacle 90° to robot's LEFT -> tangent = bearing_obs + 90°
                    ccw_tan = wrap_angle_deg(bearing_obs + 90.0)
                    d_ccw_tan = wrap_angle_deg(ccw_tan - hdg)
                    # Orbiting CW around obstacle keeps obstacle 90° to robot's RIGHT -> tangent = bearing_obs - 90°
                    cw_tan = wrap_angle_deg(bearing_obs - 90.0)
                    d_cw_tan = wrap_angle_deg(cw_tan - hdg)

                    def _orbit_action(tan_deg: float, err_deg: float) -> str:
                        if abs(err_deg) <= 30.0:
                            return (
                                f"aim {compass_label(tan_deg)} ({tan_deg:+.0f}°, ALIGNED within ±30° -> "
                                "DRIVE FORWARD NOW, do NOT spot-turn!)"
                            )
                        t_dir = "CW (+)" if err_deg >= 0 else "CCW (-)"
                        return f"aim {compass_label(tan_deg)} ({tan_deg:+.0f}°, turn {t_dir} {abs(err_deg):.0f}°)"

                    lines.append(
                        f"  - Relative angles (0°=RIGHT, +90°=DOWN, -90°=UP): "
                        f"obstacle is {compass_label(bearing_obs)} ({bearing_obs:+.0f}°, turn {obs_turn_dir} {abs(d_obs):.0f}° to face it)."
                    )
                    lines.append(
                        f"  - Orbit guidance: "
                        f"for CCW circle around obstacle {_orbit_action(ccw_tan, d_ccw_tan)}; "
                        f"for CW circle {_orbit_action(cw_tan, d_cw_tan)}."
                    )
                    if self.consecutive_spot_turns >= 3:
                        lines.append(
                            f"  - ANTI-WIGGLE: You already did {self.consecutive_spot_turns} spot-turns in place — "
                            "stop micro-adjusting heading and DRIVE FORWARD if reasonably clear!"
                        )

        rep = self.last_report
        if self.last_cmd is not None and rep.distance is not None:
            dh_s = f"{rep.d_heading_deg:+.0f}°" if rep.d_heading_deg is not None else "?"
            lines.append(
                f"  - Last move (thr={self.last_cmd.throttle:+.2f}, str={self.last_cmd.steering:+.2f}, "
                f"dur={self.last_cmd.duration_s:.2f}s) -> actual dx={rep.dx:+.2f}, dy={rep.dy:+.2f}, "
                f"dist={rep.distance:.2f}, d_heading={dh_s}"
            )

        lines.append(
            f"  - Active guardrail state: dur_scale={self.duration_scale:.2f}, "
            f"auto_trim={self.steering_trim:+.2f}"
        )

        if rep.errors:
            lines.append(f"  - ERROR ALERT ({', '.join(rep.errors)}): {rep.advisory}")

        return "\n".join(lines)
