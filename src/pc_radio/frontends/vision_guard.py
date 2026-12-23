"""Fast vectorized arena tracker, isotropic 4:3 geometry, carpet kinematics, and 4-pulse calibration.

Runs inside `pc-radio daemon` on demand (during active motion skills, `observe`, or `calibrate`)
using zero-copy OpenCV BGR frames (<5 ms on Raspberry Pi 3B), with a pure-Python fallback for
development hosts without OpenCV/NumPy.

Coordinate conventions (task-agnostic):
  * VLM/HUD boundary coordinates: normalized `(x, y)` in `[0.0..1.0] x [0.0..1.0]`
    (`x=0` left, `x=1` right; `y=0` top, `y=1` bottom).
  * Internal geometry (headings, distances, speeds, keepout radii): isotropic frame-width units
    `(x, y * aspect_ratio)` where `aspect_ratio = H / W` (0.75 for 4:3 frames). This eliminates
    the +8.1 deg diagonal heading skew and 33% vertical speed distortion of naive normalized math.
  * Heading: `0° = right (+x)`, `+90° = down (+y)`, `-90° = up (-y)`, `±180° = left (-x)`.
    Positive steering (`+`) rotates clockwise (`+Δheading`); negative (`-`) rotates counter-clockwise.
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pc_radio.frontends.camera import RawFrame

MarkerColor = Literal["yellow", "orange", "green", "magenta", "cyan", "none"]
ObstacleColor = Literal["none", "blue"]
HeadingSource = Literal["front_marker", "motion_inferred", "propagated", "none"]

TRACK_W = 160
TRACK_H = 120
DEFAULT_ASPECT = 0.75  # 4:3 camera (H / W)

# OpenCV HSV ranges (H: 0..179, S: 0..255, V: 0..255)
_HSV_MARKER_RANGES: dict[str, tuple[int, int, int, int]] = {
    # (h_min, h_max, s_min, v_min)
    "yellow": (18, 42, 65, 55),
    "orange": (5, 17, 95, 75),
    "green": (43, 85, 65, 55),
    "magenta": (140, 170, 75, 65),
    "cyan": (86, 102, 75, 65),
}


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


def iso_delta(
    dx: float, dy: float, aspect: float = DEFAULT_ASPECT
) -> tuple[float, float]:
    """Convert normalized `(dx, dy)` into isotropic frame-width deltas `(dx, dy * H/W)`."""
    return dx, dy * aspect


def iso_dist(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    aspect: float = DEFAULT_ASPECT,
) -> float:
    """Euclidean distance in isotropic frame-width units between two normalized points."""
    return math.hypot(x2 - x1, (y2 - y1) * aspect)


def iso_angle_deg(
    dx: float, dy: float, aspect: float = DEFAULT_ASPECT
) -> float:
    """Physical image-plane angle in degrees (`0=right, +90=down, -90=up`) accounting for aspect ratio."""
    return wrap_angle_deg(math.degrees(math.atan2(dy * aspect, dx)))


def iso_step_norm(
    x: float,
    y: float,
    angle_deg: float,
    iso_distance: float,
    aspect: float = DEFAULT_ASPECT,
) -> tuple[float, float]:
    """Step from normalized `(x, y)` by `iso_distance` along `angle_deg` and return normalized `(nx, ny)`."""
    rad = math.radians(angle_deg)
    safe_aspect = max(0.25, aspect)
    return (
        x + iso_distance * math.cos(rad),
        y + (iso_distance * math.sin(rad)) / safe_aspect,
    )


def decode_jpeg_to_rgb(
    jpeg_bytes: bytes,
    width: int = TRACK_W,
    height: int = TRACK_H,
) -> bytes | None:
    """Decode JPEG bytes into a compact `width x height` RGB24 buffer (OpenCV, Pillow, or ffmpeg)."""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            return rgb.tobytes()
    except Exception:
        pass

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


def _rgb_to_cv_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert 8-bit RGB to OpenCV-scaled HSV (`H: 0..179`, `S: 0..255`, `V: 0..255`)."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn
    v = mx
    if mx == 0:
        return 0, 0, 0
    s = (255 * diff) // mx
    if diff == 0:
        return 0, s, v
    if mx == r:
        h_deg = 60.0 * (((g - b) / diff) % 6.0)
    elif mx == g:
        h_deg = 60.0 * (((b - r) / diff) + 2.0)
    else:
        h_deg = 60.0 * (((r - g) / diff) + 4.0)
    h = int(round(h_deg / 2.0)) % 180
    return h, s, v


def _is_marker_hsv(h: int, s: int, v: int, color: MarkerColor) -> bool:
    spec = _HSV_MARKER_RANGES.get(color)
    if spec is None:
        return False
    h_min, h_max, s_min, v_min = spec
    return h_min <= h <= h_max and s >= s_min and v >= v_min


def _is_blue_obstacle_pixel(r: int, g: int, b: int, h: int, s: int, v: int) -> bool:
    return (95 <= h <= 135 and s >= 55 and v >= 45) or (
        b >= 60 and (b - r) >= 18 and (b - g) >= 4 and r < 180
    )


def _connected_components(points: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """8-connected components on a sparse pixel coordinate list (pure-Python fallback)."""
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
        (sum(p[0] for p in points) / n + 0.5) / w,
        (sum(p[1] for p in points) / n + 0.5) / h,
    )


def _iso_cluster_radius(
    points: list[tuple[int, int]],
    cx: float,
    cy: float,
    w: int,
    h: int,
    aspect: float,
) -> float:
    if not points:
        return 0.0
    dists = sorted(
        iso_dist((p[0] + 0.5) / w, (p[1] + 0.5) / h, cx, cy, aspect) for p in points
    )
    return dists[int(0.85 * (len(dists) - 1))]


def _near_edge(x: float, y: float, border: float = 0.10) -> bool:
    return x < border or x > (1.0 - border) or y < border or y > (1.0 - border)


@dataclass(frozen=True)
class ArenaObservation:
    """Measured arena state extracted from a single camera frame."""

    robot_detected: bool
    robot_x: float | None = None
    robot_y: float | None = None
    marker_detected: bool = False
    marker_x: float | None = None
    marker_y: float | None = None
    marker_pixels: int = 0
    chassis_pixels: int = 0
    heading_deg: float | None = None
    heading_source: HeadingSource = "none"
    obstacle_detected: bool = False
    obstacle_x: float | None = None
    obstacle_y: float | None = None
    obstacle_radius: float = 0.0
    obstacle_pixels: int = 0
    median_luma: int = 0
    aspect_ratio: float = DEFAULT_ASPECT
    frame_age_ms: float = 0.0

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
        return iso_dist(
            self.robot_x,
            self.robot_y,
            self.obstacle_x,
            self.obstacle_y,
            self.aspect_ratio,
        )

    def to_dict(self) -> dict[str, Any]:
        margin = self.min_edge_margin
        obs_d = self.obstacle_distance
        return {
            "robot_detected": self.robot_detected,
            "robot_pos": [self.robot_x, self.robot_y] if self.robot_detected else None,
            "marker_detected": self.marker_detected,
            "marker_pos": [self.marker_x, self.marker_y] if self.marker_detected else None,
            "marker_pixels": self.marker_pixels,
            "chassis_pixels": self.chassis_pixels,
            "heading_deg": self.heading_deg,
            "heading_compass": compass_label(self.heading_deg),
            "heading_source": self.heading_source,
            "min_edge_margin": round(margin, 4) if margin is not None else None,
            "obstacle_detected": self.obstacle_detected,
            "obstacle_pos": (
                [self.obstacle_x, self.obstacle_y] if self.obstacle_detected else None
            ),
            "obstacle_radius": self.obstacle_radius,
            "obstacle_distance": round(obs_d, 4) if obs_d is not None else None,
            "obstacle_pixels": self.obstacle_pixels,
            "median_luma": self.median_luma,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "frame_age_ms": round(self.frame_age_ms, 1),
        }


class ArenaTracker:
    """Vectorized HSV/luma arena tracker (<5 ms on Pi 3B with OpenCV/NumPy; pure-Python fallback).

    Key design guarantees:
      * Isotropic 4:3 angles and distances (`atan2(dy * H/W, dx)`).
      * Full border scanning (no 2-px crop) + relaxed edge thresholds so robots near `x=0.04` stay locked.
      * Task-agnostic by default (`obstacle_color="none"`). When `obstacle_color="blue"` is enabled,
        uses a tight dilated obstacle pixel mask + interior fill instead of a giant exclusion circle,
        so close-orbit yellow tape is never erased!
    """

    def __init__(
        self,
        marker_color: MarkerColor = "yellow",
        obstacle_color: ObstacleColor = "none",
    ) -> None:
        self.marker_color: MarkerColor = marker_color
        self.obstacle_color: ObstacleColor = obstacle_color

    def observe_frame(self, frame: RawFrame) -> ArenaObservation | None:
        """Observe directly from a `RawFrame` (zero-copy BGR fast path when OpenCV is active)."""
        if frame.bgr is not None:
            return self.observe_bgr(frame.bgr, frame_age_ms=frame.age_ms)
        if frame.jpeg is not None:
            return self.observe_jpeg(frame.jpeg, frame_age_ms=frame.age_ms)
        return None

    def observe_jpeg(
        self, jpeg_bytes: bytes, *, frame_age_ms: float = 0.0
    ) -> ArenaObservation | None:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                return self.observe_bgr(bgr, frame_age_ms=frame_age_ms)
        except Exception:
            pass

        raw = decode_jpeg_to_rgb(jpeg_bytes, TRACK_W, TRACK_H)
        if raw is None:
            return None
        return self.observe_rgb(raw, TRACK_W, TRACK_H, frame_age_ms=frame_age_ms)

    def observe_bgr(
        self, bgr: Any, *, frame_age_ms: float = 0.0
    ) -> ArenaObservation:
        """Fast vectorized OpenCV/NumPy tracker (<5 ms on Raspberry Pi 3B)."""
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
        aspect = (orig_h / orig_w) if orig_w > 0 else DEFAULT_ASPECT

        w, h = TRACK_W, TRACK_H
        small = (
            cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            if (orig_w != w or orig_h != h)
            else bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        med_luma = int(np.median(gray))

        # 1) Optional blue obstacle detection + tight pixel-level interior mask (NOT a giant circle!)
        obs_detected = False
        ox: float | None = None
        oy: float | None = None
        obs_radius = 0.0
        obs_px = 0
        obs_mask = np.zeros((h, w), dtype=np.uint8)

        if self.obstacle_color == "blue":
            b_ch = small[:, :, 0].astype(np.int16)
            g_ch = small[:, :, 1].astype(np.int16)
            r_ch = small[:, :, 2].astype(np.int16)
            blue_hsv = (
                (hsv[:, :, 0] >= 95)
                & (hsv[:, :, 0] <= 135)
                & (hsv[:, :, 1] >= 55)
                & (hsv[:, :, 2] >= 45)
            )
            blue_rgb = (b_ch >= 60) & ((b_ch - r_ch) >= 18) & ((b_ch - g_ch) >= 4) & (r_ch < 180)
            blue_bin = (blue_hsv | blue_rgb).astype(np.uint8)

            num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(
                blue_bin, connectivity=8
            )
            if num_lbl > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                main_idx = int(np.argmax(areas)) + 1
                if int(stats[main_idx, cv2.CC_STAT_AREA]) >= 8:
                    seed_x = float(centroids[main_idx][0] + 0.5) / w
                    seed_y = float(centroids[main_idx][1] + 0.5) / h
                    keep_mask = labels == main_idx
                    for lbl in range(1, num_lbl):
                        if lbl == main_idx or int(stats[lbl, cv2.CC_STAT_AREA]) < 4:
                            continue
                        cx = float(centroids[lbl][0] + 0.5) / w
                        cy = float(centroids[lbl][1] + 0.5) / h
                        if iso_dist(cx, cy, seed_x, seed_y, aspect) <= 0.28:
                            keep_mask |= labels == lbl
                    ys, xs = np.nonzero(keep_mask)
                    obs_px = int(len(xs))
                    if obs_px >= 8:
                        obs_detected = True
                        ox = float((xs.mean() + 0.5) / w)
                        oy = float((ys.mean() + 0.5) / h)
                        dx_arr = (xs + 0.5) / w - ox
                        dy_arr = ((ys + 0.5) / h - oy) * aspect
                        dists = np.sort(np.hypot(dx_arr, dy_arr))
                        obs_radius = max(0.09, float(dists[int(0.85 * (len(dists) - 1))]))
                        # Close internal hexapod body electronics + 3 px tight dilation (~1.8% width)
                        raw_obs = keep_mask.astype(np.uint8)
                        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                        obs_mask = cv2.dilate(
                            cv2.morphologyEx(raw_obs, cv2.MORPH_CLOSE, close_k), dil_k
                        )

        # 2) Dark chassis pixels across FULL frame (no 2-px border crop!) outside tight obstacle mask
        dark_thresh = max(28, med_luma - 38)
        dark_all = (gray < dark_thresh).astype(np.uint8)
        dark_outside_obs = (
            dark_all & (1 - obs_mask) if obs_detected else dark_all
        ).astype(np.uint8)

        # 3) Front tape marker detection via HSV
        marker_detected = False
        mx: float | None = None
        my: float | None = None
        marker_px = 0

        spec = _HSV_MARKER_RANGES.get(self.marker_color)
        if spec is not None:
            h_min, h_max, s_min, v_min = spec
            m_bin = (
                (hsv[:, :, 0] >= h_min)
                & (hsv[:, :, 0] <= h_max)
                & (hsv[:, :, 1] >= s_min)
                & (hsv[:, :, 2] >= v_min)
            ).astype(np.uint8)
            num_m, m_labels, m_stats, m_centroids = cv2.connectedComponentsWithStats(
                m_bin, connectivity=8
            )
            if num_m > 1:
                order = np.argsort(m_stats[1:, cv2.CC_STAT_AREA])[::-1][:10] + 1
                best_lbl: int | None = None
                best_score = -1.0
                win = max(8, w // 10)
                for lbl in order:
                    area = int(m_stats[lbl, cv2.CC_STAT_AREA])
                    if area < 2:
                        continue
                    cx_px = float(m_centroids[lbl][0])
                    cy_px = float(m_centroids[lbl][1])
                    cx = (cx_px + 0.5) / w
                    cy = (cy_px + 0.5) / h
                    px_i = min(w - 1, max(0, int(round(cx_px))))
                    py_i = min(h - 1, max(0, int(round(cy_px))))
                    # Ignore tiny stray highlights directly inside the obstacle mask
                    if obs_detected and obs_mask[py_i, px_i] and area < 20:
                        continue
                    x0, x1 = max(0, px_i - win), min(w, px_i + win + 1)
                    y0, y1 = max(0, py_i - win), min(h, py_i + win + 1)
                    nearby_dark = int(dark_outside_obs[y0:y1, x0:x1].sum())
                    edge = _near_edge(cx, cy)
                    if edge:
                        if nearby_dark < 2 and area < 4:
                            continue
                    else:
                        if nearby_dark < 5 and area < 12:
                            continue
                    score = area * (1.0 + 0.10 * min(nearby_dark, 120))
                    if score > best_score:
                        best_score = score
                        best_lbl = int(lbl)
                if best_lbl is not None and best_score >= 2.0:
                    marker_detected = True
                    mx = float((m_centroids[best_lbl][0] + 0.5) / w)
                    my = float((m_centroids[best_lbl][1] + 0.5) / h)
                    marker_px = int(m_stats[best_lbl, cv2.CC_STAT_AREA])

        # 4) Robot chassis centroid & isotropic heading (chassis -> front marker)
        robot_detected = False
        rx: float | None = None
        ry: float | None = None
        chassis_px = 0
        heading_deg: float | None = None
        heading_source: HeadingSource = "none"

        if marker_detected and mx is not None and my is not None:
            px_i = min(w - 1, max(0, int(round(mx * w))))
            py_i = min(h - 1, max(0, int(round(my * h))))
            local_win = max(12, w // 10)
            x0, x1 = max(0, px_i - local_win), min(w, px_i + local_win + 1)
            y0, y1 = max(0, py_i - local_win), min(h, py_i + local_win + 1)
            patch = dark_outside_obs[y0:y1, x0:x1]
            num_d, _, d_stats, d_centroids = cv2.connectedComponentsWithStats(
                patch, connectivity=8
            )
            min_local_px = 3 if _near_edge(mx, my) else max(6, (w * h) // 1600)
            best_d: tuple[float, float, float, int] | None = None
            for lbl in range(1, num_d):
                area = int(d_stats[lbl, cv2.CC_STAT_AREA])
                if area < min_local_px:
                    continue
                bx = (float(d_centroids[lbl][0]) + x0 + 0.5) / w
                by = (float(d_centroids[lbl][1]) + y0 + 0.5) / h
                dist = iso_dist(bx, by, mx, my, aspect)
                if best_d is None or dist < best_d[0]:
                    best_d = (dist, bx, by, area)
            if best_d is not None:
                dist, bx, by, area = best_d
                rx, ry = bx, by
                chassis_px = area
                robot_detected = True
                if dist >= 0.006:
                    heading_deg = round(iso_angle_deg(mx - bx, my - by, aspect), 1)
                    heading_source = "front_marker"
            else:
                rx, ry = mx, my
                robot_detected = True
        else:
            num_d, _, d_stats, d_centroids = cv2.connectedComponentsWithStats(
                dark_outside_obs, connectivity=8
            )
            if num_d > 1:
                order = np.argsort(d_stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
                for lbl in order[:5]:
                    area = int(d_stats[lbl, cv2.CC_STAT_AREA])
                    bx = (float(d_centroids[lbl][0]) + 0.5) / w
                    by = (float(d_centroids[lbl][1]) + 0.5) / h
                    min_px = 8 if _near_edge(bx, by) else max(16, (w * h) // 500)
                    if area >= min_px:
                        rx, ry = bx, by
                        chassis_px = area
                        robot_detected = True
                        break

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
            heading_source=heading_source,
            obstacle_detected=obs_detected,
            obstacle_x=round(ox, 4) if ox is not None else None,
            obstacle_y=round(oy, 4) if oy is not None else None,
            obstacle_radius=round(obs_radius, 4),
            obstacle_pixels=obs_px,
            median_luma=med_luma,
            aspect_ratio=round(aspect, 4),
            frame_age_ms=round(frame_age_ms, 1),
        )

    def observe_rgb(
        self,
        rgb: bytes,
        width: int = TRACK_W,
        height: int = TRACK_H,
        *,
        frame_age_ms: float = 0.0,
    ) -> ArenaObservation:
        """Pure-Python tracker with exact HSV, isotropic 4:3 math, full-border scan, and tight obstacle mask."""
        aspect = (height / width) if width > 0 else DEFAULT_ASPECT
        total_px = width * height
        lumas = [0] * total_px
        blue_pts: list[tuple[int, int]] = []
        marker_pts: list[tuple[int, int]] = []

        detect_blue = self.obstacle_color == "blue"
        detect_marker = self.marker_color != "none"

        for y in range(height):
            row_off = y * width
            for x in range(width):
                idx = row_off + x
                base = idx * 3
                r, g, b = rgb[base], rgb[base + 1], rgb[base + 2]
                lumas[idx] = (77 * r + 150 * g + 29 * b) >> 8
                if detect_blue or detect_marker:
                    h_v, s_v, v_v = _rgb_to_cv_hsv(r, g, b)
                    if detect_blue and _is_blue_obstacle_pixel(r, g, b, h_v, s_v, v_v):
                        blue_pts.append((x, y))
                    if detect_marker and _is_marker_hsv(h_v, s_v, v_v, self.marker_color):
                        marker_pts.append((x, y))

        med_luma = sorted(lumas)[total_px // 2]

        # 1) Optional blue obstacle + tight scanline interior fill & 3-px pixel dilation
        obs_detected = False
        ox: float | None = None
        oy: float | None = None
        obs_radius = 0.0
        obs_px = 0
        obs_pixel_mask: set[tuple[int, int]] = set()

        if detect_blue:
            blue_comps = _connected_components(blue_pts)
            if blue_comps and len(blue_comps[0]) >= 8:
                seed_x, seed_y = _centroid(blue_comps[0], width, height)
                merged_blue = list(blue_comps[0])
                for comp in blue_comps[1:]:
                    if len(comp) < 4:
                        continue
                    cx, cy = _centroid(comp, width, height)
                    if iso_dist(cx, cy, seed_x, seed_y, aspect) <= 0.28:
                        merged_blue.extend(comp)
                obs_detected = True
                ox, oy = _centroid(merged_blue, width, height)
                obs_radius = max(
                    0.09, _iso_cluster_radius(merged_blue, ox, oy, width, height, aspect)
                )
                obs_px = len(merged_blue)
                # Fill interior between blue pixels (row-span ∩ col-span) + 3-px dilation
                row_spans: dict[int, list[int]] = {}
                col_spans: dict[int, list[int]] = {}
                for bx_p, by_p in merged_blue:
                    if by_p not in row_spans:
                        row_spans[by_p] = [bx_p, bx_p]
                    else:
                        row_spans[by_p][0] = min(row_spans[by_p][0], bx_p)
                        row_spans[by_p][1] = max(row_spans[by_p][1], bx_p)
                    if bx_p not in col_spans:
                        col_spans[bx_p] = [by_p, by_p]
                    else:
                        col_spans[bx_p][0] = min(col_spans[bx_p][0], by_p)
                        col_spans[bx_p][1] = max(col_spans[bx_p][1], by_p)

                core_obs = set(merged_blue)
                for by_p, (x_lo, x_hi) in row_spans.items():
                    for bx_p in range(x_lo, x_hi + 1):
                        cs = col_spans.get(bx_p)
                        if cs is not None and cs[0] <= by_p <= cs[1]:
                            core_obs.add((bx_p, by_p))
                for bx_p, by_p in core_obs:
                    for dy_p in range(-3, 4):
                        ny = by_p + dy_p
                        if not (0 <= ny < height):
                            continue
                        for dx_p in range(-3, 4):
                            if dx_p * dx_p + dy_p * dy_p > 10:
                                continue
                            nx = bx_p + dx_p
                            if 0 <= nx < width:
                                obs_pixel_mask.add((nx, ny))

        # 2) Dark chassis pixels across FULL frame (0..width, 0..height) outside tight obstacle mask
        dark_thresh = max(28, med_luma - 38)
        dark_outside_set: set[tuple[int, int]] = set()
        dark_outside_list: list[tuple[int, int]] = []
        for y in range(height):
            row_off = y * width
            for x in range(width):
                if lumas[row_off + x] < dark_thresh:
                    pt = (x, y)
                    if not obs_detected or pt not in obs_pixel_mask:
                        dark_outside_set.add(pt)
                        dark_outside_list.append(pt)

        # 3) Front tape marker detection
        marker_detected = False
        mx: float | None = None
        my: float | None = None
        marker_px = 0

        marker_comps = [c for c in _connected_components(marker_pts) if len(c) >= 2]
        if marker_comps:
            best_comp: list[tuple[int, int]] | None = None
            best_score = -1.0
            win = max(8, width // 10)
            for comp in marker_comps[:10]:
                cx, cy = _centroid(comp, width, height)
                px_x = min(width - 1, max(0, int(round(cx * width - 0.5))))
                px_y = min(height - 1, max(0, int(round(cy * height - 0.5))))
                if obs_detected and (px_x, px_y) in obs_pixel_mask and len(comp) < 20:
                    continue
                nearby_dark = 0
                for ny in range(max(0, px_y - win), min(height, px_y + win + 1)):
                    for nx in range(max(0, px_x - win), min(width, px_x + win + 1)):
                        if (nx, ny) in dark_outside_set:
                            nearby_dark += 1
                edge = _near_edge(cx, cy)
                if edge:
                    if nearby_dark < 2 and len(comp) < 4:
                        continue
                else:
                    if nearby_dark < 5 and len(comp) < 12:
                        continue
                score = len(comp) * (1.0 + 0.10 * min(nearby_dark, 120))
                if score > best_score:
                    best_score = score
                    best_comp = comp
            if best_comp is not None and best_score >= 2.0:
                marker_detected = True
                mx, my = _centroid(best_comp, width, height)
                marker_px = len(best_comp)

        # 4) Robot chassis centroid & isotropic heading
        robot_detected = False
        rx: float | None = None
        ry: float | None = None
        chassis_px = 0
        heading_deg: float | None = None
        heading_source: HeadingSource = "none"

        if marker_detected and mx is not None and my is not None:
            px_x = min(width - 1, max(0, int(round(mx * width - 0.5))))
            px_y = min(height - 1, max(0, int(round(my * height - 0.5))))
            local_win = max(12, width // 10)
            local_dark = [
                (nx, ny)
                for ny in range(max(0, px_y - local_win), min(height, px_y + local_win + 1))
                for nx in range(max(0, px_x - local_win), min(width, px_x + local_win + 1))
                if (nx, ny) in dark_outside_set
            ]
            local_comps = _connected_components(local_dark)
            min_local_px = 3 if _near_edge(mx, my) else max(6, (width * height) // 1600)
            valid_local = [c for c in local_comps if len(c) >= min_local_px]
            if valid_local:
                dc = min(
                    valid_local,
                    key=lambda c: iso_dist(
                        _centroid(c, width, height)[0],
                        _centroid(c, width, height)[1],
                        mx,
                        my,
                        aspect,
                    ),
                )
                bx, by = _centroid(dc, width, height)
                chassis_px = len(dc)
                rx, ry = bx, by
                robot_detected = True
                if iso_dist(bx, by, mx, my, aspect) >= 0.006:
                    heading_deg = round(iso_angle_deg(mx - bx, my - by, aspect), 1)
                    heading_source = "front_marker"
            else:
                rx, ry = mx, my
                robot_detected = True
        else:
            dark_comps = _connected_components(dark_outside_list)
            for dc in dark_comps[:5]:
                bx, by = _centroid(dc, width, height)
                min_px = 8 if _near_edge(bx, by) else max(16, (width * height) // 500)
                if len(dc) >= min_px:
                    rx, ry = bx, by
                    chassis_px = len(dc)
                    robot_detected = True
                    break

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
            heading_source=heading_source,
            obstacle_detected=obs_detected,
            obstacle_x=round(ox, 4) if ox is not None else None,
            obstacle_y=round(oy, 4) if oy is not None else None,
            obstacle_radius=round(obs_radius, 4),
            obstacle_pixels=obs_px,
            median_luma=med_luma,
            aspect_ratio=round(aspect, 4),
            frame_age_ms=round(frame_age_ms, 1),
        )


@dataclass(frozen=True)
class StartupCalibration:
    """Measured floor/battery kinematics from the 4-pulse startup self-calibration."""

    cw_deg_per_s: float | None = None
    ccw_deg_per_s: float | None = None
    cw_active_deg_per_s: float | None = None
    ccw_active_deg_per_s: float | None = None
    cw_45_s: float | None = None
    cw_90_s: float | None = None
    ccw_45_s: float | None = None
    ccw_90_s: float | None = None
    drive_dist_per_s: float | None = None
    drive_active_dist_per_s: float | None = None
    drive_step_12_s: float | None = None
    drive_step_18_s: float | None = None
    straight_drift_deg: float | None = None
    straight_dir_sign: float = 1.0
    steering_sign_inverted: bool = False
    cal_throttle: float = 0.85
    cal_steering: float = 0.85
    pulses_run: int = 0
    avg_settle_ms: float | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cw_deg_per_s": self.cw_deg_per_s,
            "ccw_deg_per_s": self.ccw_deg_per_s,
            "cw_active_deg_per_s": self.cw_active_deg_per_s,
            "ccw_active_deg_per_s": self.ccw_active_deg_per_s,
            "cw_45_s": self.cw_45_s,
            "cw_90_s": self.cw_90_s,
            "ccw_45_s": self.ccw_45_s,
            "ccw_90_s": self.ccw_90_s,
            "drive_dist_per_s": self.drive_dist_per_s,
            "drive_active_dist_per_s": self.drive_active_dist_per_s,
            "drive_step_12_s": self.drive_step_12_s,
            "drive_step_18_s": self.drive_step_18_s,
            "straight_drift_deg": self.straight_drift_deg,
            "straight_dir_sign": self.straight_dir_sign,
            "steering_sign_inverted": self.steering_sign_inverted,
            "cal_throttle": self.cal_throttle,
            "cal_steering": self.cal_steering,
            "pulses_run": self.pulses_run,
            "avg_settle_ms": self.avg_settle_ms,
            "notes": list(self.notes),
        }

    def format_for_prompt(self) -> str:
        lines = [
            f"STARTUP CALIBRATION (live on THIS floor/battery at thr={self.cal_throttle:.2f}, str={self.cal_steering:.2f}):"
        ]
        if self.cw_45_s is not None and self.cw_90_s is not None and self.cw_deg_per_s is not None:
            lines.append(
                f"  - Turn CW  (str=+{self.cal_steering:.2f}): ~{self.cw_deg_per_s:.0f}°/s "
                f"(45°≈{self.cw_45_s:.2f}s, 90°≈{self.cw_90_s:.2f}s)"
            )
        if self.ccw_45_s is not None and self.ccw_90_s is not None and self.ccw_deg_per_s is not None:
            lines.append(
                f"  - Turn CCW (str=-{self.cal_steering:.2f}): ~{self.ccw_deg_per_s:.0f}°/s "
                f"(45°≈{self.ccw_45_s:.2f}s, 90°≈{self.ccw_90_s:.2f}s)"
            )
        if (
            self.drive_step_12_s is not None
            and self.drive_step_18_s is not None
            and self.drive_dist_per_s is not None
        ):
            drift_note = (
                f", straight drift={self.straight_drift_deg:+.0f}°"
                if self.straight_drift_deg is not None
                else ""
            )
            lines.append(
                f"  - Straight (thr=±{self.cal_throttle:.2f}): ~{self.drive_dist_per_s:.2f} frame-widths/s"
                f"{drift_note} (step 0.12≈{self.drive_step_12_s:.2f}s, 0.18≈{self.drive_step_18_s:.2f}s)"
            )
        if self.steering_sign_inverted:
            lines.append(
                "  - WARNING: Observed opposite turn sign to commanded steering! Check CH1 reverse or tape."
            )
        if len(lines) == 1:
            lines.append("  - Calibration incomplete; using default carpet kinematics.")
        return "\n".join(lines)


@dataclass
class CarpetKinematics:
    """Affine dead-time model for high-stiction carpet skid-steer motion (`Δ = rate * max(0, T - t_d)`).

    Maintained in-process by `MotionSkillEngine` and initialized by `run_startup_calibration`.
    All online EMA updates are strictly guarded so stalls, clipping, or propagated headings never
    corrupt the model.
    """

    t_d_turn: float = 0.06
    t_d_drive: float = 0.06
    omega_cw_deg_s: float = 520.0  # active rate after dead-time (~360 deg/s gross over 0.16s)
    omega_ccw_deg_s: float = 520.0
    v_fwd_per_s: float = 1.25  # active isotropic speed after dead-time (~0.88/s gross over 0.20s)
    v_rev_per_s: float = 1.25
    straight_trim: float = 0.0  # CW trim applied on forward (+), negated on reverse (-)
    u_turn: float = 0.85
    u_drive: float = 0.80
    frame_s: float = 0.02
    min_turn_frames: int = 5  # 0.10 s
    max_turn_frames: int = 16  # 0.32 s
    min_drive_frames: int = 5  # 0.10 s
    max_drive_frames: int = 18  # 0.36 s
    steering_sign_inverted: bool = False
    calibrated: bool = False

    def trim_for_drive(self, throttle_sign: float) -> float:
        """Signed steering trim for forward (+1) or reverse (-1) straight driving (clamped ±0.18)."""
        sign = 1.0 if throttle_sign >= 0.0 else -1.0
        return round(max(-0.18, min(0.18, self.straight_trim * sign)), 3)

    def turn_frames_for_error(
        self,
        error_deg: float,
        *,
        alpha: float = 0.80,
        extra_frames: int = 0,
    ) -> tuple[float, int]:
        """Quantize a spot-turn for signed `error_deg` (+CW, -CCW) to `(steering, n_frames)`."""
        sign = 1.0 if error_deg >= 0.0 else -1.0
        omega = self.omega_cw_deg_s if sign > 0 else self.omega_ccw_deg_s
        target_mag = abs(error_deg) * max(0.25, min(1.0, alpha))
        dur_s = self.t_d_turn + (target_mag / max(120.0, omega))
        frames = int(round(dur_s / self.frame_s)) + int(extra_frames)
        frames = max(self.min_turn_frames, min(self.max_turn_frames, frames))
        return round(sign * self.u_turn, 3), frames

    def drive_frames_for_dist(
        self,
        iso_distance: float,
        *,
        reverse: bool = False,
        alpha: float = 0.85,
        extra_frames: int = 0,
    ) -> int:
        """Quantize a straight drive pulse for isotropic distance to `n_frames` (20 ms steps)."""
        speed = self.v_rev_per_s if reverse else self.v_fwd_per_s
        target_mag = abs(iso_distance) * max(0.25, min(1.0, alpha))
        dur_s = self.t_d_drive + (target_mag / max(0.25, speed))
        frames = int(round(dur_s / self.frame_s)) + int(extra_frames)
        return max(self.min_drive_frames, min(self.max_drive_frames, frames))

    def predict_turn_deg(self, steering: float, duration_s: float) -> float:
        """Predict signed yaw change for brief dead-reckoned edge heading propagation."""
        if abs(steering) < 0.35:
            return 0.0
        active = max(0.0, duration_s - self.t_d_turn)
        if active <= 0.0:
            return 0.0
        omega = self.omega_cw_deg_s if steering > 0 else self.omega_ccw_deg_s
        sign = 1.0 if steering > 0 else -1.0
        scale = min(1.15, abs(steering) / max(0.5, self.u_turn))
        return sign * omega * active * scale

    def update_turn_ema(
        self,
        direction_sign: float,
        duration_s: float,
        measured_delta_deg: float,
        *,
        heading_source: HeadingSource,
        clipped: bool = False,
        beta: float = 0.25,
    ) -> bool:
        """Strictly guarded EMA update for CW/CCW turn rate (ignores noise, stalls, propagated headings)."""
        if clipped or heading_source != "front_marker":
            return False
        if abs(measured_delta_deg) < 12.0:
            return False
        if measured_delta_deg * direction_sign <= 0.0:
            return False
        active_s = duration_s - self.t_d_turn
        if active_s < 0.025:
            return False
        inst_omega = max(140.0, min(950.0, abs(measured_delta_deg) / active_s))
        if direction_sign > 0:
            self.omega_cw_deg_s = round(
                (1.0 - beta) * self.omega_cw_deg_s + beta * inst_omega, 1
            )
        else:
            self.omega_ccw_deg_s = round(
                (1.0 - beta) * self.omega_ccw_deg_s + beta * inst_omega, 1
            )
        return True

    def update_drive_ema(
        self,
        direction_sign: float,
        duration_s: float,
        measured_iso_dist: float,
        measured_drift_deg: float | None,
        *,
        heading_source: HeadingSource,
        clipped: bool = False,
        beta: float = 0.25,
    ) -> bool:
        """Strictly guarded EMA update for straight speed & bounded steering trim."""
        if clipped or measured_iso_dist < 0.03:
            return False
        active_s = duration_s - self.t_d_drive
        if active_s < 0.025:
            return False
        inst_v = max(0.25, min(2.8, measured_iso_dist / active_s))
        if direction_sign >= 0:
            self.v_fwd_per_s = round((1.0 - beta) * self.v_fwd_per_s + beta * inst_v, 3)
        else:
            self.v_rev_per_s = round((1.0 - beta) * self.v_rev_per_s + beta * inst_v, 3)

        if (
            heading_source == "front_marker"
            and measured_drift_deg is not None
            and 6.0 <= abs(measured_drift_deg) <= 40.0
        ):
            # Forward CCW drift (-deg) needs +trim; Reverse CW drift (+deg) also needs +trim
            sign = 1.0 if direction_sign >= 0 else -1.0
            nudge = max(-0.04, min(0.04, -sign * measured_drift_deg * 0.0018))
            self.straight_trim = round(
                max(-0.18, min(0.18, self.straight_trim + nudge)), 3
            )
        return True

    def apply_calibration(self, cal: StartupCalibration) -> None:
        """Initialize kinematics directly from a completed `StartupCalibration`."""
        if cal.cw_active_deg_per_s is not None:
            self.omega_cw_deg_s = round(
                max(140.0, min(950.0, cal.cw_active_deg_per_s)), 1
            )
        if cal.ccw_active_deg_per_s is not None:
            self.omega_ccw_deg_s = round(
                max(140.0, min(950.0, cal.ccw_active_deg_per_s)), 1
            )
        if cal.drive_active_dist_per_s is not None:
            v = round(max(0.25, min(2.8, cal.drive_active_dist_per_s)), 3)
            self.v_fwd_per_s = v
            self.v_rev_per_s = v
        if (
            cal.straight_drift_deg is not None
            and 8.0 <= abs(cal.straight_drift_deg) <= 35.0
        ):
            sign = 1.0 if cal.straight_dir_sign >= 0 else -1.0
            self.straight_trim = round(
                max(-0.12, min(0.12, -sign * cal.straight_drift_deg * 0.003)), 3
            )
        else:
            self.straight_trim = 0.0
        self.steering_sign_inverted = cal.steering_sign_inverted
        self.calibrated = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_d_turn": self.t_d_turn,
            "t_d_drive": self.t_d_drive,
            "omega_cw_deg_s": self.omega_cw_deg_s,
            "omega_ccw_deg_s": self.omega_ccw_deg_s,
            "v_fwd_per_s": self.v_fwd_per_s,
            "v_rev_per_s": self.v_rev_per_s,
            "straight_trim": self.straight_trim,
            "u_turn": self.u_turn,
            "u_drive": self.u_drive,
            "steering_sign_inverted": self.steering_sign_inverted,
            "calibrated": self.calibrated,
        }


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
        margin = obs.min_edge_margin or 0.0
        obs_d = obs.obstacle_distance
        if margin >= 0.24 and (obs_d is None or obs_d >= obs.obstacle_radius + 0.16):
            return cal_throttle
        return None

    def score_dir(sign: float) -> float:
        angle = obs.heading_deg if sign > 0 else wrap_angle_deg(obs.heading_deg + 180.0)
        nx, ny = iso_step_norm(obs.robot_x, obs.robot_y, angle, 0.18, obs.aspect_ratio)
        edge_m = min(nx, 1.0 - nx, ny, 1.0 - ny)
        if edge_m < 0.14:
            return -1.0
        obs_clear = 1.0
        if obs.obstacle_detected and obs.obstacle_x is not None and obs.obstacle_y is not None:
            mx, my = iso_step_norm(obs.robot_x, obs.robot_y, angle, 0.09, obs.aspect_ratio)
            d_end = iso_dist(nx, ny, obs.obstacle_x, obs.obstacle_y, obs.aspect_ratio)
            d_mid = iso_dist(mx, my, obs.obstacle_x, obs.obstacle_y, obs.aspect_ratio)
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
    observe_fn: Callable[[], ArenaObservation | None],
    pulse_and_settle_fn: Callable[[float, float, int], tuple[ArenaObservation | None, float]],
    *,
    kinematics: CarpetKinematics | None = None,
    cal_throttle: float = 0.85,
    cal_steering: float = 0.85,
    verbose: bool = True,
) -> StartupCalibration | None:
    """Run a fast, exact 4-pulse closed-loop calibration (CW, CCW, safe straight out & back).

    Uses exact 20 ms frame-counted pulses + visual MAD settle gating (`pulse_and_settle_fn`) so
    every measurement is strictly post-motion and free of split-turn frame lag.
    """
    notes: list[str] = []
    pulses = 0
    settle_samples_ms: list[float] = []
    frame_s = kinematics.frame_s if kinematics is not None else 0.02
    t_d_turn = kinematics.t_d_turn if kinematics is not None else 0.06
    t_d_drive = kinematics.t_d_drive if kinematics is not None else 0.06

    def do_pulse(thr: float, ste: float, n_frames: int) -> ArenaObservation | None:
        nonlocal pulses
        pulses += 1
        next_obs, settle_s = pulse_and_settle_fn(thr, ste, n_frames)
        if settle_s > 0:
            settle_samples_ms.append(settle_s * 1000.0)
        return next_obs

    obs = observe_fn()
    if obs is None or not obs.robot_detected:
        if verbose:
            print(
                "[Calibrate] Robot not detected on initial frame — skipping startup calibration.",
                flush=True,
            )
        return None

    if verbose:
        hdg_s = (
            f"{obs.heading_deg:+.0f}°({compass_label(obs.heading_deg)})"
            if obs.heading_deg is not None
            else "?"
        )
        print(
            f"[Calibrate] Starting 4-pulse self-calibration (CW/CCW + out/back) from "
            f"pos=({obs.robot_x:.2f},{obs.robot_y:.2f}) hdg={hdg_s}...",
            flush=True,
        )

    cw_deg_per_s: float | None = None
    cw_active: float | None = None
    cw_45_s: float | None = None
    cw_90_s: float | None = None
    ccw_deg_per_s: float | None = None
    ccw_active: float | None = None
    ccw_45_s: float | None = None
    ccw_90_s: float | None = None
    steering_inverted = False

    # 1) Pulse 1: CW spot-turn (+cal_steering)
    cw_frames_used = 8  # 0.16 s
    if obs.heading_deg is not None:
        for try_frames in (8, 11):  # 0.16s, 0.22s
            try_dur = try_frames * frame_s
            prev_hdg = obs.heading_deg
            next_obs = do_pulse(0.0, cal_steering, try_frames)
            if next_obs is None:
                break
            obs = next_obs
            if prev_hdg is not None and obs.heading_deg is not None:
                delta = wrap_angle_deg(obs.heading_deg - prev_hdg)
                if abs(delta) >= 10.0:
                    cw_frames_used = try_frames
                    cw_deg_per_s = round(abs(delta) / try_dur, 1)
                    cw_active = round(abs(delta) / max(0.03, try_dur - t_d_turn), 1)
                    cw_45_s = _estimate_pulse_duration(
                        try_dur, abs(delta), 45.0, dead_time_s=t_d_turn, min_s=0.10, max_s=0.26
                    )
                    cw_90_s = _estimate_pulse_duration(
                        try_dur, abs(delta), 90.0, dead_time_s=t_d_turn, min_s=0.14, max_s=0.34
                    )
                    if delta < -12.0:
                        steering_inverted = True
                        notes.append(f"CW pulse rotated {delta:+.0f}° (inverted sign!)")
                    if verbose:
                        print(
                            f"  [Calibrate] CW  (+{cal_steering:.2f}, {try_dur:.2f}s/{try_frames}f) -> "
                            f"{delta:+.0f}° (~{cw_deg_per_s:.0f}°/s | 45°≈{cw_45_s:.2f}s, 90°≈{cw_90_s:.2f}s)",
                            flush=True,
                        )
                    break
                notes.append(f"CW {try_dur:.2f}s barely rotated ({delta:+.0f}°)")
            else:
                notes.append("marker hidden after CW pulse")
                break
    else:
        notes.append("initial heading unknown; skipped turn rate calibration")

    # 2) Pulse 2: CCW spot-turn (-cal_steering) — restores heading near start!
    if obs is not None and obs.heading_deg is not None:
        ccw_tries = (cw_frames_used, 11) if cw_frames_used < 11 else (11,)
        for try_frames in ccw_tries:
            try_dur = try_frames * frame_s
            prev_hdg = obs.heading_deg
            next_obs = do_pulse(0.0, -cal_steering, try_frames)
            if next_obs is None:
                break
            obs = next_obs
            if prev_hdg is not None and obs.heading_deg is not None:
                delta = wrap_angle_deg(obs.heading_deg - prev_hdg)
                if abs(delta) >= 10.0:
                    ccw_deg_per_s = round(abs(delta) / try_dur, 1)
                    ccw_active = round(abs(delta) / max(0.03, try_dur - t_d_turn), 1)
                    ccw_45_s = _estimate_pulse_duration(
                        try_dur, abs(delta), 45.0, dead_time_s=t_d_turn, min_s=0.10, max_s=0.26
                    )
                    ccw_90_s = _estimate_pulse_duration(
                        try_dur, abs(delta), 90.0, dead_time_s=t_d_turn, min_s=0.14, max_s=0.34
                    )
                    if delta > 12.0:
                        steering_inverted = True
                        notes.append(f"CCW pulse rotated {delta:+.0f}° (inverted sign!)")
                    if verbose:
                        print(
                            f"  [Calibrate] CCW (-{cal_steering:.2f}, {try_dur:.2f}s/{try_frames}f) -> "
                            f"{delta:+.0f}° (~{ccw_deg_per_s:.0f}°/s | 45°≈{ccw_45_s:.2f}s, 90°≈{ccw_90_s:.2f}s)",
                            flush=True,
                        )
                    break
                notes.append(f"CCW {try_dur:.2f}s barely rotated ({delta:+.0f}°)")
            else:
                notes.append("marker hidden after CCW pulse")
                break

    # 3) Pulse 3 + Pulse 4: Safe straight out + opposite return
    drive_dist_per_s: float | None = None
    drive_active: float | None = None
    drive_step_12_s: float | None = None
    drive_step_18_s: float | None = None
    straight_drift_deg: float | None = None
    straight_dir_sign: float = 1.0

    if obs is not None and obs.robot_detected:
        safe_thr = _pick_safe_calibration_throttle(obs, cal_throttle)
        if safe_thr is None:
            notes.append("skipped straight pulse (too close to edge/obstacle)")
            if verbose:
                print(
                    "  [Calibrate] Skipped straight pulse (robot too close to edge/obstacle).",
                    flush=True,
                )
        else:
            straight_frames_used: int | None = None
            for try_frames in (10, 13):  # 0.20s, 0.26s
                try_dur = try_frames * frame_s
                prev_x, prev_y, prev_hdg = obs.robot_x, obs.robot_y, obs.heading_deg
                prev_aspect = obs.aspect_ratio
                next_obs = do_pulse(safe_thr, 0.0, try_frames)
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
                    dist = iso_dist(prev_x, prev_y, obs.robot_x, obs.robot_y, prev_aspect)
                    if dist >= 0.025:
                        straight_frames_used = try_frames
                        drive_dist_per_s = round(dist / try_dur, 3)
                        drive_active = round(dist / max(0.03, try_dur - t_d_drive), 3)
                        drive_step_12_s = _estimate_pulse_duration(
                            try_dur, dist, 0.12, dead_time_s=t_d_drive, min_s=0.12, max_s=0.30
                        )
                        drive_step_18_s = _estimate_pulse_duration(
                            try_dur, dist, 0.18, dead_time_s=t_d_drive, min_s=0.16, max_s=0.36
                        )
                        if prev_hdg is not None and obs.heading_deg is not None:
                            straight_drift_deg = round(
                                wrap_angle_deg(obs.heading_deg - prev_hdg), 1
                            )
                            straight_dir_sign = 1.0 if safe_thr > 0 else -1.0
                        if verbose:
                            drift_s = (
                                f" drift={straight_drift_deg:+.0f}°"
                                if straight_drift_deg is not None
                                else ""
                            )
                            print(
                                f"  [Calibrate] Straight ({safe_thr:+.2f}, {try_dur:.2f}s/{try_frames}f) -> "
                                f"dist={dist:.2f}{drift_s} (~{drive_dist_per_s:.2f}/s | "
                                f"step0.12≈{drive_step_12_s:.2f}s, step0.18≈{drive_step_18_s:.2f}s)",
                                flush=True,
                            )
                        break
                    notes.append(f"straight {try_dur:.2f}s barely moved (dist={dist:.2f})")
                else:
                    notes.append("robot lost during straight calibration pulse")
                    break

            if straight_frames_used is not None:
                ret_obs = do_pulse(-safe_thr, 0.0, straight_frames_used)
                if ret_obs is not None:
                    obs = ret_obs
                    if verbose and obs.robot_detected:
                        hdg_s = (
                            f"{obs.heading_deg:+.0f}°({compass_label(obs.heading_deg)})"
                            if obs.heading_deg is not None
                            else "?"
                        )
                        print(
                            f"  [Calibrate] Return   ({-safe_thr:+.2f}, {straight_frames_used * frame_s:.2f}s/{straight_frames_used}f) -> "
                            f"pos=({obs.robot_x:.2f},{obs.robot_y:.2f}) hdg={hdg_s}",
                            flush=True,
                        )

    avg_settle = (
        round(sum(settle_samples_ms) / len(settle_samples_ms), 1)
        if settle_samples_ms
        else None
    )
    cal = StartupCalibration(
        cw_deg_per_s=cw_deg_per_s,
        ccw_deg_per_s=ccw_deg_per_s,
        cw_active_deg_per_s=cw_active,
        ccw_active_deg_per_s=ccw_active,
        cw_45_s=cw_45_s,
        cw_90_s=cw_90_s,
        ccw_45_s=ccw_45_s,
        ccw_90_s=ccw_90_s,
        drive_dist_per_s=drive_dist_per_s,
        drive_active_dist_per_s=drive_active,
        drive_step_12_s=drive_step_12_s,
        drive_step_18_s=drive_step_18_s,
        straight_drift_deg=straight_drift_deg,
        straight_dir_sign=straight_dir_sign,
        steering_sign_inverted=steering_inverted,
        cal_throttle=cal_throttle,
        cal_steering=cal_steering,
        pulses_run=pulses,
        avg_settle_ms=avg_settle,
        notes=tuple(notes),
    )
    if kinematics is not None:
        kinematics.apply_calibration(cal)
    if verbose:
        settle_note = f", avg settle={avg_settle:.0f}ms" if avg_settle is not None else ""
        print(f"[Calibrate] Complete ({pulses} pulse(s){settle_note}).\n", flush=True)
    return cal
