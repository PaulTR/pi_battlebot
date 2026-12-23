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
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pc_radio.frontends.camera import RawFrame

MarkerColor = Literal["yellow", "orange", "green", "magenta", "cyan", "none"]
HeadingSource = Literal[
    "front_marker", "motion_inferred", "gemini_seeded", "propagated", "none"
]

TRACK_W = 160
TRACK_H = 120
DEFAULT_ASPECT = 0.75  # 4:3 camera (H / W)
KEEPOUT_MASK_SCALE = 0.92
MAX_FALLBACK_JUMP_ISO = 0.32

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


def _normalize_keepouts(
    raw: Sequence[Any] | None,
) -> tuple[tuple[float, float, float], ...]:
    """Normalize dicts, 3-tuples/lists, or KeepoutCircle-like objects into `(x, y, radius)` tuples."""
    if not raw:
        return ()
    out: list[tuple[float, float, float]] = []
    for item in raw:
        try:
            if isinstance(item, dict):
                kx = float(item["x"])
                ky = float(item["y"])
                kr = float(item.get("radius", 0.12))
            elif hasattr(item, "x") and hasattr(item, "y") and hasattr(item, "radius"):
                kx = float(item.x)
                ky = float(item.y)
                kr = float(item.radius)
            elif isinstance(item, (tuple, list)) and len(item) >= 3:
                kx = float(item[0])
                ky = float(item[1])
                kr = float(item[2])
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        out.append((kx, ky, max(0.01, min(0.48, kr))))
    return tuple(out)


def _build_keepout_pixel_set(
    keepouts: Sequence[tuple[float, float, float]],
    width: int,
    height: int,
    aspect: float,
    scale: float = KEEPOUT_MASK_SCALE,
) -> set[tuple[int, int]]:
    """Pure-Python pixel mask for active keepout circles (tight `radius * scale` in isotropic units)."""
    masked: set[tuple[int, int]] = set()
    if not keepouts or width <= 0 or height <= 0:
        return masked
    safe_aspect = max(0.25, aspect)
    for kx, ky, kr in keepouts:
        r_eff = kr * scale
        r_sq = r_eff * r_eff
        x0 = max(0, int(math.floor((kx - r_eff) * width)) - 1)
        x1 = min(width, int(math.ceil((kx + r_eff) * width)) + 1)
        y0 = max(0, int(math.floor((ky - r_eff / safe_aspect) * height)) - 1)
        y1 = min(height, int(math.ceil((ky + r_eff / safe_aspect) * height)) + 1)
        for py in range(y0, y1):
            dy = ((py + 0.5) / height - ky) * aspect
            dy2 = dy * dy
            if dy2 > r_sq:
                continue
            for px in range(x0, x1):
                dx = (px + 0.5) / width - kx
                if dx * dx + dy2 <= r_sq:
                    masked.add((px, py))
    return masked


def _build_keepout_mask_np(
    keepouts: Sequence[tuple[float, float, float]],
    width: int,
    height: int,
    aspect: float,
    scale: float = KEEPOUT_MASK_SCALE,
) -> Any:
    """Vectorized uint8 `(H, W)` keepout mask (`1` inside tight `radius * scale` isotropic circles)."""
    import numpy as np  # type: ignore[import-not-found]

    mask = np.zeros((height, width), dtype=np.uint8)
    if not keepouts or width <= 0 or height <= 0:
        return mask
    xs_norm = (np.arange(width, dtype=np.float32) + 0.5) / width
    ys_norm = (np.arange(height, dtype=np.float32) + 0.5) / height
    for kx, ky, kr in keepouts:
        r_eff = kr * scale
        dx2 = (xs_norm - kx) ** 2
        dy2 = ((ys_norm - ky) * aspect) ** 2
        mask[(dy2[:, None] + dx2[None, :]) <= (r_eff * r_eff)] = 1
    return mask


def detect_motion_centroid_rgb(
    before_rgb: bytes,
    after_rgb: bytes,
    width: int = TRACK_W,
    height: int = TRACK_H,
    *,
    aspect: float | None = None,
    expected_near: tuple[float, float] | None = None,
    keepouts: Sequence[Any] = (),
    diff_thresh: float = 24.0,
    min_pixels: int | None = None,
) -> tuple[float, float, float] | None:
    """Pure-Python mean-normalized luma motion detector for zero-tape tracking.

    Computes lighting-invariant luma absdiff between `before_rgb` and `after_rgb`, masks out
    `keepouts` (using `radius * 0.92` in isotropic units), isolates newly occupied robot pixels
    (rejecting the vacated ghost footprint at the old pose), and returns
    `(new_x, new_y, motion_score)` or `None` if nothing moved.
    """
    total_px = width * height
    if width <= 0 or height <= 0 or len(before_rgb) < total_px * 3 or len(after_rgb) < total_px * 3:
        return None

    eff_aspect = (height / width) if aspect is None else float(aspect)
    eff_keepouts = _normalize_keepouts(keepouts)
    keepout_set = _build_keepout_pixel_set(eff_keepouts, width, height, eff_aspect)

    b_lumas = [0] * total_px
    a_lumas = [0] * total_px
    b_sum = 0
    a_sum = 0
    for idx in range(total_px):
        base = idx * 3
        bl = (77 * before_rgb[base] + 150 * before_rgb[base + 1] + 29 * before_rgb[base + 2]) >> 8
        al = (77 * after_rgb[base] + 150 * after_rgb[base + 1] + 29 * after_rgb[base + 2]) >> 8
        b_lumas[idx] = bl
        a_lumas[idx] = al
        b_sum += bl
        a_sum += al

    b_mean = b_sum / total_px
    a_mean = a_sum / total_px
    gain = (b_mean / a_mean) if a_mean > 8.0 else 1.0
    b_med = sorted(b_lumas)[total_px // 2]
    a_med = sorted(a_lumas)[total_px // 2]
    b_med_norm = b_med - b_mean
    a_med_norm = a_med - a_mean

    changed_pts: list[tuple[int, int]] = []
    arrival_pts: list[tuple[int, int]] = []
    diff_map: dict[tuple[int, int], float] = {}

    for y in range(height):
        row_off = y * width
        for x in range(width):
            pt = (x, y)
            if pt in keepout_set:
                continue
            idx = row_off + x
            bl = b_lumas[idx]
            al = a_lumas[idx]
            bn = bl - b_mean
            an = al - a_mean
            # Immune to both additive ambient shifts and multiplicative UVC auto-exposure gain
            ad_add = abs(an - bn)
            ad_gain = abs(al * gain - bl)
            ad = ad_add if ad_add < ad_gain else ad_gain
            if ad >= diff_thresh:
                changed_pts.append(pt)
                diff_map[pt] = ad
                after_dev = abs(an - a_med_norm)
                before_dev = abs(bn - b_med_norm)
                if after_dev > before_dev + 4.0:
                    arrival_pts.append(pt)

    eff_min_px = min_pixels if min_pixels is not None else max(8, total_px // 1600)

    def _valid_comps(pts: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        if not pts:
            return []
        out: list[list[tuple[int, int]]] = []
        for comp in _connected_components(pts):
            cx, cy = _centroid(comp, width, height)
            req_px = max(5, eff_min_px // 2) if _near_edge(cx, cy) else eff_min_px
            if len(comp) >= req_px:
                out.append(comp)
        return out

    used_arrival = True
    candidates = _valid_comps(arrival_pts)
    if not candidates:
        used_arrival = False
        candidates = _valid_comps(changed_pts)
    if not candidates:
        return None

    best_comp: list[tuple[int, int]] | None = None
    best_cx = 0.0
    best_cy = 0.0
    best_score = -1.0
    for comp in candidates[:12]:
        cx, cy = _centroid(comp, width, height)
        area = len(comp)
        mean_diff = sum(diff_map[p] for p in comp) / area
        if expected_near is not None:
            d_near = iso_dist(cx, cy, expected_near[0], expected_near[1], eff_aspect)
            if d_near > 0.42:
                continue
            score = (area * mean_diff) / (1.0 + (d_near / 0.16) ** 2)
        else:
            score = area * mean_diff
        if score > best_score:
            best_score = score
            best_comp = comp
            best_cx = cx
            best_cy = cy

    if best_comp is None:
        return None

    # Refine small-step crescent centroid using the connected after-foreground blob overlapping arrival
    if used_arrival:
        max_fg = min(int(0.10 * total_px), max(260, len(best_comp) * 5))
        fg_visited: set[tuple[int, int]] = set(best_comp)
        stack = list(best_comp)
        overflow = False
        while stack:
            px, py = stack.pop()
            for dy in (-1, 0, 1):
                ny = py + dy
                if not (0 <= ny < height):
                    continue
                row_off = ny * width
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = px + dx
                    if not (0 <= nx < width):
                        continue
                    nb = (nx, ny)
                    if nb in fg_visited or nb in keepout_set:
                        continue
                    if abs(a_lumas[row_off + nx] - a_med) >= 28:
                        fg_visited.add(nb)
                        if len(fg_visited) > max_fg:
                            overflow = True
                            stack.clear()
                            break
                        stack.append(nb)
                if overflow:
                    break
        if not overflow and len(fg_visited) >= len(best_comp):
            fg_pts = list(fg_visited)
            fx, fy = _centroid(fg_pts, width, height)
            if iso_dist(fx, fy, best_cx, best_cy, eff_aspect) <= 0.08:
                best_cx, best_cy = fx, fy

    best_mean_diff = sum(diff_map[p] for p in best_comp) / len(best_comp)
    motion_score = min(1.0, (len(best_comp) / 60.0) * min(1.0, best_mean_diff / 45.0))
    return (round(best_cx, 4), round(best_cy, 4), round(motion_score, 4))


def _detect_motion_centroid_bgr(
    before_bgr: Any,
    after_bgr: Any,
    *,
    aspect: float | None = None,
    expected_near: tuple[float, float] | None = None,
    keepouts: Sequence[tuple[float, float, float]] = (),
    diff_thresh: float = 24.0,
    min_pixels: int | None = None,
) -> tuple[float, float, float] | None:
    """Fast vectorized OpenCV/NumPy mean-normalized luma motion detector (<1.5 ms on Pi 3B)."""
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    orig_h, orig_w = int(after_bgr.shape[0]), int(after_bgr.shape[1])
    if orig_w <= 0 or orig_h <= 0:
        return None
    eff_aspect = (orig_h / orig_w) if aspect is None else float(aspect)

    w, h = TRACK_W, TRACK_H
    b_small = (
        cv2.resize(before_bgr, (w, h), interpolation=cv2.INTER_AREA)
        if (before_bgr.shape[1] != w or before_bgr.shape[0] != h)
        else before_bgr
    )
    a_small = (
        cv2.resize(after_bgr, (w, h), interpolation=cv2.INTER_AREA)
        if (orig_w != w or orig_h != h)
        else after_bgr
    )

    b_gray = cv2.cvtColor(b_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a_gray = cv2.cvtColor(a_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_mean = float(b_gray.mean())
    a_mean = float(a_gray.mean())
    gain = (b_mean / a_mean) if a_mean > 8.0 else 1.0
    b_norm = b_gray - b_mean
    a_norm = a_gray - a_mean
    a_med = float(np.median(a_gray))
    b_med_norm = float(np.median(b_norm))
    a_med_norm = float(np.median(a_norm))

    abs_diff = np.minimum(np.abs(a_norm - b_norm), np.abs(a_gray * gain - b_gray))
    keepout_mask = _build_keepout_mask_np(keepouts, w, h, eff_aspect)
    if keepouts:
        abs_diff = np.where(keepout_mask > 0, 0.0, abs_diff)

    changed_bin = (abs_diff >= diff_thresh).astype(np.uint8)
    arrival_bin = (
        (abs_diff >= diff_thresh)
        & (np.abs(a_norm - a_med_norm) > np.abs(b_norm - b_med_norm) + 4.0)
    ).astype(np.uint8)

    eff_min_px = min_pixels if min_pixels is not None else max(8, (w * h) // 1600)

    def _pick_best(
        bin_mask: Any,
    ) -> tuple[int, Any, Any, float, float, int, float] | None:
        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(
            bin_mask, connectivity=8
        )
        if num_l <= 1:
            return None
        order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:12] + 1
        best: tuple[int, Any, Any, float, float, int, float] | None = None
        best_score = -1.0
        for lbl_raw in order:
            lbl = int(lbl_raw)
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cx = float(centroids[lbl][0] + 0.5) / w
            cy = float(centroids[lbl][1] + 0.5) / h
            req_px = max(5, eff_min_px // 2) if _near_edge(cx, cy) else eff_min_px
            if area < req_px:
                continue
            mean_diff = float(abs_diff[labels == lbl].mean())
            if expected_near is not None:
                d_near = iso_dist(cx, cy, expected_near[0], expected_near[1], eff_aspect)
                if d_near > 0.42:
                    continue
                score = (area * mean_diff) / (1.0 + (d_near / 0.16) ** 2)
            else:
                score = area * mean_diff
            if score > best_score:
                best_score = score
                best = (lbl, labels, stats, cx, cy, area, mean_diff)
        return best

    used_arrival = True
    chosen = _pick_best(arrival_bin)
    if chosen is None:
        used_arrival = False
        chosen = _pick_best(changed_bin)
    if chosen is None:
        return None

    best_lbl, labels, stats, best_cx, best_cy, best_area, best_mean_diff = chosen

    if used_arrival:
        x0 = max(0, int(stats[best_lbl, cv2.CC_STAT_LEFT]) - 24)
        y0 = max(0, int(stats[best_lbl, cv2.CC_STAT_TOP]) - 24)
        x1 = min(w, int(stats[best_lbl, cv2.CC_STAT_LEFT] + stats[best_lbl, cv2.CC_STAT_WIDTH]) + 24)
        y1 = min(h, int(stats[best_lbl, cv2.CC_STAT_TOP] + stats[best_lbl, cv2.CC_STAT_HEIGHT]) + 24)
        arr_crop = labels[y0:y1, x0:x1] == best_lbl
        fg_crop = (
            (np.abs(a_gray[y0:y1, x0:x1] - a_med) >= 28.0) & (keepout_mask[y0:y1, x0:x1] == 0)
        ) | arr_crop
        num_fg, fg_labels, fg_stats, fg_centroids = cv2.connectedComponentsWithStats(
            fg_crop.astype(np.uint8), connectivity=8
        )
        if num_fg > 1:
            overlap_lbls = np.unique(fg_labels[arr_crop])
            overlap_lbls = overlap_lbls[overlap_lbls > 0]
            if len(overlap_lbls) > 0:
                fg_lbl = int(overlap_lbls[np.argmax(fg_stats[overlap_lbls, cv2.CC_STAT_AREA])])
                fg_area = int(fg_stats[fg_lbl, cv2.CC_STAT_AREA])
                max_fg = min(int(0.10 * w * h), max(260, best_area * 5))
                if best_area <= fg_area <= max_fg:
                    fx = (float(fg_centroids[fg_lbl][0]) + x0 + 0.5) / w
                    fy = (float(fg_centroids[fg_lbl][1]) + y0 + 0.5) / h
                    if iso_dist(fx, fy, best_cx, best_cy, eff_aspect) <= 0.08:
                        best_cx, best_cy = fx, fy

    motion_score = min(1.0, (best_area / 60.0) * min(1.0, best_mean_diff / 45.0))
    return (round(best_cx, 4), round(best_cy, 4), round(motion_score, 4))


@dataclass(frozen=True)
class RobotSeed:
    """External (e.g. Gemini VLM) or motion-verified robot pose seed in normalized `[0..1]` coords."""

    x: float
    y: float
    heading_deg: float | None = None
    timestamp_s: float = 0.0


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
      * 100% obstacle- and task-agnostic: excludes dynamic Gemini `keepout_circles` (`radius * 0.92`),
        enforces temporal continuity gating (`last_robot_pos` / `RobotSeed`), and supports
        lighting-invariant motion-delta verification (`observe_motion_delta`) for zero-tape runs.
    """

    def __init__(
        self,
        marker_color: MarkerColor = "yellow",
        *,
        keepout_circles: Sequence[Any] = (),
    ) -> None:
        self.marker_color: MarkerColor = marker_color
        self._keepout_circles: tuple[tuple[float, float, float], ...] = ()
        self.set_keepouts(keepout_circles)
        self._robot_seed: RobotSeed | None = None
        self._last_robot_pos: tuple[float, float] | None = None
        self._last_robot_ts: float = 0.0

    @property
    def keepout_circles(self) -> tuple[tuple[float, float, float], ...]:
        return self._keepout_circles

    def set_keepouts(self, keepouts: Sequence[Any] | None) -> None:
        """Set active obstacle keepout circles excluded from dark fallback and stray highlights."""
        self._keepout_circles = _normalize_keepouts(keepouts)

    def clear_keepouts(self) -> None:
        """Clear all active keepout circles."""
        self._keepout_circles = ()

    @property
    def robot_seed(self) -> RobotSeed | None:
        return self._robot_seed

    @property
    def last_robot_pos(self) -> tuple[float, float] | None:
        return self._last_robot_pos

    @last_robot_pos.setter
    def last_robot_pos(self, pos: tuple[float, float] | None) -> None:
        if pos is None:
            self._last_robot_pos = None
            self._last_robot_ts = 0.0
        else:
            self._last_robot_pos = (
                max(0.0, min(1.0, float(pos[0]))),
                max(0.0, min(1.0, float(pos[1]))),
            )
            self._last_robot_ts = time.monotonic()

    def set_robot_seed(
        self,
        x: float,
        y: float,
        heading_deg: float | None = None,
        *,
        timestamp_s: float | None = None,
    ) -> RobotSeed:
        """Seed expected robot pose (e.g. from Gemini VLM) to anchor temporal continuity gating."""
        sx = round(max(0.0, min(1.0, float(x))), 4)
        sy = round(max(0.0, min(1.0, float(y))), 4)
        sh = round(wrap_angle_deg(float(heading_deg)), 1) if heading_deg is not None else None
        ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
        seed = RobotSeed(x=sx, y=sy, heading_deg=sh, timestamp_s=ts)
        self._robot_seed = seed
        self._last_robot_pos = (sx, sy)
        self._last_robot_ts = ts
        return seed

    def clear_seed(self) -> None:
        """Clear both the explicit robot seed and temporal continuity anchor."""
        self._robot_seed = None
        self._last_robot_pos = None
        self._last_robot_ts = 0.0

    def observe_motion_delta(
        self,
        before_frame: RawFrame,
        after_frame: RawFrame,
        *,
        aspect: float = DEFAULT_ASPECT,
        expected_near: tuple[float, float] | None = None,
        keepouts: Sequence[Any] = (),
    ) -> tuple[float, float, float] | None:
        """Detect the moved robot centroid `(new_x, new_y, motion_score)` between two settled frames."""
        eff_keepouts = _normalize_keepouts(keepouts) if keepouts else self._keepout_circles
        eff_near = expected_near if expected_near is not None else self._last_robot_pos

        result: tuple[float, float, float] | None = None
        if before_frame.bgr is not None and after_frame.bgr is not None:
            result = _detect_motion_centroid_bgr(
                before_frame.bgr,
                after_frame.bgr,
                aspect=aspect,
                expected_near=eff_near,
                keepouts=eff_keepouts,
            )
        elif before_frame.jpeg is not None and after_frame.jpeg is not None:
            cv_handled = False
            try:
                import cv2  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]

                b_bgr = cv2.imdecode(
                    np.frombuffer(before_frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                a_bgr = cv2.imdecode(
                    np.frombuffer(after_frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if b_bgr is not None and a_bgr is not None:
                    cv_handled = True
                    result = _detect_motion_centroid_bgr(
                        b_bgr,
                        a_bgr,
                        aspect=aspect,
                        expected_near=eff_near,
                        keepouts=eff_keepouts,
                    )
            except Exception:
                cv_handled = False
            if not cv_handled:
                b_rgb = decode_jpeg_to_rgb(before_frame.jpeg, TRACK_W, TRACK_H)
                a_rgb = decode_jpeg_to_rgb(after_frame.jpeg, TRACK_W, TRACK_H)
                if b_rgb is not None and a_rgb is not None:
                    result = detect_motion_centroid_rgb(
                        b_rgb,
                        a_rgb,
                        TRACK_W,
                        TRACK_H,
                        aspect=aspect,
                        expected_near=eff_near,
                        keepouts=eff_keepouts,
                    )

        if result is not None:
            self._last_robot_pos = (result[0], result[1])
            self._last_robot_ts = time.monotonic()
        return result

    def observe_frame(
        self,
        frame: RawFrame,
        *,
        keepouts: Sequence[Any] | None = None,
    ) -> ArenaObservation | None:
        """Observe directly from a `RawFrame` (zero-copy BGR fast path when OpenCV is active)."""
        if frame.bgr is not None:
            return self.observe_bgr(frame.bgr, frame_age_ms=frame.age_ms, keepouts=keepouts)
        if frame.jpeg is not None:
            return self.observe_jpeg(frame.jpeg, frame_age_ms=frame.age_ms, keepouts=keepouts)
        return None

    def observe_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        frame_age_ms: float = 0.0,
        keepouts: Sequence[Any] | None = None,
    ) -> ArenaObservation | None:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                return self.observe_bgr(bgr, frame_age_ms=frame_age_ms, keepouts=keepouts)
        except Exception:
            pass

        raw = decode_jpeg_to_rgb(jpeg_bytes, TRACK_W, TRACK_H)
        if raw is None:
            return None
        return self.observe_rgb(
            raw, TRACK_W, TRACK_H, frame_age_ms=frame_age_ms, keepouts=keepouts
        )

    def observe_bgr(
        self,
        bgr: Any,
        *,
        frame_age_ms: float = 0.0,
        keepouts: Sequence[Any] | None = None,
    ) -> ArenaObservation:
        """Fast vectorized OpenCV/NumPy tracker (<5 ms on Raspberry Pi 3B)."""
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
        aspect = (orig_h / orig_w) if orig_w > 0 else DEFAULT_ASPECT
        eff_keepouts = (
            self._keepout_circles if keepouts is None else _normalize_keepouts(keepouts)
        )
        anchor = self._last_robot_pos

        w, h = TRACK_W, TRACK_H
        small = (
            cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            if (orig_w != w or orig_h != h)
            else bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        med_luma = int(np.median(gray))

        # 1) Active keepout mask (any obstacle color/shape supplied dynamically by Gemini)
        keepout_mask = _build_keepout_mask_np(eff_keepouts, w, h, aspect)

        # 2) Dark chassis pixels across FULL frame outside keepout masks
        dark_thresh = max(28, med_luma - 38)
        dark_all = (gray < dark_thresh).astype(np.uint8)
        dark_outside_obs = (
            (dark_all & (1 - keepout_mask)).astype(np.uint8)
            if eff_keepouts
            else dark_all
        )

        # Extract candidate dark chassis blobs once for both anchor anti-hijack & markerless fallback
        dark_candidates: list[tuple[float, float, int]] = []
        num_d_all, _, d_all_stats, d_all_centroids = cv2.connectedComponentsWithStats(
            dark_outside_obs, connectivity=8
        )
        if num_d_all > 1:
            d_order = np.argsort(d_all_stats[1:, cv2.CC_STAT_AREA])[::-1][:20] + 1
            for lbl in d_order:
                area = int(d_all_stats[lbl, cv2.CC_STAT_AREA])
                bx = (float(d_all_centroids[lbl][0]) + 0.5) / w
                by = (float(d_all_centroids[lbl][1]) + 0.5) / h
                d_anc = iso_dist(bx, by, anchor[0], anchor[1], aspect) if anchor is not None else None
                if _near_edge(bx, by):
                    min_px = 8
                elif d_anc is not None and d_anc <= 0.18:
                    min_px = max(12, (w * h) // 1000)
                else:
                    min_px = max(16, (w * h) // 500)
                if area >= min_px:
                    dark_candidates.append((bx, by, area))

        # 3) Front tape marker detection via HSV (with keepout exclusion & continuity gating)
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
            num_m, _, m_stats, m_centroids = cv2.connectedComponentsWithStats(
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
                    in_keepout = bool(eff_keepouts and keepout_mask[py_i, px_i])
                    if in_keepout and area < 45:
                        continue
                    x0, x1 = max(0, px_i - win), min(w, px_i + win + 1)
                    y0, y1 = max(0, py_i - win), min(h, py_i + win + 1)
                    nearby_dark = int(dark_outside_obs[y0:y1, x0:x1].sum())
                    if in_keepout and nearby_dark < 8:
                        continue
                    edge = _near_edge(cx, cy)
                    if edge:
                        if nearby_dark < 2 and area < 4:
                            continue
                    else:
                        if nearby_dark < 5 and area < 12:
                            continue
                    base_score = area * (1.0 + 0.10 * min(nearby_dark, 120))
                    if base_score < 2.0:
                        continue
                    prox = 1.0
                    if anchor is not None:
                        d_anc = iso_dist(cx, cy, anchor[0], anchor[1], aspect)
                        if d_anc > 0.185:
                            has_distinct_anchor_dark = any(
                                iso_dist(bx, by, anchor[0], anchor[1], aspect) <= 0.14
                                and iso_dist(bx, by, cx, cy, aspect) > 0.10
                                for bx, by, _ in dark_candidates
                            )
                            if has_distinct_anchor_dark:
                                continue
                            if d_anc > MAX_FALLBACK_JUMP_ISO and (area < 10 or nearby_dark < 10):
                                continue
                        prox = 1.0 / (1.0 + (d_anc / 0.16) ** 2)
                    score = base_score * prox
                    if score > best_score:
                        best_score = score
                        best_lbl = int(lbl)
                if best_lbl is not None:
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
            elif anchor is not None and iso_dist(mx, my, anchor[0], anchor[1], aspect) > MAX_FALLBACK_JUMP_ISO:
                # Reject distant marker-only jump without a verified local dark chassis
                marker_detected = False
                mx = None
                my = None
                marker_px = 0
            else:
                rx, ry = mx, my
                robot_detected = True

        if not robot_detected and dark_candidates:
            if anchor is not None:
                near_candidates = [
                    (iso_dist(bx, by, anchor[0], anchor[1], aspect), bx, by, area)
                    for bx, by, area in dark_candidates
                ]
                near_candidates = [c for c in near_candidates if c[0] <= MAX_FALLBACK_JUMP_ISO]
                if near_candidates:
                    _, bx, by, area = min(
                        near_candidates,
                        key=lambda c: c[0] - 0.005 * min(1.0, c[3] / 120.0),
                    )
                    rx, ry = bx, by
                    chassis_px = area
                    robot_detected = True
            else:
                bx, by, area = dark_candidates[0]
                rx, ry = bx, by
                chassis_px = area
                robot_detected = True

        if robot_detected and rx is not None and ry is not None:
            self._last_robot_pos = (round(rx, 4), round(ry, 4))
            self._last_robot_ts = time.monotonic()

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
        keepouts: Sequence[Any] | None = None,
    ) -> ArenaObservation:
        """Pure-Python tracker with exact HSV, isotropic 4:3 math, keepout masking, and temporal continuity."""
        aspect = (height / width) if width > 0 else DEFAULT_ASPECT
        eff_keepouts = (
            self._keepout_circles if keepouts is None else _normalize_keepouts(keepouts)
        )
        anchor = self._last_robot_pos

        total_px = width * height
        lumas = [0] * total_px
        marker_pts: list[tuple[int, int]] = []
        detect_marker = self.marker_color != "none"

        for y in range(height):
            row_off = y * width
            for x in range(width):
                idx = row_off + x
                base = idx * 3
                r, g, b = rgb[base], rgb[base + 1], rgb[base + 2]
                lumas[idx] = (77 * r + 150 * g + 29 * b) >> 8
                if detect_marker:
                    h_v, s_v, v_v = _rgb_to_cv_hsv(r, g, b)
                    if _is_marker_hsv(h_v, s_v, v_v, self.marker_color):
                        marker_pts.append((x, y))

        med_luma = sorted(lumas)[total_px // 2]

        # 1) Active keepout pixel mask (task-agnostic, supplied dynamically by Gemini)
        keepout_pixel_mask = _build_keepout_pixel_set(eff_keepouts, width, height, aspect)

        # 2) Dark chassis pixels across FULL frame outside keepout masks
        dark_thresh = max(28, med_luma - 38)
        dark_outside_set: set[tuple[int, int]] = set()
        dark_outside_list: list[tuple[int, int]] = []
        for y in range(height):
            row_off = y * width
            for x in range(width):
                if lumas[row_off + x] < dark_thresh:
                    pt = (x, y)
                    if pt not in keepout_pixel_mask:
                        dark_outside_set.add(pt)
                        dark_outside_list.append(pt)

        # Extract candidate dark chassis blobs once for both anchor anti-hijack & markerless fallback
        dark_candidates: list[tuple[float, float, int]] = []
        for dc in _connected_components(dark_outside_list)[:20]:
            bx, by = _centroid(dc, width, height)
            area = len(dc)
            d_anc = iso_dist(bx, by, anchor[0], anchor[1], aspect) if anchor is not None else None
            if _near_edge(bx, by):
                min_px = 8
            elif d_anc is not None and d_anc <= 0.18:
                min_px = max(12, total_px // 1000)
            else:
                min_px = max(16, total_px // 500)
            if area >= min_px:
                dark_candidates.append((bx, by, area))

        # 3) Front tape marker detection (with keepout exclusion & continuity gating)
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
                area = len(comp)
                cx, cy = _centroid(comp, width, height)
                px_x = min(width - 1, max(0, int(round(cx * width - 0.5))))
                px_y = min(height - 1, max(0, int(round(cy * height - 0.5))))
                in_keepout = (px_x, px_y) in keepout_pixel_mask
                if in_keepout and area < 45:
                    continue
                nearby_dark = 0
                for ny in range(max(0, px_y - win), min(height, px_y + win + 1)):
                    for nx in range(max(0, px_x - win), min(width, px_x + win + 1)):
                        if (nx, ny) in dark_outside_set:
                            nearby_dark += 1
                if in_keepout and nearby_dark < 8:
                    continue
                edge = _near_edge(cx, cy)
                if edge:
                    if nearby_dark < 2 and area < 4:
                        continue
                else:
                    if nearby_dark < 5 and area < 12:
                        continue
                base_score = area * (1.0 + 0.10 * min(nearby_dark, 120))
                if base_score < 2.0:
                    continue
                prox = 1.0
                if anchor is not None:
                    d_anc = iso_dist(cx, cy, anchor[0], anchor[1], aspect)
                    if d_anc > 0.185:
                        has_distinct_anchor_dark = any(
                            iso_dist(bx, by, anchor[0], anchor[1], aspect) <= 0.14
                            and iso_dist(bx, by, cx, cy, aspect) > 0.10
                            for bx, by, _ in dark_candidates
                        )
                        if has_distinct_anchor_dark:
                            continue
                        if d_anc > MAX_FALLBACK_JUMP_ISO and (area < 10 or nearby_dark < 10):
                            continue
                    prox = 1.0 / (1.0 + (d_anc / 0.16) ** 2)
                score = base_score * prox
                if score > best_score:
                    best_score = score
                    best_comp = comp
            if best_comp is not None:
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
            min_local_px = 3 if _near_edge(mx, my) else max(6, total_px // 1600)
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
            elif anchor is not None and iso_dist(mx, my, anchor[0], anchor[1], aspect) > MAX_FALLBACK_JUMP_ISO:
                marker_detected = False
                mx = None
                my = None
                marker_px = 0
            else:
                rx, ry = mx, my
                robot_detected = True

        if not robot_detected and dark_candidates:
            if anchor is not None:
                near_candidates = [
                    (iso_dist(bx, by, anchor[0], anchor[1], aspect), bx, by, area)
                    for bx, by, area in dark_candidates
                ]
                near_candidates = [c for c in near_candidates if c[0] <= MAX_FALLBACK_JUMP_ISO]
                if near_candidates:
                    _, bx, by, area = min(
                        near_candidates,
                        key=lambda c: c[0] - 0.005 * min(1.0, c[3] / 120.0),
                    )
                    rx, ry = bx, by
                    chassis_px = area
                    robot_detected = True
            else:
                bx, by, area = dark_candidates[0]
                rx, ry = bx, by
                chassis_px = area
                robot_detected = True

        if robot_detected and rx is not None and ry is not None:
            self._last_robot_pos = (round(rx, 4), round(ry, 4))
            self._last_robot_ts = time.monotonic()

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
