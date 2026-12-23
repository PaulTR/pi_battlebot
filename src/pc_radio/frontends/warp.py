"""Optional 4-point bird's-eye floor homography warp for angled-camera arenas.

Corrects tilted-tripod perspective distortion (vertical foreshortening and non-uniform
top-vs-bottom travel speed) by warping raw camera frames into a true top-down 1:1 floor
map BEFORE both `ArenaTracker` and HUD rendering.

Zero-dependency guarantee:
  * All geometry validation, JSON persistence, and pure-Python 3x3 projective `map_point()`
    run with the Python standard library alone (no NumPy/OpenCV required).
  * `warp_bgr()` and `warp_jpeg()` accelerate via cached `cv2.getPerspectiveTransform` +
    `cv2.warpPerspective` (~1 ms on Raspberry Pi 3B) and degrade to a clean no-op when
    OpenCV/NumPy are unavailable.
  * `render_warp_calibration_grid()` uses OpenCV primary, Pillow fallback, and safe
    passthrough if neither is installed.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_WARP_PATH = Path("/tmp/battlebot_warp.json")

FloorPoint = tuple[float, float]
FloorCorners = tuple[FloorPoint, FloorPoint, FloorPoint, FloorPoint]
HomographyMatrix = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

_CORNER_LABELS = ("TL", "TR", "BR", "BL")
_NEUTRAL_BORDER_BGR = (90, 90, 90)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve small dense square system Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            raise ValueError("Singular homography matrix (corners are collinear or degenerate)")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        inv_pivot = 1.0 / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_pivot

        for r in range(col + 1, n):
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]

    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        val = aug[r][n]
        for j in range(r + 1, n):
            val -= aug[r][j] * sol[j]
        sol[r] = val
    return sol


def _compute_homography_matrix(
    src_corners: Sequence[FloorPoint],
    dst_corners: Sequence[FloorPoint],
) -> HomographyMatrix:
    """Solve exact 3x3 projective homography mapping 4 source points -> 4 dest points (pure Python).

    Centers source coordinates around the quadrilateral centroid before solving so the
    8x8 system is well-conditioned and guaranteed non-singular even if the vanishing line
    passes through the image origin `(0, 0)`.
    """
    cx = sum(p[0] for p in src_corners) * 0.25
    cy = sum(p[1] for p in src_corners) * 0.25

    a: list[list[float]] = []
    b: list[float] = []
    for (x, y), (u, v) in zip(src_corners, dst_corners, strict=True):
        xs = x - cx
        ys = y - cy
        a.append([xs, ys, 1.0, 0.0, 0.0, 0.0, -u * xs, -u * ys])
        b.append(u)
        a.append([0.0, 0.0, 0.0, xs, ys, 1.0, -v * xs, -v * ys])
        b.append(v)

    h00, h01, h02, h10, h11, h12, h20, h21 = _solve_linear_system(a, b)
    # Fold centroid shift back into H: H = H_shifted @ T(-cx, -cy)
    return (
        (h00, h01, h02 - h00 * cx - h01 * cy),
        (h10, h11, h12 - h10 * cx - h11 * cy),
        (h20, h21, 1.0 - h20 * cx - h21 * cy),
    )


def parse_corners_string(raw: str) -> FloorCorners:
    """Parse `'x1,y1;x2,y2;x3,y3;x4,y4'` into 4 normalized `(x, y)` corner pairs."""
    if not isinstance(raw, str):
        raise ValueError(f"Expected corners string, got {type(raw).__name__}")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Corners string cannot be empty")
    parts = [part.strip() for part in cleaned.split(";")]
    if len(parts) != 4:
        raise ValueError(
            f"Expected 4 semicolon-separated 'x,y' corners (TL;TR;BR;BL), got {len(parts)}"
        )

    parsed: list[FloorPoint] = []
    for idx, part in enumerate(parts):
        coords = [c.strip() for c in part.split(",")]
        if len(coords) != 2:
            raise ValueError(
                f"Corner {idx + 1} ({part!r}) must be formatted as 'x,y'"
            )
        try:
            x = float(coords[0])
            y = float(coords[1])
        except ValueError as exc:
            raise ValueError(f"Corner {idx + 1} ({part!r}) has non-numeric coordinates") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Corner {idx + 1} ({part!r}) coordinates must be finite")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(
                f"Corner {idx + 1} ({x}, {y}) must lie within normalized [0.0, 1.0]"
            )
        parsed.append((x, y))
    return (parsed[0], parsed[1], parsed[2], parsed[3])


@dataclass(frozen=True)
class FloorWarp:
    """4-point bird's-eye floor homography mapping angled camera pixels into a top-down plane.

    `corners` must specify the 4 normalized `[0..1]` floor vertices in exact clockwise
    image order `(top_left, top_right, bottom_right, bottom_left)` on the angled image.
    They map onto the rectangle `[margin .. 1-margin] x [margin .. 1-margin]` in the
    warped `out_width x out_height` output so the robot remains visible slightly outside
    the calibrated square.
    """

    corners: FloorCorners
    out_width: int = 640
    out_height: int = 480
    margin: float = 0.08
    _cv2_matrix_cache: dict[tuple[int, int], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _norm_matrix_cache: list[HomographyMatrix] = field(
        default_factory=list, init=False, repr=False, compare=False, hash=False
    )

    @property
    def dest_corners(self) -> FloorCorners:
        """Normalized destination corners `(TL, TR, BR, BL)` on the bird's-eye plane."""
        m = float(self.margin)
        hi = 1.0 - m
        return ((m, m), (hi, m), (hi, hi), (m, hi))

    def validate(self) -> None:
        """Verify 4 distinct convex `[0..1]` corners in TL->TR->BR->BL order and valid output params."""
        if not isinstance(self.corners, (tuple, list)) or len(self.corners) != 4:
            raise ValueError(
                f"FloorWarp.corners must have exactly 4 (x, y) points, got {len(self.corners) if isinstance(self.corners, (tuple, list)) else type(self.corners).__name__}"
            )

        pts: list[FloorPoint] = []
        for idx, pt in enumerate(self.corners):
            if not isinstance(pt, (tuple, list)) or len(pt) != 2:
                raise ValueError(f"FloorWarp.corners[{idx}] must be a 2-element (x, y) pair")
            x, y = float(pt[0]), float(pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"FloorWarp.corners[{idx}] must be finite, got ({x}, {y})")
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"FloorWarp.corners[{idx}]=({x}, {y}) out of normalized [0.0, 1.0] range"
                )
            pts.append((x, y))

        # Verify all 4 points are distinct
        for i in range(4):
            for j in range(i + 1, 4):
                if math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) <= 1e-6:
                    raise ValueError(
                        f"FloorWarp corners {i} and {j} are identical or too close: {pts[i]}"
                    )

        # In image coordinates (+x right, +y down), clockwise TL->TR->BR->BL has positive area
        # and strictly positive consecutive edge cross-products (convex, non-collinear, non-bowtie).
        signed_area = 0.5 * sum(
            pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
            for i in range(4)
        )
        if signed_area <= 1e-6:
            raise ValueError(
                "FloorWarp corners must form a positive-area polygon in TL, TR, BR, BL order "
                f"(got signed area {signed_area:.6f})"
            )

        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            p2 = pts[(i + 2) % 4]
            cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            if cross <= 1e-8:
                raise ValueError(
                    "FloorWarp corners must be strictly convex and non-collinear in "
                    "TL, TR, BR, BL order"
                )

        if isinstance(self.out_width, bool) or self.out_width <= 0:
            raise ValueError(f"out_width must be a positive integer, got {self.out_width!r}")
        if isinstance(self.out_height, bool) or self.out_height <= 0:
            raise ValueError(f"out_height must be a positive integer, got {self.out_height!r}")
        if not math.isfinite(self.margin) or not (0.0 <= self.margin <= 0.35):
            raise ValueError(f"margin must be within [0.0, 0.35], got {self.margin!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize warp configuration to a JSON-friendly dictionary."""
        return {
            "corners": [[float(x), float(y)] for x, y in self.corners],
            "out_width": int(self.out_width),
            "out_height": int(self.out_height),
            "margin": float(self.margin),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FloorWarp:
        """Deserialize and validate a `FloorWarp` from a dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for FloorWarp, got {type(data).__name__}")
        raw_corners = data.get("corners")
        if isinstance(raw_corners, str):
            corners = parse_corners_string(raw_corners)
        elif isinstance(raw_corners, (list, tuple)) and len(raw_corners) == 4:
            pts: list[FloorPoint] = []
            for idx, item in enumerate(raw_corners):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(f"corners[{idx}] must be a 2-element [x, y] pair")
                pts.append((float(item[0]), float(item[1])))
            corners = (pts[0], pts[1], pts[2], pts[3])
        else:
            raise ValueError("FloorWarp dict requires 'corners' with 4 [x, y] pairs")

        warp = cls(
            corners=corners,
            out_width=int(data.get("out_width", 640)),
            out_height=int(data.get("out_height", 480)),
            margin=float(data.get("margin", 0.08)),
        )
        warp.validate()
        return warp

    @staticmethod
    def parse_corners_string(raw: str) -> FloorCorners:
        """Parse `'x1,y1;x2,y2;x3,y3;x4,y4'` into 4 normalized `(x, y)` corner pairs."""
        return parse_corners_string(raw)

    def _get_norm_matrix(self) -> HomographyMatrix:
        if self._norm_matrix_cache:
            return self._norm_matrix_cache[0]
        self.validate()
        mat = _compute_homography_matrix(self.corners, self.dest_corners)
        self._norm_matrix_cache.append(mat)
        return mat

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        """Project a normalized angled-image point `(x, y)` into bird's-eye `[0..1]` space (pure Python)."""
        (h00, h01, h02), (h10, h11, h12), (h20, h21, h22) = self._get_norm_matrix()
        denom = h20 * x + h21 * y + h22
        if abs(denom) < 1e-12:
            raise ValueError(f"Point ({x}, {y}) lies on the vanishing line of the floor homography")
        u = (h00 * x + h01 * y + h02) / denom
        v = (h10 * x + h11 * y + h12) / denom
        return (u, v)

    def _get_cv2_matrix(self, src_w: int, src_h: int, *, cv2: Any, np: Any) -> Any:
        key = (src_w, src_h)
        cached = self._cv2_matrix_cache.get(key)
        if cached is not None:
            return cached
        self.validate()
        src_pts = np.array(
            [[x * src_w, y * src_h] for x, y in self.corners],
            dtype=np.float32,
        )
        dst_pts = np.array(
            [[u * self.out_width, v * self.out_height] for u, v in self.dest_corners],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self._cv2_matrix_cache[key] = matrix
        return matrix

    def warp_bgr(self, bgr: Any) -> Any:
        """Warp an OpenCV BGR image into the top-down floor view (~1 ms on Pi 3B; no-op without cv2)."""
        if bgr is None:
            return None
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return bgr

        shape = getattr(bgr, "shape", None)
        if shape is None or len(shape) < 2:
            return bgr
        src_h, src_w = int(shape[0]), int(shape[1])
        if src_w <= 0 or src_h <= 0:
            return bgr

        matrix = self._get_cv2_matrix(src_w, src_h, cv2=cv2, np=np)
        return cv2.warpPerspective(
            bgr,
            matrix,
            (int(self.out_width), int(self.out_height)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_NEUTRAL_BORDER_BGR,
        )

    def warp_jpeg(self, jpeg_bytes: bytes, *, jpeg_quality: int = 82) -> bytes:
        """Decode JPEG via OpenCV, apply `warp_bgr`, and re-encode (passthrough without cv2)."""
        if not jpeg_bytes:
            return jpeg_bytes
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return jpeg_bytes

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return jpeg_bytes
        warped = self.warp_bgr(bgr)
        ok, enc = cv2.imencode(
            ".jpg",
            warped,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        return enc.tobytes() if ok else jpeg_bytes


def save_floor_warp(warp: FloorWarp, path: str | Path = DEFAULT_WARP_PATH) -> Path:
    """Validate and atomically save a `FloorWarp` configuration to JSON."""
    warp.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(warp.to_dict(), indent=2) + "\n"
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise
    return target.resolve()


def load_floor_warp(path: str | Path = DEFAULT_WARP_PATH) -> FloorWarp | None:
    """Load and validate a `FloorWarp` JSON file, returning `None` if the file does not exist."""
    target = Path(path)
    if not target.is_file():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    return FloorWarp.from_dict(raw)


def render_warp_calibration_grid(
    jpeg_bytes: bytes,
    *,
    corners: Sequence[tuple[float, float]] | None = None,
    save_path: Path | None = None,
    width: int = 640,
    height: int = 480,
    jpeg_quality: int = 85,
) -> bytes:
    """Overlay a fine `0.1..0.9` coordinate grid + optional green corner quad onto raw camera JPEG.

    OpenCV primary, Pillow fallback, safe passthrough if neither is installed.
    """
    out_bytes = _render_grid_opencv(
        jpeg_bytes,
        corners=corners,
        width=width,
        height=height,
        jpeg_quality=jpeg_quality,
    )
    if out_bytes is None:
        out_bytes = _render_grid_pillow(
            jpeg_bytes,
            corners=corners,
            width=width,
            height=height,
            jpeg_quality=jpeg_quality,
        )
    if out_bytes is None:
        out_bytes = jpeg_bytes

    if save_path is not None:
        target = Path(save_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(out_bytes)
            tmp.replace(target)
        except Exception:
            pass
    return out_bytes


def _render_grid_opencv(
    jpeg_bytes: bytes,
    *,
    corners: Sequence[tuple[float, float]] | None,
    width: int,
    height: int,
    jpeg_quality: int,
) -> bytes | None:
    if not jpeg_bytes:
        return None
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return None

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)

    font = cv2.FONT_HERSHEY_SIMPLEX
    ticks = tuple(round(i * 0.1, 1) for i in range(1, 10))

    # Fine 0.1..0.9 blended grid lines (slightly brighter on 0.5 centerlines)
    overlay = img.copy()
    for idx, t in enumerate(ticks, start=1):
        px = int(round(t * width))
        py = int(round(t * height))
        is_major = idx == 5 or idx % 2 == 0
        color = (240, 240, 120) if idx == 5 else ((220, 220, 220) if is_major else (165, 165, 165))
        cv2.line(overlay, (px, 22), (px, height), color, 1)
        cv2.line(overlay, (0, py), (width, py), color, 1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Crisp dark-backed labels along top/bottom X and left/right Y edges
    for t in ticks:
        px = int(round(t * width))
        py = int(round(t * height))
        lbl = f"{t:.1f}"
        # Top X label
        cv2.rectangle(img, (px - 13, 23), (px + 13, 36), (18, 18, 18), -1)
        cv2.putText(img, lbl, (px - 10, 33), font, 0.35, (245, 245, 245), 1, cv2.LINE_AA)
        # Bottom X label
        cv2.rectangle(img, (px - 13, height - 16), (px + 13, height - 2), (18, 18, 18), -1)
        cv2.putText(img, lbl, (px - 10, height - 5), font, 0.35, (245, 245, 245), 1, cv2.LINE_AA)
        # Left Y label
        cv2.rectangle(img, (2, py - 7), (28, py + 7), (18, 18, 18), -1)
        cv2.putText(img, lbl, (5, py + 4), font, 0.35, (245, 245, 245), 1, cv2.LINE_AA)
        # Right Y label
        cv2.rectangle(img, (width - 28, py - 7), (width - 2, py + 7), (18, 18, 18), -1)
        cv2.putText(img, lbl, (width - 25, py + 4), font, 0.35, (245, 245, 245), 1, cv2.LINE_AA)

    # Optional green quadrilateral overlay for candidate corners
    if corners:
        pts_px = [(int(round(float(x) * width)), int(round(float(y) * height))) for x, y in corners]
        quad_color = (60, 255, 60)  # Bright green (BGR)
        n_pts = len(pts_px)
        for i in range(n_pts - 1):
            cv2.line(img, pts_px[i], pts_px[i + 1], quad_color, 2, cv2.LINE_AA)
        if n_pts >= 3:
            cv2.line(img, pts_px[-1], pts_px[0], quad_color, 2, cv2.LINE_AA)
        for idx, ((cx, cy), (px, py)) in enumerate(zip(corners, pts_px, strict=True)):
            cv2.circle(img, (px, py), 6, quad_color, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 8, (15, 15, 15), 1, cv2.LINE_AA)
            name = _CORNER_LABELS[idx] if idx < len(_CORNER_LABELS) else f"P{idx + 1}"
            tag = f"{name}({float(cx):.2f},{float(cy):.2f})"
            tx = max(32, min(width - 130, px + 8))
            ty = max(48, min(height - 22, py - 8))
            cv2.rectangle(img, (tx - 3, ty - 11), (tx + len(tag) * 6 + 4, ty + 4), (15, 15, 15), -1)
            cv2.putText(img, tag, (tx, ty), font, 0.36, quad_color, 1, cv2.LINE_AA)

    # Top legend banner
    cv2.rectangle(img, (0, 0), (width, 21), (18, 18, 18), -1)
    cv2.putText(
        img,
        "FLOOR WARP GRID (0.1 step) | Corners: TL, TR, BR, BL in normalized [0.0..1.0]",
        (6, 14),
        font,
        0.38,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return enc.tobytes() if ok else None


def _render_grid_pillow(
    jpeg_bytes: bytes,
    *,
    corners: Sequence[tuple[float, float]] | None,
    width: int,
    height: int,
    jpeg_quality: int,
) -> bytes | None:
    if not jpeg_bytes:
        return None
    try:
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            img = im.convert("RGB").resize((width, height))
    except Exception:
        return None

    draw = ImageDraw.Draw(img)
    ticks = tuple(round(i * 0.1, 1) for i in range(1, 10))
    for idx, t in enumerate(ticks, start=1):
        px = int(round(t * width))
        py = int(round(t * height))
        line_color = (120, 240, 240) if idx == 5 else ((170, 170, 170) if idx % 2 == 0 else (120, 120, 120))
        draw.line([(px, 21), (px, height)], fill=line_color, width=1)
        draw.line([(0, py), (width, py)], fill=line_color, width=1)
        lbl = f"{t:.1f}"
        draw.rectangle([(px - 11, 22), (px + 11, 34)], fill=(18, 18, 18))
        draw.text((px - 9, 23), lbl, fill=(245, 245, 245))
        draw.rectangle([(px - 11, height - 14), (px + 11, height - 2)], fill=(18, 18, 18))
        draw.text((px - 9, height - 13), lbl, fill=(245, 245, 245))
        draw.rectangle([(2, py - 6), (25, py + 6)], fill=(18, 18, 18))
        draw.text((4, py - 5), lbl, fill=(245, 245, 245))
        draw.rectangle([(width - 25, py - 6), (width - 2, py + 6)], fill=(18, 18, 18))
        draw.text((width - 23, py - 5), lbl, fill=(245, 245, 245))

    if corners:
        pts_px = [(int(round(float(x) * width)), int(round(float(y) * height))) for x, y in corners]
        quad_color = (60, 255, 60)
        if len(pts_px) >= 2:
            poly = pts_px + [pts_px[0]] if len(pts_px) >= 3 else pts_px
            draw.line(poly, fill=quad_color, width=2)
        for idx, ((cx, cy), (px, py)) in enumerate(zip(corners, pts_px, strict=True)):
            draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=quad_color, outline=(15, 15, 15))
            name = _CORNER_LABELS[idx] if idx < len(_CORNER_LABELS) else f"P{idx + 1}"
            tag = f"{name}({float(cx):.2f},{float(cy):.2f})"
            tx = max(30, min(width - 110, px + 8))
            ty = max(38, min(height - 26, py - 12))
            draw.rectangle([(tx - 2, ty - 1), (tx + len(tag) * 6 + 2, ty + 11)], fill=(15, 15, 15))
            draw.text((tx, ty), tag, fill=quad_color)

    draw.rectangle([(0, 0), (width, 20)], fill=(18, 18, 18))
    draw.text(
        (6, 4),
        "FLOOR WARP GRID (0.1 step) | Corners: TL, TR, BR, BL in [0.0..1.0]",
        fill=(245, 245, 245),
    )

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=jpeg_quality)
    return out.getvalue()
