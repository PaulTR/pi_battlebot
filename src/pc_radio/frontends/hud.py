"""Client-side 640x480 Visual Grounding HUD overlay for Gemini Live (never runs inside daemon).

Draws a crisp, task-agnostic visual coordinate frame onto a copy of each JPEG sent to Gemini:
  - Normalized 0.0-1.0 coordinate grid (0.2, 0.4, 0.6, 0.8) with high-contrast axis labels
  - Safe arena boundary box ([0.12..0.88])
  - Robot pose ring + bold heading arrow + compact `(x, y) hdg°` label
  - Active waypoint path (numbered dots + connecting polyline) & any keepout circles
  - Top status/legend banner (`AGE | CW+ CCW- | 0°-> +90°↓ | SKILL:...`)

Strict invariant: `ArenaTracker` always processes the RAW unannotated frame before `render_hud_jpeg()`
touches a copy for VLM consumption.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HUD_WIDTH = 640
HUD_HEIGHT = 480
DEFAULT_HUD_PATH = Path("/tmp/battlebot_hud.jpg")


def render_hud_jpeg(
    jpeg_bytes: bytes,
    observation: dict[str, Any] | None = None,
    *,
    waypoints: Sequence[tuple[float, float]] = (),
    keepout_circles: Sequence[tuple[float, float, float]] = (),
    skill_status: str = "IDLE",
    frame_age_ms: float | None = None,
    width: int = HUD_WIDTH,
    height: int = HUD_HEIGHT,
    jpeg_quality: int = 82,
    save_path: Path | None = None,
) -> bytes:
    """Render a 640x480 Visual Grounding HUD onto `jpeg_bytes` (OpenCV primary, Pillow fallback)."""
    out_bytes = _render_hud_opencv(
        jpeg_bytes,
        observation,
        waypoints=waypoints,
        keepout_circles=keepout_circles,
        skill_status=skill_status,
        frame_age_ms=frame_age_ms,
        width=width,
        height=height,
        jpeg_quality=jpeg_quality,
    )
    if out_bytes is None:
        out_bytes = _render_hud_pillow(
            jpeg_bytes,
            observation,
            waypoints=waypoints,
            keepout_circles=keepout_circles,
            skill_status=skill_status,
            frame_age_ms=frame_age_ms,
            width=width,
            height=height,
            jpeg_quality=jpeg_quality,
        )
    if out_bytes is None:
        out_bytes = jpeg_bytes

    if save_path is not None:
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = save_path.with_suffix(save_path.suffix + ".tmp")
            tmp.write_bytes(out_bytes)
            tmp.replace(save_path)
        except Exception:
            pass
    return out_bytes


def _render_hud_opencv(
    jpeg_bytes: bytes,
    obs: dict[str, Any] | None,
    *,
    waypoints: Sequence[tuple[float, float]],
    keepout_circles: Sequence[tuple[float, float, float]],
    skill_status: str,
    frame_age_ms: float | None,
    width: int,
    height: int,
    jpeg_quality: int,
) -> bytes | None:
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

    # 1) Subtle 0.2..0.8 coordinate grid + labeled ticks on top X & left Y margins
    overlay = img.copy()
    for t in (0.2, 0.4, 0.6, 0.8):
        px = int(round(t * width))
        py = int(round(t * height))
        cv2.line(overlay, (px, 24), (px, height), (210, 210, 210), 1)
        cv2.line(overlay, (0, py), (width, py), (210, 210, 210), 1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    for t in (0.2, 0.4, 0.6, 0.8):
        px = int(round(t * width))
        py = int(round(t * height))
        lbl = f"{t:.1f}"
        cv2.rectangle(img, (px - 14, 24), (px + 14, 38), (20, 20, 20), -1)
        cv2.putText(img, lbl, (px - 11, 35), font, 0.38, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(img, (2, py - 8), (30, py + 7), (20, 20, 20), -1)
        cv2.putText(img, lbl, (5, py + 4), font, 0.38, (240, 240, 240), 1, cv2.LINE_AA)

    # 2) Safe arena boundary box [0.12..0.88]
    x1, y1 = int(0.12 * width), int(0.12 * height)
    x2, y2 = int(0.88 * width), int(0.88 * height)
    margin = obs.get("min_edge_margin") if obs else None
    box_color = (0, 60, 255) if (margin is not None and margin < 0.12) else (0, 190, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)

    # 3) Optional detected obstacle + caller keepout circles (isotropic radius in frame-width units)
    all_keepouts = list(keepout_circles)
    if obs and obs.get("obstacle_detected") and obs.get("obstacle_pos"):
        ox, oy = obs["obstacle_pos"]
        orad = float(obs.get("obstacle_radius", 0.10))
        all_keepouts.append((float(ox), float(oy), orad))
    for kx, ky, krad in all_keepouts:
        cx, cy = int(round(kx * width)), int(round(ky * height))
        # Isotropic radius in pixels = krad * width (since krad is in frame-width units!)
        r_px = max(8, int(round(krad * width)))
        cv2.circle(img, (cx, cy), r_px, (0, 120, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r_px + int(round(0.06 * width)), (0, 60, 220), 1, cv2.LINE_AA)

    # 4) Active waypoint polyline & numbered targets
    if waypoints:
        pts_px = [(int(round(wx * width)), int(round(wy * height))) for wx, wy in waypoints]
        for i in range(len(pts_px) - 1):
            cv2.line(img, pts_px[i], pts_px[i + 1], (255, 40, 230), 2, cv2.LINE_AA)
        for idx, (wx_px, wy_px) in enumerate(pts_px, start=1):
            cv2.circle(img, (wx_px, wy_px), 9, (255, 40, 230), -1, cv2.LINE_AA)
            cv2.putText(img, str(idx), (wx_px - 4, wy_px + 4), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # 5) Robot open ring + bold isotropic heading arrow + compact tag
    pos_str = "LOST"
    hdg_str = "?"
    if obs and obs.get("robot_detected") and obs.get("robot_pos"):
        rx, ry = float(obs["robot_pos"][0]), float(obs["robot_pos"][1])
        cx, cy = int(round(rx * width)), int(round(ry * height))
        pos_str = f"({rx:.2f},{ry:.2f})"
        cv2.circle(img, (cx, cy), 18, (80, 255, 80), 2, cv2.LINE_AA)
        hdg = obs.get("heading_deg")
        src = obs.get("heading_source", "none")
        if hdg is not None:
            hdg_f = float(hdg)
            hdg_str = f"{hdg_f:+.0f}deg"
            rad = math.radians(hdg_f)
            # Heading angle is isotropic in pixels!
            ax = int(round(cx + 38 * math.cos(rad)))
            ay = int(round(cy + 38 * math.sin(rad)))
            arrow_color = (255, 240, 0) if src != "propagated" else (0, 165, 255)
            cv2.arrowedLine(img, (cx, cy), (ax, ay), arrow_color, 3, cv2.LINE_AA, tipLength=0.32)
        tag = f"BOT {pos_str} {hdg_str}"
        tx = max(4, min(width - 175, cx - 55))
        ty = max(48, cy - 24)
        cv2.rectangle(img, (tx - 3, ty - 13), (tx + len(tag) * 7 + 4, ty + 4), (15, 15, 15), -1)
        cv2.putText(img, tag, (tx, ty), font, 0.40, (80, 255, 180), 1, cv2.LINE_AA)

    # 6) Top status & coordinate convention bar
    cv2.rectangle(img, (0, 0), (width, 22), (18, 18, 18), -1)
    age_s = f"{frame_age_ms:.0f}ms" if frame_age_ms is not None else "-"
    banner = f"SKILL:{skill_status[:18]} | BOT:{pos_str} {hdg_str} | AGE:{age_s} | 0=R +90=D -90=U | CW+ CCW-"
    cv2.putText(img, banner[:96], (6, 15), font, 0.40, (245, 245, 245), 1, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return enc.tobytes() if ok else None


def _render_hud_pillow(
    jpeg_bytes: bytes,
    obs: dict[str, Any] | None,
    *,
    waypoints: Sequence[tuple[float, float]],
    keepout_circles: Sequence[tuple[float, float, float]],
    skill_status: str,
    frame_age_ms: float | None,
    width: int,
    height: int,
    jpeg_quality: int,
) -> bytes | None:
    try:
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    except ImportError:
        return None

    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        img = im.convert("RGB").resize((width, height))
    draw = ImageDraw.Draw(img)

    for t in (0.2, 0.4, 0.6, 0.8):
        px = int(round(t * width))
        py = int(round(t * height))
        draw.line([(px, 22), (px, height)], fill=(140, 140, 140), width=1)
        draw.line([(0, py), (width, py)], fill=(140, 140, 140), width=1)
        draw.rectangle([(px - 12, 23), (px + 12, 35)], fill=(20, 20, 20))
        draw.text((px - 9, 24), f"{t:.1f}", fill=(240, 240, 240))
        draw.rectangle([(2, py - 6), (26, py + 6)], fill=(20, 20, 20))
        draw.text((4, py - 5), f"{t:.1f}", fill=(240, 240, 240))

    draw.rectangle(
        [(int(0.12 * width), int(0.12 * height)), (int(0.88 * width), int(0.88 * height))],
        outline=(255, 190, 0),
        width=1,
    )

    for kx, ky, krad in keepout_circles:
        cx, cy = int(round(kx * width)), int(round(ky * height))
        r_px = max(8, int(round(krad * width)))
        draw.ellipse([(cx - r_px, cy - r_px), (cx + r_px, cy + r_px)], outline=(255, 120, 0), width=2)

    if waypoints:
        pts_px = [(int(round(wx * width)), int(round(wy * height))) for wx, wy in waypoints]
        if len(pts_px) >= 2:
            draw.line(pts_px, fill=(230, 40, 255), width=2)
        for idx, (wx_px, wy_px) in enumerate(pts_px, start=1):
            draw.ellipse([(wx_px - 8, wy_px - 8), (wx_px + 8, wy_px + 8)], fill=(230, 40, 255))
            draw.text((wx_px - 3, wy_px - 5), str(idx), fill=(255, 255, 255))

    pos_str = "LOST"
    hdg_str = "?"
    if obs and obs.get("robot_detected") and obs.get("robot_pos"):
        rx, ry = float(obs["robot_pos"][0]), float(obs["robot_pos"][1])
        cx, cy = int(round(rx * width)), int(round(ry * height))
        pos_str = f"({rx:.2f},{ry:.2f})"
        draw.ellipse([(cx - 18, cy - 18), (cx + 18, cy + 18)], outline=(80, 255, 80), width=2)
        hdg = obs.get("heading_deg")
        if hdg is not None:
            hdg_f = float(hdg)
            hdg_str = f"{hdg_f:+.0f}deg"
            rad = math.radians(hdg_f)
            ax = int(round(cx + 38 * math.cos(rad)))
            ay = int(round(cy + 38 * math.sin(rad)))
            draw.line([(cx, cy), (ax, ay)], fill=(0, 240, 255), width=3)

    draw.rectangle([(0, 0), (width, 20)], fill=(18, 18, 18))
    age_s = f"{frame_age_ms:.0f}ms" if frame_age_ms is not None else "-"
    draw.text(
        (6, 4),
        f"SKILL:{skill_status[:16]} | BOT:{pos_str} {hdg_str} | AGE:{age_s} | CW+ CCW-",
        fill=(245, 245, 245),
    )

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=jpeg_quality)
    return out.getvalue()
