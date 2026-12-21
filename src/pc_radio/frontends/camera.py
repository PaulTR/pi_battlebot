"""USB webcam snapshot wrapper using verified V4L2 YUYV settings for Raspberry Pi."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from pc_radio.core.types import CameraConfig

DEFAULT_SNAP_PATH = Path("/tmp/battlebot_view.jpg")


@dataclass(frozen=True)
class SnapResult:
    """Metadata returned after capturing a webcam frame."""

    path: Path
    size_bytes: int
    elapsed_ms: float


def snap_camera(
    out_path: str | Path = DEFAULT_SNAP_PATH,
    camera: CameraConfig | None = None,
    *,
    brightness: int | None = None,
    skip_frames: int | None = None,
) -> SnapResult:
    """Capture a single JPEG frame from the USB webcam using V4L2 + fswebcam."""
    cfg = camera or CameraConfig()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fswebcam_bin = shutil.which("fswebcam")
    if fswebcam_bin is None:
        raise RuntimeError(
            "fswebcam is not installed. Run `sudo apt-get install -y fswebcam` on the Pi."
        )

    eff_brightness = cfg.brightness if brightness is None else brightness
    eff_skip = cfg.skip_frames if skip_frames is None else skip_frames

    # Apply V4L2 lighting controls best-effort before capturing
    v4l2_bin = shutil.which("v4l2-ctl")
    if v4l2_bin is not None:
        ctrl_str = (
            f"auto_exposure=3,"
            f"power_line_frequency={cfg.power_line_frequency},"
            f"brightness={eff_brightness},"
            f"gain={cfg.gain},"
            f"backlight_compensation={cfg.backlight_compensation}"
        )
        subprocess.run(
            [v4l2_bin, "-d", cfg.device, "-c", ctrl_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    t0 = time.monotonic()
    cmd = [
        fswebcam_bin,
        "-d",
        cfg.device,
        "-r",
        f"{cfg.width}x{cfg.height}",
        "-p",
        cfg.palette,
        "--no-banner",
        "-S",
        str(eff_skip),
        str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not target.is_file():
        raise RuntimeError(
            f"fswebcam failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return SnapResult(
        path=target.resolve(),
        size_bytes=target.stat().st_size,
        elapsed_ms=round(elapsed_ms, 1),
    )
