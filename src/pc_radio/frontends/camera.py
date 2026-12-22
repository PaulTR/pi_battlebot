"""USB webcam capture: instant persistent ffmpeg stream + fswebcam fallback."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from pc_radio.core.types import CameraConfig

DEFAULT_SNAP_PATH = Path("/tmp/battlebot_view.jpg")
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


@dataclass(frozen=True)
class SnapResult:
    """Metadata returned after capturing a webcam frame."""

    path: Path
    size_bytes: int
    elapsed_ms: float
    source: str = "fswebcam"


def apply_v4l2_controls(cfg: CameraConfig, brightness: int | None = None) -> None:
    """Apply verified V4L2 lighting controls best-effort (ignores missing v4l2-ctl)."""
    v4l2_bin = shutil.which("v4l2-ctl")
    if v4l2_bin is None:
        return
    eff_brightness = cfg.brightness if brightness is None else brightness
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


def extract_jpegs_from_buffer(buf: bytearray) -> list[bytes]:
    """Extract all complete SOI..EOI JPEG frames from a rolling byte buffer in place."""
    frames: list[bytes] = []
    while True:
        start = buf.find(JPEG_SOI)
        if start == -1:
            # Keep only a trailing 0xFF in case SOI spans two reads
            if buf.endswith(b"\xff"):
                del buf[:-1]
            else:
                buf.clear()
            break
        if start > 0:
            del buf[:start]
        end = buf.find(JPEG_EOI, 2)
        if end == -1:
            break
        frames.append(bytes(buf[: end + 2]))
        del buf[: end + 2]
    return frames


class PersistentCamera:
    """Keeps /dev/video0 open via a lightweight ffmpeg YUYV->MJPEG pipe for ~50 ms snaps.

    Eliminates the ~2.0 second cold-open + 20-frame auto-exposure warmup penalty of fswebcam
    and downscales to compact ~15-25 KB JPEGs for fast Gemini API / Live API streaming.
    """

    def __init__(self, camera: CameraConfig | None = None) -> None:
        self._cfg = camera or CameraConfig()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._frame_time_s = 0.0
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def frame_seq(self) -> int:
        with self._cond:
            return self._frame_seq

    def start(self, warmup_timeout_s: float = 4.0) -> None:
        if self.is_running:
            return
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "ffmpeg is not installed. Run `sudo apt-get install -y ffmpeg` on the Pi."
            )

        apply_v4l2_controls(self._cfg)
        self._stop_event.clear()
        self._error = None

        input_fmt = "yuyv422" if self._cfg.palette.upper() == "YUYV" else "mjpeg"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-f",
            "v4l2",
            "-input_format",
            input_fmt,
            "-video_size",
            f"{self._cfg.width}x{self._cfg.height}",
            "-framerate",
            str(self._cfg.stream_fps),
            "-i",
            self._cfg.device,
            "-vf",
            f"scale={self._cfg.stream_width}:{self._cfg.stream_height}",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            str(self._cfg.jpeg_quality),
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._thread = threading.Thread(
            target=self._reader_loop, name="pc-radio-cam", daemon=True
        )
        self._thread.start()

        # Wait briefly for at least a few frames so auto-exposure is already warm
        deadline = time.monotonic() + warmup_timeout_s
        with self._cond:
            while self._frame_seq < 3 and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.2, remaining))
            if self._error is not None and self._latest_jpeg is None:
                err = self._error
                self.stop()
                raise RuntimeError(f"PersistentCamera failed to start: {err}")

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        buf = bytearray()
        stdout = self._proc.stdout
        while not self._stop_event.is_set():
            chunk = stdout.read(8192)
            if not chunk:
                break
            buf.extend(chunk)
            frames = extract_jpegs_from_buffer(buf)
            if frames:
                now = time.monotonic()
                with self._cond:
                    self._latest_jpeg = frames[-1]
                    self._frame_seq += len(frames)
                    self._frame_time_s = now
                    self._cond.notify_all()
        if not self._stop_event.is_set():
            stderr_msg = ""
            if self._proc and self._proc.stderr:
                try:
                    stderr_msg = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            with self._cond:
                self._error = stderr_msg or "ffmpeg camera stream exited unexpectedly"
                self._cond.notify_all()

    def get_latest_jpeg(
        self,
        *,
        wait_fresh: bool = False,
        min_new_frames: int = 1,
        timeout_s: float = 2.0,
    ) -> bytes:
        """Return the latest JPEG bytes from RAM.

        When `wait_fresh=True`, waits for at least `min_new_frames` newly decoded frames to arrive
        so any stale frames sitting in the kernel V4L2 ring buffer are flushed before returning.
        """
        if not self.is_running:
            raise RuntimeError("PersistentCamera is not running.")
        deadline = time.monotonic() + timeout_s
        steps = max(1, int(min_new_frames))
        with self._cond:
            target_seq = (self._frame_seq + steps) if wait_fresh else max(1, self._frame_seq)
            while self._frame_seq < target_seq or self._latest_jpeg is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._latest_jpeg is not None:
                        return self._latest_jpeg
                    raise TimeoutError(
                        f"Timed out waiting for camera frame ({self._error or 'no frames yet'})"
                    )
                self._cond.wait(timeout=min(0.1, remaining))
            return self._latest_jpeg

    def save_snapshot(
        self,
        out_path: str | Path = DEFAULT_SNAP_PATH,
        *,
        wait_fresh: bool = True,
        min_new_frames: int = 1,
        timeout_s: float = 2.0,
    ) -> SnapResult:
        """Write a fresh warm JPEG frame to disk atomically."""
        t0 = time.monotonic()
        jpeg = self.get_latest_jpeg(
            wait_fresh=wait_fresh, min_new_frames=min_new_frames, timeout_s=timeout_s
        )
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(jpeg)
        tmp.replace(target)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return SnapResult(
            path=target.resolve(),
            size_bytes=len(jpeg),
            elapsed_ms=round(elapsed_ms, 1),
            source="warm_camera",
        )

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._cond:
            self._cond.notify_all()


def snap_camera(
    out_path: str | Path = DEFAULT_SNAP_PATH,
    camera: CameraConfig | None = None,
    *,
    brightness: int | None = None,
    skip_frames: int | None = None,
) -> SnapResult:
    """Capture a single cold JPEG frame via fswebcam (fallback when daemon camera is off)."""
    cfg = camera or CameraConfig()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fswebcam_bin = shutil.which("fswebcam")
    if fswebcam_bin is None:
        raise RuntimeError(
            "fswebcam is not installed. Run `sudo apt-get install -y fswebcam` on the Pi."
        )

    eff_skip = cfg.skip_frames if skip_frames is None else skip_frames
    apply_v4l2_controls(cfg, brightness=brightness)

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
        source="fswebcam",
    )
