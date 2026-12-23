"""Low-latency USB webcam capture: OpenCV V4L2 grab-drain thread + visual MAD settle + ffmpeg/fswebcam fallback."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pc_radio.core.types import CameraConfig
from pc_radio.frontends.warp import FloorWarp, load_floor_warp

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
    frame_age_ms: float = 0.0


@dataclass(frozen=True)
class RawFrame:
    """Timestamped frame held in RAM by PersistentCamera."""

    timestamp_s: float
    seq: int
    width: int
    height: int
    bgr: Any | None = None  # numpy.ndarray (H, W, 3) uint8 BGR when OpenCV backend is active
    jpeg: bytes | None = None  # cached/encoded JPEG bytes (always present for ffmpeg backend)
    backend: str = "opencv"

    @property
    def age_ms(self) -> float:
        return max(0.0, (time.monotonic() - self.timestamp_s) * 1000.0)


def read_pi_throttled_status() -> str | None:
    """Read Raspberry Pi `vcgencmd get_throttled` hex flag (0x0 = healthy power/thermals)."""
    vc = shutil.which("vcgencmd")
    if vc is None:
        return None
    try:
        proc = subprocess.run(
            [vc, "get_throttled"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            out = proc.stdout.strip()
            return out.split("=", 1)[-1].strip()
    except Exception:
        return None
    return None


def apply_v4l2_controls(cfg: CameraConfig, brightness: int | None = None) -> None:
    """Apply verified V4L2 lighting/exposure controls individually so unsupported ones never abort the batch."""
    v4l2_bin = shutil.which("v4l2-ctl")
    if v4l2_bin is None:
        return
    eff_brightness = cfg.brightness if brightness is None else brightness
    controls = (
        f"auto_exposure=3",
        f"exposure_dynamic_framerate=0",
        f"power_line_frequency={cfg.power_line_frequency}",
        f"brightness={eff_brightness}",
        f"gain={cfg.gain}",
        f"backlight_compensation={cfg.backlight_compensation}",
    )
    for ctrl in controls:
        subprocess.run(
            [v4l2_bin, "-d", cfg.device, "-c", ctrl],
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


def compute_normalized_luma_mad(prev_bgr: Any, curr_bgr: Any) -> float:
    """Compute mean-normalized luma MAD (0..255) on 80x60 downsampled frames (<0.3 ms in OpenCV/NumPy).

    Subtracting each frame's mean luminance makes visual settle detection immune to indoor
    auto-exposure flicker.
    """
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    g1 = cv2.cvtColor(cv2.resize(prev_bgr, (80, 60)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(cv2.resize(curr_bgr, (80, 60)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 -= float(g1.mean())
    g2 -= float(g2.mean())
    return float(np.mean(np.abs(g2 - g1)))


def _encode_bgr_to_jpeg(bgr: Any, *, width: int | None = None, height: int | None = None, quality: int = 82) -> bytes:
    import cv2  # type: ignore[import-not-found]

    frame = bgr
    if width and height and (frame.shape[1] != width or frame.shape[0] != height):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return enc.tobytes()


class PersistentCamera:
    """Zero-backlog USB camera stream for <100 ms local tracking and on-demand JPEG snaps.

    Backend selection:
      1. Primary: OpenCV V4L2 (`cv2.VideoCapture(dev, CAP_V4L2)`) with `CAP_PROP_BUFFERSIZE = 1`
         and a continuous `cap.grab()` background thread. Auto-negotiates 30 fps MJPG (validated
         non-black `median_luma > 10`) or YUYV so local tracking runs with ZERO JPEG encode/decode.
      2. Fallback: Low-delay `ffmpeg` V4L2 pipe (`-threads 1 -thread_queue_size 2 -fflags nobuffer`)
         when OpenCV is not installed.
    """

    def __init__(
        self,
        camera: CameraConfig | None = None,
        floor_warp: FloorWarp | None = None,
    ) -> None:
        self._cfg = camera or CameraConfig()
        self._cap: Any | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._latest_frame: RawFrame | None = None
        self._frame_seq = 0
        self._frame_times: list[float] = []
        self._error: str | None = None
        self._backend_name = "stopped"
        self._negotiated_mode = ""
        self._floor_warp: FloorWarp | None = None

        if floor_warp is not None:
            floor_warp.validate()
            self._floor_warp = floor_warp
        elif self._cfg.floor_corners is not None:
            fc = self._cfg.floor_corners
            if len(fc) != 4:
                raise ValueError(
                    f"CameraConfig.floor_corners must have 4 corners, got {len(fc)}"
                )
            auto_warp = FloorWarp(
                corners=(
                    (float(fc[0][0]), float(fc[0][1])),
                    (float(fc[1][0]), float(fc[1][1])),
                    (float(fc[2][0]), float(fc[2][1])),
                    (float(fc[3][0]), float(fc[3][1])),
                ),
                out_width=self._cfg.width,
                out_height=self._cfg.height,
            )
            auto_warp.validate()
            self._floor_warp = auto_warp
        elif self._cfg.warp_file:
            self._floor_warp = load_floor_warp(Path(self._cfg.warp_file))

    @property
    def floor_warp(self) -> FloorWarp | None:
        """Current active bird's-eye floor homography, or `None` if unwarped."""
        with self._cond:
            return self._floor_warp

    @property
    def warp_enabled(self) -> bool:
        """True when a floor homography warp is configured on this camera."""
        with self._cond:
            return self._floor_warp is not None

    def set_floor_warp(self, warp: FloorWarp | None) -> None:
        """Thread-safely enable, replace, or disable (`None`) live floor homography warping."""
        if warp is not None:
            warp.validate()
        with self._cond:
            self._floor_warp = warp

    @property
    def is_running(self) -> bool:
        if self._cap is not None and self._thread is not None and self._thread.is_alive():
            return True
        return self._proc is not None and self._proc.poll() is None

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def negotiated_mode(self) -> str:
        return self._negotiated_mode

    @property
    def frame_seq(self) -> int:
        with self._cond:
            return self._frame_seq

    @property
    def measured_fps(self) -> float:
        with self._cond:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            if span <= 1e-6:
                return 0.0
            return round((len(self._frame_times) - 1) / span, 1)

    def start(self, warmup_timeout_s: float = 4.0) -> None:
        if self.is_running:
            return
        apply_v4l2_controls(self._cfg)
        self._stop_event.clear()
        self._error = None
        self._frame_times.clear()

        if self._try_start_opencv(warmup_timeout_s=warmup_timeout_s):
            return
        self._start_ffmpeg(warmup_timeout_s=warmup_timeout_s)

    def _try_start_opencv(self, warmup_timeout_s: float) -> bool:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return False

        dev: str | int = self._cfg.device
        # Try 30 fps MJPG first (low USB bandwidth ~2.5 MB/s on Pi 3B; validated non-black!),
        # then fall back to raw YUYV @ 30 fps / configured fps.
        candidates = [
            ("MJPG", 640, 480, 30),
            ("YUYV", 320, 240, 30),
            ("YUYV", self._cfg.width, self._cfg.height, 30),
            ("YUYV", self._cfg.width, self._cfg.height, self._cfg.stream_fps),
        ]
        chosen_cap = None
        chosen_mode = ""

        for fourcc_str, req_w, req_h, req_fps in candidates:
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_FPS, req_fps)
            apply_v4l2_controls(self._cfg)

            # Warm up a few grabs and validate non-black output (guards against broken MJPG sensors)
            good_frame = None
            for _ in range(10):
                if cap.grab():
                    ok, img = cap.retrieve()
                    if ok and img is not None and img.size > 0:
                        good_frame = img
            if good_frame is None:
                cap.release()
                continue

            med_luma = int(np.median(cv2.cvtColor(good_frame, cv2.COLOR_BGR2GRAY)))
            if med_luma <= 10:
                cap.release()
                continue

            act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or good_frame.shape[1]
            act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or good_frame.shape[0]
            act_fps = int(round(cap.get(cv2.CAP_PROP_FPS) or req_fps))
            chosen_cap = cap
            chosen_mode = f"{act_w}x{act_h} {fourcc_str}@{act_fps}fps"
            with self._cond:
                warp = self._floor_warp
            stored_frame = warp.warp_bgr(good_frame) if warp is not None else good_frame
            with self._cond:
                now = time.monotonic()
                self._frame_seq += 1
                self._latest_frame = RawFrame(
                    timestamp_s=now,
                    seq=self._frame_seq,
                    width=int(stored_frame.shape[1]),
                    height=int(stored_frame.shape[0]),
                    bgr=stored_frame,
                    jpeg=None,
                    backend="opencv",
                )
                self._frame_times.append(now)
            break

        if chosen_cap is None:
            return False

        self._cap = chosen_cap
        self._backend_name = "opencv"
        self._negotiated_mode = chosen_mode
        self._thread = threading.Thread(
            target=self._opencv_reader_loop, name="pc-radio-cam-cv2", daemon=True
        )
        self._thread.start()

        deadline = time.monotonic() + warmup_timeout_s
        with self._cond:
            while self._frame_seq < 3 and self._error is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(0.1, rem))
        return True

    def _opencv_reader_loop(self) -> None:
        assert self._cap is not None
        cap = self._cap
        while not self._stop_event.is_set():
            if not cap.grab():
                time.sleep(0.005)
                continue
            capture_ts = time.monotonic()
            ok, bgr = cap.retrieve()
            if not ok or bgr is None:
                continue
            with self._cond:
                warp = self._floor_warp
            if warp is not None:
                bgr = warp.warp_bgr(bgr)
            with self._cond:
                self._frame_seq += 1
                self._latest_frame = RawFrame(
                    timestamp_s=capture_ts,
                    seq=self._frame_seq,
                    width=int(bgr.shape[1]),
                    height=int(bgr.shape[0]),
                    bgr=bgr,
                    jpeg=None,
                    backend="opencv",
                )
                self._frame_times.append(capture_ts)
                if len(self._frame_times) > 30:
                    del self._frame_times[:-30]
                self._cond.notify_all()

    def _start_ffmpeg(self, warmup_timeout_s: float) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "Neither python3-opencv nor ffmpeg is available. "
                "On Pi run: `sudo apt-get install -y python3-opencv python3-numpy ffmpeg`"
            )

        input_fmt = "yuyv422" if self._cfg.palette.upper() == "YUYV" else "mjpeg"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-thread_queue_size",
            "2",
            "-fflags",
            "nobuffer+discardcorrupt",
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
            f"scale={self._cfg.stream_width}:{self._cfg.stream_height}:flags=fast_bilinear",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            str(self._cfg.jpeg_quality),
            "-avioflags",
            "direct",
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
        self._backend_name = "ffmpeg"
        self._negotiated_mode = (
            f"{self._cfg.stream_width}x{self._cfg.stream_height} ffmpeg-{input_fmt}@{self._cfg.stream_fps}fps"
        )
        self._thread = threading.Thread(
            target=self._ffmpeg_reader_loop, name="pc-radio-cam-ff", daemon=True
        )
        self._thread.start()

        deadline = time.monotonic() + warmup_timeout_s
        with self._cond:
            while self._frame_seq < 3 and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.2, remaining))
            if self._error is not None and self._latest_frame is None:
                err = self._error
                self.stop()
                raise RuntimeError(f"PersistentCamera failed to start: {err}")

    def _ffmpeg_reader_loop(self) -> None:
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
                latest_jpeg = frames[-1]
                frame_w = self._cfg.stream_width
                frame_h = self._cfg.stream_height
                with self._cond:
                    warp = self._floor_warp
                if warp is not None:
                    warped_jpeg = warp.warp_jpeg(latest_jpeg)
                    if warped_jpeg is not latest_jpeg:
                        latest_jpeg = warped_jpeg
                        frame_w = warp.out_width
                        frame_h = warp.out_height
                with self._cond:
                    # Only advance seq by 1 per read batch so draining buffered pipe bursts
                    # cannot fool min_new_frames into counting stale frames as fresh!
                    self._frame_seq += 1
                    self._latest_frame = RawFrame(
                        timestamp_s=now,
                        seq=self._frame_seq,
                        width=frame_w,
                        height=frame_h,
                        bgr=None,
                        jpeg=latest_jpeg,
                        backend="ffmpeg",
                    )
                    self._frame_times.append(now)
                    if len(self._frame_times) > 30:
                        del self._frame_times[:-30]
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

    def get_latest_frame(
        self,
        *,
        wait_fresh: bool = False,
        min_new_frames: int = 1,
        min_timestamp_s: float = 0.0,
        timeout_s: float = 2.0,
    ) -> RawFrame:
        """Return the latest timestamped RawFrame (zero-copy BGR when OpenCV backend is active)."""
        if not self.is_running:
            raise RuntimeError("PersistentCamera is not running.")
        deadline = time.monotonic() + timeout_s
        steps = max(1, int(min_new_frames))
        with self._cond:
            target_seq = (self._frame_seq + steps) if wait_fresh else max(1, self._frame_seq)
            while (
                self._latest_frame is None
                or self._frame_seq < target_seq
                or self._latest_frame.timestamp_s < min_timestamp_s
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._latest_frame is not None:
                        return self._latest_frame
                    raise TimeoutError(
                        f"Timed out waiting for camera frame ({self._error or 'no frames yet'})"
                    )
                self._cond.wait(timeout=min(0.05, remaining))
            return self._latest_frame

    def wait_until_settled(
        self,
        *,
        min_after_ts: float,
        mad_thresh: float = 2.0,
        quiet_frames: int = 2,
        max_wait_s: float = 0.55,
    ) -> tuple[RawFrame, float]:
        """Wait until camera frames strictly after `min_after_ts` are visually stationary (MAD < thresh).

        Returns `(settled_frame, settle_elapsed_s)`. Replaces blind sleep + flush_frames with
        provable post-motion visual settlement (~120-180 ms typical on OpenCV 30 fps V4L2).
        """
        t0 = time.monotonic()
        deadline = t0 + max_wait_s
        # Wait for first frame captured strictly after motion ended + small RF/coast margin
        barrier = min_after_ts + 0.05
        prev = self.get_latest_frame(
            wait_fresh=True,
            min_new_frames=1,
            min_timestamp_s=barrier,
            timeout_s=max(0.15, deadline - time.monotonic()),
        )

        # If running ffmpeg fallback (no BGR in RAM), flush 3 fresh post-barrier frames cleanly
        if prev.bgr is None:
            settled = self.get_latest_frame(
                wait_fresh=True,
                min_new_frames=3,
                min_timestamp_s=barrier,
                timeout_s=max(0.15, deadline - time.monotonic()),
            )
            return settled, round(time.monotonic() - t0, 3)

        quiet_streak = 0
        latest = prev
        while time.monotonic() < deadline:
            rem = deadline - time.monotonic()
            if rem <= 0.01:
                break
            curr = self.get_latest_frame(
                wait_fresh=True,
                min_new_frames=1,
                timeout_s=min(0.15, rem),
            )
            if curr.bgr is not None and latest.bgr is not None:
                mad = compute_normalized_luma_mad(latest.bgr, curr.bgr)
                if mad < mad_thresh:
                    quiet_streak += 1
                else:
                    quiet_streak = 0
            latest = curr
            if quiet_streak >= quiet_frames:
                break
        return latest, round(time.monotonic() - t0, 3)

    def get_latest_jpeg(
        self,
        *,
        wait_fresh: bool = False,
        min_new_frames: int = 1,
        min_timestamp_s: float = 0.0,
        timeout_s: float = 2.0,
        jpeg_quality: int = 82,
    ) -> bytes:
        """Return JPEG bytes for the latest frame (encodes on-demand for OpenCV frames)."""
        frame = self.get_latest_frame(
            wait_fresh=wait_fresh,
            min_new_frames=min_new_frames,
            min_timestamp_s=min_timestamp_s,
            timeout_s=timeout_s,
        )
        if frame.jpeg is not None:
            return frame.jpeg
        assert frame.bgr is not None
        return _encode_bgr_to_jpeg(frame.bgr, quality=jpeg_quality)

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
        frame = self.get_latest_frame(
            wait_fresh=wait_fresh, min_new_frames=min_new_frames, timeout_s=timeout_s
        )
        jpeg = (
            frame.jpeg
            if frame.jpeg is not None
            else _encode_bgr_to_jpeg(frame.bgr, quality=82)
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
            source=f"warm_camera_{self._backend_name}",
            frame_age_ms=round(frame.age_ms, 1),
        )

    def stop(self) -> None:
        self._stop_event.set()
        cap = self._cap
        self._cap = None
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
            self._thread.join(timeout=1.5)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._backend_name = "stopped"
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
