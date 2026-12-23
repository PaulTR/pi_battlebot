"""Core types, safety states, and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Literal

ChannelMode = Literal["bipolar", "unipolar"]

HARD_MIN_US = 1000
HARD_MAX_US = 2000


class SafetyState(str, Enum):
    """Top-level arming and safety state machine."""

    DISARMED = "DISARMED"
    ARMED = "ARMED"
    ESTOP = "ESTOP"


@dataclass(frozen=True)
class ChannelConfig:
    """Configuration for a single RC channel (1-indexed)."""

    name: str
    index: int  # 1-based channel number (CH1 = 1)
    mode: ChannelMode = "bipolar"
    min_us: int = 1000
    center_us: int = 1500
    max_us: int = 2000
    safe_us: int = 1500
    deadband: float = 0.0
    reverse: bool = False
    slew_us_per_s: float = 0.0

    def validate(self, max_channels: int) -> None:
        if not (1 <= self.index <= max_channels):
            raise ValueError(
                f"Channel '{self.name}' index {self.index} out of range 1..{max_channels}"
            )
        if not (HARD_MIN_US <= self.min_us <= self.center_us <= self.max_us <= HARD_MAX_US):
            raise ValueError(
                f"Channel '{self.name}' endpoints must satisfy "
                f"{HARD_MIN_US} <= min_us ({self.min_us}) <= center_us ({self.center_us}) "
                f"<= max_us ({self.max_us}) <= {HARD_MAX_US}"
            )
        if not (self.min_us <= self.safe_us <= self.max_us):
            raise ValueError(
                f"Channel '{self.name}' safe_us ({self.safe_us}) must lie within "
                f"[{self.min_us}, {self.max_us}]"
            )
        if not (0.0 <= self.deadband < 0.5):
            raise ValueError(
                f"Channel '{self.name}' deadband ({self.deadband}) must be in [0.0, 0.5)"
            )
        if self.slew_us_per_s < 0.0:
            raise ValueError(
                f"Channel '{self.name}' slew_us_per_s ({self.slew_us_per_s}) must be >= 0"
            )


@dataclass(frozen=True)
class PPMConfig:
    """Hardware PPM waveform and loop settings."""

    gpio: int = 18
    channel_count: int = 6
    frame_length_us: int = 20000
    pulse_length_us: int = 400
    positive_polarity: bool = False
    burst_frames: int = 2
    tx_rate_hz: float = 50.0

    def validate(self) -> None:
        if not (4 <= self.channel_count <= 8):
            raise ValueError(f"channel_count must be 4..8, got {self.channel_count}")
        if not (100 <= self.pulse_length_us <= 600):
            raise ValueError(f"pulse_length_us must be 100..600 us, got {self.pulse_length_us}")
        min_frame = self.channel_count * HARD_MAX_US + self.pulse_length_us + 3000
        if self.frame_length_us < min_frame:
            raise ValueError(
                f"frame_length_us ({self.frame_length_us}) too short for {self.channel_count} ch; "
                f"need >= {min_frame} us to preserve >= 3000 us sync gap"
            )
        if not (1 <= self.burst_frames <= 10):
            raise ValueError(
                f"burst_frames must be 1..10 for fast finite-burst crash cutoff, got {self.burst_frames}"
            )
        if not (20.0 <= self.tx_rate_hz <= 100.0):
            raise ValueError(f"tx_rate_hz must be 20..100 Hz, got {self.tx_rate_hz}")


@dataclass(frozen=True)
class SafetyConfig:
    """Safety interlock and scaling settings."""

    neutral_tolerance: float = 0.05
    throttle_deadman_s: float = 0.18
    steering_deadman_s: float = 0.12
    max_throttle_scale: float = 1.0
    max_steering_scale: float = 1.0
    max_weapon_scale: float = 1.0

    @property
    def drive_deadman_s(self) -> float:
        return max(self.throttle_deadman_s, self.steering_deadman_s)

    def validate(self) -> None:
        if not (0.0 < self.neutral_tolerance <= 0.25):
            raise ValueError("neutral_tolerance must be in (0.0, 0.25]")
        if self.throttle_deadman_s <= 0.0:
            raise ValueError("throttle_deadman_s must be > 0")
        if self.steering_deadman_s <= 0.0:
            raise ValueError("steering_deadman_s must be > 0")
        if not (0.0 < self.max_throttle_scale <= 1.0):
            raise ValueError("max_throttle_scale must be in (0.0, 1.0]")
        if not (0.0 < self.max_steering_scale <= 1.0):
            raise ValueError("max_steering_scale must be in (0.0, 1.0]")
        if not (0.0 < self.max_weapon_scale <= 1.0):
            raise ValueError("max_weapon_scale must be in (0.0, 1.0]")


@dataclass(frozen=True)
class CameraConfig:
    """USB UVC webcam capture settings (verified YUYV defaults for Pi 3B)."""

    device: str = "/dev/video0"
    width: int = 640
    height: int = 480
    stream_width: int = 320
    stream_height: int = 240
    stream_fps: int = 15
    jpeg_quality: int = 7  # ffmpeg mjpeg qscale (2=best/large, 7=crisp ~20KB, 12=small)
    palette: str = "YUYV"
    skip_frames: int = 20
    brightness: int = 80
    gain: int = 20
    backlight_compensation: int = 1
    power_line_frequency: int = 2  # 2 = 60 Hz (US), 1 = 50 Hz, 0 = disabled
    floor_corners: tuple[tuple[float, float], ...] | None = None
    warp_file: str = ""

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid camera resolution {self.width}x{self.height}")
        if self.stream_width <= 0 or self.stream_height <= 0:
            raise ValueError(
                f"Invalid stream resolution {self.stream_width}x{self.stream_height}"
            )
        if not (1 <= self.stream_fps <= 30):
            raise ValueError(f"stream_fps must be 1..30, got {self.stream_fps}")
        if self.skip_frames < 0:
            raise ValueError("skip_frames must be >= 0")
        if self.floor_corners is not None:
            if len(self.floor_corners) != 4:
                raise ValueError(
                    f"floor_corners must contain exactly 4 (x, y) pairs, got {len(self.floor_corners)}"
                )
            pts: list[tuple[float, float]] = []
            for idx, pt in enumerate(self.floor_corners):
                if len(pt) != 2:
                    raise ValueError(f"floor_corners[{idx}] must be a 2-element (x, y) pair")
                x, y = float(pt[0]), float(pt[1])
                if not (
                    math.isfinite(x)
                    and math.isfinite(y)
                    and 0.0 <= x <= 1.0
                    and 0.0 <= y <= 1.0
                ):
                    raise ValueError(
                        f"floor_corners[{idx}]=({x}, {y}) must be finite and in [0.0, 1.0]"
                    )
                pts.append((x, y))
            signed_area = 0.5 * sum(
                pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
                for i in range(4)
            )
            if signed_area <= 1e-6:
                raise ValueError(
                    "floor_corners must be 4 non-collinear corners in TL, TR, BR, BL order "
                    "with positive polygon area"
                )
            for i in range(4):
                p0, p1, p2 = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
                cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
                if cross <= 1e-8:
                    raise ValueError(
                        "floor_corners must be strictly convex and non-collinear in "
                        "TL, TR, BR, BL order"
                    )


@dataclass(frozen=True)
class RobotConfig:
    """Complete validated configuration for a robot."""

    name: str
    ppm: PPMConfig
    safety: SafetyConfig
    channels: dict[str, ChannelConfig] = field(default_factory=dict)
    camera: CameraConfig = field(default_factory=CameraConfig)

    def validate(self) -> None:
        self.ppm.validate()
        self.safety.validate()
        self.camera.validate()
        seen_indices: dict[int, str] = {}
        for name, ch in self.channels.items():
            ch.validate(self.ppm.channel_count)
            if ch.index in seen_indices:
                raise ValueError(
                    f"Duplicate channel index {ch.index} for '{seen_indices[ch.index]}' and '{name}'"
                )
            seen_indices[ch.index] = name
        for required in ("steering", "throttle", "weapon"):
            if required not in self.channels:
                raise ValueError(f"Missing required channel config: '{required}'")

    def safe_channels_us(self) -> tuple[int, ...]:
        """Return safe pulse widths in microseconds for all PPM channels (1..N)."""
        values = [1500] * self.ppm.channel_count
        for ch in self.channels.values():
            values[ch.index - 1] = ch.safe_us
        return tuple(values)


@dataclass(frozen=True)
class ChannelFrame:
    """Immutable snapshot of microsecond pulse widths sent to the radio backend."""

    channels_us: tuple[int, ...]
    timestamp_s: float
    safety_state: SafetyState
    weapon_armed: bool
    seq: int = 0
