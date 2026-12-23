"""TOML configuration loader and defaults for pc-radio."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pc_radio.core.types import CameraConfig, ChannelConfig, PPMConfig, RobotConfig, SafetyConfig

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "combat_bot.toml"


def default_malenki_hv_config() -> RobotConfig:
    """Built-in safe default config for Turnabot Malenki-HV (CH3 weapon -100% = 1000 us OFF)."""
    cfg = RobotConfig(
        name="malenki-hv-combat-bot",
        ppm=PPMConfig(),
        safety=SafetyConfig(),
        channels={
            "steering": ChannelConfig(
                name="steering", index=1, mode="bipolar", safe_us=1500, deadband=0.03
            ),
            "throttle": ChannelConfig(
                name="throttle", index=2, mode="bipolar", safe_us=1500, deadband=0.03
            ),
            "weapon": ChannelConfig(
                name="weapon",
                index=3,
                mode="unipolar",
                min_us=1000,
                center_us=1500,
                max_us=2000,
                safe_us=1000,
                slew_us_per_s=2000.0,
            ),
            "aux4": ChannelConfig(name="aux4", index=4, mode="bipolar", safe_us=1500),
            "aux5": ChannelConfig(name="aux5", index=5, mode="bipolar", safe_us=1500),
            "aux6": ChannelConfig(name="aux6", index=6, mode="bipolar", safe_us=1500),
        },
    )
    cfg.validate()
    return cfg


def load_robot_config(path: str | Path | None = None) -> RobotConfig:
    """Load and validate a RobotConfig from a TOML file (or built-in default)."""
    if path is None:
        if DEFAULT_CONFIG_PATH.is_file():
            path = DEFAULT_CONFIG_PATH
        else:
            return default_malenki_hv_config()

    config_path = Path(path)
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    robot_sec = raw.get("robot", {})
    ppm_sec = raw.get("ppm", {})
    safety_sec = raw.get("safety", {})
    camera_sec = raw.get("camera", {})
    channels_sec = raw.get("channels", {})

    ppm = PPMConfig(
        gpio=int(ppm_sec.get("gpio", 18)),
        channel_count=int(ppm_sec.get("channel_count", 6)),
        frame_length_us=int(ppm_sec.get("frame_length_us", 22500)),
        pulse_length_us=int(ppm_sec.get("pulse_length_us", 300)),
        positive_polarity=bool(ppm_sec.get("positive_polarity", True)),
        burst_frames=int(ppm_sec.get("burst_frames", 8)),
        tx_rate_hz=float(ppm_sec.get("tx_rate_hz", 50.0)),
    )

    legacy_drive = float(safety_sec.get("max_drive_scale", 1.0))
    legacy_deadman = safety_sec.get("drive_deadman_s")
    safety = SafetyConfig(
        neutral_tolerance=float(safety_sec.get("neutral_tolerance", 0.05)),
        throttle_deadman_s=float(
            safety_sec.get(
                "throttle_deadman_s", 0.18 if legacy_deadman is None else legacy_deadman
            )
        ),
        steering_deadman_s=float(
            safety_sec.get(
                "steering_deadman_s", 0.12 if legacy_deadman is None else legacy_deadman
            )
        ),
        max_throttle_scale=float(safety_sec.get("max_throttle_scale", legacy_drive)),
        max_steering_scale=float(safety_sec.get("max_steering_scale", legacy_drive)),
        max_weapon_scale=float(safety_sec.get("max_weapon_scale", 1.0)),
    )

    channels: dict[str, ChannelConfig] = {}
    for ch_name, ch_data in channels_sec.items():
        channels[ch_name] = ChannelConfig(
            name=ch_name,
            index=int(ch_data["index"]),
            mode=str(ch_data.get("mode", "bipolar")),  # type: ignore[arg-type]
            min_us=int(ch_data.get("min_us", 1000)),
            center_us=int(ch_data.get("center_us", 1500)),
            max_us=int(ch_data.get("max_us", 2000)),
            safe_us=int(ch_data.get("safe_us", 1500)),
            deadband=float(ch_data.get("deadband", 0.0)),
            reverse=bool(ch_data.get("reverse", False)),
            slew_us_per_s=float(ch_data.get("slew_us_per_s", 0.0)),
        )

    raw_floor_corners = camera_sec.get("floor_corners")
    floor_corners: tuple[tuple[float, float], ...] | None = None
    if raw_floor_corners is not None:
        if isinstance(raw_floor_corners, str):
            parts = [part.strip() for part in raw_floor_corners.strip().split(";")]
            parsed_pts: list[tuple[float, float]] = []
            for idx, part in enumerate(parts):
                coords = [c.strip() for c in part.split(",")]
                if len(coords) != 2:
                    raise ValueError(
                        f"camera.floor_corners entry {idx + 1} ({part!r}) must be 'x,y'"
                    )
                parsed_pts.append((float(coords[0]), float(coords[1])))
            floor_corners = tuple(parsed_pts)
        elif isinstance(raw_floor_corners, list):
            parsed_pts = []
            for idx, item in enumerate(raw_floor_corners):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(
                        f"camera.floor_corners[{idx}] must be a [x, y] pair, got {item!r}"
                    )
                parsed_pts.append((float(item[0]), float(item[1])))
            floor_corners = tuple(parsed_pts)
        else:
            raise ValueError(
                "camera.floor_corners must be a list of 4 [x, y] pairs, "
                f"got {type(raw_floor_corners).__name__}"
            )

    camera = CameraConfig(
        device=str(camera_sec.get("device", "/dev/video0")),
        width=int(camera_sec.get("width", 640)),
        height=int(camera_sec.get("height", 480)),
        stream_width=int(camera_sec.get("stream_width", 320)),
        stream_height=int(camera_sec.get("stream_height", 240)),
        stream_fps=int(camera_sec.get("stream_fps", 15)),
        jpeg_quality=int(camera_sec.get("jpeg_quality", 7)),
        palette=str(camera_sec.get("palette", "YUYV")),
        skip_frames=int(camera_sec.get("skip_frames", 20)),
        brightness=int(camera_sec.get("brightness", 80)),
        gain=int(camera_sec.get("gain", 20)),
        backlight_compensation=int(camera_sec.get("backlight_compensation", 1)),
        power_line_frequency=int(camera_sec.get("power_line_frequency", 2)),
        floor_corners=floor_corners,
        warp_file=str(camera_sec.get("warp_file", "")).strip(),
    )

    cfg = RobotConfig(
        name=str(robot_sec.get("name", config_path.stem)),
        ppm=ppm,
        safety=safety,
        channels=channels,
        camera=camera,
    )
    cfg.validate()
    return cfg
