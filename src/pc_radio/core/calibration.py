"""Per-channel signal conditioning: deadband, reverse, endpoint mapping, slew, hard clamp."""

from __future__ import annotations

from pc_radio.core.types import HARD_MAX_US, HARD_MIN_US, ChannelConfig


def clamp_float(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def clamp_us(value: float, low: int = HARD_MIN_US, high: int = HARD_MAX_US) -> int:
    return int(round(max(low, min(high, value))))


def apply_deadband(value: float, deadband: float) -> float:
    """Zero small inputs inside deadband and smoothly rescale remaining travel to full range."""
    if deadband <= 0.0:
        return value
    if abs(value) <= deadband:
        return 0.0
    sign = 1.0 if value > 0.0 else -1.0
    return sign * (abs(value) - deadband) / (1.0 - deadband)


def map_normalized_to_us(value: float, cfg: ChannelConfig, scale: float = 1.0) -> int:
    """Map normalized control input to calibrated microsecond pulse width.

    - bipolar: value in [-1.0, +1.0], 0.0 -> center_us, +/-1.0 -> max_us/min_us
    - unipolar: value in [0.0, 1.0], 0.0 -> min_us (-100% OFF), 1.0 -> max_us (+100% FULL)
      (If reverse=True on unipolar, 0.0 -> max_us, 1.0 -> min_us.)
    """
    scale = clamp_float(scale, 0.0, 1.0)

    if cfg.mode == "unipolar":
        v = clamp_float(value, 0.0, 1.0)
        if cfg.deadband > 0.0:
            v = 0.0 if v <= cfg.deadband else (v - cfg.deadband) / (1.0 - cfg.deadband)
        v *= scale
        if cfg.reverse:
            us = cfg.max_us - v * (cfg.max_us - cfg.min_us)
        else:
            us = cfg.min_us + v * (cfg.max_us - cfg.min_us)
        return clamp_us(us, cfg.min_us, cfg.max_us)

    # Bipolar mode
    v = clamp_float(value, -1.0, 1.0)
    v = apply_deadband(v, cfg.deadband)
    v *= scale
    if cfg.reverse:
        v = -v

    if v >= 0.0:
        us = cfg.center_us + v * (cfg.max_us - cfg.center_us)
    else:
        us = cfg.center_us + v * (cfg.center_us - cfg.min_us)
    return clamp_us(us, cfg.min_us, cfg.max_us)


def apply_slew_limit(
    previous_us: int,
    target_us: int,
    safe_us: int,
    slew_us_per_s: float,
    dt_s: float,
    bypass_for_safety: bool = False,
) -> int:
    """Rate-limit pulse changes, ALWAYS bypassing slew when moving toward safe_us or disarming."""
    if bypass_for_safety or slew_us_per_s <= 0.0 or dt_s <= 0.0:
        return target_us

    # Instantaneously allow movement that gets strictly closer to safe_us (faster braking/spin-down)
    prev_dist = abs(previous_us - safe_us)
    target_dist = abs(target_us - safe_us)
    if target_dist < prev_dist:
        return target_us

    max_step = slew_us_per_s * dt_s
    delta = target_us - previous_us
    if abs(delta) <= max_step:
        return target_us
    return int(round(previous_us + (max_step if delta > 0 else -max_step)))
