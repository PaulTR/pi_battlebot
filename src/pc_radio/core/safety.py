"""Combat-robot safety state machine with independent weapon interlock and E-stop latch."""

from __future__ import annotations

import threading
import time

from pc_radio.core.calibration import apply_slew_limit, clamp_float, map_normalized_to_us
from pc_radio.core.types import ChannelFrame, RobotConfig, SafetyState


class SafetyInterlockError(RuntimeError):
    """Raised when an unsafe state transition is attempted (e.g., arming with non-zero throttle)."""


class SafetyController:
    """Thread-safe controller enforcing DISARMED / ARMED / ESTOP + separate weapon interlock.

    Safety invariants:
    1. Boots DISARMED with weapon_armed=False; always outputs safe_us (CH3=1000 us OFF).
    2. Arming drive requires all drive inputs within neutral_tolerance AND weapon == 0.0.
    3. Weapon can ONLY emit > safe_us when state == ARMED AND weapon_armed == True.
    4. E-stop latches SafetyState.ESTOP, immediately disarms weapon, zeroes all targets,
       and requires explicit reset_estop() before re-arming.
    5. Disarming or E-stop bypasses slew-rate limiting so weapon/drive cut instantaneously.
    """

    def __init__(self, config: RobotConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._state = SafetyState.DISARMED
        self._weapon_armed = False
        self._steering = 0.0
        self._throttle = 0.0
        self._weapon = 0.0
        self._pulse_throttle = 0.0
        self._pulse_steering = 0.0
        self._pulse_frames_remaining = 0
        self._last_throttle_input_s = 0.0
        self._last_steering_input_s = 0.0
        self._last_step_s = time.monotonic()
        self._current_us = list(config.safe_channels_us())
        self._seq = 0
        self._drive_deadman_enabled = False

    @property
    def config(self) -> RobotConfig:
        return self._config

    @property
    def state(self) -> SafetyState:
        with self._lock:
            return self._state

    @property
    def weapon_armed(self) -> bool:
        with self._lock:
            return self._weapon_armed

    @property
    def pulse_active(self) -> bool:
        with self._lock:
            return self._pulse_frames_remaining > 0

    @property
    def pulse_frames_remaining(self) -> int:
        with self._lock:
            return self._pulse_frames_remaining

    def start_pulse(self, throttle: float, steering: float, n_frames: int) -> None:
        """Queue an exact frame-counted drive pulse (each frame = 20 ms at 50 Hz).

        After `n_frames` stepped frames clock out, drive automatically snaps to neutral (0.0, 0.0)
        on the very next frame with zero timer-polling or burst-quantization jitter.
        """
        frames = int(n_frames)
        if frames < 1:
            raise ValueError(f"n_frames must be >= 1, got {n_frames}")
        with self._lock:
            if self._state != SafetyState.ARMED:
                raise SafetyInterlockError(
                    f"Cannot start pulse in state {self._state.value}; arm drive first."
                )
            self._pulse_throttle = clamp_float(float(throttle), -1.0, 1.0)
            self._pulse_steering = clamp_float(float(steering), -1.0, 1.0)
            self._pulse_frames_remaining = frames
            self._throttle = 0.0
            self._steering = 0.0

    def cancel_pulse(self) -> None:
        """Immediately abort any active frame-counted pulse and snap drive to neutral."""
        with self._lock:
            self._pulse_frames_remaining = 0
            self._pulse_throttle = 0.0
            self._pulse_steering = 0.0
            self._throttle = 0.0
            self._steering = 0.0

    def enable_drive_deadman(self, enabled: bool) -> None:
        """Enable automatic per-axis drive-zeroing if inputs stop arriving (useful for SSH teleop)."""
        with self._lock:
            self._drive_deadman_enabled = enabled
            if enabled:
                now = time.monotonic()
                self._last_throttle_input_s = now
                self._last_steering_input_s = now

    def set_drive(self, throttle: float, steering: float) -> None:
        """Set normalized throttle [-1..1] and steering [-1..1]."""
        with self._lock:
            now = time.monotonic()
            self._pulse_frames_remaining = 0
            self._pulse_throttle = 0.0
            self._pulse_steering = 0.0
            self._throttle = clamp_float(float(throttle), -1.0, 1.0)
            self._steering = clamp_float(float(steering), -1.0, 1.0)
            self._last_throttle_input_s = now
            self._last_steering_input_s = now

    def set_throttle(self, throttle: float) -> None:
        """Set normalized throttle [-1..1] without clearing active steering."""
        with self._lock:
            self._pulse_frames_remaining = 0
            self._throttle = clamp_float(float(throttle), -1.0, 1.0)
            self._last_throttle_input_s = time.monotonic()

    def set_steering(self, steering: float) -> None:
        """Set normalized steering [-1..1] without clearing active throttle."""
        with self._lock:
            self._pulse_frames_remaining = 0
            self._steering = clamp_float(float(steering), -1.0, 1.0)
            self._last_steering_input_s = time.monotonic()

    def set_weapon(self, level: float) -> None:
        """Set normalized weapon command [0.0 .. 1.0] (0.0 = -100% / 1000 us completely OFF)."""
        with self._lock:
            self._weapon = clamp_float(float(level), 0.0, 1.0)

    def get_targets(self) -> tuple[float, float, float]:
        """Return (throttle, steering, weapon) currently requested."""
        with self._lock:
            return (self._throttle, self._steering, self._weapon)

    def arm_drive(self) -> None:
        """Transition DISARMED -> ARMED (drive only; weapon stays disarmed)."""
        with self._lock:
            if self._state == SafetyState.ESTOP:
                raise SafetyInterlockError("Cannot arm while ESTOP is latched; call reset_estop() first.")
            tol = self._config.safety.neutral_tolerance
            if abs(self._throttle) > tol or abs(self._steering) > tol:
                raise SafetyInterlockError(
                    f"Cannot arm drive with non-neutral drive inputs "
                    f"(throttle={self._throttle:.2f}, steering={self._steering:.2f})."
                )
            if self._weapon > 0.0:
                raise SafetyInterlockError(
                    f"Cannot arm drive while weapon command is non-zero ({self._weapon:.2f})."
                )
            self._state = SafetyState.ARMED
            self._weapon_armed = False
            now = time.monotonic()
            self._last_throttle_input_s = now
            self._last_steering_input_s = now

    def arm_weapon(self) -> None:
        """Enable weapon output (requires drive ARMED and weapon command == 0.0)."""
        with self._lock:
            if self._state != SafetyState.ARMED:
                raise SafetyInterlockError(
                    f"Cannot arm weapon in state {self._state.value}; arm drive first."
                )
            if self._weapon > 0.0:
                raise SafetyInterlockError(
                    f"Cannot arm weapon while weapon level is non-zero ({self._weapon:.2f}); "
                    "set weapon to 0.0 first."
                )
            self._weapon_armed = True

    def disarm_weapon(self) -> None:
        """Immediately disarm weapon and zero weapon target (drive remains as-is)."""
        with self._lock:
            self._weapon_armed = False
            self._weapon = 0.0
            weapon_cfg = self._config.channels["weapon"]
            self._current_us[weapon_cfg.index - 1] = weapon_cfg.safe_us

    def disarm(self) -> None:
        """Safely disarm drive and weapon, snapping all outputs to safe_us."""
        with self._lock:
            if self._state != SafetyState.ESTOP:
                self._state = SafetyState.DISARMED
            self._weapon_armed = False
            self._pulse_frames_remaining = 0
            self._pulse_throttle = 0.0
            self._pulse_steering = 0.0
            self._throttle = 0.0
            self._steering = 0.0
            self._weapon = 0.0
            self._current_us = list(self._config.safe_channels_us())

    def estop(self) -> None:
        """Immediately latch ESTOP, disarm weapon, zero targets, and snap to safe_us."""
        with self._lock:
            self._state = SafetyState.ESTOP
            self._weapon_armed = False
            self._pulse_frames_remaining = 0
            self._pulse_throttle = 0.0
            self._pulse_steering = 0.0
            self._throttle = 0.0
            self._steering = 0.0
            self._weapon = 0.0
            self._current_us = list(self._config.safe_channels_us())

    def reset_estop(self) -> None:
        """Clear latched ESTOP -> DISARMED once all targets are at neutral/zero."""
        with self._lock:
            if self._state != SafetyState.ESTOP:
                return
            self._throttle = 0.0
            self._steering = 0.0
            self._weapon = 0.0
            self._weapon_armed = False
            self._current_us = list(self._config.safe_channels_us())
            self._state = SafetyState.DISARMED

    def step(self, now_s: float | None = None) -> ChannelFrame:
        """Compute the next safe ChannelFrame for transmission."""
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            dt = max(0.0, now - self._last_step_s)
            self._last_step_s = now
            self._seq += 1

            safe_us = self._config.safe_channels_us()
            if self._state != SafetyState.ARMED:
                self._current_us = list(safe_us)
                return ChannelFrame(
                    channels_us=tuple(self._current_us),
                    timestamp_s=now,
                    safety_state=self._state,
                    weapon_armed=False,
                    seq=self._seq,
                )

            # Active frame-counted pulse overrides continuous drive targets cleanly for exact N frames
            if self._pulse_frames_remaining > 0:
                throttle_cmd = self._pulse_throttle
                steering_cmd = self._pulse_steering
                self._pulse_frames_remaining -= 1
                if self._pulse_frames_remaining == 0:
                    self._pulse_throttle = 0.0
                    self._pulse_steering = 0.0
            else:
                # Enforce independent SSH teleop throttle & steering pulse deadmans
                throttle_cmd = self._throttle
                steering_cmd = self._steering
                if self._drive_deadman_enabled:
                    if (now - self._last_throttle_input_s) > self._config.safety.throttle_deadman_s:
                        throttle_cmd = 0.0
                        self._throttle = 0.0
                    if (now - self._last_steering_input_s) > self._config.safety.steering_deadman_s:
                        steering_cmd = 0.0
                        self._steering = 0.0

            next_us = list(safe_us)

            # Steering (CH1) & Throttle (CH2) with independent scaling
            drive_axes = (
                ("steering", steering_cmd, self._config.safety.max_steering_scale),
                ("throttle", throttle_cmd, self._config.safety.max_throttle_scale),
            )
            for name, raw_val, axis_scale in drive_axes:
                ch_cfg = self._config.channels[name]
                idx = ch_cfg.index - 1
                target = map_normalized_to_us(raw_val, ch_cfg, scale=axis_scale)
                next_us[idx] = apply_slew_limit(
                    previous_us=self._current_us[idx],
                    target_us=target,
                    safe_us=ch_cfg.safe_us,
                    slew_us_per_s=ch_cfg.slew_us_per_s,
                    dt_s=dt,
                    bypass_for_safety=False,
                )

            # Weapon (CH3): HARD-LOCKED to safe_us (1000 us) unless weapon_armed is True
            w_cfg = self._config.channels["weapon"]
            w_idx = w_cfg.index - 1
            if not self._weapon_armed:
                next_us[w_idx] = w_cfg.safe_us
            else:
                w_target = map_normalized_to_us(
                    self._weapon, w_cfg, scale=self._config.safety.max_weapon_scale
                )
                next_us[w_idx] = apply_slew_limit(
                    previous_us=self._current_us[w_idx],
                    target_us=w_target,
                    safe_us=w_cfg.safe_us,
                    slew_us_per_s=w_cfg.slew_us_per_s,
                    dt_s=dt,
                    bypass_for_safety=(self._weapon <= 0.0),
                )

            self._current_us = next_us
            return ChannelFrame(
                channels_us=tuple(self._current_us),
                timestamp_s=now,
                safety_state=self._state,
                weapon_armed=self._weapon_armed,
                seq=self._seq,
            )
