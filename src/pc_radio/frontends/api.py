"""High-level Python API for scripted or autonomous combat robot control."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pc_radio.backends.base import RadioBackend
from pc_radio.backends.mock import MockBackend
from pc_radio.backends.pigpio_ppm import PigpioPPMBackend
from pc_radio.core.config import load_robot_config
from pc_radio.core.loop import RadioTxLoop
from pc_radio.core.safety import SafetyController
from pc_radio.core.types import ChannelFrame, RobotConfig, SafetyState

BackendName = Literal["pigpio", "mock"]


def create_backend(name: BackendName, config: RobotConfig) -> RadioBackend:
    if name == "pigpio":
        return PigpioPPMBackend(config.ppm)
    if name == "mock":
        return MockBackend(config.ppm)
    raise ValueError(f"Unknown backend '{name}'. Expected 'pigpio' or 'mock'.")


class CombatRobotController:
    """Context manager combining SafetyController + RadioTxLoop + RadioBackend.

    Example:
        with CombatRobotController(backend="pigpio") as bot:
            bot.arm_drive()
            bot.set_drive(throttle=0.4, steering=0.0)
            time.sleep(0.5)
            bot.set_drive(0.0, 0.0)
    """

    def __init__(
        self,
        config: RobotConfig | str | Path | None = None,
        backend: BackendName | RadioBackend = "pigpio",
        install_signal_handlers: bool = True,
    ) -> None:
        self._config = (
            config if isinstance(config, RobotConfig) else load_robot_config(config)
        )
        self._backend = (
            backend
            if isinstance(backend, RadioBackend)
            else create_backend(backend, self._config)
        )
        self._safety = SafetyController(self._config)
        self._loop = RadioTxLoop(self._safety, self._backend)
        self._install_signal_handlers = install_signal_handlers

    @property
    def config(self) -> RobotConfig:
        return self._config

    @property
    def backend(self) -> RadioBackend:
        return self._backend

    @property
    def safety(self) -> SafetyController:
        return self._safety

    @property
    def state(self) -> SafetyState:
        return self._safety.state

    @property
    def weapon_armed(self) -> bool:
        return self._safety.weapon_armed

    @property
    def last_frame(self) -> ChannelFrame | None:
        return self._loop.last_frame

    @property
    def pulse_active(self) -> bool:
        return self._safety.pulse_active

    def tx_stats(self) -> dict[str, float | int]:
        return self._loop.tx_stats()

    def start_pulse(self, throttle: float, steering: float, n_frames: int) -> None:
        """Start an exact frame-counted drive pulse (each frame = 20 ms at 50 Hz)."""
        self._safety.start_pulse(throttle=throttle, steering=steering, n_frames=n_frames)

    def cancel_pulse(self) -> None:
        """Abort any active frame-counted pulse immediately and snap drive to neutral."""
        self._safety.cancel_pulse()

    def start(self) -> None:
        self._loop.start(install_signal_handlers=self._install_signal_handlers)

    def stop(self) -> None:
        self._loop.stop()

    def __enter__(self) -> CombatRobotController:
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.stop()

    def enable_drive_deadman(self, enabled: bool) -> None:
        self._safety.enable_drive_deadman(enabled)

    def arm_drive(self) -> None:
        self._safety.arm_drive()

    def arm_weapon(self) -> None:
        self._safety.arm_weapon()

    def disarm_weapon(self) -> None:
        self._safety.disarm_weapon()

    def disarm(self) -> None:
        self._safety.disarm()

    def estop(self) -> None:
        self._safety.estop()

    def reset_estop(self) -> None:
        self._safety.reset_estop()

    def set_drive(self, throttle: float, steering: float) -> None:
        self._safety.set_drive(throttle=throttle, steering=steering)

    def set_throttle(self, throttle: float) -> None:
        self._safety.set_throttle(throttle)

    def set_steering(self, steering: float) -> None:
        self._safety.set_steering(steering)

    def set_weapon(self, level: float) -> None:
        """Set weapon level in [0.0 .. 1.0] (0.0 = -100% / 1000 us completely OFF)."""
        self._safety.set_weapon(level)
