"""Unit tests for combat-robot safety interlocks, calibration, and CH3 weapon -100% OFF lock."""

from __future__ import annotations

import pytest

from pc_radio.core.calibration import apply_deadband, apply_slew_limit, map_normalized_to_us
from pc_radio.core.config import default_malenki_hv_config, load_robot_config
from pc_radio.core.safety import SafetyController, SafetyInterlockError
from pc_radio.core.types import ChannelConfig, SafetyState


def test_default_config_weapon_safe_is_1000us_off() -> None:
    cfg = load_robot_config()
    assert cfg.channels["steering"].index == 1
    assert cfg.channels["throttle"].index == 2
    assert cfg.channels["weapon"].index == 3
    assert cfg.channels["weapon"].mode == "unipolar"
    assert cfg.channels["weapon"].safe_us == 1000
    assert cfg.safe_channels_us() == (1500, 1500, 1000, 1500, 1500, 1500)


def test_boots_disarmed_and_ignores_commands_until_armed() -> None:
    safety = SafetyController(default_malenki_hv_config())
    assert safety.state == SafetyState.DISARMED
    assert safety.weapon_armed is False

    safety.set_drive(throttle=1.0, steering=-1.0)
    safety.set_weapon(1.0)
    frame = safety.step(now_s=1.0)
    assert frame.channels_us == (1500, 1500, 1000, 1500, 1500, 1500)
    assert frame.safety_state == SafetyState.DISARMED
    assert frame.weapon_armed is False


def test_arm_drive_rejects_non_neutral_inputs() -> None:
    safety = SafetyController(default_malenki_hv_config())
    safety.set_drive(throttle=0.2, steering=0.0)
    with pytest.raises(SafetyInterlockError):
        safety.arm_drive()

    safety.set_drive(throttle=0.0, steering=0.0)
    safety.set_weapon(0.1)
    with pytest.raises(SafetyInterlockError):
        safety.arm_drive()

    safety.set_weapon(0.0)
    safety.arm_drive()
    assert safety.state == SafetyState.ARMED
    assert safety.weapon_armed is False


def test_weapon_interlock_requires_explicit_arm_and_zero_level() -> None:
    safety = SafetyController(default_malenki_hv_config())

    # Cannot arm weapon while drive disarmed
    with pytest.raises(SafetyInterlockError):
        safety.arm_weapon()

    safety.arm_drive()
    # Weapon stays hard-locked at 1000 us even if commanded while weapon_armed=False
    safety.set_weapon(1.0)
    frame = safety.step(now_s=1.0)
    assert frame.channels_us[2] == 1000

    # Cannot arm weapon while weapon command > 0
    with pytest.raises(SafetyInterlockError):
        safety.arm_weapon()

    safety.set_weapon(0.0)
    safety.arm_weapon()
    assert safety.weapon_armed is True

    # Slew-limited spin up (2000 us/s -> +200 us in 0.1 s)
    safety.step(now_s=1.0)
    safety.set_weapon(1.0)
    frame_up = safety.step(now_s=1.1)
    assert frame_up.channels_us[2] == 1200

    # Commanding weapon OFF (0.0) bypasses slew and snaps instantaneously to 1000 us!
    safety.set_weapon(0.0)
    frame_off = safety.step(now_s=1.11)
    assert frame_off.channels_us[2] == 1000


def test_estop_latches_and_cuts_weapon_instantly() -> None:
    safety = SafetyController(default_malenki_hv_config())
    safety.arm_drive()
    safety.arm_weapon()
    safety.step(now_s=1.0)
    safety.set_drive(throttle=0.8, steering=-0.5)
    safety.set_weapon(1.0)
    frame_live = safety.step(now_s=2.0)
    assert frame_live.channels_us[2] == 2000
    assert frame_live.channels_us[1] > 1800

    safety.estop()
    assert safety.state == SafetyState.ESTOP
    assert safety.weapon_armed is False
    frame_estop = safety.step(now_s=2.01)
    assert frame_estop.channels_us == (1500, 1500, 1000, 1500, 1500, 1500)

    # Cannot re-arm without explicit reset_estop()
    with pytest.raises(SafetyInterlockError):
        safety.arm_drive()

    safety.reset_estop()
    assert safety.state == SafetyState.DISARMED
    safety.arm_drive()
    assert safety.state == SafetyState.ARMED


def test_ssh_drive_deadman_auto_zeros_drive_only() -> None:
    cfg = default_malenki_hv_config()
    safety = SafetyController(cfg)
    safety.enable_drive_deadman(True)
    safety.arm_drive()
    safety.set_drive(throttle=0.8, steering=0.5)

    # Fresh input -> both throttle and steering active
    t0 = safety._last_throttle_input_s  # noqa: SLF001
    frame_active = safety.step(now_s=t0 + 0.05)
    assert frame_active.channels_us[0] > 1700
    assert frame_active.channels_us[1] > 1800

    # After steering_deadman_s (0.12s) but before throttle_deadman_s (0.18s): steering stops first
    frame_mid = safety.step(now_s=t0 + 0.14)
    assert frame_mid.channels_us[0] == 1500
    assert frame_mid.channels_us[1] > 1800

    # After throttle_deadman_s -> both auto-zero to 1500 us
    frame_stale = safety.step(now_s=t0 + cfg.safety.throttle_deadman_s + 0.05)
    assert frame_stale.channels_us[0] == 1500
    assert frame_stale.channels_us[1] == 1500
    assert frame_stale.channels_us[2] == 1000


def test_calibration_helpers() -> None:
    assert apply_deadband(0.02, 0.05) == 0.0
    assert apply_deadband(1.0, 0.05) == pytest.approx(1.0)

    weapon_ch = ChannelConfig(name="weapon", index=3, mode="unipolar", safe_us=1000)
    assert map_normalized_to_us(-0.5, weapon_ch) == 1000
    assert map_normalized_to_us(0.0, weapon_ch) == 1000
    assert map_normalized_to_us(0.5, weapon_ch) == 1500
    assert map_normalized_to_us(1.0, weapon_ch) == 2000

    # Slew toward safe_us is always instantaneous
    assert apply_slew_limit(1900, 1000, safe_us=1000, slew_us_per_s=500.0, dt_s=0.02) == 1000
    # Slew away from safe_us is rate-limited
    assert apply_slew_limit(1000, 2000, safe_us=1000, slew_us_per_s=500.0, dt_s=0.1) == 1050


def test_independent_throttle_and_steering_scales() -> None:
    from dataclasses import replace
    from pc_radio.core.types import SafetyConfig

    base_cfg = default_malenki_hv_config()
    cfg = replace(
        base_cfg,
        safety=SafetyConfig(max_throttle_scale=0.8, max_steering_scale=0.4),
    )
    safety = SafetyController(cfg)
    safety.arm_drive()
    safety.set_drive(throttle=1.0, steering=1.0)
    frame = safety.step(now_s=1.0)
    assert frame.channels_us[0] == 1700  # steering: +0.4 -> 1500 + 200
    assert frame.channels_us[1] == 1900  # throttle: +0.8 -> 1500 + 400
