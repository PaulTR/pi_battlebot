"""Integration tests for RadioTxLoop, CombatRobotController, and CLI commands."""

from __future__ import annotations

import time

from pc_radio.backends.mock import MockBackend
from pc_radio.core.config import default_malenki_hv_config
from pc_radio.core.types import SafetyState
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.cli import main as cli_main


def test_controller_context_manager_streams_and_flushes_safe_frames_on_exit() -> None:
    cfg = default_malenki_hv_config()
    mock = MockBackend(cfg.ppm)

    with CombatRobotController(config=cfg, backend=mock, install_signal_handlers=False) as bot:
        time.sleep(0.06)
        assert mock.is_open is True
        assert mock.last_frame is not None
        assert mock.last_frame.channels_us == (1500, 1500, 1000, 1500, 1500, 1500)

        bot.arm_drive()
        bot.arm_weapon()
        bot.set_drive(throttle=0.5, steering=-0.5)
        bot.set_weapon(0.5)
        time.sleep(0.08)

        assert mock.last_frame.safety_state == SafetyState.ARMED
        assert mock.last_frame.channels_us[2] > 1000

    # After context exit: closed cleanly and final >=3 frames are DISARMED with CH3=1000 us OFF
    assert mock.is_open is False
    assert len(mock.frames) >= 5
    for final_frame in mock.frames[-3:]:
        assert final_frame.safety_state == SafetyState.DISARMED
        assert final_frame.channels_us == (1500, 1500, 1000, 1500, 1500, 1500)


def test_cli_show_config_and_mock_bench_test() -> None:
    assert cli_main(["show-config"]) == 0
    assert (
        cli_main(
            [
                "bench-test",
                "--backend",
                "mock",
                "--channel",
                "weapon",
                "--step-seconds",
                "0.03",
            ]
        )
        == 0
    )
