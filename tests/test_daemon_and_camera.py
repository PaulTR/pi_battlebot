"""Tests for the AI driving Unix-socket daemon, weapon lock, preemption, and YUYV camera snap."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pc_radio.backends.mock import MockBackend
from pc_radio.core.config import default_malenki_hv_config
from pc_radio.core.types import CameraConfig, SafetyState
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.camera import snap_camera
from pc_radio.frontends.cli import main as cli_main
from pc_radio.frontends.daemon import RadioDaemonServer, send_daemon_command


@pytest.fixture()
def short_sock_path() -> Iterator[Path]:
    """Use a short /tmp socket path to stay under macOS's 104-byte AF_UNIX limit."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="pcr-") as d:
        yield Path(d) / "d.sock"


def test_daemon_bounded_move_auto_neutralizes_and_clamps_duration(
    short_sock_path: Path,
) -> None:
    cfg = default_malenki_hv_config()
    mock = MockBackend(cfg.ppm)
    controller = CombatRobotController(config=cfg, backend=mock, install_signal_handlers=False)
    sock_path = short_sock_path

    daemon = RadioDaemonServer(
        controller=controller,
        socket_path=sock_path,
        arm_drive_on_start=True,
        allow_weapon=False,
        max_move_s=0.12,
        settle_s=0.02,
    )
    daemon.start()
    try:
        status = send_daemon_command({"cmd": "status"}, socket_path=sock_path)
        assert status["ok"] is True
        assert status["state"] == "ARMED"
        assert status["allow_weapon"] is False

        # Request 5.0s -> daemon must clamp to max_move_s=0.12s and auto-return to neutral!
        t0 = time.monotonic()
        resp = send_daemon_command(
            {"cmd": "move", "throttle": 0.9, "steering": 0.0, "seconds": 5.0},
            socket_path=sock_path,
        )
        elapsed = time.monotonic() - t0
        assert resp["ok"] is True
        assert resp["executed"]["clamped"] is True
        assert resp["executed"]["seconds"] == pytest.approx(0.12)
        assert elapsed < 0.8

        # Confirm drive moved during burst and returned to neutral afterwards
        assert any(f.channels_us[1] > 1800 for f in mock.frames)
        time.sleep(0.05)
        assert mock.last_frame is not None
        assert mock.last_frame.channels_us == (1500, 1500, 1000, 1500, 1500, 1500)

        # Weapon MUST be rejected when allow_weapon=False
        wpn = send_daemon_command({"cmd": "weapon", "level": 0.8, "seconds": 0.1}, socket_path=sock_path)
        assert wpn["ok"] is False
        assert "HARD-LOCKED OFF" in wpn["error"]
        assert all(f.channels_us[2] == 1000 for f in mock.frames)
    finally:
        daemon.stop()


def test_daemon_stop_preempts_in_progress_move(short_sock_path: Path) -> None:
    cfg = default_malenki_hv_config()
    mock = MockBackend(cfg.ppm)
    controller = CombatRobotController(config=cfg, backend=mock, install_signal_handlers=False)
    sock_path = short_sock_path

    daemon = RadioDaemonServer(
        controller=controller,
        socket_path=sock_path,
        arm_drive_on_start=True,
        max_move_s=2.0,
        settle_s=0.0,
    )
    daemon.start()
    try:
        move_result: dict[str, object] = {}

        def _run_long_move() -> None:
            move_result["resp"] = send_daemon_command(
                {"cmd": "move", "throttle": 1.0, "steering": 0.0, "seconds": 2.0},
                socket_path=sock_path,
            )

        t0 = time.monotonic()
        worker = threading.Thread(target=_run_long_move)
        worker.start()
        time.sleep(0.08)

        stop_resp = send_daemon_command({"cmd": "stop"}, socket_path=sock_path)
        worker.join(timeout=1.0)
        elapsed = time.monotonic() - t0

        assert stop_resp["ok"] is True
        assert stop_resp["state"] == SafetyState.ESTOP.value
        assert elapsed < 0.6  # Aborted well before 2.0s!
        assert move_result["resp"]["executed"]["aborted"] is True  # type: ignore[index]
    finally:
        daemon.stop()


def test_snap_camera_uses_verified_yuyv_and_v4l2_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def _fake_which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in ("fswebcam", "v4l2-ctl") else None

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[0].endswith("fswebcam"):
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("shutil.which", _fake_which)
    monkeypatch.setattr("subprocess.run", _fake_run)

    out_jpg = tmp_path / "view.jpg"
    res = snap_camera(out_jpg, CameraConfig())

    assert res.path == out_jpg.resolve()
    assert res.size_bytes > 0
    v4l2_calls = [c for c in calls if c[0].endswith("v4l2-ctl")]
    fswebcam_calls = [c for c in calls if c[0].endswith("fswebcam")]
    assert len(fswebcam_calls) == 1
    joined_ctrls = " ".join(c[-1] for c in v4l2_calls)
    assert "brightness=80" in joined_ctrls
    assert "gain=20" in joined_ctrls
    assert "backlight_compensation=1" in joined_ctrls
    assert "power_line_frequency=2" in joined_ctrls
    assert "-p" in fswebcam_calls[0] and "YUYV" in fswebcam_calls[0]
    assert "-S" in fswebcam_calls[0] and "20" in fswebcam_calls[0]


def test_cli_move_with_snap_and_status(
    tmp_path: Path,
    short_sock_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = default_malenki_hv_config()
    mock = MockBackend(cfg.ppm)
    controller = CombatRobotController(config=cfg, backend=mock, install_signal_handlers=False)
    sock_path = short_sock_path
    out_jpg = tmp_path / "after_move.jpg"

    def _fake_which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name == "fswebcam" else None

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0].endswith("fswebcam"):
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0SNAP")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("shutil.which", _fake_which)
    monkeypatch.setattr("subprocess.run", _fake_run)

    daemon = RadioDaemonServer(
        controller=controller,
        socket_path=sock_path,
        arm_drive_on_start=True,
        max_move_s=0.5,
        settle_s=0.01,
    )
    daemon.start()
    try:
        rc = cli_main(
            [
                "--socket",
                str(sock_path),
                "move",
                "--throttle",
                "0.5",
                "--steering",
                "-0.5",
                "--seconds",
                "0.06",
                "--snap",
                str(out_jpg),
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["snapshot"]["path"] == str(out_jpg.resolve())
        assert out_jpg.is_file()
    finally:
        daemon.stop()
