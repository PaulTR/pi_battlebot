"""Command-line interface for pc-radio (teleop, bench-test, AI daemon, camera snap, bounded moves)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pc_radio.core.config import load_robot_config
from pc_radio.frontends.api import BackendName, CombatRobotController
from pc_radio.frontends.camera import DEFAULT_SNAP_PATH, snap_camera
from pc_radio.frontends.daemon import (
    DEFAULT_SOCKET_PATH,
    RadioDaemonServer,
    send_daemon_command,
)
from pc_radio.frontends.teleop import run_ssh_teleop


def _cmd_show_config(config_path: Path | None) -> int:
    cfg = load_robot_config(config_path)
    print(f"Robot: {cfg.name}")
    print(
        f"PPM:   GPIO={cfg.ppm.gpio}, channels={cfg.ppm.channel_count}, "
        f"frame={cfg.ppm.frame_length_us} us, pulse={cfg.ppm.pulse_length_us} us, "
        f"positive={cfg.ppm.positive_polarity}, burst={cfg.ppm.burst_frames} frames "
        f"(~{cfg.ppm.burst_frames * cfg.ppm.frame_length_us / 1000:.0f} ms crash cutoff)"
    )
    print(
        f"Safety: throttle_pulse={cfg.safety.throttle_deadman_s}s, "
        f"steering_pulse={cfg.safety.steering_deadman_s}s, "
        f"max_throttle_scale={cfg.safety.max_throttle_scale}, "
        f"max_steering_scale={cfg.safety.max_steering_scale}, "
        f"max_weapon_scale={cfg.safety.max_weapon_scale}"
    )
    print(
        f"Camera: device={cfg.camera.device}, {cfg.camera.width}x{cfg.camera.height} "
        f"{cfg.camera.palette}, skip={cfg.camera.skip_frames}, "
        f"brightness={cfg.camera.brightness}, power_line_freq={cfg.camera.power_line_frequency}"
    )
    print("Channels:")
    for ch in sorted(cfg.channels.values(), key=lambda c: c.index):
        print(
            f"  CH{ch.index} ({ch.name:<8}): mode={ch.mode:<8} "
            f"[{ch.min_us}, {ch.center_us}, {ch.max_us}] us  safe={ch.safe_us} us  "
            f"rev={ch.reverse}  slew={ch.slew_us_per_s:.0f} us/s"
        )
    return 0


def _cmd_check_pi(gpio: int) -> int:
    try:
        import pigpio  # type: ignore[import-not-found]
    except ImportError:
        print("FAIL: Python `pigpio` package is not installed.")
        print("      On Raspberry Pi run: ./scripts/setup_pi.sh")
        return 1

    pi = pigpio.pi()
    if not pi.connected:
        print("FAIL: Cannot connect to pigpiod daemon on localhost:8888.")
        print("      Start it with: sudo systemctl enable --now pigpiod")
        return 1

    hw_rev = pi.get_hardware_revision()
    pigpio_ver = pi.get_pigpio_version()
    pi.stop()
    print(f"OK: Connected to pigpiod (version {pigpio_ver}, Pi hardware rev 0x{hw_rev:x}).")
    print(f"OK: Ready to output 3.3V DMA PPM on BCM GPIO {gpio}.")
    return 0


def _cmd_bench_test(
    config_path: Path | None,
    backend: BackendName,
    channel: str,
    duration_s: float,
) -> int:
    """Safely sweep one channel while watching the FS-i6 LCD Display (KEEP ROBOT POWERED OFF!)."""
    cfg = load_robot_config(config_path)
    print("BENCH TEST — Ensure combat robot battery is DISCONNECTED (watch FS-i6 LCD Display).")
    with CombatRobotController(config=cfg, backend=backend) as bot:
        bot.arm_drive()
        if channel == "weapon":
            bot.arm_weapon()
            steps = [0.0, 0.25, 0.5, 1.0, 0.0]
            for val in steps:
                bot.set_weapon(val)
                time.sleep(duration_s)
                frame = bot.last_frame
                ch3 = frame.channels_us[2] if frame else 0
                print(f"  weapon={val:.2f} -> CH3={ch3} us  (all={frame.channels_us if frame else ()})")
            bot.disarm_weapon()
        elif channel in ("steering", "throttle"):
            steps = [0.0, 0.5, 1.0, 0.0, -0.5, -1.0, 0.0]
            for val in steps:
                if channel == "steering":
                    bot.set_drive(throttle=0.0, steering=val)
                else:
                    bot.set_drive(throttle=val, steering=0.0)
                time.sleep(duration_s)
                frame = bot.last_frame
                print(f"  {channel}={val:+.2f} -> {frame.channels_us if frame else ()}")
        else:
            raise ValueError(f"Unsupported bench-test channel: {channel}")
        bot.disarm()
    print("Bench test complete (disarmed safely).")
    return 0


def _cmd_snap(
    config_path: Path | None,
    out_path: Path,
    brightness: int | None,
    skip_frames: int | None,
) -> int:
    cfg = load_robot_config(config_path)
    result = snap_camera(
        out_path=out_path,
        camera=cfg.camera,
        brightness=brightness,
        skip_frames=skip_frames,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "path": str(result.path),
                "size_bytes": result.size_bytes,
                "elapsed_ms": result.elapsed_ms,
            }
        )
    )
    return 0


def _cmd_daemon(
    config_path: Path | None,
    backend: BackendName,
    socket_path: Path,
    arm_drive: bool,
    allow_weapon: bool,
    max_move_s: float,
    max_weapon_s: float,
    settle_s: float,
) -> int:
    cfg = load_robot_config(config_path)
    controller = CombatRobotController(
        config=cfg, backend=backend, install_signal_handlers=False
    )
    daemon = RadioDaemonServer(
        controller=controller,
        socket_path=socket_path,
        arm_drive_on_start=arm_drive,
        allow_weapon=allow_weapon,
        max_move_s=max_move_s,
        max_weapon_s=max_weapon_s,
        settle_s=settle_s,
    )
    weapon_note = "ALLOWED (bounded)" if allow_weapon else "HARD-LOCKED OFF (CH3=1000us)"
    drive_note = "ARMED" if arm_drive else "DISARMED (run `pc-radio arm` to enable)"
    print(f"pc-radio daemon listening on {socket_path}")
    print(f"  Backend: {backend} | Drive: {drive_note} | Weapon: {weapon_note}")
    print(f"  Max burst: move <= {max_move_s:.2f}s | settle={settle_s:.2f}s")
    print("  Press Ctrl-C (or flip FS-i6 SwD UP) anytime to stop safely.")
    daemon.serve_forever()
    print("pc-radio daemon stopped cleanly (safe neutral flushed).")
    return 0


def _cmd_daemon_rpc(
    payload: dict[str, object],
    socket_path: Path,
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, object]]:
    resp = send_daemon_command(payload, socket_path=socket_path, timeout_s=timeout_s)
    return (0 if resp.get("ok") else 1), resp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pc-radio",
        description="Raspberry Pi -> FlySky FS-i6 Trainer PPM battlebot controller (Teleop & AI)",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Path to robot TOML config (default: configs/combat_bot.toml)",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=DEFAULT_SOCKET_PATH,
        help=f"Unix socket path for daemon commands (default: {DEFAULT_SOCKET_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("show-config", help="Print validated robot channel, safety, and camera config")

    p_check = sub.add_parser("check-pi", help="Verify pigpiod daemon and GPIO readiness on Pi")
    p_check.add_argument("--gpio", type=int, default=18, help="BCM GPIO pin (default: 18)")

    p_teleop = sub.add_parser("teleop", help="Launch interactive SSH terminal teleop")
    p_teleop.add_argument(
        "--backend",
        choices=("pigpio", "mock"),
        default="pigpio",
        help="Transmitter backend (use 'mock' on Mac without Pi hardware)",
    )

    p_bench = sub.add_parser(
        "bench-test",
        help="Sweep a single channel to verify FS-i6 LCD Display (KEEP ROBOT POWERED OFF!)",
    )
    p_bench.add_argument("--backend", choices=("pigpio", "mock"), default="pigpio")
    p_bench.add_argument(
        "--channel", choices=("steering", "throttle", "weapon"), default="steering"
    )
    p_bench.add_argument("--step-seconds", type=float, default=0.75)

    p_snap = sub.add_parser("snap", help="Capture a USB webcam JPEG frame for AI vision")
    p_snap.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_SNAP_PATH,
        help=f"Output JPEG path (default: {DEFAULT_SNAP_PATH})",
    )
    p_snap.add_argument("--brightness", type=int, default=None, help="Override V4L2 brightness")
    p_snap.add_argument("--skip", type=int, default=None, help="Override warmup skip frames")

    p_daemon = sub.add_parser(
        "daemon",
        help="Run background 50 Hz PPM safety daemon for AI agent control (`move`, `stop`, `status`)",
    )
    p_daemon.add_argument("--backend", choices=("pigpio", "mock"), default="pigpio")
    p_daemon.add_argument(
        "--arm-drive",
        action="store_true",
        help="Arm drive immediately on startup (weapon still stays locked OFF)",
    )
    p_daemon.add_argument(
        "--allow-weapon",
        action="store_true",
        help="Allow bounded `pc-radio weapon` bursts (default: HARD-LOCKED OFF)",
    )
    p_daemon.add_argument(
        "--max-move-s",
        type=float,
        default=1.5,
        help="Hard ceiling in seconds for any single `move` burst (default: 1.5)",
    )
    p_daemon.add_argument(
        "--max-weapon-s",
        type=float,
        default=1.5,
        help="Hard ceiling in seconds for any single `weapon` burst (default: 1.5)",
    )
    p_daemon.add_argument(
        "--settle-s",
        type=float,
        default=0.15,
        help="Post-move settle wait before returning so snapshots are sharp (default: 0.15)",
    )

    p_move = sub.add_parser(
        "move",
        help="Execute one bounded drive burst via the running daemon and auto-stop to neutral",
    )
    p_move.add_argument(
        "--throttle",
        type=float,
        default=0.0,
        help="Forward (+1.0) to Reverse (-1.0), 0.0 = stop",
    )
    p_move.add_argument(
        "--steering",
        type=float,
        default=0.0,
        help="Right (+1.0) to Left (-1.0), 0.0 = straight",
    )
    p_move.add_argument(
        "--seconds",
        type=float,
        default=0.25,
        help="Burst duration in seconds (clamped by daemon --max-move-s, default: 0.25)",
    )
    p_move.add_argument(
        "--snap",
        nargs="?",
        const=DEFAULT_SNAP_PATH,
        default=None,
        type=Path,
        help="Capture a fresh JPEG immediately after stopping (default path: /tmp/battlebot_view.jpg)",
    )

    p_weapon = sub.add_parser(
        "weapon",
        help="Execute one bounded weapon burst (only if daemon started with --allow-weapon)",
    )
    p_weapon.add_argument("--level", type=float, required=True, help="Weapon power [0.0 .. 1.0]")
    p_weapon.add_argument("--seconds", type=float, default=0.5, help="Burst duration in seconds")

    sub.add_parser("stop", help="Instant latched E-STOP on the running daemon")
    sub.add_parser("arm", help="Arm drive on the running daemon (weapon stays locked OFF)")
    sub.add_parser("disarm", help="Disarm drive & weapon on the running daemon")
    sub.add_parser("reset-estop", help="Clear latched E-STOP -> DISARMED on the running daemon")
    sub.add_parser("status", help="Print JSON status from the running daemon")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "show-config":
        return _cmd_show_config(args.config)
    if args.command == "check-pi":
        return _cmd_check_pi(args.gpio)
    if args.command == "teleop":
        with CombatRobotController(config=args.config, backend=args.backend) as bot:
            run_ssh_teleop(bot)
        return 0
    if args.command == "bench-test":
        return _cmd_bench_test(
            config_path=args.config,
            backend=args.backend,
            channel=args.channel,
            duration_s=args.step_seconds,
        )
    if args.command == "snap":
        return _cmd_snap(args.config, args.output, args.brightness, args.skip)
    if args.command == "daemon":
        return _cmd_daemon(
            config_path=args.config,
            backend=args.backend,
            socket_path=args.socket,
            arm_drive=args.arm_drive,
            allow_weapon=args.allow_weapon,
            max_move_s=args.max_move_s,
            max_weapon_s=args.max_weapon_s,
            settle_s=args.settle_s,
        )
    if args.command == "move":
        code, resp = _cmd_daemon_rpc(
            {
                "cmd": "move",
                "throttle": args.throttle,
                "steering": args.steering,
                "seconds": args.seconds,
            },
            socket_path=args.socket,
            timeout_s=max(10.0, args.seconds + 5.0),
        )
        if code == 0 and args.snap is not None:
            cfg = load_robot_config(args.config)
            snap_res = snap_camera(out_path=args.snap, camera=cfg.camera)
            resp["snapshot"] = {
                "path": str(snap_res.path),
                "size_bytes": snap_res.size_bytes,
                "elapsed_ms": snap_res.elapsed_ms,
            }
        print(json.dumps(resp))
        return code
    if args.command == "weapon":
        code, resp = _cmd_daemon_rpc(
            {"cmd": "weapon", "level": args.level, "seconds": args.seconds},
            socket_path=args.socket,
            timeout_s=max(10.0, args.seconds + 5.0),
        )
        print(json.dumps(resp))
        return code
    if args.command in ("stop", "arm", "disarm", "status", "reset-estop"):
        rpc_cmd = "reset_estop" if args.command == "reset-estop" else args.command
        code, resp = _cmd_daemon_rpc({"cmd": rpc_cmd}, socket_path=args.socket)
        print(json.dumps(resp))
        return code
    return 1


if __name__ == "__main__":
    sys.exit(main())
