"""Command-line interface for pc-radio."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pc_radio.core.config import load_robot_config
from pc_radio.frontends.api import BackendName, CombatRobotController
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
        print("      On Raspberry Pi Zero W run: ./scripts/setup_pi_zero_w.sh")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pc-radio",
        description="Raspberry Pi Zero W -> FlySky FS-i6 Trainer PPM combat robot controller",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Path to robot TOML config (default: configs/combat_bot.toml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("show-config", help="Print validated robot channel and safety configuration")

    p_check = sub.add_parser("check-pi", help="Verify pigpiod daemon and GPIO readiness on Pi Zero W")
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
    p_bench.add_argument(
        "--backend",
        choices=("pigpio", "mock"),
        default="pigpio",
        help="Transmitter backend",
    )
    p_bench.add_argument(
        "--channel",
        choices=("steering", "throttle", "weapon"),
        default="steering",
        help="Channel to sweep",
    )
    p_bench.add_argument(
        "--step-seconds",
        type=float,
        default=0.75,
        help="Seconds to hold each sweep step",
    )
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
    return 1


if __name__ == "__main__":
    sys.exit(main())
