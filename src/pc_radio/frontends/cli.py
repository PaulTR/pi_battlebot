"""Command-line interface for pc-radio (teleop, bench-test, AI daemon, Gemini API & Live drivers)."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

from pc_radio.core.config import load_robot_config
from pc_radio.frontends.ai_driver import (
    DEFAULT_AI_MAX_HOLD_S,
    DEFAULT_AI_MAX_STEERING,
    DEFAULT_AI_MAX_THROTTLE,
    DEFAULT_AI_MODEL,
    DEFAULT_AI_THINKING_LEVEL,
    run_fast_ai_driver,
)
from pc_radio.frontends.api import BackendName, CombatRobotController
from pc_radio.frontends.camera import DEFAULT_SNAP_PATH, snap_camera
from pc_radio.frontends.daemon import (
    DEFAULT_SOCKET_PATH,
    RadioDaemonServer,
    send_daemon_command,
)
from pc_radio.frontends.live_driver import (
    DEFAULT_LIVE_MAX_HOLD_S,
    DEFAULT_LIVE_MAX_STEERING,
    DEFAULT_LIVE_MAX_THROTTLE,
    LIVE_MODEL,
    run_live_ai_driver,
)
from pc_radio.frontends.teleop import run_ssh_teleop
from pc_radio.frontends.vision_guard import (
    ArenaTracker,
    MarkerColor,
    compass_label,
    run_startup_calibration,
)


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
        f"Camera: device={cfg.camera.device}, capture={cfg.camera.width}x{cfg.camera.height} "
        f"{cfg.camera.palette}, stream={cfg.camera.stream_width}x{cfg.camera.stream_height} "
        f"@{cfg.camera.stream_fps}fps (q={cfg.camera.jpeg_quality}), "
        f"brightness={cfg.camera.brightness}, gain={cfg.camera.gain}, "
        f"backlight={cfg.camera.backlight_compensation}"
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


def _snap_prefer_warm_daemon(
    config_path: Path | None,
    out_path: Path,
    socket_path: Path,
    *,
    brightness: int | None = None,
    skip_frames: int | None = None,
) -> dict[str, Any]:
    """Use the running daemon's ~50 ms warm camera when available; fall back to fswebcam."""
    if brightness is None and skip_frames is None and socket_path.exists():
        try:
            resp = send_daemon_command(
                {"cmd": "snap", "path": str(out_path), "wait_fresh": True},
                socket_path=socket_path,
                timeout_s=4.0,
            )
            if resp.get("ok"):
                return resp
        except Exception:
            pass

    cfg = load_robot_config(config_path)
    result = snap_camera(
        out_path=out_path,
        camera=cfg.camera,
        brightness=brightness,
        skip_frames=skip_frames,
    )
    return {
        "ok": True,
        "path": str(result.path),
        "size_bytes": result.size_bytes,
        "elapsed_ms": result.elapsed_ms,
        "source": result.source,
    }


def _cmd_daemon(
    config_path: Path | None,
    backend: BackendName,
    socket_path: Path,
    arm_drive: bool,
    allow_weapon: bool,
    max_move_s: float,
    max_weapon_s: float,
    settle_s: float,
    enable_camera: bool,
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
        enable_camera=enable_camera,
    )
    daemon.start()
    weapon_note = "ALLOWED (bounded)" if allow_weapon else "HARD-LOCKED OFF (CH3=1000us)"
    drive_note = "ARMED" if arm_drive else "DISARMED (run `pc-radio arm` to enable)"
    cam_note = (
        f"WARM ({cfg.camera.stream_width}x{cfg.camera.stream_height}@{cfg.camera.stream_fps}fps)"
        if daemon.camera_ready
        else "OFF (fallback fswebcam)"
    )
    print(f"pc-radio daemon listening on {socket_path}")
    print(f"  Backend: {backend} | Drive: {drive_note} | Weapon: {weapon_note}")
    print(f"  Camera:  {cam_note} | Max burst: <= {max_move_s:.2f}s | settle={settle_s:.2f}s")
    print("  Press Ctrl-C (or flip FS-i6 SwD UP) anytime to stop safely.")
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        daemon.stop()
    print("pc-radio daemon stopped cleanly (safe neutral flushed).")
    return 0


def _cmd_track_check(
    config_path: Path | None,
    socket_path: Path,
    image_path: Path | None,
    marker_color: MarkerColor,
) -> int:
    """Inspect a live snap (or JPEG file) with ArenaTracker and print detected robot/obstacle state."""
    if image_path is not None:
        jpeg_bytes = image_path.read_bytes()
        source = str(image_path)
    else:
        snap_resp = _snap_prefer_warm_daemon(config_path, DEFAULT_SNAP_PATH, socket_path)
        if not snap_resp.get("ok"):
            print(json.dumps(snap_resp))
            return 1
        jpeg_bytes = Path(str(snap_resp["path"])).read_bytes()
        source = f"{snap_resp['path']} ({snap_resp.get('source', 'camera')})"

    tracker = ArenaTracker(marker_color=marker_color)
    obs = tracker.observe_jpeg(jpeg_bytes)
    if obs is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Could not decode JPEG (install pillow or ffmpeg).",
                    "source": source,
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "source": source,
                "marker_color": marker_color,
                "robot_detected": obs.robot_detected,
                "robot_pos": [obs.robot_x, obs.robot_y] if obs.robot_detected else None,
                "marker_detected": obs.marker_detected,
                "marker_pos": [obs.marker_x, obs.marker_y] if obs.marker_detected else None,
                "marker_pixels": obs.marker_pixels,
                "chassis_pixels": obs.chassis_pixels,
                "heading_deg": obs.heading_deg,
                "heading_compass": compass_label(obs.heading_deg),
                "min_edge_margin": round(obs.min_edge_margin, 4)
                if obs.min_edge_margin is not None
                else None,
                "obstacle_detected": obs.obstacle_detected,
                "obstacle_pos": [obs.obstacle_x, obs.obstacle_y]
                if obs.obstacle_detected
                else None,
                "obstacle_radius": obs.obstacle_radius,
                "obstacle_distance": round(obs.obstacle_distance, 4)
                if obs.obstacle_distance is not None
                else None,
                "median_luma": obs.median_luma,
            },
            indent=2,
        )
    )
    return 0


def _cmd_calibrate(
    socket_path: Path,
    marker_color: MarkerColor,
    throttle: float,
    steering: float,
) -> int:
    """Run standalone 3-pulse closed-loop floor/battery calibration via running daemon."""
    status = send_daemon_command({"cmd": "status"}, socket_path=socket_path)
    if not status.get("ok"):
        print(json.dumps(status))
        return 1
    if status.get("state") != "ARMED":
        arm_resp = send_daemon_command({"cmd": "arm"}, socket_path=socket_path)
        if not arm_resp.get("ok"):
            print(json.dumps(arm_resp))
            return 1

    def _snap_bytes() -> bytes:
        resp = send_daemon_command(
            {"cmd": "snap", "wait_fresh": True, "include_base64": True},
            socket_path=socket_path,
            timeout_s=5.0,
        )
        if not resp.get("ok") or "jpeg_b64" not in resp:
            raise RuntimeError(f"Daemon snap failed: {resp.get('error', 'unknown')}")
        return base64.b64decode(resp["jpeg_b64"])

    cal = run_startup_calibration(
        ArenaTracker(marker_color=marker_color),
        _snap_bytes,
        lambda payload: send_daemon_command(payload, socket_path=socket_path, timeout_s=10.0),
        cal_throttle=throttle,
        cal_steering=steering,
        verbose=True,
    )
    if cal is None:
        return 1
    print(cal.format_for_prompt())
    return 0


def _cmd_daemon_rpc(
    payload: dict[str, object],
    socket_path: Path,
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, Any]]:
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
    p_teleop.add_argument("--backend", choices=("pigpio", "mock"), default="pigpio")

    p_bench = sub.add_parser(
        "bench-test",
        help="Sweep a single channel to verify FS-i6 LCD Display (KEEP ROBOT POWERED OFF!)",
    )
    p_bench.add_argument("--backend", choices=("pigpio", "mock"), default="pigpio")
    p_bench.add_argument(
        "--channel", choices=("steering", "throttle", "weapon"), default="steering"
    )
    p_bench.add_argument("--step-seconds", type=float, default=0.75)

    p_snap = sub.add_parser("snap", help="Capture a USB webcam JPEG (~50ms warm daemon or fswebcam)")
    p_snap.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_SNAP_PATH,
        help=f"Output JPEG path (default: {DEFAULT_SNAP_PATH})",
    )
    p_snap.add_argument("--brightness", type=int, default=None, help="Override V4L2 brightness (forces cold snap)")
    p_snap.add_argument("--skip", type=int, default=None, help="Override fswebcam warmup skip frames")

    p_daemon = sub.add_parser(
        "daemon",
        help="Run background 50 Hz PPM + warm camera safety daemon for AI agent control",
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
        "--no-camera",
        action="store_true",
        help="Disable persistent warm ffmpeg camera inside the daemon",
    )
    p_daemon.add_argument("--max-move-s", type=float, default=1.5)
    p_daemon.add_argument("--max-weapon-s", type=float, default=1.5)
    p_daemon.add_argument("--settle-s", type=float, default=0.45)

    p_move = sub.add_parser(
        "move",
        help="Execute one bounded drive burst (straight or curved arc) via daemon and auto-stop",
    )
    p_move.add_argument("--throttle", type=float, default=0.0, help="Forward (+1) to Reverse (-1)")
    p_move.add_argument("--steering", type=float, default=0.0, help="Right (+1) to Left (-1)")
    p_move.add_argument("--seconds", type=float, default=0.35, help="Burst duration (default: 0.35s)")
    p_move.add_argument(
        "--snap",
        nargs="?",
        const=DEFAULT_SNAP_PATH,
        default=None,
        type=Path,
        help="Capture a fresh warm JPEG right after stopping (default: /tmp/battlebot_view.jpg)",
    )

    p_seq = sub.add_parser(
        "sequence",
        help="Execute chained back-to-back curved/straight segments without pausing between them",
    )
    p_seq.add_argument(
        "--moves",
        required=True,
        help='JSON array, e.g. \'[{"throttle":0.85,"steering":0.45,"seconds":0.6},{"throttle":0.85,"steering":0.0,"seconds":0.4}]\'',
    )
    p_seq.add_argument(
        "--snap",
        nargs="?",
        const=DEFAULT_SNAP_PATH,
        default=None,
        type=Path,
        help="Capture a fresh warm JPEG right after the sequence finishes",
    )

    p_track = sub.add_parser(
        "track-check",
        help="Verify yellow front tape, robot heading, and blue obstacle detection on a live frame or JPEG",
    )
    p_track.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=None,
        help="Optional JPEG file to analyze (defaults to snapping a live camera frame)",
    )
    p_track.add_argument(
        "--marker-color",
        choices=("yellow", "orange", "green", "none"),
        default="yellow",
        help="Front tape marker color (default: yellow)",
    )

    p_cal = sub.add_parser(
        "calibrate",
        help="Run standalone 3-pulse floor/battery calibration (CW turn, CCW turn, safe straight step)",
    )
    p_cal.add_argument(
        "--marker-color",
        choices=("yellow", "orange", "green", "none"),
        default="yellow",
    )
    p_cal.add_argument("--throttle", type=float, default=0.85)
    p_cal.add_argument("--steering", type=float, default=0.85)

    p_ai = sub.add_parser(
        "ai-drive",
        help="Tier 2: Fast direct Gemini Interactions API vision loop with closed-loop error guardrails",
    )
    p_ai.add_argument(
        "--goal",
        default="Drive the robot in a smooth, complete 360-degree circle around the blue hexapod without colliding or leaving the camera frame.",
        help="Natural-language driving goal",
    )
    p_ai.add_argument(
        "--model",
        default=DEFAULT_AI_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_AI_MODEL})",
    )
    p_ai.add_argument(
        "--thinking",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default=DEFAULT_AI_THINKING_LEVEL,
        help=f"Gemini thinking level (default: {DEFAULT_AI_THINKING_LEVEL} for fastest real-time driving)",
    )
    p_ai.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional step cap (default: 0 = unlimited until goal complete or Ctrl-C)",
    )
    p_ai.add_argument(
        "--max-hold-s",
        type=float,
        default=DEFAULT_AI_MAX_HOLD_S,
        help=f"Max single-move burst/hold duration in seconds (default: {DEFAULT_AI_MAX_HOLD_S})",
    )
    p_ai.add_argument(
        "--max-throttle",
        type=float,
        default=DEFAULT_AI_MAX_THROTTLE,
        help=f"AI forward/reverse throttle cap [0.1..1.0] (default: {DEFAULT_AI_MAX_THROTTLE})",
    )
    p_ai.add_argument(
        "--max-steering",
        type=float,
        default=DEFAULT_AI_MAX_STEERING,
        help=f"AI CW/CCW steering cap [0.1..1.0] (default: {DEFAULT_AI_MAX_STEERING})",
    )
    p_ai.add_argument(
        "--marker-color",
        choices=("yellow", "orange", "green", "none"),
        default="yellow",
        help="Front tape marker color tracked by the error-correction guardrail (default: yellow)",
    )
    p_ai.add_argument(
        "--no-guard",
        action="store_true",
        help="Disable visual tracker error detection & frame-edge guardrails (keeps speed clamps)",
    )
    p_ai.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip the 3-pulse startup self-calibration step",
    )
    p_ai.add_argument(
        "--continuous",
        action="store_true",
        help="Pipeline non-blocking bursts (bounded <= max-hold-s) instead of crisp stop-and-verify steps",
    )
    p_ai.add_argument(
        "--step-mode",
        action="store_true",
        help="Explicitly run crisp stop-and-verify steps (default)",
    )

    p_live = sub.add_parser(
        "live-drive",
        help="Tier 3: Real-time streaming Gemini Live 1 (`gemini-live-1`) WebSocket pilot with error guardrails",
    )
    p_live.add_argument(
        "--goal",
        default="Drive the robot in a smooth, continuous 360-degree circle around the blue hexapod without hitting it or leaving the camera view.",
        help="Natural-language driving goal",
    )
    p_live.add_argument("--model", default=LIVE_MODEL, help=f"Live API model (default: {LIVE_MODEL})")
    p_live.add_argument("--fps", type=float, default=1.5, help="Video stream FPS to Gemini Live (default: 1.5)")
    p_live.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional session duration cap in seconds (default: 0 = unlimited until goal complete or Ctrl-C)",
    )
    p_live.add_argument(
        "--max-hold-s",
        type=float,
        default=DEFAULT_LIVE_MAX_HOLD_S,
        help=f"Per-command watchdog hold cap in seconds (default: {DEFAULT_LIVE_MAX_HOLD_S})",
    )
    p_live.add_argument(
        "--max-throttle",
        type=float,
        default=DEFAULT_LIVE_MAX_THROTTLE,
        help=f"AI forward/reverse throttle cap [0.1..1.0] (default: {DEFAULT_LIVE_MAX_THROTTLE})",
    )
    p_live.add_argument(
        "--max-steering",
        type=float,
        default=DEFAULT_LIVE_MAX_STEERING,
        help=f"AI CW/CCW steering cap [0.1..1.0] (default: {DEFAULT_LIVE_MAX_STEERING})",
    )
    p_live.add_argument(
        "--marker-color",
        choices=("yellow", "orange", "green", "none"),
        default="yellow",
        help="Front tape marker color tracked by the error-correction guardrail (default: yellow)",
    )
    p_live.add_argument(
        "--no-guard",
        action="store_true",
        help="Disable visual tracker error detection & frame-edge guardrails (keeps speed clamps)",
    )
    p_live.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip the 3-pulse startup self-calibration step",
    )
    p_live.add_argument(
        "--thinking",
        choices=("minimal", "low", "medium", "high"),
        default="minimal",
        help="Gemini Live thinking level (minimal = lowest latency)",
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
        snap_resp = _snap_prefer_warm_daemon(
            args.config,
            args.output,
            args.socket,
            brightness=args.brightness,
            skip_frames=args.skip,
        )
        print(json.dumps(snap_resp))
        return 0 if snap_resp.get("ok") else 1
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
            enable_camera=not args.no_camera,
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
            resp["snapshot"] = _snap_prefer_warm_daemon(args.config, args.snap, args.socket)
        print(json.dumps(resp))
        return code
    if args.command == "sequence":
        moves = json.loads(args.moves)
        code, resp = _cmd_daemon_rpc(
            {"cmd": "sequence", "moves": moves},
            socket_path=args.socket,
            timeout_s=15.0,
        )
        if code == 0 and args.snap is not None:
            resp["snapshot"] = _snap_prefer_warm_daemon(args.config, args.snap, args.socket)
        print(json.dumps(resp))
        return code
    if args.command == "track-check":
        return _cmd_track_check(
            config_path=args.config,
            socket_path=args.socket,
            image_path=args.image,
            marker_color=args.marker_color,
        )
    if args.command == "calibrate":
        return _cmd_calibrate(
            socket_path=args.socket,
            marker_color=args.marker_color,
            throttle=args.throttle,
            steering=args.steering,
        )
    if args.command == "ai-drive":
        cfg = load_robot_config(args.config)
        run_fast_ai_driver(
            goal=args.goal,
            config=cfg,
            model=args.model,
            thinking_level=args.thinking,
            socket_path=args.socket,
            max_steps=args.max_steps,
            continuous=bool(args.continuous and not args.step_mode),
            max_hold_s=args.max_hold_s,
            max_throttle=args.max_throttle,
            max_steering=args.max_steering,
            enable_guard=not args.no_guard,
            calibrate=not args.no_calibrate,
            marker_color=args.marker_color,
        )
        return 0
    if args.command == "live-drive":
        cfg = load_robot_config(args.config)
        run_live_ai_driver(
            goal=args.goal,
            config=cfg,
            model=args.model,
            socket_path=args.socket,
            video_fps=args.fps,
            max_duration_s=args.max_seconds,
            max_hold_s=args.max_hold_s,
            max_throttle=args.max_throttle,
            max_steering=args.max_steering,
            thinking_level=args.thinking,
            enable_guard=not args.no_guard,
            calibrate=not args.no_calibrate,
            marker_color=args.marker_color,
        )
        return 0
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
