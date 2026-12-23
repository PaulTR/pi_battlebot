"""Command-line interface for pc-radio (teleop, bench-test, daemon, local skills, and Gemini Live)."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

from pc_radio.core.config import load_robot_config
from pc_radio.frontends.api import BackendName, CombatRobotController
from pc_radio.frontends.camera import (
    DEFAULT_SNAP_PATH,
    PersistentCamera,
    read_pi_throttled_status,
    snap_camera,
)
from pc_radio.frontends.daemon import (
    DEFAULT_SOCKET_PATH,
    RadioDaemonServer,
    send_daemon_command,
)
from pc_radio.frontends.hud import DEFAULT_HUD_PATH, render_hud_jpeg
from pc_radio.frontends.live_driver import LIVE_MODEL, run_live_ai_driver
from pc_radio.frontends.teleop import run_ssh_teleop
from pc_radio.frontends.vision_guard import (
    ArenaTracker,
    MarkerColor,
)
from pc_radio.frontends.warp import (
    DEFAULT_WARP_PATH,
    FloorWarp,
    parse_corners_string,
    render_warp_calibration_grid,
    save_floor_warp,
)

MARKER_CHOICES = ("yellow", "orange", "green", "magenta", "cyan", "none")


def _parse_keepouts_cli(raw_list: list[str] | None) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for spec in raw_list or []:
        parts = [p.strip() for p in spec.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Keepout must be 'x,y,radius', got '{spec}'")
        out.append({"x": float(parts[0]), "y": float(parts[1]), "radius": float(parts[2])})
    return out


def _parse_waypoints_cli(raw: str) -> list[dict[str, float]]:
    raw = raw.strip()
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON waypoints must be a list of {x, y} objects.")
        return data
    out: list[dict[str, float]] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Waypoint must be 'x,y', got '{chunk}'")
        out.append({"x": float(parts[0]), "y": float(parts[1])})
    return out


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
    throttled = read_pi_throttled_status()
    print(f"OK: Connected to pigpiod (version {pigpio_ver}, Pi hardware rev 0x{hw_rev:x}).")
    print(f"OK: Ready to output 3.3V DMA PPM on BCM GPIO {gpio}.")
    if throttled is not None:
        health = "HEALTHY" if throttled == "0x0" else "WARNING: power/thermal throttling detected!"
        print(f"Pi power/thermal status (vcgencmd get_throttled): {throttled} ({health})")
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        print(f"OK: OpenCV {cv2.__version__} + NumPy {np.__version__} available (fast V4L2 + <5ms tracker).")
    except ImportError:
        print("WARN: python3-opencv / python3-numpy not found in .venv.")
        print("      Install via apt: sudo apt-get install -y python3-opencv python3-numpy")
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
    """Use the running daemon's warm camera when available; fall back to fswebcam."""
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
    enable_warp: bool,
    marker_color: MarkerColor,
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
        enable_warp=enable_warp,
        marker_color=marker_color,
    )
    daemon.start()
    st = daemon._status_dict()
    weapon_note = "ALLOWED (bounded)" if allow_weapon else "HARD-LOCKED OFF (CH3=1000us)"
    drive_note = "ARMED" if arm_drive else "DISARMED (run `pc-radio arm` to enable)"
    cam_note = (
        f"WARM [{st['camera_backend']}: {st['camera_mode']}]"
        if daemon.camera_ready
        else f"OFF ({st['camera_error'] or 'disabled'})"
    )
    warp_note = "ON (bird's-eye)" if st.get("warp_enabled") else "OFF (raw)"
    print(f"pc-radio daemon listening on {socket_path}")
    print(f"  Backend: {backend} | Drive: {drive_note} | Weapon: {weapon_note}")
    print(f"  Camera:  {cam_note} | Warp: {warp_note}")
    print(
        f"  Tracker: marker={marker_color} | "
        f"Max burst: <= {max_move_s:.2f}s | Throttled: {st['throttled'] or 'n/a'}"
    )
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


def _cmd_camera_bench(
    config_path: Path | None,
    socket_path: Path,
    seconds: float,
    marker_color: MarkerColor,
) -> int:
    """Measure live camera FPS, frame age, tracker ms, TX jitter, and Pi power flags."""
    if socket_path.exists():
        resp = send_daemon_command(
            {
                "cmd": "camera_bench",
                "seconds": seconds,
                "marker_color": marker_color,
            },
            socket_path=socket_path,
            timeout_s=max(15.0, seconds + 10.0),
        )
        print(json.dumps(resp, indent=2))
        return 0 if resp.get("ok") else 1

    cfg = load_robot_config(config_path)
    cam = PersistentCamera(cfg.camera)
    tracker = ArenaTracker(marker_color=marker_color)
    cam.start()
    try:
        t0 = time.monotonic()
        ages_ms: list[float] = []
        track_ms: list[float] = []
        last_seq = -1
        while (time.monotonic() - t0) < seconds:
            frame = cam.get_latest_frame(wait_fresh=True, min_new_frames=1, timeout_s=0.5)
            if frame.seq == last_seq:
                continue
            last_seq = frame.seq
            ages_ms.append(frame.age_ms)
            t_tr = time.monotonic()
            tracker.observe_frame(frame)
            track_ms.append((time.monotonic() - t_tr) * 1000.0)
        elapsed = max(0.001, time.monotonic() - t0)
        ages_sorted = sorted(ages_ms)
        track_sorted = sorted(track_ms)

        def pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            return round(vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))], 2)

        out = {
            "ok": True,
            "seconds": round(elapsed, 2),
            "frames_sampled": len(ages_ms),
            "measured_fps": round(len(ages_ms) / elapsed, 1),
            "camera_fps": cam.measured_fps,
            "camera_backend": cam.backend_name,
            "camera_mode": cam.negotiated_mode,
            "frame_age_p50_ms": pct(ages_sorted, 0.50),
            "frame_age_p95_ms": pct(ages_sorted, 0.95),
            "tracker_p50_ms": pct(track_sorted, 0.50),
            "tracker_p95_ms": pct(track_sorted, 0.95),
            "throttled": read_pi_throttled_status(),
        }
        print(json.dumps(out, indent=2))
        return 0
    finally:
        cam.stop()


def _cmd_track_check(
    config_path: Path | None,
    socket_path: Path,
    image_path: Path | None,
    marker_color: MarkerColor,
    hud_out: Path | None,
) -> int:
    """Inspect a live frame or JPEG with ArenaTracker v2 and optionally save a 640x480 HUD preview."""
    obs_dict: dict[str, Any] | None = None
    jpeg_bytes: bytes | None = None
    hud_state: dict[str, Any] = {}
    frame_age_ms: float | None = None
    tracker_ms: float | None = None
    source = ""

    if image_path is not None:
        jpeg_bytes = image_path.read_bytes()
        source = str(image_path)
    elif socket_path.exists():
        try:
            resp = send_daemon_command(
                {
                    "cmd": "observe",
                    "wait_fresh": True,
                    "include_base64": hud_out is not None,
                    "marker_color": marker_color,
                },
                socket_path=socket_path,
                timeout_s=5.0,
            )
            if resp.get("ok") and resp.get("observation") is not None:
                obs_dict = resp["observation"]
                hud_state = resp.get("hud_state") or {}
                frame_age_ms = resp.get("frame_age_ms")
                tracker_ms = resp.get("tracker_ms")
                source = f"daemon ({resp.get('camera_backend', 'camera')})"
                if "jpeg_b64" in resp:
                    jpeg_bytes = base64.b64decode(resp["jpeg_b64"])
        except Exception:
            pass

    if obs_dict is None:
        if jpeg_bytes is None:
            snap_resp = _snap_prefer_warm_daemon(config_path, DEFAULT_SNAP_PATH, socket_path)
            if not snap_resp.get("ok"):
                print(json.dumps(snap_resp))
                return 1
            jpeg_bytes = Path(str(snap_resp["path"])).read_bytes()
            source = f"{snap_resp['path']} ({snap_resp.get('source', 'camera')})"
        tracker = ArenaTracker(marker_color=marker_color)
        t0 = time.monotonic()
        obs = tracker.observe_jpeg(jpeg_bytes)
        tracker_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if obs is None:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Could not decode JPEG (install python3-opencv or ffmpeg).",
                        "source": source,
                    }
                )
            )
            return 1
        obs_dict = obs.to_dict()

    saved_hud: str | None = None
    if hud_out is not None and jpeg_bytes is not None:
        render_hud_jpeg(
            jpeg_bytes,
            obs_dict,
            skill_status=str(hud_state.get("skill_status", "TRACK_CHECK")),
            frame_age_ms=float(frame_age_ms) if frame_age_ms is not None else None,
            save_path=hud_out,
        )
        saved_hud = str(hud_out)

    out: dict[str, Any] = {
        "ok": True,
        "source": source,
        "marker_color": marker_color,
        "tracker_ms": tracker_ms,
        **obs_dict,
    }
    if saved_hud is not None:
        out["hud_path"] = saved_hud
    print(json.dumps(out, indent=2))
    return 0


def _cmd_calibrate(
    socket_path: Path,
    marker_color: MarkerColor,
    throttle: float,
    steering: float,
) -> int:
    """Run exact 4-pulse closed-loop floor/battery calibration inside the running daemon."""
    status = send_daemon_command({"cmd": "status"}, socket_path=socket_path)
    if not status.get("ok"):
        print(json.dumps(status))
        return 1
    if status.get("state") != "ARMED":
        arm_resp = send_daemon_command({"cmd": "arm"}, socket_path=socket_path)
        if not arm_resp.get("ok"):
            print(json.dumps(arm_resp))
            return 1

    resp = send_daemon_command(
        {
            "cmd": "calibrate",
            "marker_color": marker_color,
            "cal_throttle": throttle,
            "cal_steering": steering,
        },
        socket_path=socket_path,
        timeout_s=20.0,
    )
    if not resp.get("ok"):
        print(json.dumps(resp, indent=2))
        return 1
    if resp.get("summary"):
        print(resp["summary"])
    print(
        json.dumps(
            {
                "ok": True,
                "calibration": resp.get("calibration"),
                "kinematics": resp.get("kinematics"),
                "tx_stats": resp.get("tx_stats"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_calibrate_warp(
    config_path: Path | None,
    socket_path: Path,
    *,
    corners_str: str | None,
    margin: float,
    clear: bool,
    out_path: Path,
    grid_out: Path,
    result_out: Path,
) -> int:
    """Preview 0.1 grid or configure/clear the 4-point bird's-eye floor homography warp."""
    daemon_up = socket_path.exists()

    if clear:
        if daemon_up:
            resp = send_daemon_command(
                {"cmd": "set_warp", "clear": True, "remove_file": True, "path": str(out_path)},
                socket_path=socket_path,
            )
            print(json.dumps(resp, indent=2))
            return 0 if resp.get("ok") else 1
        if out_path.exists():
            out_path.unlink()
        print(json.dumps({"ok": True, "message": f"Cleared warp file {out_path}"}))
        return 0

    prev_corners = None
    if daemon_up:
        st = send_daemon_command({"cmd": "status"}, socket_path=socket_path)
        if st.get("ok") and st.get("warp_enabled"):
            prev_corners = st.get("warp_corners")
            send_daemon_command({"cmd": "set_warp", "clear": True}, socket_path=socket_path)
            time.sleep(0.15)

    snap_resp = _snap_prefer_warm_daemon(config_path, Path("/tmp/warp_raw.jpg"), socket_path)
    if not snap_resp.get("ok"):
        print(json.dumps(snap_resp))
        return 1
    raw_jpeg = Path(str(snap_resp["path"])).read_bytes()

    if not corners_str:
        render_warp_calibration_grid(raw_jpeg, corners=None, save_path=grid_out)
        if daemon_up and prev_corners:
            send_daemon_command(
                {"cmd": "set_warp", "corners": prev_corners, "save": False},
                socket_path=socket_path,
            )
        print(
            json.dumps(
                {
                    "ok": True,
                    "grid_path": str(grid_out),
                    "next_step": (
                        "Inspect grid_path to read 4 floor square corners (TL;TR;BR;BL), then run: "
                        'pc-radio calibrate-warp --corners "x1,y1;x2,y2;x3,y3;x4,y4"'
                    ),
                },
                indent=2,
            )
        )
        return 0

    corners = parse_corners_string(corners_str)
    warp = FloorWarp(corners=corners, margin=margin)
    warp.validate()
    render_warp_calibration_grid(raw_jpeg, corners=corners, save_path=grid_out)
    warped_jpeg = warp.warp_jpeg(raw_jpeg)
    result_out.parent.mkdir(parents=True, exist_ok=True)
    result_out.write_bytes(warped_jpeg)
    saved = save_floor_warp(warp, out_path)

    daemon_resp: dict[str, Any] | None = None
    if daemon_up:
        daemon_resp = send_daemon_command(
            {
                "cmd": "set_warp",
                "corners": [list(pt) for pt in corners],
                "margin": margin,
                "save": True,
                "path": str(out_path),
            },
            socket_path=socket_path,
        )

    print(
        json.dumps(
            {
                "ok": True,
                "warp": warp.to_dict(),
                "saved_path": str(saved),
                "grid_path": str(grid_out),
                "result_path": str(result_out),
                "daemon_updated": bool(daemon_resp and daemon_resp.get("ok")),
            },
            indent=2,
        )
    )
    return 0


def _cmd_skill(args: argparse.Namespace) -> int:
    """Execute one standalone closed-loop motion skill via daemon (for Stages 3-4 bench testing)."""
    sub = args.skill_cmd
    if sub == "cancel":
        code, resp = _cmd_daemon_rpc({"cmd": "cancel_skill"}, socket_path=args.socket)
        print(json.dumps(resp, indent=2))
        return code
    if sub == "locate":
        code, resp = _cmd_daemon_rpc(
            {"cmd": "seed_robot", "x": args.x, "y": args.y, "heading_deg": args.heading},
            socket_path=args.socket,
        )
        print(json.dumps(resp, indent=2))
        return code

    skill_args: dict[str, Any] = {}
    if sub == "turn-to":
        skill_name = "turn_to_heading"
        skill_args = {"target_deg": args.deg, "tolerance_deg": args.tol}
    elif sub == "turn-by":
        skill_name = "turn_by"
        skill_args = {"delta_deg": args.deg}
    elif sub == "move-rel":
        skill_name = "move_relative"
        skill_args = {"distance": args.distance, "allow_contact": args.allow_contact}
    elif sub == "drive-to":
        skill_name = "drive_to"
        skill_args = {
            "x": args.x,
            "y": args.y,
            "arrival_radius": args.radius,
            "final_heading_deg": args.heading,
            "reverse": args.reverse,
            "keepout_circles": _parse_keepouts_cli(args.keepout),
            "allow_contact": args.allow_contact,
        }
    elif sub == "waypoints":
        skill_name = "follow_waypoints"
        skill_args = {
            "waypoints": _parse_waypoints_cli(args.points),
            "waypoint_radius": args.radius,
            "keepout_circles": _parse_keepouts_cli(args.keepout),
            "total_timeout_s": args.timeout,
        }
    else:
        raise ValueError(f"Unsupported skill subcommand: {sub}")

    payload: dict[str, Any] = {
        "cmd": "run_skill",
        "skill": skill_name,
        "args": skill_args,
        "marker_color": args.marker_color,
    }
    code, resp = _cmd_daemon_rpc(payload, socket_path=args.socket, timeout_s=20.0)
    print(json.dumps(resp, indent=2))
    return code


def _cmd_daemon_rpc(
    payload: dict[str, object],
    socket_path: Path,
    timeout_s: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    resp = send_daemon_command(payload, socket_path=socket_path, timeout_s=timeout_s)
    return (0 if resp.get("ok") else 1), resp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pc-radio",
        description="Raspberry Pi -> FlySky FS-i6 Trainer PPM battlebot controller (Teleop, Skills & Gemini Live)",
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

    p_check = sub.add_parser("check-pi", help="Verify pigpiod, OpenCV/NumPy, and Pi power health")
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

    p_snap = sub.add_parser("snap", help="Capture a USB webcam JPEG (warm daemon or fswebcam)")
    p_snap.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_SNAP_PATH,
        help=f"Output JPEG path (default: {DEFAULT_SNAP_PATH})",
    )
    p_snap.add_argument("--brightness", type=int, default=None, help="Override V4L2 brightness (cold snap)")
    p_snap.add_argument("--skip", type=int, default=None, help="Override fswebcam warmup skip frames")

    p_cbench = sub.add_parser(
        "camera-bench",
        help="Benchmark camera FPS, frame age, tracker ms, TX jitter, and Pi throttling",
    )
    p_cbench.add_argument("--seconds", type=float, default=5.0, help="Soak duration (default: 5s)")
    p_cbench.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")

    p_daemon = sub.add_parser(
        "daemon",
        help="Run background 50 Hz PPM + warm V4L2 camera + local closed-loop motion skill daemon",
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
        help="Disable persistent warm camera inside the daemon",
    )
    p_daemon.add_argument(
        "--no-warp",
        action="store_true",
        help="Disable automatic 4-point bird's-eye floor warp even if configured",
    )
    p_daemon.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")
    p_daemon.add_argument("--max-move-s", type=float, default=1.5)
    p_daemon.add_argument("--max-weapon-s", type=float, default=1.5)
    p_daemon.add_argument("--settle-s", type=float, default=0.25)

    p_move = sub.add_parser(
        "move",
        help="Execute one exact frame-counted drive burst via daemon and auto-stop",
    )
    p_move.add_argument("--throttle", type=float, default=0.0, help="Forward (+1) to Reverse (-1)")
    p_move.add_argument("--steering", type=float, default=0.0, help="CW (+1) to CCW (-1)")
    p_move.add_argument("--seconds", type=float, default=0.20, help="Burst duration (default: 0.20s)")
    p_move.add_argument(
        "--snap",
        nargs="?",
        const=DEFAULT_SNAP_PATH,
        default=None,
        type=Path,
        help="Capture a fresh warm JPEG right after stopping",
    )

    p_seq = sub.add_parser(
        "sequence",
        help="Execute chained back-to-back drive segments without pausing between them",
    )
    p_seq.add_argument(
        "--moves",
        required=True,
        help='JSON array, e.g. \'[{"throttle":0.80,"steering":0.0,"seconds":0.25}]\'',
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
        help="Inspect live/JPEG ArenaTracker v2 lock & save 640x480 Visual Grounding HUD preview",
    )
    p_track.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=None,
        help="Optional JPEG file to analyze (defaults to live camera frame)",
    )
    p_track.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")
    p_track.add_argument(
        "--hud-out",
        type=Path,
        default=DEFAULT_HUD_PATH,
        help=f"Save 640x480 HUD preview JPEG (default: {DEFAULT_HUD_PATH})",
    )
    p_track.add_argument("--no-hud", action="store_true", help="Skip saving HUD preview JPEG")

    p_cal = sub.add_parser(
        "calibrate",
        help="Run exact 4-pulse floor/battery calibration (CW, CCW, safe straight out & back)",
    )
    p_cal.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")
    p_cal.add_argument("--throttle", type=float, default=0.85)
    p_cal.add_argument("--steering", type=float, default=0.85)

    p_warp = sub.add_parser(
        "calibrate-warp",
        help="Preview 0.1 coordinate grid or configure 4-point bird's-eye floor perspective warp",
    )
    p_warp.add_argument(
        "--corners",
        default=None,
        help='Four normalized floor corners TL;TR;BR;BL (e.g. "0.18,0.22;0.82,0.22;0.94,0.88;0.06,0.88")',
    )
    p_warp.add_argument("--margin", type=float, default=0.08, help="Output border margin [0..0.35] (default: 0.08)")
    p_warp.add_argument("--clear", action="store_true", help="Disable floor warp and remove saved warp file")
    p_warp.add_argument("--out", type=Path, default=DEFAULT_WARP_PATH, help=f"Warp JSON path (default: {DEFAULT_WARP_PATH})")
    p_warp.add_argument("--grid-out", type=Path, default=Path("/tmp/warp_grid.jpg"))
    p_warp.add_argument("--result-out", type=Path, default=Path("/tmp/warp_result.jpg"))

    p_skill = sub.add_parser(
        "skill",
        help="Run a standalone local closed-loop motion skill on the daemon (no VLM)",
    )
    p_skill.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")
    skill_sub = p_skill.add_subparsers(dest="skill_cmd", required=True)

    ps_tt = skill_sub.add_parser("turn-to", help="Closed-loop spot-turn to absolute HUD heading")
    ps_tt.add_argument("--deg", type=float, required=True, help="Target heading [-180..180] (0=R, +90=D, -90=U)")
    ps_tt.add_argument("--tol", type=float, default=12.0, help="Tolerance degrees (default: 12)")

    ps_tb = skill_sub.add_parser("turn-by", help="Relative spot-turn (+CW, -CCW); works markerless")
    ps_tb.add_argument("--deg", type=float, required=True, help="Relative degrees [-180..180]")

    ps_mr = skill_sub.add_parser("move-rel", help="Move straight forward (+) or reverse (-)")
    ps_mr.add_argument("--distance", type=float, required=True, help="Frame-width units [-0.45..+0.45]")
    ps_mr.add_argument("--allow-contact", action="store_true")

    ps_dt = skill_sub.add_parser("drive-to", help="Closed-loop drive to normalized HUD point (x, y)")
    ps_dt.add_argument("--x", type=float, required=True, help="Target X [0.08..0.92]")
    ps_dt.add_argument("--y", type=float, required=True, help="Target Y [0.08..0.92]")
    ps_dt.add_argument("--radius", type=float, default=0.06, help="Arrival radius (default: 0.06)")
    ps_dt.add_argument("--heading", type=float, default=None, help="Optional final heading deg")
    ps_dt.add_argument("--reverse", action="store_true")
    ps_dt.add_argument("--keepout", action="append", help="Keepout circle 'x,y,radius' (repeatable)")
    ps_dt.add_argument("--allow-contact", action="store_true")

    ps_wp = skill_sub.add_parser("waypoints", help="Follow up to 4 HUD waypoints (<=8.0s wall cap)")
    ps_wp.add_argument(
        "--points",
        required=True,
        help="Semicolon-separated 'x1,y1;x2,y2;...' or JSON array",
    )
    ps_wp.add_argument("--radius", type=float, default=0.07)
    ps_wp.add_argument("--keepout", action="append", help="Keepout circle 'x,y,radius' (repeatable)")
    ps_wp.add_argument("--timeout", type=float, default=8.0)

    ps_loc = skill_sub.add_parser("locate", help="Seed local tracker robot pose (x, y) & optional heading")
    ps_loc.add_argument("--x", type=float, required=True, help="Robot X [0..1]")
    ps_loc.add_argument("--y", type=float, required=True, help="Robot Y [0..1]")
    ps_loc.add_argument("--heading", type=float, default=None, help="Optional heading deg [-180..180]")

    skill_sub.add_parser("cancel", help="Immediately cancel any running skill without ESTOP")

    p_live = sub.add_parser(
        "live-drive",
        help="Gemini Live 1 (`gemini-live-1`) visual pilot driving via local closed-loop skills + 640x480 HUD",
    )
    p_live.add_argument(
        "--goal",
        required=True,
        help="Natural-language mission goal (e.g. 'Drive around the center obstacle and park in the top-left corner without colliding or leaving the frame.')",
    )
    p_live.add_argument("--model", default=LIVE_MODEL, help=f"Live API model (default: {LIVE_MODEL})")
    p_live.add_argument("--fps", type=float, default=1.0, help="HUD video stream FPS (default: 1.0)")
    p_live.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional session cap in seconds (default: 0 = unlimited until task_complete or Ctrl-C)",
    )
    p_live.add_argument(
        "--thinking",
        choices=("minimal", "low", "medium", "high"),
        default="medium",
        help="Gemini Live thinking level (default: medium = background reasoning + NON_BLOCKING skills; minimal = lowest-latency BLOCKING)",
    )
    p_live.add_argument("--marker-color", choices=MARKER_CHOICES, default="yellow")
    p_live.add_argument("--no-calibrate", action="store_true", help="Skip 4-pulse startup self-calibration")
    p_live.add_argument("--no-hud", action="store_true", help="Send raw frames without 640x480 HUD overlay")
    p_live.add_argument(
        "--hud-out",
        type=Path,
        default=DEFAULT_HUD_PATH,
        help=f"Path to continuously save latest HUD JPEG (default: {DEFAULT_HUD_PATH})",
    )
    p_live.add_argument(
        "--pure-gemini",
        action="store_true",
        help="Teaching mode: expose ONLY turn_by + move_relative (pure Gemini visual loop, no closed-loop waypoints)",
    )
    p_live.add_argument(
        "--hud-server",
        action="store_true",
        help="Serve live offline browser HUD dashboard (MJPEG stream, transcripts & controls)",
    )
    p_live.add_argument(
        "--hud-port",
        type=int,
        default=8080,
        help="Port for --hud-server dashboard (default: 8080)",
    )
    p_live.add_argument(
        "--audio-out",
        action="store_true",
        help="Play Gemini Live 24 kHz voice commentary out the Pi speaker (via aplay/paplay/play)",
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
    if args.command == "camera-bench":
        return _cmd_camera_bench(
            config_path=args.config,
            socket_path=args.socket,
            seconds=args.seconds,
            marker_color=args.marker_color,
        )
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
            enable_warp=not args.no_warp,
            marker_color=args.marker_color,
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
            hud_out=None if args.no_hud else args.hud_out,
        )
    if args.command == "calibrate":
        return _cmd_calibrate(
            socket_path=args.socket,
            marker_color=args.marker_color,
            throttle=args.throttle,
            steering=args.steering,
        )
    if args.command == "calibrate-warp":
        return _cmd_calibrate_warp(
            config_path=args.config,
            socket_path=args.socket,
            corners_str=args.corners,
            margin=args.margin,
            clear=args.clear,
            out_path=args.out,
            grid_out=args.grid_out,
            result_out=args.result_out,
        )
    if args.command == "skill":
        return _cmd_skill(args)
    if args.command == "live-drive":
        cfg = load_robot_config(args.config)
        run_live_ai_driver(
            goal=args.goal,
            config=cfg,
            model=args.model,
            socket_path=args.socket,
            video_fps=args.fps,
            max_duration_s=args.max_seconds,
            thinking_level=args.thinking,
            calibrate=not args.no_calibrate,
            enable_hud=not args.no_hud,
            hud_path=None if args.no_hud else args.hud_out,
            marker_color=args.marker_color,
            pure_gemini=args.pure_gemini,
            hud_server=args.hud_server,
            hud_port=args.hud_port,
            audio_out=args.audio_out,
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
