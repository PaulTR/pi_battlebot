"""Real-time Gemini Live 1 (`gemini-live-1`) WebSocket video streaming battlebot pilot (Tier 3)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import sys
import time
from pathlib import Path
from typing import Any, Callable

from pc_radio.core.env import require_gemini_api_key
from pc_radio.core.types import RobotConfig
from pc_radio.frontends.camera import PersistentCamera
from pc_radio.frontends.daemon import DEFAULT_SOCKET_PATH, send_daemon_command
from pc_radio.frontends.vision_guard import (
    ArenaTracker,
    DriveGuardrail,
    MarkerColor,
    StartupCalibration,
    compass_label,
    run_startup_calibration,
)

# Gemini Live 1 (GA Dec 2026): recommended production Live API model on v1beta
# BidiGenerateContent WebSockets (drop-in upgrade over `gemini-4-live`, supporting
# `thinking_level="minimal"`, proactive video, and NON_BLOCKING tool calls).
LIVE_MODEL = "gemini-live-1"
DEFAULT_LIVE_MAX_THROTTLE = 0.85
DEFAULT_LIVE_MAX_STEERING = 0.90
DEFAULT_LIVE_MAX_HOLD_S = 0.32


def build_live_tool_declarations(types_mod: Any) -> list[Any]:
    """Build NON_BLOCKING function declarations for real-time continuous robot steering."""
    set_drive_decl = types_mod.FunctionDeclaration(
        name="set_drive",
        description=(
            "Continuously steer and drive the robot right now. Updates take effect immediately "
            "and auto-stop after hold_seconds unless refreshed by another set_drive call. "
            "Steering is top-down rotation: positive (+) = CLOCKWISE, negative (-) = COUNTER-CLOCKWISE. "
            "Combine throttle (0.65-0.9) with gentle steering (±0.20 to ±0.45) for smooth curves."
        ),
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "throttle": {
                    "type": "NUMBER",
                    "description": "Forward (+1.0) to reverse (-1.0); 0.0 = spot turn / no forward-back motion.",
                },
                "steering": {
                    "type": "NUMBER",
                    "description": (
                        "Top-down rotation: +1.0 = CLOCKWISE (turns right from robot's front), "
                        "-1.0 = COUNTER-CLOCKWISE (turns left from robot's front), 0.0 = straight. "
                        "CARPET RULE: ±0.45 stalls! Use firm ±0.85 with short hold_seconds=0.12-0.16s for turns."
                    ),
                },
                "hold_seconds": {
                    "type": "NUMBER",
                    "description": "Short watchdog burst in seconds (0.12-0.18s for turns, 0.16-0.26s for forward steps).",
                },
                "note": {
                    "type": "STRING",
                    "description": "Short 3-6 word description of the maneuver.",
                },
            },
            "required": ["throttle", "steering"],
        },
    )
    stop_robot_decl = types_mod.FunctionDeclaration(
        name="stop_robot",
        description="Immediately stop all robot motion (0.0 throttle, 0.0 steering).",
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "reason": {"type": "STRING", "description": "Why the robot is stopping."},
            },
        },
    )
    task_complete_decl = types_mod.FunctionDeclaration(
        name="task_complete",
        description="Stop the robot and end the live driving session once the mission is complete.",
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "summary": {"type": "STRING", "description": "Short summary of mission completion."},
            },
            "required": ["summary"],
        },
    )
    return [
        types_mod.Tool(
            function_declarations=[set_drive_decl, stop_robot_decl, task_complete_decl]
        )
    ]


def build_live_system_instruction(
    goal: str,
    calibration: StartupCalibration | None = None,
) -> str:
    cal_block = f"{calibration.format_for_prompt()}\n" if calibration is not None else ""
    return (
        "You are a fast, real-time visual pilot driving a small combat robot on carpet using a live "
        "stationary, NON-MIRRORED overhead/angled camera feed.\n"
        f"MISSION GOAL: {goal}\n"
        f"{cal_block}"
        "VERIFIED KINEMATICS (CRITICAL):\n"
        "- The camera is NOT mirrored.\n"
        "- `steering > 0` (+0.1 to +1.0) spins the robot CLOCKWISE (CW) viewed from above "
        "(turns right from the robot's own front).\n"
        "- `steering < 0` (-0.1 to -1.0) spins the robot COUNTER-CLOCKWISE (CCW) viewed from above "
        "(turns left from the robot's own front).\n"
        "- NEVER equate steering sign with screen-left/screen-right! First identify the robot's FRONT "
        "(sloped wedge / colored front tape marker, or direction of positive-throttle motion), then "
        "choose CLOCKWISE (+) or COUNTER-CLOCKWISE (-) to rotate its nose toward the desired path.\n"
        "- CARPET TORQUE PHYSICS (BENCH-MEASURED): weak steering (±0.40..±0.55) STALLS on carpet, "
        "and mixing forward throttle with steering (e.g. thr=0.75, str=0.35) whips wildly! "
        "ALWAYS use crisp, SEPARATE calibrated moves matching STARTUP CALIBRATION above: "
        "either a pure spot-turn (`throttle=0, steering=±0.85, hold_seconds=0.12..0.19`) to aim at "
        "the Orbit Guidance tangent heading, OR a straight forward step (`throttle=0.80, steering=0.0, hold_seconds=0.14..0.18`).\n"
        "- Follow the `Orbit guidance` line in [TELEMETRY] — pick ONE orbit direction (CCW or CW) and "
        "stick with it until you complete the full 360° loop around the blue hexapod! "
        "Whenever `Orbit guidance` says ALIGNED (within ±30°), IMMEDIATELY drive FORWARD—do NOT keep "
        "wiggling CW/CCW in place trying to hit 0°!\n"
        "- A local safety guardrail monitors the camera and may clamp/override commands near frame edges "
        "or obstacles; follow any [GUARDRAIL] or [TELEMETRY] messages immediately.\n"
        "DRIVING RULES:\n"
        "1. Immediately start steering by calling `set_drive(throttle, steering, hold_seconds)`.\n"
        "2. Watch the live video stream continuously and refresh `set_drive` every ~0.4-0.7 seconds.\n"
        "3. Keep clear of furniture, walls, obstacles, and camera frame edges. IF BLOCKED/STALLED pushing "
        "forward into the hexapod: NEVER keep pushing forward! Immediately call `set_drive(throttle=-0.85, "
        "steering=0.0, hold_seconds=0.18)` to BACK UP, then spot-turn away and go around with wider clearance.\n"
        "4. IF THE ROBOT LEAVES THE FRAME: Do NOT give up or call `task_complete`! Backtrack right away "
        "by reversing/inverting your last move (e.g. negative throttle if you drove forward out of view, "
        "or follow any [TELEMETRY ALERT] backtrack suggestion) until the robot is back in frame, then "
        "resume the mission.\n"
        "5. Keep spoken commentary ultra-brief (2-5 words) so tool calls stay snappy.\n"
        "6. Call `task_complete` ONLY when the mission goal is finished (or after repeated backtracks fail)."
    )


def _fetch_daemon_jpeg(socket_path: Path) -> bytes:
    resp = send_daemon_command(
        {"cmd": "snap", "wait_fresh": False, "include_base64": True},
        socket_path=socket_path,
        timeout_s=3.0,
    )
    if not resp.get("ok") or "jpeg_b64" not in resp:
        raise RuntimeError(f"Daemon snap failed: {resp.get('error', 'unknown')}")
    return base64.b64decode(resp["jpeg_b64"])


async def _run_live_session_async(
    goal: str,
    config: RobotConfig,
    *,
    model: str = LIVE_MODEL,
    socket_path: Path = DEFAULT_SOCKET_PATH,
    video_fps: float = 1.5,
    max_duration_s: float = 0.0,  # 0 = run until task_complete (or Ctrl-C / 'stop')
    max_hold_s: float = DEFAULT_LIVE_MAX_HOLD_S,
    max_throttle: float = DEFAULT_LIVE_MAX_THROTTLE,
    max_steering: float = DEFAULT_LIVE_MAX_STEERING,
    thinking_level: str = "minimal",
    enable_guard: bool = True,
    calibrate: bool = True,
    marker_color: MarkerColor = "yellow",
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    tracker: ArenaTracker | None = None,
    guardrail: DriveGuardrail | None = None,
) -> dict[str, Any]:
    api_key = require_gemini_api_key()
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai >= 3.8.0 is required for Gemini Live 1. "
            "Install with: `pip install -e '.[ai]'`"
        ) from exc

    # Live API (BidiGenerateContent) requires v1beta!
    client = (
        client_factory(api_key)
        if client_factory is not None
        else genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    )
    send_cmd = command_sender or (lambda payload: send_daemon_command(payload, socket_path=socket_path))

    status = send_cmd({"cmd": "status"})
    if not status.get("ok"):
        raise RuntimeError(f"pc-radio daemon error: {status.get('error')}")
    if status.get("state") != "ARMED":
        arm_resp = send_cmd({"cmd": "arm"})
        if not arm_resp.get("ok"):
            raise RuntimeError(f"Could not arm daemon drive: {arm_resp.get('error')}")

    local_cam: PersistentCamera | None = None
    if frame_provider is None:
        if status.get("camera_ready"):
            frame_provider = lambda: _fetch_daemon_jpeg(socket_path)
        else:
            local_cam = PersistentCamera(config.camera)
            local_cam.start()
            frame_provider = lambda: local_cam.get_latest_jpeg(wait_fresh=False)

    active_tracker = tracker if tracker is not None else (ArenaTracker(marker_color) if enable_guard else None)
    active_guard = (
        guardrail
        if guardrail is not None
        else DriveGuardrail(
            max_throttle=max_throttle,
            max_steering=max_steering,
            max_hold_s=max_hold_s,
        )
    )

    cal: StartupCalibration | None = None
    if enable_guard and calibrate and active_tracker is not None:
        cal = await asyncio.to_thread(
            run_startup_calibration,
            active_tracker,
            frame_provider,
            send_cmd,
            cal_throttle=min(0.85, max_throttle),
            cal_steering=min(0.85, max_steering),
        )
        active_guard.apply_calibration(cal)
        if cal is not None:
            print(
                f"  [Guardrail Tuned] max_hold_s={active_guard.max_hold_s:.2f}s "
                f"max_turn_s={active_guard.max_turn_s:.2f}s trim={active_guard.steering_trim:+.2f}\n",
                flush=True,
            )

    tools = build_live_tool_declarations(types)
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_live_system_instruction(goal, calibration=cal),
        tools=tools,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        proactivity=types.ProactivityConfig(proactive_video=True),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
    )

    done_event = asyncio.Event()
    stats: dict[str, Any] = {
        "frames_sent": 0,
        "tool_calls": 0,
        "guard_overrides": 0,
        "calibrated": cal is not None,
        "completed": False,
        "summary": "",
    }
    last_tool_time = [time.monotonic()]
    last_motion_done_s = [0.0]
    target_lost_announced = [False]
    frame_interval = 1.0 / max(0.5, min(5.0, video_fps))

    dur_label = "unlimited" if max_duration_s <= 0 else f"{max_duration_s:.0f}s"
    print(
        f"=== pc-radio Gemini Live Pilot ({model} @ {video_fps:.1f} fps, thinking={thinking_level}, "
        f"duration={dur_label}, guard={'ON' if enable_guard else 'OFF'}, "
        f"caps=thr:{active_guard.max_throttle:.2f}/str:{active_guard.max_steering:.2f}/"
        f"hold:{active_guard.max_hold_s:.2f}s/turn:{active_guard.max_turn_s:.2f}s) ==="
    )
    print(f"Goal: {goal}")
    print("Type live instructions + Enter anytime (e.g. 'tighter circle', 'stop'), or Ctrl-C to abort.\n")

    try:
        async with client.aio.live.connect(model=model, config=live_config) as session:
            async def receive_loop() -> None:
                while not done_event.is_set():
                    async for msg in session.receive():
                        if msg.go_away:
                            print(f"\n[Live] GoAway received (time_left={msg.go_away.time_left})")
                            done_event.set()
                            return

                        sc = msg.server_content
                        if sc and sc.output_transcription and sc.output_transcription.text:
                            print(f"[Gemini] {sc.output_transcription.text}", flush=True)

                        if msg.tool_call and msg.tool_call.function_calls:
                            responses = []
                            for fc in msg.tool_call.function_calls:
                                args = dict(fc.args or {})
                                stats["tool_calls"] += 1
                                last_tool_time[0] = time.monotonic()

                                if fc.name == "set_drive":
                                    raw_thr = max(-1.0, min(1.0, float(args.get("throttle", 0.0))))
                                    raw_ste = max(-1.0, min(1.0, float(args.get("steering", 0.0))))
                                    eff_max_hold = active_guard.max_hold_s if enable_guard else max_hold_s
                                    raw_hold = max(0.10, min(eff_max_hold, float(args.get("hold_seconds", 0.22))))
                                    note = str(args.get("note", ""))

                                    if enable_guard:
                                        guarded = active_guard.filter_command(raw_thr, raw_ste, raw_hold)
                                        thr, ste, hold = guarded.throttle, guarded.steering, guarded.duration_s
                                        active_guard.record_executed(guarded)
                                        if guarded.overridden:
                                            stats["guard_overrides"] += 1
                                            print(
                                                f"[GUARDRAIL OVERRIDE #{stats['guard_overrides']}] {guarded.reason} "
                                                f"-> thr={thr:+.2f} str={ste:+.2f} hold={hold:.2f}s",
                                                flush=True,
                                            )
                                    else:
                                        guarded = None
                                        thr = max(-max_throttle, min(max_throttle, raw_thr))
                                        ste = max(-max_steering, min(max_steering, raw_ste))
                                        hold = raw_hold

                                    res = await asyncio.to_thread(
                                        send_cmd,
                                        {
                                            "cmd": "set_drive",
                                            "throttle": thr,
                                            "steering": ste,
                                            "hold_s": hold,
                                        },
                                    )
                                    # Wait briefly past hold_s before letting video_loop grade this move,
                                    # preventing async phase-lag from misattributing motion to the wrong tool!
                                    last_motion_done_s[0] = time.monotonic() + hold + 0.35
                                    print(
                                        f"[Tool #{stats['tool_calls']}] set_drive "
                                        f"thr={thr:+.2f} str={ste:+.2f} hold={hold:.2f}s | {note}",
                                        flush=True,
                                    )
                                    resp_body: dict[str, Any] = {
                                        "result": (
                                            "overridden_by_guardrail"
                                            if (guarded is not None and guarded.overridden)
                                            else ("ok" if res.get("ok") else f"error: {res.get('error')}")
                                        ),
                                        "executed_throttle": thr,
                                        "executed_steering": ste,
                                        "executed_hold_s": hold,
                                    }
                                    cur_obs = active_guard.last_obs
                                    if cur_obs is not None and cur_obs.robot_detected:
                                        cur_hdg = active_guard.effective_heading(cur_obs)
                                        resp_body["robot_pos"] = [cur_obs.robot_x, cur_obs.robot_y]
                                        resp_body["heading_deg"] = cur_hdg
                                        resp_body["heading_compass"] = compass_label(cur_hdg)
                                        if cur_obs.obstacle_distance is not None:
                                            resp_body["obstacle_distance"] = round(cur_obs.obstacle_distance, 3)
                                    if guarded is not None and guarded.overridden:
                                        resp_body["guardrail_reason"] = guarded.reason
                                    if thinking_level == "minimal" and not (guarded is not None and guarded.overridden):
                                        resp_body["scheduling"] = "SILENT"
                                    responses.append(
                                        types.FunctionResponse(
                                            id=fc.id, name=fc.name, response=resp_body
                                        )
                                    )
                                elif fc.name == "stop_robot":
                                    reason = str(args.get("reason", "requested"))
                                    await asyncio.to_thread(
                                        send_cmd,
                                        {"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1},
                                    )
                                    print(f"[Tool #{stats['tool_calls']}] stop_robot | {reason}", flush=True)
                                    responses.append(
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fc.name,
                                            response={"result": "stopped"},
                                        )
                                    )
                                elif fc.name == "task_complete":
                                    summary = str(args.get("summary", "done"))
                                    await asyncio.to_thread(
                                        send_cmd,
                                        {"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1},
                                    )
                                    print(f"\n[Live] TASK COMPLETE: {summary}", flush=True)
                                    stats["completed"] = True
                                    stats["summary"] = summary
                                    responses.append(
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fc.name,
                                            response={"result": "acknowledged"},
                                        )
                                    )
                                    await session.send_tool_response(function_responses=responses)
                                    done_event.set()
                                    return
                                else:
                                    responses.append(
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fc.name,
                                            response={"error": f"Unknown tool {fc.name}"},
                                        )
                                    )
                            if responses:
                                await session.send_tool_response(function_responses=responses)

            async def _check_frame_guard(jpeg_bytes: bytes, *, send_telemetry: bool = False) -> bool:
                """Run local visual tracker on live frame; trigger immediate edge/lost-target recovery."""
                if not enable_guard or active_tracker is None:
                    return True
                # Skip error-grading frames captured mid-move/pre-settle so stale motion isn't misattributed!
                if time.monotonic() < last_motion_done_s[0]:
                    return True
                obs = await asyncio.to_thread(active_tracker.observe_jpeg, jpeg_bytes)
                report = active_guard.observe(obs)

                if "TARGET_LOST" in report.errors:
                    if not target_lost_announced[0]:
                        target_lost_announced[0] = True
                        await asyncio.to_thread(
                            send_cmd,
                            {"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1},
                        )
                        print(f"[GUARDRAIL] TARGET_LOST: {report.advisory}", flush=True)
                        await session.send_realtime_input(
                            text="[GUARDRAIL] Robot left camera view — stopped immediately. Wait until visible."
                        )
                    return False
                target_lost_announced[0] = False

                # Proactive geofence / obstacle recovery if robot is currently moving into danger
                if (
                    obs is not None
                    and obs.robot_detected
                    and active_guard.last_cmd is not None
                    and (abs(active_guard.last_cmd.throttle) > 0.05 or abs(active_guard.last_cmd.steering) > 0.05)
                ):
                    probe = active_guard.filter_command(
                        active_guard.last_cmd.throttle,
                        active_guard.last_cmd.steering,
                        0.22,
                        obs=obs,
                    )
                    if probe.overridden:
                        stats["guard_overrides"] += 1
                        active_guard.record_executed(probe)
                        await asyncio.to_thread(
                            send_cmd,
                            {
                                "cmd": "set_drive",
                                "throttle": probe.throttle,
                                "steering": probe.steering,
                                "hold_s": probe.duration_s,
                            },
                        )
                        print(f"[GUARDRAIL ACTIVE] {probe.reason}", flush=True)
                        await session.send_realtime_input(
                            text=f"[GUARDRAIL] {probe.reason}\n{active_guard.format_telemetry_for_prompt()}"
                        )
                        return True

                if report.errors:
                    print(f"[ERROR DETECTED] {', '.join(report.errors)}: {report.advisory}", flush=True)
                    await session.send_realtime_input(
                        text=f"[TELEMETRY ALERT] {report.advisory}\n{active_guard.format_telemetry_for_prompt()}"
                    )
                elif send_telemetry and obs is not None and obs.robot_detected:
                    await session.send_realtime_input(text=active_guard.format_telemetry_for_prompt())
                return True

            async def video_loop() -> None:
                t_start = time.monotonic()
                # Send initial frame immediately so Gemini starts seeing video with zero added delay
                first_jpeg = await asyncio.to_thread(frame_provider)
                await session.send_realtime_input(
                    video=types.Blob(data=first_jpeg, mime_type="image/jpeg")
                )
                stats["frames_sent"] += 1
                if enable_guard and active_tracker is not None:
                    first_obs = await asyncio.to_thread(active_tracker.observe_jpeg, first_jpeg)
                    active_guard.observe(first_obs)
                telem_intro = (
                    f"\n{active_guard.format_telemetry_for_prompt()}"
                    if (enable_guard and active_guard.last_obs is not None)
                    else ""
                )
                await session.send_realtime_input(
                    text=(
                        f"Begin driving now! Goal: {goal}. Call set_drive with gentle steering "
                        f"and short hold_seconds (0.20-0.45s).{telem_intro}"
                    )
                )

                while not done_event.is_set():
                    if max_duration_s > 0 and (time.monotonic() - t_start) >= max_duration_s:
                        print(f"\n[Live] Reached max duration ({max_duration_s:.0f}s) — stopping.")
                        done_event.set()
                        return
                    await asyncio.sleep(frame_interval)
                    if done_event.is_set():
                        break
                    jpeg = await asyncio.to_thread(frame_provider)
                    await session.send_realtime_input(
                        video=types.Blob(data=jpeg, mime_type="image/jpeg")
                    )
                    stats["frames_sent"] += 1
                    await _check_frame_guard(jpeg, send_telemetry=(stats["frames_sent"] % 2 == 0))
                    # Gentle nudge if no tool call for >3.5s so live steering stays responsive
                    if (time.monotonic() - last_tool_time[0]) > 3.5:
                        last_tool_time[0] = time.monotonic()
                        telem_nudge = (
                            f"\n{active_guard.format_telemetry_for_prompt()}"
                            if (enable_guard and active_guard.last_obs is not None)
                            else ""
                        )
                        await session.send_realtime_input(
                            text=(
                                "Update set_drive based on the latest frame and telemetry "
                                f"(or call task_complete if done).{telem_nudge}"
                            )
                        )

            async def stdin_loop() -> None:
                if not sys.stdin or not sys.stdin.isatty():
                    return
                loop = asyncio.get_running_loop()
                while not done_event.is_set():
                    line = await loop.run_in_executor(None, sys.stdin.readline)
                    if not line:
                        return
                    text = line.strip()
                    if not text:
                        continue
                    if text.lower() in ("stop", "q", "quit", "estop"):
                        await asyncio.to_thread(send_cmd, {"cmd": "stop"})
                        print("[Operator] Local STOP triggered.")
                        done_event.set()
                        return
                    await session.send_realtime_input(text=text)
                    print(f"[Operator -> Gemini] {text}", flush=True)

            tasks = [
                asyncio.create_task(receive_loop(), name="live-rx"),
                asyncio.create_task(video_loop(), name="live-vid"),
                asyncio.create_task(stdin_loop(), name="live-stdin"),
            ]
            try:
                await done_event.wait()
            finally:
                for task in tasks:
                    task.cancel()
                for task in tasks:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
    finally:
        try:
            send_cmd({"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1})
        except Exception:
            pass
        if local_cam is not None:
            local_cam.stop()

    return stats


def run_live_ai_driver(
    goal: str,
    config: RobotConfig,
    *,
    model: str = LIVE_MODEL,
    socket_path: Path = DEFAULT_SOCKET_PATH,
    video_fps: float = 1.5,
    max_duration_s: float = 0.0,  # 0 = run until task_complete (or Ctrl-C / 'stop')
    max_hold_s: float = DEFAULT_LIVE_MAX_HOLD_S,
    max_throttle: float = DEFAULT_LIVE_MAX_THROTTLE,
    max_steering: float = DEFAULT_LIVE_MAX_STEERING,
    thinking_level: str = "minimal",
    enable_guard: bool = True,
    calibrate: bool = True,
    marker_color: MarkerColor = "yellow",
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    tracker: ArenaTracker | None = None,
    guardrail: DriveGuardrail | None = None,
) -> dict[str, Any]:
    """Synchronous entry point for `pc-radio live-drive`."""
    try:
        return asyncio.run(
            _run_live_session_async(
                goal,
                config,
                model=model,
                socket_path=socket_path,
                video_fps=video_fps,
                max_duration_s=max_duration_s,
                max_hold_s=max_hold_s,
                max_throttle=max_throttle,
                max_steering=max_steering,
                thinking_level=thinking_level,
                enable_guard=enable_guard,
                calibrate=calibrate,
                marker_color=marker_color,
                client_factory=client_factory,
                frame_provider=frame_provider,
                command_sender=command_sender,
                tracker=tracker,
                guardrail=guardrail,
            )
        )
    except KeyboardInterrupt:
        try:
            (command_sender or (lambda p: send_daemon_command(p, socket_path=socket_path)))(
                {"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1}
            )
        except Exception:
            pass
        print("\nInterrupted — robot stopped safely.")
        return {"completed": False, "interrupted": True}
