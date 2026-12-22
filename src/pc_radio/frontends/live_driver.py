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

# Gemini Live 1 (GA Dec 2026): recommended production Live API model on v1beta
# BidiGenerateContent WebSockets (drop-in upgrade over `gemini-4-live`, supporting
# `thinking_level="minimal"`, proactive video, and NON_BLOCKING tool calls).
LIVE_MODEL = "gemini-live-1"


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
                        "Note: ±0.85 for 0.35s spins ~180 deg, so use gentle ±0.20..±0.45 for smooth arcs."
                    ),
                },
                "hold_seconds": {
                    "type": "NUMBER",
                    "description": "Watchdog auto-stop timeout in seconds (0.3 to 1.5, default 1.0).",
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


def build_live_system_instruction(goal: str) -> str:
    return (
        "You are a fast, real-time visual pilot driving a small combat robot on carpet using a live "
        "stationary, NON-MIRRORED overhead/angled camera feed.\n"
        f"MISSION GOAL: {goal}\n"
        "VERIFIED KINEMATICS (CRITICAL):\n"
        "- The camera is NOT mirrored.\n"
        "- `steering > 0` (+0.1 to +1.0) spins the robot CLOCKWISE (CW) viewed from above "
        "(turns right from the robot's own front).\n"
        "- `steering < 0` (-0.1 to -1.0) spins the robot COUNTER-CLOCKWISE (CCW) viewed from above "
        "(turns left from the robot's own front).\n"
        "- NEVER equate steering sign with screen-left/screen-right! First identify the robot's FRONT "
        "(sloped wedge / colored front tape marker, or direction of positive-throttle motion), then "
        "choose CLOCKWISE (+) or COUNTER-CLOCKWISE (-) to rotate its nose toward the desired path.\n"
        "- Turn rate is FAST: `throttle=0, steering=+0.85` for `0.35s` spins ~180 degrees (~500 deg/s). "
        "To drive smooth curves without wildly over-spinning, pair `throttle` (0.65-0.90) with GENTLE "
        "`steering` (±0.20 to ±0.45), and keep spot-turns brief (`hold_seconds=0.25-0.35`, `steering=±0.40..±0.60`).\n"
        "DRIVING RULES:\n"
        "1. Immediately start steering by calling `set_drive(throttle, steering, hold_seconds)`.\n"
        "2. Watch the live video stream continuously and refresh `set_drive` every ~0.5-0.9 seconds to "
        "keep the robot moving in smooth continuous arcs without stopping between moves.\n"
        "3. Keep clear of furniture, walls, obstacles, and camera frame edges. Call `stop_robot` if unsure.\n"
        "4. Keep spoken commentary ultra-brief (2-5 words) so tool calls stay snappy.\n"
        "5. Call `task_complete` as soon as the mission goal is finished."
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
    max_duration_s: float = 90.0,
    max_hold_s: float = 1.2,
    thinking_level: str = "minimal",
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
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

    tools = build_live_tool_declarations(types)
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_live_system_instruction(goal),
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
        "completed": False,
        "summary": "",
    }
    last_tool_time = [time.monotonic()]
    frame_interval = 1.0 / max(0.5, min(5.0, video_fps))

    print(f"=== pc-radio Gemini Live Pilot ({model} @ {video_fps:.1f} fps, thinking={thinking_level}) ===")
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
                                    thr = max(-1.0, min(1.0, float(args.get("throttle", 0.0))))
                                    ste = max(-1.0, min(1.0, float(args.get("steering", 0.0))))
                                    hold = max(0.25, min(max_hold_s, float(args.get("hold_seconds", 1.0))))
                                    note = str(args.get("note", ""))
                                    res = await asyncio.to_thread(
                                        send_cmd,
                                        {
                                            "cmd": "set_drive",
                                            "throttle": thr,
                                            "steering": ste,
                                            "hold_s": hold,
                                        },
                                    )
                                    print(
                                        f"[Tool #{stats['tool_calls']}] set_drive "
                                        f"thr={thr:+.2f} str={ste:+.2f} hold={hold:.2f}s | {note}",
                                        flush=True,
                                    )
                                    resp_body: dict[str, Any] = {
                                        "result": "ok" if res.get("ok") else f"error: {res.get('error')}"
                                    }
                                    if thinking_level == "minimal":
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

            async def video_loop() -> None:
                t_start = time.monotonic()
                # Send initial frame + kick off the driving session cleanly
                first_jpeg = await asyncio.to_thread(frame_provider)
                await session.send_realtime_input(
                    video=types.Blob(data=first_jpeg, mime_type="image/jpeg")
                )
                stats["frames_sent"] += 1
                await session.send_realtime_input(
                    text=f"Begin driving now! Goal: {goal}. Call set_drive immediately based on the live video."
                )

                while not done_event.is_set():
                    if (time.monotonic() - t_start) >= max_duration_s:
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
                    # Gentle nudge if no tool call for >3.5s so live steering stays responsive
                    if (time.monotonic() - last_tool_time[0]) > 3.5:
                        last_tool_time[0] = time.monotonic()
                        await session.send_realtime_input(
                            text="Update set_drive based on the latest frame (or call task_complete if done)."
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
    max_duration_s: float = 90.0,
    max_hold_s: float = 1.2,
    thinking_level: str = "minimal",
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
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
                thinking_level=thinking_level,
                client_factory=client_factory,
                frame_provider=frame_provider,
                command_sender=command_sender,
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
