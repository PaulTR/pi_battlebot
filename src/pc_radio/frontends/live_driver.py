"""Real-time Gemini Live 1 (`gemini-live-1`) WebSocket pilot using local closed-loop motion skills.

Architecture:
  * Client renders a 640x480 Visual Grounding HUD (`hud.py`) at native 1.0 FPS (keeping `daemon.py`
    100% free of HUD/JPEG/base64/TLS GIL work).
  * Gemini issues task-agnostic high-level spatial skills (`drive_to`, `follow_waypoints`,
    `turn_to_heading`, `turn_by`, `move_relative`, `stop_robot`, `task_complete`).
  * `pc-radio daemon` executes every skill locally at 15-30 Hz with exact 20 ms frame-counted PPM
    pulses and visual MAD settle gating, returning compact structured `SkillResult` JSON.
  * Live API protocol compliance:
      - `response_modalities=["AUDIO"]` (required by `gemini-live-1`) + draining 24 kHz PCM bytes
      - `proactivity=ProactivityConfig(proactive_video=False)` (no unsolicited visual barge-in)
      - Zero periodic text telemetry spam; phase-locked settled HUD handoff before `FunctionResponse`
      - Mode 1 default (`thinking_level="minimal"`): `BLOCKING` skills + `NON_BLOCKING` `stop_robot`
        + top-level `FunctionResponse(..., scheduling="SILENT")` on operator preemption
      - Mode 2 opt-in (`thinking_level="low"`): `NON_BLOCKING` all tools, no `scheduling`,
        `server_content.interaction_status` tracking, and anti-thrash busy guard
      - Serialized `ws_send_lock`, `tool_call_cancellation` support, `ContextWindowCompression`,
        and `SessionResumption` across `GoAway` reconnects
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import socket
import sys
import time
from pathlib import Path
from typing import Any, Callable

from pc_radio.core.env import require_gemini_api_key
from pc_radio.core.types import RobotConfig
from pc_radio.frontends.audio_out import LiveAudioPlayer
from pc_radio.frontends.camera import PersistentCamera
from pc_radio.frontends.daemon import DEFAULT_SOCKET_PATH, send_daemon_command
from pc_radio.frontends.hud import DEFAULT_HUD_PATH, render_hud_jpeg
from pc_radio.frontends.vision_guard import (
    DEFAULT_ASPECT,
    MarkerColor,
    iso_dist,
)
from pc_radio.frontends.web_hud import LiveHudWebServer

LIVE_MODEL = "gemini-live-1"
MOTION_SKILLS = frozenset(
    {"drive_to", "follow_waypoints", "turn_to_heading", "turn_by", "move_relative"}
)


def _is_reasoning_mode(thinking_level: str) -> bool:
    return thinking_level.strip().lower() in ("low", "medium", "high")


def build_live_tool_declarations(
    types_mod: Any, *, thinking_level: str = "medium", pure_gemini: bool = False
) -> list[Any]:
    """Build task-agnostic motion skill declarations (or pure-Gemini open-loop tools)."""
    skill_behavior = "NON_BLOCKING" if _is_reasoning_mode(thinking_level) else "BLOCKING"

    keepout_schema = {
        "type": "ARRAY",
        "description": (
            "Optional circular keepout zones to avoid (normalized x,y center and width-unit radius)."
        ),
        "items": {
            "type": "OBJECT",
            "properties": {
                "x": {"type": "NUMBER", "description": "Center X in [0.0..1.0]."},
                "y": {"type": "NUMBER", "description": "Center Y in [0.0..1.0]."},
                "radius": {
                    "type": "NUMBER",
                    "description": "Obstacle radius in frame-width units (typically 0.12-0.20).",
                },
            },
            "required": ["x", "y", "radius"],
        },
    }

    drive_to_decl = types_mod.FunctionDeclaration(
        name="drive_to",
        description=(
            "Closed-loop navigate the robot to normalized HUD grid point (x, y) inside [0.08..0.92]. "
            "Locally handles carpet stiction, alignment turns, obstacle keepouts, and stall backoff."
        ),
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "x": {"type": "NUMBER", "description": "Target X on HUD grid [0.08..0.92] (0=left, 1=right)."},
                "y": {"type": "NUMBER", "description": "Target Y on HUD grid [0.08..0.92] (0=top, 1=bottom)."},
                "arrival_radius": {
                    "type": "NUMBER",
                    "description": "Stop tolerance in frame-width units (default 0.06).",
                },
                "final_heading_deg": {
                    "type": "NUMBER",
                    "description": "Optional final heading [-180..180] after reaching (x, y) (0=right, +90=down, -90=up).",
                },
                "reverse": {
                    "type": "BOOLEAN",
                    "description": "Set true to back up to (x, y) instead of driving forward.",
                },
                "keepout_circles": keepout_schema,
                "allow_contact": {
                    "type": "BOOLEAN",
                    "description": "Set true ONLY when the goal explicitly asks to push or touch an object.",
                },
            },
            "required": ["x", "y"],
        },
    )

    follow_waypoints_decl = types_mod.FunctionDeclaration(
        name="follow_waypoints",
        description=(
            "Closed-loop drive sequentially through 1 to 4 normalized HUD grid waypoints under a "
            "strict <=8.0s wall-clock cap. Ideal for multi-point curves, arcs, or looping around obstacles."
        ),
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "waypoints": {
                    "type": "ARRAY",
                    "description": "Ordered list of 1-4 target points [{x, y}] in [0.08..0.92].",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "NUMBER"},
                            "y": {"type": "NUMBER"},
                        },
                        "required": ["x", "y"],
                    },
                },
                "waypoint_radius": {
                    "type": "NUMBER",
                    "description": "Arrival tolerance per waypoint (default 0.07).",
                },
                "keepout_circles": keepout_schema,
            },
            "required": ["waypoints"],
        },
    )

    turn_to_heading_decl = types_mod.FunctionDeclaration(
        name="turn_to_heading",
        description=(
            "Closed-loop spot-turn in place to an absolute HUD heading in degrees "
            "(0=right, +90=down, -90=up, ±180=left)."
        ),
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "target_deg": {
                    "type": "NUMBER",
                    "description": "Target heading in degrees [-180..180].",
                },
                "tolerance_deg": {
                    "type": "NUMBER",
                    "description": "Heading tolerance in degrees (default 12).",
                },
            },
            "required": ["target_deg"],
        },
    )

    turn_by_decl = types_mod.FunctionDeclaration(
        name="turn_by",
        description=(
            "Rotate in place by a relative angle in degrees (+CW clockwise, -CCW counter-clockwise). "
            "Works even if heading marker is hidden (falls back to calibrated open-loop turn)."
        ),
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "delta_deg": {
                    "type": "NUMBER",
                    "description": "Relative angle [-180..180]: positive=CW, negative=CCW.",
                },
            },
            "required": ["delta_deg"],
        },
    )

    move_relative_decl = types_mod.FunctionDeclaration(
        name="move_relative",
        description=(
            "Drive straight forward (+) or reverse (-) by a distance in frame-width units [-0.45..+0.45]. "
            "Works even if the robot temporarily left the camera frame (use negative distance to backtrack in)."
        ),
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "distance": {
                    "type": "NUMBER",
                    "description": "Signed distance in frame-width units: +forward, -reverse (e.g. -0.15 to back up).",
                },
                "allow_contact": {
                    "type": "BOOLEAN",
                    "description": "Set true ONLY if pushing an object intentionally.",
                },
            },
            "required": ["distance"],
        },
    )

    locate_robot_decl = types_mod.FunctionDeclaration(
        name="locate_robot",
        description=(
            "Seed or correct the local tracker's robot position (x, y) and optional heading_deg directly "
            "from what you see on the HUD grid. Call this anytime the green BOT ring is missing, on the "
            "wrong object, or running without colored front tape."
        ),
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "x": {"type": "NUMBER", "description": "Robot center X on HUD grid [0.0..1.0]."},
                "y": {"type": "NUMBER", "description": "Robot center Y on HUD grid [0.0..1.0]."},
                "heading_deg": {
                    "type": "NUMBER",
                    "description": "Optional robot nose heading [-180..180] (0=right, +90=down, -90=up, ±180=left).",
                },
            },
            "required": ["x", "y"],
        },
    )

    stop_robot_decl = types_mod.FunctionDeclaration(
        name="stop_robot",
        description="Immediately cancel any running motion skill and halt all robot movement.",
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "reason": {"type": "STRING", "description": "Short reason for stopping."},
            },
        },
    )

    task_complete_decl = types_mod.FunctionDeclaration(
        name="task_complete",
        description="Stop the robot and end the session ONLY after the full mission goal is visibly completed.",
        behavior=skill_behavior,
        parameters={
            "type": "OBJECT",
            "properties": {
                "summary": {"type": "STRING", "description": "Short summary of what was accomplished."},
            },
            "required": ["summary"],
        },
    )

    if pure_gemini:
        decls = [turn_by_decl, move_relative_decl, stop_robot_decl, task_complete_decl]
    else:
        decls = [
            drive_to_decl,
            follow_waypoints_decl,
            turn_to_heading_decl,
            turn_by_decl,
            move_relative_decl,
            locate_robot_decl,
            stop_robot_decl,
            task_complete_decl,
        ]
    return [types_mod.Tool(function_declarations=decls)]


def build_live_system_instruction(
    goal: str,
    calibration_summary: str = "",
    *,
    pure_gemini: bool = False,
) -> str:
    """Task-agnostic visual-pilot system prompt grounded directly on the 640x480 HUD grid."""
    cal_block = f"\n{calibration_summary}\n" if calibration_summary else ""
    if pure_gemini:
        return (
            "You are an autonomous visual robot pilot in PURE-GEMINI mode watching a stationary, "
            "NON-MIRRORED camera feed annotated with a 640x480 coordinate grid.\n"
            f"MISSION GOAL: {goal}\n"
            f"{cal_block}\n"
            "HOW TO DRIVE:\n"
            "- You drive the robot directly using ONLY `turn_by(delta_deg)` (+CW clockwise, -CCW counter-clockwise) "
            "and `move_relative(distance)` (+forward, -reverse in frame-width units, typically 0.12 to 0.25).\n"
            "- Visually inspect each settled frame, steer clear of obstacles and stay inside the [0.12..0.88] safe box.\n"
            "- If you lose visuals on the robot (`BOT:LOST` or it leaves the frame): DO NOT give up or call `task_complete`! "
            "Immediately backtrack your recent steps via `move_relative` (e.g. `-0.18` if you drove forward out of view, "
            "`+0.18` if you reversed out) until the robot is visibly back inside the frame.\n"
            "- Keep spoken commentary concise and clear (1 short sentence) so viewers can follow your plan.\n"
            "- Obey live operator instructions immediately, and call `task_complete` ONLY when the full goal is visibly done."
        )

    return (
        "You are an autonomous visual robot pilot watching a stationary, NON-MIRRORED overhead/angled "
        "camera feed annotated with a 640x480 Visual Grounding HUD.\n"
        f"MISSION GOAL: {goal}\n"
        f"{cal_block}\n"
        "HUD CONVENTIONS:\n"
        "- Grid lines mark normalized coordinates [0.0..1.0]: x=0 left to x=1 right; y=0 top to y=1 bottom.\n"
        "- The yellow/orange inner rectangle marks the safe driving box [0.12..0.88]. Keep waypoints inside [0.12..0.88].\n"
        "- A green ring + bold arrow + `BOT (x,y) hdg` tag shows the local tracker's robot pose. "
        "Headings: 0°=right (+x), +90°=down (+y), -90°=up (-y), ±180°=left (-x). +CW clockwise, -CCW counter-clockwise.\n"
        "- Magenta numbered dots show active waypoints; orange circles show keepout zones.\n\n"
        "HOW TO DRIVE RELIABLY:\n"
        "1. You control the robot ONLY via local closed-loop motion skills—never guess raw motor PWM. "
        "The local Pi controller handles carpet stiction, dead-time, and alignment automatically.\n"
        "2. GEMINI-SEEDED TRACKING (`locate_robot`): If the green `BOT` ring is missing (`BOT:LOST`), "
        "stuck on the wrong object/obstacle, or running with zero tape, IMMEDIATELY call "
        "`locate_robot(x, y, heading_deg)` with the robot's true HUD grid coordinates to lock the tracker onto it!\n"
        "3. For multi-point paths, curves, or going around an obstacle: visually estimate the obstacle center "
        "and radius on the HUD grid, pass it in `keepout_circles` (this ALSO tells the tracker to ignore that obstacle!), "
        "and call `follow_waypoints` with 2-4 clear waypoints inside [0.14..0.86] spaced safely outside the keepout circle.\n"
        "4. For single points, use `drive_to(x, y, ...)` (add `final_heading_deg` if a final orientation matters, "
        "`reverse=true` to back in, or `allow_contact=true` ONLY if the goal requires pushing/touching).\n"
        "5. Every skill returns a settled HUD pose and `status`:\n"
        "   - `reached`: proceed to the next phase of the mission.\n"
        "   - `partial_timeout`: check `waypoints_completed` and the current HUD frame, then issue the next 2-4 waypoints.\n"
        "   - `blocked` or `edge_limit`: pick a wider intermediate waypoint with more clearance or back up with `move_relative(distance=-0.12)`.\n"
        "   - `target_lost` (or HUD shows `BOT:LOST` / robot leaves frame): DO NOT give up or call `task_complete`! "
        "If the robot is actually visible on the HUD, call `locate_robot(x, y, heading_deg)`. "
        "If it left the camera view, immediately backtrack your recent steps:\n"
        "       * Follow any `move_relative(distance=...)` backtrack suggestion in the skill `detail`, OR invert your last movement "
        "(call `move_relative(distance=-0.18)` if you drove forward out of view, or `move_relative(distance=+0.18)` if you reversed out of view).\n"
        "       * Repeat backtracking steps (up to 3-4 times, optionally undoing your last `turn_by` with the opposite angle if you turned before exiting) "
        "until the robot is visibly back inside the HUD safe box, then re-center and resume the mission.\n"
        "   - `heading_unknown`: call `locate_robot(x, y, heading_deg)` if you can see its orientation, or use `turn_by` / `move_relative` / `drive_to`.\n"
        "6. Keep spoken commentary concise and clear (3-8 words) so actions stay crisp and viewers can follow along.\n"
        "7. Always obey any live operator instructions immediately.\n"
        "8. Call `task_complete` ONLY once the full mission goal is visibly accomplished on the HUD."
    )


def _build_live_connect_config(
    types_mod: Any,
    *,
    system_instruction: str,
    tools: list[Any],
    thinking_level: str,
    resumption_handle: str | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "system_instruction": system_instruction,
        "tools": tools,
        "thinking_config": types_mod.ThinkingConfig(thinking_level=thinking_level),
        "output_audio_transcription": types_mod.AudioTranscriptionConfig(),
        "proactivity": types_mod.ProactivityConfig(proactive_video=False),
        "context_window_compression": types_mod.ContextWindowCompressionConfig(
            trigger_tokens=64000,
            sliding_window=types_mod.SlidingWindow(target_tokens=32000),
        ),
    }

    if hasattr(types_mod, "MediaResolution"):
        kwargs["media_resolution"] = getattr(
            types_mod.MediaResolution,
            "MEDIA_RESOLUTION_MEDIUM",
            "MEDIA_RESOLUTION_MEDIUM",
        )
    if hasattr(types_mod, "RealtimeInputConfig"):
        kwargs["realtime_input_config"] = types_mod.RealtimeInputConfig(
            turn_coverage="TURN_INCLUDES_ALL_INPUT",
            activity_handling="START_OF_ACTIVITY_INTERRUPTS",
        )
    if hasattr(types_mod, "SessionResumptionConfig"):
        if resumption_handle:
            kwargs["session_resumption"] = types_mod.SessionResumptionConfig(
                handle=resumption_handle
            )
        else:
            kwargs["session_resumption"] = types_mod.SessionResumptionConfig()

    return types_mod.LiveConnectConfig(**kwargs)


def _extract_skill_target(name: str, args: dict[str, Any]) -> tuple[float, float] | None:
    if name == "drive_to" and "x" in args and "y" in args:
        try:
            return float(args["x"]), float(args["y"])
        except (TypeError, ValueError):
            return None
    if name == "follow_waypoints":
        wps = args.get("waypoints")
        if isinstance(wps, list) and wps and isinstance(wps[0], dict):
            try:
                return float(wps[0]["x"]), float(wps[0]["y"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


async def _run_live_session_async(
    goal: str,
    config: RobotConfig,
    *,
    model: str = LIVE_MODEL,
    socket_path: Path = DEFAULT_SOCKET_PATH,
    video_fps: float = 1.0,
    max_duration_s: float = 0.0,  # 0 = run until task_complete (or Ctrl-C / 'stop')
    thinking_level: str = "medium",
    calibrate: bool = True,
    enable_hud: bool = True,
    hud_path: Path | None = DEFAULT_HUD_PATH,
    marker_color: MarkerColor = "yellow",
    pure_gemini: bool = False,
    hud_server: bool = False,
    hud_port: int = 8080,
    audio_out: bool = False,
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    operator_queue: asyncio.Queue[str] | None = None,
) -> dict[str, Any]:
    api_key = require_gemini_api_key()
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai >= 3.2.0 is required for Gemini Live 1. "
            "Install with: `pip install -e '.[ai]'`"
        ) from exc

    # Live API (BidiGenerateContent) requires v1beta!
    client = (
        client_factory(api_key)
        if client_factory is not None
        else genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    )
    send_cmd = command_sender or (
        lambda payload: send_daemon_command(payload, socket_path=socket_path, timeout_s=20.0)
    )

    status = await asyncio.to_thread(send_cmd, {"cmd": "status"})
    if not status.get("ok"):
        raise RuntimeError(f"pc-radio daemon error: {status.get('error')}")
    if status.get("state") != "ARMED":
        arm_resp = await asyncio.to_thread(send_cmd, {"cmd": "arm"})
        if not arm_resp.get("ok"):
            raise RuntimeError(f"Could not arm daemon drive: {arm_resp.get('error')}")

    local_cam: PersistentCamera | None = None
    use_daemon_observe = frame_provider is None and bool(status.get("camera_ready"))
    if frame_provider is None and not use_daemon_observe:
        local_cam = PersistentCamera(config.camera)
        local_cam.start()
        frame_provider = lambda: local_cam.get_latest_jpeg(wait_fresh=False)

    # 1) Startup 4-pulse calibration inside daemon (uses exact frame-counted PPM + visual settle!)
    cal_summary = ""
    calibrated = False
    if calibrate and (use_daemon_observe or command_sender is not None):
        cal_resp = await asyncio.to_thread(
            send_cmd,
            {
                "cmd": "calibrate",
                "marker_color": marker_color,
            },
        )
        if cal_resp.get("ok"):
            calibrated = True
            cal_summary = str(cal_resp.get("summary", ""))
            if cal_summary:
                print(cal_summary, flush=True)
            kin = cal_resp.get("kinematics") or {}
            if kin:
                print(
                    f"  [Kinematics] cw={kin.get('omega_cw_deg_s')}°/s "
                    f"ccw={kin.get('omega_ccw_deg_s')}°/s "
                    f"v={kin.get('v_fwd_per_s')}/s trim={kin.get('straight_trim', 0.0):+.3f}\n",
                    flush=True,
                )
        else:
            print(f"[Calibrate] Skipped ({cal_resp.get('error', 'not available')}).\n", flush=True)

    reasoning_mode = _is_reasoning_mode(thinking_level)
    tools = build_live_tool_declarations(
        types, thinking_level=thinking_level, pure_gemini=pure_gemini
    )
    sys_instruction = build_live_system_instruction(
        goal, calibration_summary=cal_summary, pure_gemini=pure_gemini
    )

    done_event = asyncio.Event()
    stats: dict[str, Any] = {
        "frames_sent": 0,
        "tool_calls": 0,
        "tool_cancellations": 0,
        "audio_bytes_drained": 0,
        "audio_bytes_played": 0,
        "reconnects": 0,
        "calibrated": calibrated,
        "pure_gemini": pure_gemini,
        "warp_enabled": bool(status.get("warp_enabled", False)),
        "completed": False,
        "summary": "",
    }
    frame_interval = 1.0 / max(0.5, min(2.0, video_fps))
    dur_label = "unlimited" if max_duration_s <= 0 else f"{max_duration_s:.0f}s"
    mode_label = (
        "Pure-Gemini"
        if pure_gemini
        else ("Mode2(NON_BLOCKING)" if reasoning_mode else "Mode1(BLOCKING)")
    )
    warp_label = "ON" if status.get("warp_enabled") else "OFF"

    live_op_queue: asyncio.Queue[str] = operator_queue if operator_queue is not None else asyncio.Queue()
    running_loop = asyncio.get_running_loop()

    web_hud: LiveHudWebServer | None = None
    if hud_server:
        web_hud = LiveHudWebServer(
            host="0.0.0.0",
            port=hud_port,
            goal=goal,
            model=model,
            thinking_level=thinking_level,
            on_operator_command=lambda cmd_txt: running_loop.call_soon_threadsafe(
                live_op_queue.put_nowait, cmd_txt
            ),
        )
        web_hud.start()
        web_hud.update_state(
            mode=mode_label,
            calibrated=calibrated,
            warp_enabled=bool(status.get("warp_enabled", False)),
            active_skill="IDLE",
        )
        host_hint = socket.gethostname()
        print(f"  [Audience HUD] Open http://{host_hint}:{web_hud.port} (or http://<pi-ip>:{web_hud.port})", flush=True)

    audio_player: LiveAudioPlayer | None = None
    if audio_out:
        audio_player = LiveAudioPlayer(sample_rate=24000, enabled=True)
        if audio_player.start():
            print(f"  [Audio Out] Streaming 24 kHz Gemini voice via `{audio_player.backend_name}`", flush=True)
        else:
            print("  [Audio Out] No CLI PCM player (`aplay`/`paplay`/`play`) found — continuing silently.", flush=True)

    print(
        f"=== pc-radio Gemini Live Pilot ({model} @ {video_fps:.1f} fps, "
        f"thinking={thinking_level}, {mode_label}, HUD={'ON' if enable_hud else 'OFF'}, "
        f"warp={warp_label}, duration={dur_label}, marker={marker_color}) ==="
    )
    print(f"Goal: {goal}")
    print("Type live instructions + Enter anytime (e.g. 'tighter circle', 'reverse', 'stop'), or Ctrl-C.\n")

    async def _fetch_hud_jpeg(*, wait_fresh: bool = False) -> tuple[bytes, dict[str, Any] | None]:
        """Fetch raw frame + observation atomically and draw 640x480 HUD in client process."""
        if use_daemon_observe:
            resp = await asyncio.to_thread(
                send_cmd,
                {
                    "cmd": "observe",
                    "wait_fresh": wait_fresh,
                    "include_base64": True,
                    "marker_color": marker_color,
                },
            )
            if not resp.get("ok") or "jpeg_b64" not in resp:
                raise RuntimeError(f"Daemon observe failed: {resp.get('error', 'unknown')}")
            raw_jpeg = base64.b64decode(resp["jpeg_b64"])
            obs_dict = resp.get("observation")
            hud_state = resp.get("hud_state") or {}
            age_ms = resp.get("frame_age_ms")
        else:
            assert frame_provider is not None
            raw_jpeg = await asyncio.to_thread(frame_provider)
            obs_dict = None
            hud_state = {}
            age_ms = None

        if not enable_hud:
            return raw_jpeg, obs_dict

        wps = [
            (float(p[0]), float(p[1]))
            for p in (hud_state.get("waypoints") or [])
            if len(p) >= 2
        ]
        kos = [
            (float(k[0]), float(k[1]), float(k[2]))
            for k in (hud_state.get("keepout_circles") or [])
            if len(k) >= 3
        ]
        hud_jpeg = await asyncio.to_thread(
            render_hud_jpeg,
            raw_jpeg,
            obs_dict,
            waypoints=wps,
            keepout_circles=kos,
            skill_status=str(hud_state.get("skill_status", "IDLE")),
            frame_age_ms=float(age_ms) if age_ms is not None else None,
            save_path=hud_path,
        )
        if web_hud is not None:
            web_hud.update_frame(hud_jpeg)
            web_hud.update_state(
                active_skill=str(hud_state.get("skill_status", "IDLE")),
                robot_pos=obs_dict.get("robot_pos") if obs_dict else None,
                heading_deg=obs_dict.get("heading_deg") if obs_dict else None,
                heading_source=obs_dict.get("heading_source") if obs_dict else "none",
                frame_age_ms=age_ms,
            )
        return hud_jpeg, obs_dict

    t_session_start = time.monotonic()
    resumption_handle: str | None = None
    max_reconnects = 5
    first_connect = True

    try:
        while not done_event.is_set() and stats["reconnects"] <= max_reconnects:
            live_config = _build_live_connect_config(
                types,
                system_instruction=sys_instruction,
                tools=tools,
                thinking_level=thinking_level,
                resumption_handle=resumption_handle,
            )
            reconnect_requested = asyncio.Event()
            ws_send_lock = asyncio.Lock()

            pending_tool_ids: dict[str, str] = {}
            active_skill_task: list[asyncio.Task[Any] | None] = [None]
            active_tool_meta: dict[str, Any] = {
                "id": None,
                "name": None,
                "target": None,
                "started_s": 0.0,
            }
            last_activity_s = [time.monotonic()]
            last_frame_sent_s = [0.0]
            server_interaction_status = ["IDLE"]

            async with client.aio.live.connect(model=model, config=live_config) as session:
                async def _send_video_frame(*, wait_fresh: bool = False) -> dict[str, Any] | None:
                    hud_jpeg, obs_dict = await _fetch_hud_jpeg(wait_fresh=wait_fresh)
                    async with ws_send_lock:
                        await session.send_realtime_input(
                            video=types.Blob(data=hud_jpeg, mime_type="image/jpeg")
                        )
                    stats["frames_sent"] += 1
                    last_frame_sent_s[0] = time.monotonic()
                    return obs_dict

                async def _send_tool_resp(responses: list[Any]) -> None:
                    if not responses:
                        return
                    async with ws_send_lock:
                        await session.send_tool_response(function_responses=responses)

                async def _cancel_running_skill() -> None:
                    await asyncio.to_thread(send_cmd, {"cmd": "cancel_skill"})
                    task = active_skill_task[0]
                    if task is not None and not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                    active_skill_task[0] = None
                    active_tool_meta["id"] = None
                    active_tool_meta["name"] = None
                    active_tool_meta["target"] = None

                async def _execute_skill_and_reply(fc: Any, args: dict[str, Any]) -> None:
                    call_id = fc.id
                    call_name = fc.name
                    try:
                        print(f"[Skill #{stats['tool_calls']}] {call_name}({args})", flush=True)
                        if web_hud is not None:
                            web_hud.add_event("skill", f"{call_name}({args})")
                            web_hud.update_state(active_skill=call_name)
                        resp = await asyncio.to_thread(
                            send_cmd,
                            {
                                "cmd": "run_skill",
                                "skill": call_name,
                                "args": args,
                                "marker_color": marker_color,
                            },
                        )
                        skill_result = (
                            resp.get("result")
                            if resp.get("ok") and isinstance(resp.get("result"), dict)
                            else {
                                "status": "error",
                                "detail": str(resp.get("error", "skill execution failed")),
                            }
                        )
                        res_summary = (
                            f"status={skill_result.get('status')} "
                            f"pos={skill_result.get('robot_pos')} "
                            f"hdg={skill_result.get('heading_deg')} "
                            f"pulses={skill_result.get('pulses_used')} "
                            f"({skill_result.get('detail', '')})"
                        )
                        print(f"  -> {res_summary}", flush=True)
                        if web_hud is not None:
                            web_hud.add_event("skill", f"-> {res_summary}")
                            web_hud.update_state(
                                active_skill="IDLE",
                                robot_pos=skill_result.get("robot_pos"),
                                heading_deg=skill_result.get("heading_deg"),
                            )
                        # Honor cancellation or operator preemption cleanly (never double-respond!)
                        if call_id not in pending_tool_ids:
                            return

                        # Phase-locked handoff: push 1 fresh settled HUD frame right before FunctionResponse!
                        with contextlib.suppress(Exception):
                            await _send_video_frame(wait_fresh=True)

                        if call_id not in pending_tool_ids:
                            return
                        pending_tool_ids.pop(call_id, None)
                        last_activity_s[0] = time.monotonic()
                        await _send_tool_resp(
                            [
                                types.FunctionResponse(
                                    id=call_id,
                                    name=call_name,
                                    response=skill_result,
                                )
                            ]
                        )
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        if call_id in pending_tool_ids:
                            pending_tool_ids.pop(call_id, None)
                            with contextlib.suppress(Exception):
                                await _send_tool_resp(
                                    [
                                        types.FunctionResponse(
                                            id=call_id,
                                            name=call_name,
                                            response={"status": "error", "detail": str(exc)},
                                        )
                                    ]
                                )
                    finally:
                        if active_tool_meta["id"] == call_id:
                            active_skill_task[0] = None
                            active_tool_meta["id"] = None
                            active_tool_meta["name"] = None
                            active_tool_meta["target"] = None

                async def _handle_operator_instruction(text: str) -> None:
                    if audio_player is not None:
                        audio_player.interrupt()
                    if web_hud is not None:
                        web_hud.add_event("operator", text)
                    if text.lower() in ("stop", "q", "quit", "estop"):
                        await asyncio.to_thread(send_cmd, {"cmd": "stop"})
                        await _cancel_running_skill()
                        print("[Operator] Local STOP triggered.", flush=True)
                        if web_hud is not None:
                            web_hud.add_event("system", "Local STOP triggered.")
                            web_hud.update_state(active_skill="STOPPED")
                        done_event.set()
                        return

                    # Race-free operator redirect:
                    # 1. Atomically claim & cancel any running skill so its worker won't double-respond
                    preempted_id = active_tool_meta["id"]
                    preempted_name = active_tool_meta["name"]
                    if preempted_id is not None and preempted_id in pending_tool_ids:
                        pending_tool_ids.pop(preempted_id, None)
                        await _cancel_running_skill()
                        with contextlib.suppress(Exception):
                            await _send_video_frame(wait_fresh=True)
                        fr_kwargs: dict[str, Any] = {
                            "id": preempted_id,
                            "name": preempted_name,
                            "response": {
                                "status": "preempted_by_operator",
                                "operator_instruction": text,
                            },
                        }
                        # Top-level FunctionResponse.scheduling is ONLY valid at minimal thinking!
                        if not reasoning_mode:
                            fr_kwargs["scheduling"] = "SILENT"
                        await _send_tool_resp([types.FunctionResponse(**fr_kwargs)])
                    else:
                        with contextlib.suppress(Exception):
                            await _send_video_frame(wait_fresh=False)

                    # 2. Deliver operator instruction as a single clean turn
                    async with ws_send_lock:
                        await session.send_realtime_input(text=f"Operator instruction: {text}")
                    last_activity_s[0] = time.monotonic()
                    print(f"[Operator -> Gemini] {text}", flush=True)

                async def receive_loop() -> None:
                    while not done_event.is_set() and not reconnect_requested.is_set():
                        async for msg in session.receive():
                            # Track session resumption handle
                            sru = getattr(msg, "session_resumption_update", None)
                            if sru and getattr(sru, "resumable", False) and getattr(sru, "new_handle", None):
                                nonlocal resumption_handle
                                resumption_handle = sru.new_handle

                            if getattr(msg, "go_away", None):
                                print(
                                    f"\n[Live] GoAway received (time_left={msg.go_away.time_left}); reconnecting...",
                                    flush=True,
                                )
                                await _cancel_running_skill()
                                stats["reconnects"] += 1
                                reconnect_requested.set()
                                return

                            # Server-initiated tool call cancellations (never double-respond!)
                            tcc = getattr(msg, "tool_call_cancellation", None)
                            if tcc and getattr(tcc, "ids", None):
                                for cid in tcc.ids:
                                    stats["tool_cancellations"] += 1
                                    pending_tool_ids.pop(cid, None)
                                    if active_tool_meta["id"] == cid:
                                        print(f"[Live] Server canceled tool {cid}", flush=True)
                                        await _cancel_running_skill()

                            sc = getattr(msg, "server_content", None)
                            if sc:
                                istatus = getattr(sc, "interaction_status", None)
                                if istatus is not None:
                                    server_interaction_status[0] = str(istatus)
                                if getattr(sc, "interrupted", False) and audio_player is not None:
                                    audio_player.interrupt()
                                # Drain or play 24 kHz PCM output audio chunks so memory stays flat
                                model_turn = getattr(sc, "model_turn", None)
                                if model_turn and getattr(model_turn, "parts", None):
                                    for part in model_turn.parts:
                                        inline = getattr(part, "inline_data", None)
                                        if inline and getattr(inline, "data", None):
                                            pcm = inline.data
                                            stats["audio_bytes_drained"] += len(pcm)
                                            if audio_player is not None and audio_player.is_active:
                                                audio_player.enqueue(pcm)
                                out_tr = getattr(sc, "output_transcription", None)
                                if out_tr and getattr(out_tr, "text", None):
                                    print(f"[Gemini] {out_tr.text}", flush=True)
                                    if web_hud is not None:
                                        web_hud.add_event("gemini", out_tr.text)

                            tc = getattr(msg, "tool_call", None)
                            if tc and getattr(tc, "function_calls", None):
                                for fc in tc.function_calls:
                                    args = dict(fc.args or {})
                                    stats["tool_calls"] += 1
                                    last_activity_s[0] = time.monotonic()

                                    if fc.name == "stop_robot":
                                        reason = str(args.get("reason", "requested"))
                                        await _cancel_running_skill()
                                        print(f"[Skill #{stats['tool_calls']}] stop_robot | {reason}", flush=True)
                                        if web_hud is not None:
                                            web_hud.add_event("skill", f"stop_robot | {reason}")
                                        await _send_tool_resp(
                                            [
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response={"status": "stopped", "reason": reason},
                                                )
                                            ]
                                        )
                                    elif fc.name == "locate_robot":
                                        print(f"[Skill #{stats['tool_calls']}] locate_robot({args})", flush=True)
                                        seed_resp = await asyncio.to_thread(
                                            send_cmd,
                                            {
                                                "cmd": "seed_robot",
                                                "x": args.get("x"),
                                                "y": args.get("y"),
                                                "heading_deg": args.get("heading_deg"),
                                            },
                                        )
                                        seed_result = (
                                            seed_resp.get("result")
                                            if seed_resp.get("ok") and isinstance(seed_resp.get("result"), dict)
                                            else {"status": "error", "detail": str(seed_resp.get("error", "seed failed"))}
                                        )
                                        if web_hud is not None:
                                            web_hud.add_event("skill", f"locate_robot -> {seed_result.get('robot_pos')}")
                                        with contextlib.suppress(Exception):
                                            await _send_video_frame(wait_fresh=False)
                                        await _send_tool_resp(
                                            [
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response=seed_result,
                                                )
                                            ]
                                        )
                                    elif fc.name == "task_complete":
                                        summary = str(args.get("summary", "done"))
                                        await _cancel_running_skill()
                                        print(f"\n[Live] TASK COMPLETE: {summary}", flush=True)
                                        if web_hud is not None:
                                            web_hud.add_event("system", f"TASK COMPLETE: {summary}")
                                            web_hud.update_state(active_skill="COMPLETE")
                                        stats["completed"] = True
                                        stats["summary"] = summary
                                        await _send_tool_resp(
                                            [
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response={"status": "acknowledged"},
                                                )
                                            ]
                                        )
                                        done_event.set()
                                        return
                                    elif fc.name in MOTION_SKILLS:
                                        # Mode 2 (NON_BLOCKING) anti-thrash guard: don't interrupt a
                                        # brand-new skill heading to essentially the same target
                                        new_target = _extract_skill_target(fc.name, args)
                                        cur_task = active_skill_task[0]
                                        if cur_task is not None and not cur_task.done():
                                            elapsed_cur = time.monotonic() - active_tool_meta["started_s"]
                                            cur_target = active_tool_meta["target"]
                                            same_target = (
                                                new_target is not None
                                                and cur_target is not None
                                                and iso_dist(
                                                    new_target[0],
                                                    new_target[1],
                                                    cur_target[0],
                                                    cur_target[1],
                                                    DEFAULT_ASPECT,
                                                )
                                                <= 0.12
                                            )
                                            if reasoning_mode and elapsed_cur < 0.8 and same_target:
                                                await _send_tool_resp(
                                                    [
                                                        types.FunctionResponse(
                                                            id=fc.id,
                                                            name=fc.name,
                                                            response={
                                                                "status": "busy_in_progress",
                                                                "detail": "active skill still executing toward same target",
                                                            },
                                                        )
                                                    ]
                                                )
                                                continue
                                            # Otherwise preempt prior skill cleanly
                                            old_id = active_tool_meta["id"]
                                            if old_id is not None:
                                                pending_tool_ids.pop(old_id, None)
                                            await _cancel_running_skill()

                                        pending_tool_ids[fc.id] = fc.name
                                        active_tool_meta["id"] = fc.id
                                        active_tool_meta["name"] = fc.name
                                        active_tool_meta["target"] = new_target
                                        active_tool_meta["started_s"] = time.monotonic()
                                        active_skill_task[0] = asyncio.create_task(
                                            _execute_skill_and_reply(fc, args),
                                            name=f"skill-{fc.name}-{fc.id}",
                                        )
                                    else:
                                        await _send_tool_resp(
                                            [
                                                types.FunctionResponse(
                                                    id=fc.id,
                                                    name=fc.name,
                                                    response={"error": f"Unknown tool '{fc.name}'"},
                                                )
                                            ]
                                        )

                async def video_loop() -> None:
                    # Send initial HUD frame + kickoff prompt once on first connect
                    await _send_video_frame(wait_fresh=False)
                    if first_connect:
                        async with ws_send_lock:
                            await session.send_realtime_input(
                                text=(
                                    f"Begin mission: {goal}. Read the HUD grid and call a motion skill "
                                    "(such as follow_waypoints or drive_to)."
                                )
                            )
                        last_activity_s[0] = time.monotonic()

                    while not done_event.is_set() and not reconnect_requested.is_set():
                        if max_duration_s > 0 and (time.monotonic() - t_session_start) >= max_duration_s:
                            print(f"\n[Live] Reached max duration ({max_duration_s:.0f}s) — stopping.")
                            done_event.set()
                            return
                        await asyncio.sleep(frame_interval)
                        if done_event.is_set() or reconnect_requested.is_set():
                            break
                        # Skip duplicate tick if a skill handoff just pushed a fresh HUD frame
                        if (time.monotonic() - last_frame_sent_s[0]) >= (frame_interval * 0.55):
                            with contextlib.suppress(Exception):
                                await _send_video_frame(wait_fresh=False)

                        # Quiet idle watchdog (no periodic telemetry spam!): only nudge if truly idle >8s
                        skill_busy = active_skill_task[0] is not None and not active_skill_task[0].done()
                        server_idle = (
                            not reasoning_mode
                            or "IDLE" in server_interaction_status[0].upper()
                        )
                        if (
                            not skill_busy
                            and server_idle
                            and (time.monotonic() - last_activity_s[0]) > 8.0
                        ):
                            last_activity_s[0] = time.monotonic()
                            async with ws_send_lock:
                                await session.send_realtime_input(
                                    text="Review the latest HUD frame and call the next motion skill or task_complete."
                                )

                async def op_queue_loop() -> None:
                    while not done_event.is_set() and not reconnect_requested.is_set():
                        try:
                            text = await asyncio.wait_for(live_op_queue.get(), timeout=0.2)
                        except asyncio.TimeoutError:
                            continue
                        text = text.strip()
                        if text:
                            await _handle_operator_instruction(text)

                async def stdin_loop() -> None:
                    if operator_queue is not None or not sys.stdin or not sys.stdin.isatty():
                        return
                    loop = asyncio.get_running_loop()
                    while not done_event.is_set() and not reconnect_requested.is_set():
                        line = await loop.run_in_executor(None, sys.stdin.readline)
                        if not line:
                            return
                        text = line.strip()
                        if text:
                            await live_op_queue.put(text)

                tasks = [
                    asyncio.create_task(receive_loop(), name="live-rx"),
                    asyncio.create_task(video_loop(), name="live-vid"),
                    asyncio.create_task(op_queue_loop(), name="live-op"),
                    asyncio.create_task(stdin_loop(), name="live-stdin"),
                ]
                first_connect = False
                try:
                    wait_done = asyncio.create_task(done_event.wait())
                    wait_reconn = asyncio.create_task(reconnect_requested.wait())
                    _, pending = await asyncio.wait(
                        {wait_done, wait_reconn}, return_when=asyncio.FIRST_COMPLETED
                    )
                    for p in pending:
                        p.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await p
                finally:
                    await _cancel_running_skill()
                    for task in tasks:
                        task.cancel()
                    for task in tasks:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
    finally:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(send_cmd, {"cmd": "cancel_skill"})
        if audio_player is not None:
            stats["audio_bytes_played"] = audio_player.bytes_played
            audio_player.stop()
        if web_hud is not None:
            web_hud.stop()
        if local_cam is not None:
            local_cam.stop()

    return stats


def run_live_ai_driver(
    goal: str,
    config: RobotConfig,
    *,
    model: str = LIVE_MODEL,
    socket_path: Path = DEFAULT_SOCKET_PATH,
    video_fps: float = 1.0,
    max_duration_s: float = 0.0,
    thinking_level: str = "medium",
    calibrate: bool = True,
    enable_hud: bool = True,
    hud_path: Path | None = DEFAULT_HUD_PATH,
    marker_color: MarkerColor = "yellow",
    pure_gemini: bool = False,
    hud_server: bool = False,
    hud_port: int = 8080,
    audio_out: bool = False,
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
                thinking_level=thinking_level,
                calibrate=calibrate,
                enable_hud=enable_hud,
                hud_path=hud_path,
                marker_color=marker_color,
                pure_gemini=pure_gemini,
                hud_server=hud_server,
                hud_port=hud_port,
                audio_out=audio_out,
                client_factory=client_factory,
                frame_provider=frame_provider,
                command_sender=command_sender,
            )
        )
    except KeyboardInterrupt:
        try:
            (command_sender or (lambda p: send_daemon_command(p, socket_path=socket_path)))(
                {"cmd": "cancel_skill"}
            )
        except Exception:
            pass
        print("\nInterrupted — robot stopped safely.")
        return {"completed": False, "interrupted": True}
