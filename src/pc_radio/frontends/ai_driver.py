"""Fast direct Gemini Interactions API vision driving loop (Tier 2: ~0.6-1.2s per decision)."""

from __future__ import annotations

import base64
import json
import time
from collections import deque
from dataclasses import dataclass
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
    compass_label,
    run_startup_calibration,
)

DEFAULT_AI_MODEL = "gemini-helium"
DEFAULT_AI_THINKING_LEVEL = "minimal"
DEFAULT_AI_MAX_THROTTLE = 0.85
DEFAULT_AI_MAX_STEERING = 0.90
DEFAULT_AI_MAX_HOLD_S = 0.28


def resolve_ai_thinking_level(model: str, thinking_level: str) -> str:
    """Ensure thinking_level is valid for the selected Gemini 4 / Helium model.

    `gemini-helium` defaults to `high` reasoning if omitted, so we explicitly pass
    `minimal` for low-latency real-time driving. `gemini-4-neon` and `gemini-4-carbon`
    do not support `minimal`, so fall back cleanly to `low` if selected.
    """
    level = thinking_level.strip().lower()
    if level == "minimal" and (
        model.startswith("gemini-4-neon") or model.startswith("gemini-4-carbon")
    ):
        return "low"
    return level

DRIVE_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "throttle": {
            "type": "number",
            "description": "Forward (+1.0) to Reverse (-1.0), 0.0 = stop. Carpet usually needs 0.6-1.0.",
        },
        "steering": {
            "type": "number",
            "description": (
                "Top-down yaw rotation: +1.0 = CLOCKWISE (turns right from robot's front), "
                "-1.0 = COUNTER-CLOCKWISE (turns left from robot's front), 0.0 = straight. "
                "CARPET RULE: weak spot-turns (±0.40..±0.50) STALL! Use FIRM torque (±0.80..±0.90) "
                "with SHORT duration (0.10-0.16s) for clean 45-75 deg turns."
            ),
        },
        "duration_s": {
            "type": "number",
            "description": "Short crisp burst in seconds (0.10-0.16s for turns, 0.14-0.24s for forward steps).",
        },
        "phase": {
            "type": "string",
            "description": "Short 2-4 word status of progress (e.g. 'calibrating', 'passing_right', 'behind_obstacle', 'done').",
        },
        "note": {
            "type": "string",
            "description": "Very brief (<12 words) observation of robot position/heading and next move.",
        },
        "done": {
            "type": "boolean",
            "description": (
                "True ONLY when the mission goal is fully complete OR after multiple backtrack "
                "attempts still fail to bring the robot back into frame. Do NOT set True on the "
                "first frame the robot leaves view — backtrack first!"
            ),
        },
    },
    "required": ["throttle", "steering", "duration_s", "phase", "note", "done"],
}


@dataclass(frozen=True)
class DriveDecision:
    """Validated driving action returned by Gemini."""

    throttle: float
    steering: float
    duration_s: float
    phase: str
    note: str
    done: bool

    @classmethod
    def from_json_text(cls, raw_text: str, max_duration_s: float = 1.2) -> DriveDecision:
        data = json.loads(raw_text)
        return cls(
            throttle=max(-1.0, min(1.0, float(data.get("throttle", 0.0)))),
            steering=max(-1.0, min(1.0, float(data.get("steering", 0.0)))),
            duration_s=max(0.10, min(max_duration_s, float(data.get("duration_s", 0.5)))),
            phase=str(data.get("phase", "driving"))[:40],
            note=str(data.get("note", ""))[:120],
            done=bool(data.get("done", False)),
        )


def build_driver_prompt(
    goal: str,
    history: list[str],
    continuous: bool,
    telemetry: str = "",
) -> str:
    mode_note = (
        "CONTINUOUS PIPELINED MODE: the robot keeps executing your command for `duration_s` "
        "(bounded <= 0.50s) while your next frame is processed, so favor gentle curved arcs "
        "(e.g., throttle=0.65, steering=±0.18..±0.30)."
        if continuous
        else "CLOSED-LOOP STEP MODE: the robot executes your command for `duration_s` (0.15-0.45s), "
        "stops cleanly so the next frame has zero motion blur, and reports measured motion error."
    )
    hist_block = "\n".join(f"  - {item}" for item in history[-4:]) if history else "  (first frame)"
    telemetry_block = f"{telemetry}\n" if telemetry else ""
    return (
        "You are a fast real-time vision pilot controlling a small differential-drive combat robot "
        "seen from a stationary, NON-MIRRORED overhead/angled camera.\n"
        f"GOAL: {goal}\n"
        f"{mode_note}\n"
        "VERIFIED KINEMATICS (CRITICAL — DO NOT GUESS):\n"
        "- Camera is NOT mirrored.\n"
        "- `steering > 0` (+0.1 to +1.0) rotates the robot CLOCKWISE (CW) viewed from above "
        "(right turn from the robot's own front).\n"
        "- `steering < 0` (-0.1 to -1.0) rotates the robot COUNTER-CLOCKWISE (CCW) viewed from above "
        "(left turn from the robot's own front).\n"
        "- NEVER confuse steering sign with image-left/image-right! First identify the robot's FRONT "
        "(sloped wedge / colored front tape marker, or direction it moves under positive throttle), "
        "then choose CLOCKWISE (+) or COUNTER-CLOCKWISE (-) to rotate its nose toward your target path.\n"
        "- CARPET TORQUE PHYSICS (BENCH-MEASURED ON THIS ROBOT):\n"
        "  * Weak steering (±0.40 to ±0.55) STALLS on carpet and makes the motors whine without turning!\n"
        "  * Spot-turns NEED firm torque (`throttle=0.0, steering=±0.85`) with a VERY SHORT pulse: "
        "`0.11-0.14s` ≈ 45-60°, `0.16-0.18s` ≈ 75-90° (`0.35s` = 180°).\n"
        "  * Forward steps NEED firm throttle (`throttle=0.75..0.85, steering=0.0`) with a SHORT pulse: "
        "`0.15-0.22s` ≈ 10-15% of frame width (`0.35s` jumps >33% of frame width — too far!).\n"
        "  * Prefer crisp TURN-THEN-DRIVE steps (firm short spot-turn to aim, then firm short straight step) "
        "rather than weak simultaneous arcs that stall or shoot straight off-camera.\n"
        "- Trust MEASURED TELEMETRY below (exact ground-truth position, heading, and last-move deltas) "
        "and act immediately on any ERROR ALERT.\n"
        f"{telemetry_block}"
        "RULES:\n"
        "- Output strict JSON only.\n"
        "- Keep clear of furniture legs, walls, obstacles, and the edges of the camera frame.\n"
        "- IF BLOCKED / STALLED PUSHING FORWARD (especially near the blue hexapod): NEVER keep ramming "
        "forward! Immediately BACK UP (`throttle=-0.85, steering=0.0, duration_s=0.18`), then spot-turn "
        "away from the obstacle and pass around it with wider clearance.\n"
        "- IF THE ROBOT LEAVES THE FRAME (or is not visible): DO NOT give up or set `done=true`! "
        "Instead, BACKTRACK immediately to return into the camera frame by reversing/inverting your "
        "recent move(s) (follow the suggested backtrack command in MEASURED TELEMETRY—e.g. negative "
        "throttle to back up if you drove forward off the edge, or undo the last turn), then resume "
        "the mission once visible again. Only set `done=true` if the mission goal is complete or "
        "3 backtrack attempts fail to bring the robot back into view.\n"
        f"RECENT ACTIONS:\n{hist_block}\n"
        "Inspect the attached live frame and measured telemetry, then choose the next controlled drive command."
    )


def _fetch_frame_from_daemon(socket_path: Path) -> bytes:
    resp = send_daemon_command(
        {"cmd": "snap", "wait_fresh": True, "include_base64": True},
        socket_path=socket_path,
        timeout_s=5.0,
    )
    if not resp.get("ok") or "jpeg_b64" not in resp:
        raise RuntimeError(f"Daemon camera snap failed: {resp.get('error', 'unknown error')}")
    return base64.b64decode(resp["jpeg_b64"])


def run_fast_ai_driver(
    goal: str,
    config: RobotConfig,
    *,
    model: str = DEFAULT_AI_MODEL,
    thinking_level: str = DEFAULT_AI_THINKING_LEVEL,
    socket_path: Path = DEFAULT_SOCKET_PATH,
    max_steps: int = 0,  # 0 = unlimited until goal complete (or Ctrl-C / SwD UP)
    continuous: bool = False,
    max_hold_s: float = DEFAULT_AI_MAX_HOLD_S,
    max_throttle: float = DEFAULT_AI_MAX_THROTTLE,
    max_steering: float = DEFAULT_AI_MAX_STEERING,
    enable_guard: bool = True,
    calibrate: bool = True,
    marker_color: MarkerColor = "yellow",
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    tracker: ArenaTracker | None = None,
    guardrail: DriveGuardrail | None = None,
) -> list[DriveDecision]:
    """Run a fast stateless Interactions API vision loop with closed-loop error detection."""
    api_key = require_gemini_api_key()

    if client_factory is not None:
        client = client_factory(api_key)
    else:
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK is not installed. Run `pip install -e '.[ai]'` (or `pip install -U google-genai`)."
            ) from exc
        client = genai.Client(api_key=api_key)

    send_cmd = command_sender or (lambda payload: send_daemon_command(payload, socket_path=socket_path))

    # Verify daemon is reachable and armed; start local fallback camera only if daemon camera is off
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
            frame_provider = lambda: _fetch_frame_from_daemon(socket_path)
        else:
            local_cam = PersistentCamera(config.camera)
            local_cam.start()
            frame_provider = lambda: local_cam.get_latest_jpeg(wait_fresh=True)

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

    effective_thinking = resolve_ai_thinking_level(model, thinking_level)
    decisions: list[DriveDecision] = []
    history: deque[str] = deque(maxlen=6)
    print(
        f"=== pc-radio Fast AI Driver ({model}, thinking={effective_thinking}, "
        f"continuous={continuous}, guard={'ON' if enable_guard else 'OFF'}, "
        f"calibrate={'ON' if (enable_guard and calibrate) else 'OFF'}) ==="
    )
    print(f"Goal: {goal}")
    print("Press Ctrl-C (or flip FS-i6 SwD UP) anytime to stop immediately.\n")

    try:
        if enable_guard and calibrate and active_tracker is not None:
            cal = run_startup_calibration(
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

        step_idx = 0
        while max_steps <= 0 or step_idx < max_steps:
            step_idx += 1
            t0 = time.monotonic()
            jpeg = frame_provider()

            telemetry = ""
            if enable_guard and active_tracker is not None:
                obs = active_tracker.observe_jpeg(jpeg)
                report = active_guard.observe(obs)
                telemetry = active_guard.format_telemetry_for_prompt()
                if obs is not None and obs.robot_detected:
                    hdg = active_guard.effective_heading(obs)
                    hdg_s = f"{hdg:+.0f}°({compass_label(hdg)})" if hdg is not None else "?"
                    dist_s = f"{obs.obstacle_distance:.2f}" if obs.obstacle_distance is not None else "?"
                    print(
                        f"  [Track] pos=({obs.robot_x:.2f},{obs.robot_y:.2f}) hdg={hdg_s} "
                        f"edge={obs.min_edge_margin:.2f} obs_d={dist_s} "
                        f"dur_scale={active_guard.duration_scale:.2f} "
                        f"trim={active_guard.steering_trim:+.2f}",
                        flush=True,
                    )
                if report.errors:
                    print(f"  [ERROR DETECTED] {', '.join(report.errors)}: {report.advisory}", flush=True)
                if "TARGET_LOST" in report.errors:
                    send_cmd({"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1})
                    print("\n[GUARDRAIL] Robot lost from camera view — stopped safely.")
                    break

            prompt = build_driver_prompt(
                goal,
                list(history),
                continuous=continuous,
                telemetry=telemetry,
            )

            interaction = client.interactions.create(
                model=model,
                store=False,
                input=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "data": base64.b64encode(jpeg).decode("ascii"),
                        "mime_type": "image/jpeg",
                    },
                ],
                generation_config={"thinking_level": effective_thinking},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": DRIVE_DECISION_SCHEMA,
                },
            )
            raw_text = interaction.output_text or ""
            eff_max_dur = active_guard.max_hold_s if enable_guard else max_hold_s
            decision = DriveDecision.from_json_text(raw_text, max_duration_s=eff_max_dur)
            decisions.append(decision)
            latency_ms = (time.monotonic() - t0) * 1000.0

            step_cap_str = f"{max_steps}" if max_steps > 0 else "∞"
            print(
                f"[{step_idx:02d}/{step_cap_str} | {latency_ms:5.0f}ms | {len(jpeg)//1024}KB] "
                f"phase={decision.phase:<16} thr={decision.throttle:+.2f} "
                f"str={decision.steering:+.2f} dur={decision.duration_s:.2f}s "
                f"done={decision.done} | {decision.note}",
                flush=True,
            )

            if decision.done:
                if enable_guard and 1 <= active_guard.lost_frames < active_guard.max_lost_frames:
                    print(
                        "  [GUARDRAIL BACKTRACK] Ignoring premature done=True while off-frame; "
                        "backtracking to return into view.",
                        flush=True,
                    )
                else:
                    send_cmd({"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1})
                    print("\nMission marked DONE by AI — drive zeroed safely.")
                    break

            if enable_guard:
                guarded = active_guard.filter_command(
                    decision.throttle,
                    decision.steering,
                    decision.duration_s,
                )
                if guarded.overridden:
                    print(
                        f"  [GUARDRAIL OVERRIDE] {guarded.reason} -> "
                        f"thr={guarded.throttle:+.2f} str={guarded.steering:+.2f} dur={guarded.duration_s:.2f}s",
                        flush=True,
                    )
                elif (
                    abs(guarded.throttle - decision.throttle) > 0.03
                    or abs(guarded.steering - decision.steering) > 0.03
                ):
                    print(
                        f"  [GUARDRAIL CLAMP/TRIM] thr={guarded.throttle:+.2f} "
                        f"str={guarded.steering:+.2f} dur={guarded.duration_s:.2f}s "
                        f"{list(guarded.flags) if guarded.flags else ''}",
                        flush=True,
                    )
                exec_thr, exec_ste, exec_dur = guarded.throttle, guarded.steering, guarded.duration_s
                active_guard.record_executed(guarded)
            else:
                exec_thr = max(-max_throttle, min(max_throttle, decision.throttle))
                exec_ste = max(-max_steering, min(max_steering, decision.steering))
                exec_dur = max(0.12, min(max_hold_s, decision.duration_s))

            history.append(
                f"step {step_idx}: sent thr={exec_thr:+.2f}, str={exec_ste:+.2f}, "
                f"dur={exec_dur:.2f}s -> {decision.phase} ({decision.note})"
            )

            if continuous:
                # Bounded non-blocking drive: NEVER stretch hold_s beyond max_hold_s!
                res = send_cmd(
                    {
                        "cmd": "set_drive",
                        "throttle": exec_thr,
                        "steering": exec_ste,
                        "hold_s": exec_dur,
                    }
                )
            else:
                res = send_cmd(
                    {
                        "cmd": "move",
                        "throttle": exec_thr,
                        "steering": exec_ste,
                        "seconds": exec_dur,
                    }
                )

            if not res.get("ok"):
                print(f"\nDaemon stopped execution: {res.get('error')}")
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user — stopping robot immediately.")
    finally:
        try:
            send_cmd({"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1})
        except Exception:
            pass
        if local_cam is not None:
            local_cam.stop()

    return decisions
