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

DEFAULT_AI_MODEL = "gemini-helium"
DEFAULT_AI_THINKING_LEVEL = "minimal"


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
                "Bench calibration: throttle=0, steering=±0.85 for 0.35s spins ~180 deg; "
                "use gentle ±0.20..±0.45 with throttle for smooth arcs."
            ),
        },
        "duration_s": {
            "type": "number",
            "description": "Duration / hold window in seconds (0.15 to 1.2).",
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
            "description": "True ONLY when the mission goal is fully complete or an unsafe boundary requires stopping.",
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


def build_driver_prompt(goal: str, history: list[str], continuous: bool) -> str:
    mode_note = (
        "CONTINUOUS PIPELINED MODE: the robot keeps executing your command for `duration_s` "
        "(use 0.5-1.0s) while your next frame is processed, so favor smooth curved arcs "
        "(e.g., throttle=0.75, steering=±0.25..±0.40) instead of stop-and-go taps."
        if continuous
        else "STEP MODE: the robot executes your command for `duration_s` (0.15-0.55s) and stops."
    )
    hist_block = "\n".join(f"  - {item}" for item in history[-4:]) if history else "  (first frame)"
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
        "- Turn rate is FAST: pure spin `throttle=0, steering=+0.85` for `0.35s` rotates ~180 deg (~500 deg/s). "
        "For smooth curved arcs use gentle steering (±0.20 to ±0.45) with forward throttle (0.65 to 0.90); "
        "for small spot-turns use short pulses (0.12-0.20s) or moderate steering (±0.40 to ±0.60) so you do not overshoot.\n"
        "RULES:\n"
        "- Output strict JSON only.\n"
        "- Keep clear of furniture legs, walls, obstacles, and the edges of the camera frame.\n"
        "- Never stop early unless the goal is achieved (`done=true`) or the robot is about to leave frame.\n"
        f"RECENT ACTIONS:\n{hist_block}\n"
        "Inspect the attached live frame, identify the robot's front heading, and choose the next smooth drive command."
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
    max_steps: int = 40,
    continuous: bool = True,
    max_hold_s: float = 1.2,
    client_factory: Callable[[str], Any] | None = None,
    frame_provider: Callable[[], bytes] | None = None,
    command_sender: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[DriveDecision]:
    """Run a fast stateless Interactions API vision loop driving via `pc-radio daemon`."""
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

    effective_thinking = resolve_ai_thinking_level(model, thinking_level)
    decisions: list[DriveDecision] = []
    history: deque[str] = deque(maxlen=6)
    print(
        f"=== pc-radio Fast AI Driver ({model}, thinking={effective_thinking}, "
        f"continuous={continuous}) ==="
    )
    print(f"Goal: {goal}")
    print("Press Ctrl-C (or flip FS-i6 SwD UP) anytime to stop immediately.\n")

    try:
        for step_idx in range(1, max_steps + 1):
            t0 = time.monotonic()
            jpeg = frame_provider()
            prompt = build_driver_prompt(goal, list(history), continuous=continuous)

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
            decision = DriveDecision.from_json_text(raw_text, max_duration_s=max_hold_s)
            decisions.append(decision)
            latency_ms = (time.monotonic() - t0) * 1000.0

            print(
                f"[{step_idx:02d}/{max_steps} | {latency_ms:5.0f}ms | {len(jpeg)//1024}KB] "
                f"phase={decision.phase:<16} thr={decision.throttle:+.2f} "
                f"str={decision.steering:+.2f} dur={decision.duration_s:.2f}s "
                f"done={decision.done} | {decision.note}",
                flush=True,
            )

            history.append(
                f"step {step_idx}: thr={decision.throttle:+.2f}, str={decision.steering:+.2f}, "
                f"dur={decision.duration_s:.2f}s -> {decision.phase} ({decision.note})"
            )

            if decision.done:
                send_cmd({"cmd": "set_drive", "throttle": 0.0, "steering": 0.0, "hold_s": 0.1})
                print("\nMission marked DONE by AI — drive zeroed safely.")
                break

            if continuous:
                # Non-blocking pipelined drive: keep moving smoothly while next frame & API call run!
                hold_s = max(decision.duration_s, min(max_hold_s, (latency_ms / 1000.0) + 0.45))
                res = send_cmd(
                    {
                        "cmd": "set_drive",
                        "throttle": decision.throttle,
                        "steering": decision.steering,
                        "hold_s": hold_s,
                    }
                )
            else:
                res = send_cmd(
                    {
                        "cmd": "move",
                        "throttle": decision.throttle,
                        "steering": decision.steering,
                        "seconds": decision.duration_s,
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
