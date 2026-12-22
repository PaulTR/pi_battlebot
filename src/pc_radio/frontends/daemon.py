"""Local Unix-socket daemon holding a live 50 Hz PPM link + warm camera for fast AI driving."""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

from pc_radio.core.safety import SafetyInterlockError
from pc_radio.core.types import SafetyState
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.camera import DEFAULT_SNAP_PATH, PersistentCamera

DEFAULT_SOCKET_PATH = Path("/tmp/pc-radio.sock")


class RadioDaemonServer:
    """Keeps the FS-i6 PPM link + warm camera alive for instant snaps & continuous AI driving.

    Safety guarantees enforced inside the daemon:
      1. Bounded `move` / `sequence` bursts always auto-return drive to (0.0, 0.0).
      2. Continuous `set_drive` (used by direct Gemini API / Gemini Live 1 loops) enforces a
         background `hold_s` watchdog (clamped to `max_move_s`) that automatically zeroes drive
         if the AI loop pauses or disconnects.
      3. Weapon output is HARD-DISABLED unless `allow_weapon=True` is explicitly passed at startup.
      4. `stop` immediately aborts any in-progress action, cancels hold timers, and latches ESTOP.
    """

    def __init__(
        self,
        controller: CombatRobotController,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        *,
        arm_drive_on_start: bool = False,
        allow_weapon: bool = False,
        max_move_s: float = 1.5,
        max_sequence_s: float = 3.0,
        max_weapon_s: float = 1.5,
        settle_s: float = 0.45,
        enable_camera: bool = False,
        camera: PersistentCamera | None = None,
    ) -> None:
        self._controller = controller
        self._socket_path = Path(socket_path)
        self._arm_drive_on_start = arm_drive_on_start
        self._allow_weapon = allow_weapon
        self._max_move_s = max(0.05, float(max_move_s))
        self._max_sequence_s = max(self._max_move_s, float(max_sequence_s))
        self._max_weapon_s = max(0.05, float(max_weapon_s))
        self._settle_s = max(0.0, float(settle_s))
        self._enable_camera = enable_camera
        self._camera = camera

        self._server_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._abort_action_event = threading.Event()
        self._action_lock = threading.Lock()
        self._hold_lock = threading.Lock()
        self._hold_deadline_s: float | None = None
        self._accept_thread: threading.Thread | None = None
        self._hold_thread: threading.Thread | None = None
        self._started_at = 0.0
        self._move_count = 0
        self._last_motion_end_s = 0.0
        self._camera_error: str | None = None

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def camera_ready(self) -> bool:
        return self._camera is not None and self._camera.is_running

    def start(self) -> None:
        if self._server_sock is not None:
            return
        if self._socket_path.exists():
            self._socket_path.unlink()

        self._stop_event.clear()
        self._abort_action_event.clear()
        self._controller.start()
        self._controller.enable_drive_deadman(False)
        if self._arm_drive_on_start:
            self._controller.arm_drive()

        if self._enable_camera and self._camera is None:
            cam = PersistentCamera(self._controller.config.camera)
            try:
                cam.start()
                self._camera = cam
                self._camera_error = None
            except Exception as exc:
                self._camera = None
                self._camera_error = str(exc)

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self._socket_path))
            os.chmod(self._socket_path, 0o600)
            sock.listen(16)
            sock.settimeout(0.25)
        except Exception:
            sock.close()
            if self._camera is not None:
                self._camera.stop()
            self._controller.stop()
            raise
        self._server_sock = sock
        self._started_at = time.monotonic()

        self._hold_thread = threading.Thread(
            target=self._hold_watchdog_loop, name="pc-radio-hold-wd", daemon=True
        )
        self._hold_thread.start()

        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="pc-radio-daemon", daemon=True
        )
        self._accept_thread.start()

    def serve_forever(self) -> None:
        """Start the daemon and block until KeyboardInterrupt or stop()."""
        self.start()
        try:
            while not self._stop_event.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self._abort_action_event.set()
        with self._hold_lock:
            self._hold_deadline_s = None
        self._controller.disarm()
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
        if self._hold_thread is not None and self._hold_thread.is_alive():
            self._hold_thread.join(timeout=1.0)
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None
        if self._socket_path.exists():
            try:
                self._socket_path.unlink()
            except OSError:
                pass
        if self._camera is not None:
            self._camera.stop()
            self._camera = None
        self._controller.stop()

    def _hold_watchdog_loop(self) -> None:
        """Auto-zeros continuous `set_drive` commands when their hold_s deadline expires."""
        while not self._stop_event.is_set():
            expired = False
            with self._hold_lock:
                if self._hold_deadline_s is not None and time.monotonic() >= self._hold_deadline_s:
                    self._hold_deadline_s = None
                    expired = True
            if expired:
                self._controller.set_drive(0.0, 0.0)
            time.sleep(0.02)

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            t.start()

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            with conn:
                conn.settimeout(10.0)
                buf = b""
                while b"\n" not in buf and len(buf) < 65536:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                if not line:
                    resp = {"ok": False, "error": "Empty request"}
                else:
                    try:
                        req = json.loads(line)
                    except json.JSONDecodeError as exc:
                        resp = {"ok": False, "error": f"Invalid JSON: {exc}"}
                    else:
                        resp = self._dispatch(req)
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception:
            pass

    def _status_dict(self) -> dict[str, Any]:
        frame = self._controller.last_frame
        return {
            "ok": True,
            "state": self._controller.state.value,
            "weapon_armed": self._controller.weapon_armed,
            "allow_weapon": self._allow_weapon,
            "max_move_s": self._max_move_s,
            "move_count": self._move_count,
            "uptime_s": round(max(0.0, time.monotonic() - self._started_at), 2),
            "channels_us": list(frame.channels_us) if frame else None,
            "seq": frame.seq if frame else 0,
            "camera_ready": self.camera_ready,
            "camera_error": self._camera_error,
        }

    def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).lower()

        if cmd == "status":
            return self._status_dict()

        if cmd == "snap":
            return self._execute_snap(req)

        if cmd == "stop":
            with self._hold_lock:
                self._hold_deadline_s = None
            self._abort_action_event.set()
            self._controller.estop()
            res = self._status_dict()
            res["message"] = "ESTOP latched; all outputs locked safe (CH3=1000us OFF)."
            return res

        if cmd == "disarm":
            with self._hold_lock:
                self._hold_deadline_s = None
            self._abort_action_event.set()
            self._controller.disarm()
            res = self._status_dict()
            res["message"] = "Disarmed cleanly."
            return res

        if cmd == "reset_estop":
            self._controller.reset_estop()
            res = self._status_dict()
            res["message"] = "ESTOP cleared -> DISARMED."
            return res

        if cmd == "arm":
            try:
                if self._controller.state == SafetyState.ESTOP:
                    return {
                        "ok": False,
                        "error": "ESTOP is latched; run `pc-radio reset-estop` first.",
                    }
                self._controller.arm_drive()
            except SafetyInterlockError as exc:
                return {"ok": False, "error": str(exc)}
            res = self._status_dict()
            res["message"] = "Drive ARMED (weapon stays locked OFF)."
            return res

        if cmd == "set_drive":
            return self._execute_set_drive(req)

        if cmd == "move":
            return self._execute_move(req)

        if cmd == "sequence":
            return self._execute_sequence(req)

        if cmd == "weapon":
            return self._execute_weapon(req)

        return {"ok": False, "error": f"Unknown command '{cmd}'"}

    def _execute_snap(self, req: dict[str, Any]) -> dict[str, Any]:
        if not self.camera_ready or self._camera is None:
            return {
                "ok": False,
                "error": self._camera_error or "Daemon warm camera is not enabled.",
            }
        wait_fresh = bool(req.get("wait_fresh", True))
        include_b64 = bool(req.get("include_base64", False))
        out_path = req.get("path")
        # Flush 5 frames (~330 ms @ 15 fps) right after a recent robot move so every buffered V4L2
        # and ffmpeg pipe frame captured before the robot fully stopped is completely discarded!
        recently_moved = (time.monotonic() - self._last_motion_end_s) < 1.0
        flush_frames = int(req.get("flush_frames", 5 if (wait_fresh and recently_moved) else 1))
        t0 = time.monotonic()
        try:
            if out_path:
                snap = self._camera.save_snapshot(
                    out_path, wait_fresh=wait_fresh, min_new_frames=flush_frames
                )
                resp: dict[str, Any] = {
                    "ok": True,
                    "path": str(snap.path),
                    "size_bytes": snap.size_bytes,
                    "elapsed_ms": snap.elapsed_ms,
                    "source": snap.source,
                }
                if include_b64:
                    resp["jpeg_b64"] = base64.b64encode(snap.path.read_bytes()).decode("ascii")
                return resp

            jpeg = self._camera.get_latest_jpeg(wait_fresh=wait_fresh, min_new_frames=flush_frames)
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            resp = {
                "ok": True,
                "size_bytes": len(jpeg),
                "elapsed_ms": elapsed_ms,
                "source": "warm_camera",
            }
            if include_b64:
                resp["jpeg_b64"] = base64.b64encode(jpeg).decode("ascii")
            else:
                snap = self._camera.save_snapshot(DEFAULT_SNAP_PATH, wait_fresh=False)
                resp["path"] = str(snap.path)
            return resp
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _execute_set_drive(self, req: dict[str, Any]) -> dict[str, Any]:
        """Non-blocking continuous drive update with automatic hold_s safety watchdog."""
        if self._controller.state != SafetyState.ARMED:
            return {
                "ok": False,
                "error": (
                    f"Cannot set_drive while state is {self._controller.state.value}. "
                    "Arm drive first."
                ),
            }
        throttle = max(-1.0, min(1.0, float(req.get("throttle", 0.0))))
        steering = max(-1.0, min(1.0, float(req.get("steering", 0.0))))
        raw_hold = float(req.get("hold_s", 0.8))
        hold_s = max(0.05, min(self._max_move_s, raw_hold))

        self._controller.set_drive(throttle=throttle, steering=steering)
        with self._hold_lock:
            if throttle == 0.0 and steering == 0.0:
                self._hold_deadline_s = None
            else:
                self._hold_deadline_s = time.monotonic() + hold_s
        self._move_count += 1
        res = self._status_dict()
        res["applied"] = {"throttle": throttle, "steering": steering, "hold_s": hold_s}
        return res

    def _execute_move(self, req: dict[str, Any]) -> dict[str, Any]:
        throttle = max(-1.0, min(1.0, float(req.get("throttle", 0.0))))
        steering = max(-1.0, min(1.0, float(req.get("steering", 0.0))))
        raw_seconds = float(req.get("seconds", 0.25))
        seconds = max(0.05, min(self._max_move_s, raw_seconds))
        clamped = abs(raw_seconds - seconds) > 1e-6

        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": (
                        f"Cannot move while state is {self._controller.state.value}. "
                        "Run `pc-radio arm` (or start daemon with `--arm-drive`)."
                    ),
                }
            with self._hold_lock:
                self._hold_deadline_s = None
            self._abort_action_event.clear()
            aborted = False
            try:
                self._controller.set_drive(throttle=throttle, steering=steering)
                aborted = self._abort_action_event.wait(timeout=seconds)
            finally:
                self._controller.set_drive(throttle=0.0, steering=0.0)

            self._move_count += 1
            if not aborted and self._settle_s > 0.0:
                self._abort_action_event.wait(timeout=self._settle_s)
            self._last_motion_end_s = time.monotonic()

        res = self._status_dict()
        res["executed"] = {
            "throttle": throttle,
            "steering": steering,
            "seconds": seconds,
            "clamped": clamped,
            "aborted": aborted,
        }
        return res

    def _execute_sequence(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a short list of back-to-back curved/straight segments without pausing between."""
        raw_moves = req.get("moves")
        if not isinstance(raw_moves, list) or not raw_moves:
            return {"ok": False, "error": "sequence requires a non-empty `moves` list."}

        segments: list[tuple[float, float, float]] = []
        total_s = 0.0
        for item in raw_moves[:8]:
            if not isinstance(item, dict):
                return {"ok": False, "error": "Each move in `moves` must be an object."}
            thr = max(-1.0, min(1.0, float(item.get("throttle", 0.0))))
            ste = max(-1.0, min(1.0, float(item.get("steering", 0.0))))
            dur = max(0.05, min(self._max_move_s, float(item.get("seconds", 0.25))))
            remaining_budget = self._max_sequence_s - total_s
            if remaining_budget <= 0.02:
                break
            dur = min(dur, remaining_budget)
            segments.append((thr, ste, dur))
            total_s += dur

        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": f"Cannot run sequence while state is {self._controller.state.value}.",
                }
            with self._hold_lock:
                self._hold_deadline_s = None
            self._abort_action_event.clear()
            aborted = False
            completed = 0
            try:
                for thr, ste, dur in segments:
                    self._controller.set_drive(throttle=thr, steering=ste)
                    if self._abort_action_event.wait(timeout=dur):
                        aborted = True
                        break
                    completed += 1
            finally:
                self._controller.set_drive(throttle=0.0, steering=0.0)

            self._move_count += completed
            if not aborted and self._settle_s > 0.0:
                self._abort_action_event.wait(timeout=self._settle_s)
            self._last_motion_end_s = time.monotonic()

        res = self._status_dict()
        res["executed"] = {
            "segments_completed": completed,
            "total_seconds": round(total_s, 3),
            "aborted": aborted,
        }
        return res

    def _execute_weapon(self, req: dict[str, Any]) -> dict[str, Any]:
        if not self._allow_weapon:
            return {
                "ok": False,
                "error": (
                    "Weapon is HARD-LOCKED OFF by daemon policy. "
                    "Restart daemon with `--allow-weapon` only when safe."
                ),
            }

        level = max(0.0, min(1.0, float(req.get("level", 0.0))))
        raw_seconds = float(req.get("seconds", 0.5))
        seconds = max(0.05, min(self._max_weapon_s, raw_seconds))

        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": f"Cannot run weapon while state is {self._controller.state.value}.",
                }
            self._abort_action_event.clear()
            aborted = False
            try:
                if not self._controller.weapon_armed:
                    self._controller.arm_weapon()
                self._controller.set_weapon(level)
                aborted = self._abort_action_event.wait(timeout=seconds)
            except SafetyInterlockError as exc:
                return {"ok": False, "error": str(exc)}
            finally:
                self._controller.set_weapon(0.0)
                self._controller.disarm_weapon()

        res = self._status_dict()
        res["executed"] = {
            "weapon_level": level,
            "seconds": seconds,
            "aborted": aborted,
        }
        return res


def send_daemon_command(
    payload: dict[str, Any],
    socket_path: str | Path = DEFAULT_SOCKET_PATH,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Send one JSON command to a running `pc-radio daemon` and return the JSON response."""
    sock_path = Path(socket_path)
    if not sock_path.exists():
        raise RuntimeError(
            f"pc-radio daemon socket not found at {sock_path}. "
            "Start the daemon first: `pc-radio daemon --arm-drive`"
        )

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk

    if not buf:
        raise RuntimeError("Empty response from pc-radio daemon.")
    return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
