"""Local Unix-socket daemon holding a live 50 Hz PPM link for safe, bounded AI driving."""

from __future__ import annotations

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

DEFAULT_SOCKET_PATH = Path("/tmp/pc-radio.sock")


class RadioDaemonServer:
    """Keeps the FS-i6 PPM link alive at neutral and executes time-bounded AI move bursts.

    Safety guarantees enforced inside the daemon:
      1. Every `move` burst is clamped to [0.05, max_move_s] and ALWAYS returns drive
         to (0.0, 0.0) in a `finally` block before returning.
      2. Weapon output is HARD-DISABLED unless `allow_weapon=True` is explicitly passed
         at daemon startup, and every `weapon` burst is time-bounded and snaps to 0.0
         (1000 us / -100% OFF) immediately when done.
      3. `stop` immediately sets an abort event and latches ESTOP, preempting any
         in-progress move or weapon burst without waiting for it to finish.
    """

    def __init__(
        self,
        controller: CombatRobotController,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        *,
        arm_drive_on_start: bool = False,
        allow_weapon: bool = False,
        max_move_s: float = 1.5,
        max_weapon_s: float = 1.5,
        settle_s: float = 0.15,
    ) -> None:
        self._controller = controller
        self._socket_path = Path(socket_path)
        self._arm_drive_on_start = arm_drive_on_start
        self._allow_weapon = allow_weapon
        self._max_move_s = max(0.05, float(max_move_s))
        self._max_weapon_s = max(0.05, float(max_weapon_s))
        self._settle_s = max(0.0, float(settle_s))

        self._server_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._abort_action_event = threading.Event()
        self._action_lock = threading.Lock()
        self._accept_thread: threading.Thread | None = None
        self._started_at = 0.0
        self._move_count = 0

    @property
    def socket_path(self) -> Path:
        return self._socket_path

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

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self._socket_path))
            os.chmod(self._socket_path, 0o600)
            sock.listen(8)
            sock.settimeout(0.25)
        except Exception:
            sock.close()
            self._controller.stop()
            raise
        self._server_sock = sock
        self._started_at = time.monotonic()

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
        self._controller.disarm()
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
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
        self._controller.stop()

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
                conn.settimeout(5.0)
                buf = b""
                while b"\n" not in buf and len(buf) < 16384:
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
        }

    def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).lower()

        if cmd == "status":
            return self._status_dict()

        if cmd == "stop":
            # Preempt any in-progress move or weapon burst immediately
            self._abort_action_event.set()
            self._controller.estop()
            res = self._status_dict()
            res["message"] = "ESTOP latched; all outputs locked safe (CH3=1000us OFF)."
            return res

        if cmd == "disarm":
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

        if cmd == "move":
            return self._execute_move(req)

        if cmd == "weapon":
            return self._execute_weapon(req)

        return {"ok": False, "error": f"Unknown command '{cmd}'"}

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
            self._abort_action_event.clear()
            aborted = False
            try:
                self._controller.set_drive(throttle=throttle, steering=steering)
                # Wait in small chunks so `stop` / `disarm` aborts immediately
                aborted = self._abort_action_event.wait(timeout=seconds)
            finally:
                self._controller.set_drive(throttle=0.0, steering=0.0)

            self._move_count += 1
            if not aborted and self._settle_s > 0.0:
                self._abort_action_event.wait(timeout=self._settle_s)

        res = self._status_dict()
        res.update(
            {
                "executed": {
                    "throttle": throttle,
                    "steering": steering,
                    "seconds": seconds,
                    "clamped": clamped,
                    "aborted": aborted,
                }
            }
        )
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
        res.update(
            {
                "executed": {
                    "weapon_level": level,
                    "seconds": seconds,
                    "aborted": aborted,
                }
            }
        )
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
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk

    if not buf:
        raise RuntimeError("Empty response from pc-radio daemon.")
    return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
