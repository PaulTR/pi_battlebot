"""Local Unix-socket daemon holding a live 50 Hz PPM link, warm camera, and local motion skills."""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pc_radio.core.safety import SafetyInterlockError
from pc_radio.core.types import SafetyState
from pc_radio.frontends.api import CombatRobotController
from pc_radio.frontends.camera import (
    DEFAULT_SNAP_PATH,
    PersistentCamera,
    _encode_bgr_to_jpeg,
    read_pi_throttled_status,
)
from pc_radio.frontends.motion_skills import MotionSkillEngine
from pc_radio.frontends.vision_guard import (
    DEFAULT_ASPECT,
    ArenaObservation,
    ArenaTracker,
    CarpetKinematics,
    MarkerColor,
    run_startup_calibration,
)
from pc_radio.frontends.warp import (
    DEFAULT_WARP_PATH,
    FloorWarp,
    load_floor_warp,
    save_floor_warp,
)

DEFAULT_SOCKET_PATH = Path("/tmp/pc-radio.sock")


class RadioDaemonServer:
    """Keeps the FS-i6 PPM link + warm V4L2 camera + local closed-loop skill engine alive.

    Safety guarantees enforced inside the daemon:
      1. Exact 20 ms frame-counted pulses (`start_pulse`) and bounded `move` / `sequence` bursts
         always auto-return drive to (0.0, 0.0).
      2. Continuous `set_drive` enforces a 5 ms background `hold_s` watchdog (clamped to
         `max_move_s`) that automatically zeroes drive if the client pauses or disconnects.
      3. Weapon output is HARD-DISABLED unless `allow_weapon=True` is explicitly passed at startup.
      4. `cancel_skill`, `stop`, `disarm`, `status`, `snap`, and `observe` NEVER block on
         `_action_lock`, guaranteeing instant <=40-80 ms skill preemption and ESTOP latency.
      5. `ArenaTracker` runs on demand only (during skills, `observe`, `calibrate`, or
         `camera_bench`) — never as an idle 30 Hz CPU loop.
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
        settle_s: float = 0.25,
        enable_camera: bool = False,
        camera: PersistentCamera | None = None,
        enable_warp: bool = True,
        marker_color: MarkerColor = "yellow",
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
        self._enable_warp = enable_warp
        self._camera = camera

        self._tracker_lock = threading.Lock()
        self._tracker = ArenaTracker(marker_color=marker_color)
        self._kinematics = CarpetKinematics(
            frame_s=self._controller.config.ppm.frame_length_us / 1_000_000.0
        )
        self._skill_engine = MotionSkillEngine(
            observe_fn=self._observe_now,
            pulse_and_settle_fn=self._pulse_and_settle,
            cancel_pulse_fn=self._cancel_active_pulse,
            kinematics=self._kinematics,
            seed_callback=self._on_robot_seed,
            set_keepouts_callback=self._on_keepouts_update,
        )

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
        self._throttled_status: str | None = None

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def camera_ready(self) -> bool:
        return self._camera is not None and self._camera.is_running

    @property
    def skill_engine(self) -> MotionSkillEngine:
        return self._skill_engine

    def start(self) -> None:
        if self._server_sock is not None:
            return
        if self._socket_path.exists():
            self._socket_path.unlink()

        self._stop_event.clear()
        self._abort_action_event.clear()
        self._throttled_status = read_pi_throttled_status()
        self._controller.start()
        self._controller.enable_drive_deadman(False)
        if self._arm_drive_on_start:
            self._controller.arm_drive()

        if self._enable_camera and self._camera is None:
            cam_cfg = self._controller.config.camera
            initial_warp: FloorWarp | None = None
            if (
                self._enable_warp
                and cam_cfg.floor_corners is None
                and not cam_cfg.warp_file
                and DEFAULT_WARP_PATH.is_file()
            ):
                initial_warp = load_floor_warp(DEFAULT_WARP_PATH)
            cam = PersistentCamera(cam_cfg, floor_warp=initial_warp)
            if not self._enable_warp:
                cam.set_floor_warp(None)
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
        self._skill_engine.cancel()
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
        """Auto-zeros continuous `set_drive` commands at 5 ms resolution when hold_s expires."""
        while not self._stop_event.is_set():
            expired = False
            with self._hold_lock:
                if self._hold_deadline_s is not None and time.monotonic() >= self._hold_deadline_s:
                    self._hold_deadline_s = None
                    expired = True
            if expired:
                self._controller.set_drive(0.0, 0.0)
                self._last_motion_end_s = time.monotonic()
            time.sleep(0.005)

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
                conn.settimeout(15.0)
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

    def _cancel_active_pulse(self) -> None:
        self._abort_action_event.set()
        with self._hold_lock:
            self._hold_deadline_s = None
        self._controller.cancel_pulse()
        self._controller.set_drive(0.0, 0.0)
        self._last_motion_end_s = time.monotonic()

    def _on_robot_seed(
        self, x: float, y: float, heading_deg: float | None
    ) -> None:
        with self._tracker_lock:
            self._tracker.set_robot_seed(x, y, heading_deg)

    def _on_keepouts_update(
        self, keepouts: Sequence[tuple[float, float, float]]
    ) -> None:
        with self._tracker_lock:
            self._tracker.set_keepouts(keepouts)

    def _configure_tracker(self, req: dict[str, Any]) -> None:
        mc = req.get("marker_color")
        if mc is None:
            return
        with self._tracker_lock:
            if mc in ("yellow", "orange", "green", "magenta", "cyan", "none"):
                self._tracker.marker_color = mc

    def _observe_now(self, *, wait_fresh: bool = False) -> ArenaObservation | None:
        if not self.camera_ready or self._camera is None:
            return None
        frame = self._camera.get_latest_frame(wait_fresh=wait_fresh, min_new_frames=1)
        with self._tracker_lock:
            return self._tracker.observe_frame(frame)

    def _pulse_and_settle(
        self, throttle: float, steering: float, n_frames: int
    ) -> tuple[ArenaObservation | None, float]:
        """Clock out exact `n_frames` PPM frames, wait for visual MAD settle, and return fresh obs."""
        if self._controller.state != SafetyState.ARMED:
            return None, 0.0
        max_frames = max(1, int(round(self._max_move_s / max(0.005, self._kinematics.frame_s))))
        frames = max(1, min(max_frames, int(n_frames)))

        before_frame = None
        if self.camera_ready and self._camera is not None:
            try:
                before_frame = self._camera.get_latest_frame(wait_fresh=False)
            except Exception:
                before_frame = None

        with self._hold_lock:
            self._hold_deadline_s = None
        self._controller.start_pulse(throttle=throttle, steering=steering, n_frames=frames)

        # Wait for hardware/mock TX loop to finish clocking all active frames
        max_wait = frames * self._kinematics.frame_s + 0.5
        deadline = time.monotonic() + max_wait
        aborted = False
        while self._controller.pulse_active and time.monotonic() < deadline:
            if self._abort_action_event.is_set() or self._stop_event.is_set():
                aborted = True
                break
            time.sleep(0.005)

        if self._abort_action_event.is_set() or self._stop_event.is_set():
            aborted = True
        if aborted or self._controller.pulse_active:
            self._controller.cancel_pulse()
            self._controller.set_drive(0.0, 0.0)

        pulse_end_ts = time.monotonic()
        self._last_motion_end_s = pulse_end_ts
        self._move_count += 1

        if aborted:
            return self._observe_now(wait_fresh=False), 0.0

        if self.camera_ready and self._camera is not None:
            frame, settle_s = self._camera.wait_until_settled(min_after_ts=pulse_end_ts)
            with self._tracker_lock:
                obs = self._tracker.observe_frame(frame)
                # Zero-tape motion-delta fusion when static/dark tracking misses the moved robot
                if before_frame is not None and (obs is None or not obs.robot_detected):
                    aspect = (
                        (frame.height / frame.width)
                        if frame.width > 0
                        else DEFAULT_ASPECT
                    )
                    motion = self._tracker.observe_motion_delta(
                        before_frame,
                        frame,
                        aspect=aspect,
                        expected_near=self._tracker.last_robot_pos,
                    )
                    if motion is not None:
                        obs = ArenaObservation(
                            robot_detected=True,
                            robot_x=round(motion[0], 4),
                            robot_y=round(motion[1], 4),
                            heading_source="none",
                            aspect_ratio=round(aspect, 4),
                            frame_age_ms=round(frame.age_ms, 1),
                        )
            return obs, settle_s

        if self._settle_s > 0.0:
            self._abort_action_event.wait(timeout=min(self._settle_s, 0.1))
        return None, 0.0

    def _status_dict(self) -> dict[str, Any]:
        frame = self._controller.last_frame
        hud = self._skill_engine.hud_state()
        cur_warp = getattr(self._camera, "floor_warp", None) if self._camera else None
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
            "tx_stats": self._controller.tx_stats(),
            "camera_ready": self.camera_ready,
            "camera_backend": self._camera.backend_name if self._camera else "none",
            "camera_mode": self._camera.negotiated_mode if self._camera else "",
            "camera_fps": self._camera.measured_fps if self._camera else 0.0,
            "camera_error": self._camera_error,
            "warp_enabled": bool(getattr(self._camera, "warp_enabled", False)) if self._camera else False,
            "warp_corners": [list(c) for c in cur_warp.corners] if cur_warp is not None else None,
            "throttled": self._throttled_status,
            "active_skill": hud["skill_status"],
            "active_keepouts": [list(k) for k in self._tracker.keepout_circles],
            "kinematics": self._kinematics.to_dict(),
        }

    def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).lower()

        if cmd == "status":
            return self._status_dict()

        if cmd == "snap":
            return self._execute_snap(req)

        if cmd == "observe":
            return self._execute_observe(req)

        if cmd == "seed_robot":
            return self._execute_seed_robot(req)

        if cmd == "set_warp":
            return self._execute_set_warp(req)

        if cmd == "cancel_skill":
            # NEVER acquires _action_lock -> instant preemption!
            self._skill_engine.cancel()
            res = self._status_dict()
            res["message"] = "Active skill canceled; drive zeroed."
            return res

        if cmd == "stop":
            self._skill_engine.cancel()
            self._controller.estop()
            res = self._status_dict()
            res["message"] = "ESTOP latched; all outputs locked safe (CH3=1000us OFF)."
            return res

        if cmd == "disarm":
            self._skill_engine.cancel()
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

        if cmd == "pulse":
            return self._execute_pulse_rpc(req)

        if cmd == "move":
            return self._execute_move(req)

        if cmd == "sequence":
            return self._execute_sequence(req)

        if cmd == "calibrate":
            return self._execute_calibrate(req)

        if cmd == "run_skill":
            return self._execute_run_skill(req)

        if cmd == "camera_bench":
            return self._execute_camera_bench(req)

        if cmd == "weapon":
            return self._execute_weapon(req)

        return {"ok": False, "error": f"Unknown command '{cmd}'"}

    def _execute_seed_robot(self, req: dict[str, Any]) -> dict[str, Any]:
        """Seed expected robot pose/heading (e.g. from Gemini VLM) without blocking motion."""
        try:
            x = float(req["x"])
            y = float(req["y"])
            hdg = float(req["heading_deg"]) if req.get("heading_deg") is not None else None
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"seed_robot requires numeric x and y: {exc}"}
        res = self._skill_engine.seed_robot(x=x, y=y, heading_deg=hdg)
        return {
            "ok": True,
            "result": res.to_dict(),
            "hud_state": self._skill_engine.hud_state(),
        }

    def _execute_set_warp(self, req: dict[str, Any]) -> dict[str, Any]:
        """Live-configure or clear the 4-point bird's-eye floor homography on the warm camera."""
        if not self.camera_ready or self._camera is None:
            return {
                "ok": False,
                "error": self._camera_error or "Daemon warm camera is not enabled.",
            }
        if not hasattr(self._camera, "set_floor_warp"):
            return {"ok": False, "error": "Active camera does not support live floor warp."}

        save_path = Path(str(req.get("path") or DEFAULT_WARP_PATH))
        if bool(req.get("clear", False)):
            self._camera.set_floor_warp(None)
            if bool(req.get("remove_file", False)) and save_path.exists():
                try:
                    save_path.unlink()
                except OSError:
                    pass
            res = self._status_dict()
            res["message"] = "Floor warp cleared (raw angled view restored)."
            return res

        raw_corners = req.get("corners")
        if not raw_corners:
            return {"ok": False, "error": "set_warp requires `corners` (4 [x, y] pairs) or `clear: true`."}
        try:
            corners = tuple((float(pt[0]), float(pt[1])) for pt in raw_corners)
            warp = FloorWarp(
                corners=corners,  # type: ignore[arg-type]
                out_width=int(req.get("out_width", 640)),
                out_height=int(req.get("out_height", 480)),
                margin=float(req.get("margin", 0.08)),
            )
            warp.validate()
        except Exception as exc:
            return {"ok": False, "error": f"Invalid floor warp: {exc}"}

        self._camera.set_floor_warp(warp)
        saved_to: str | None = None
        if bool(req.get("save", True)):
            saved_to = str(save_floor_warp(warp, save_path))
        res = self._status_dict()
        res["warp"] = warp.to_dict()
        if saved_to is not None:
            res["saved_path"] = saved_to
        res["message"] = "4-point bird's-eye floor warp active."
        return res

    def _execute_observe(self, req: dict[str, Any]) -> dict[str, Any]:
        """Non-blocking atomic frame + tracker observation + HUD state (for Live pilot & track-check)."""
        if not self.camera_ready or self._camera is None:
            return {
                "ok": False,
                "error": self._camera_error or "Daemon warm camera is not enabled.",
            }
        self._configure_tracker(req)
        wait_fresh = bool(req.get("wait_fresh", False))
        include_b64 = bool(req.get("include_base64", False))
        jpeg_quality = int(req.get("jpeg_quality", 82))

        try:
            frame = self._camera.get_latest_frame(wait_fresh=wait_fresh, min_new_frames=1)
            t_tr = time.monotonic()
            with self._tracker_lock:
                obs = self._tracker.observe_frame(frame)
            tracker_ms = round((time.monotonic() - t_tr) * 1000.0, 2)

            resp: dict[str, Any] = {
                "ok": True,
                "observation": obs.to_dict() if obs is not None else None,
                "hud_state": self._skill_engine.hud_state(),
                "frame_age_ms": round(frame.age_ms, 1),
                "tracker_ms": tracker_ms,
                "camera_backend": self._camera.backend_name,
                "camera_fps": self._camera.measured_fps,
            }
            if include_b64:
                jpeg = (
                    frame.jpeg
                    if frame.jpeg is not None
                    else _encode_bgr_to_jpeg(frame.bgr, quality=jpeg_quality)
                )
                resp["jpeg_b64"] = base64.b64encode(jpeg).decode("ascii")
                resp["size_bytes"] = len(jpeg)
            return resp
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _execute_camera_bench(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run a multi-second soak measuring FPS, frame age, tracker ms, TX jitter, and Pi power flags."""
        if not self.camera_ready or self._camera is None:
            return {
                "ok": False,
                "error": self._camera_error or "Daemon warm camera is not enabled.",
            }
        self._configure_tracker(req)
        seconds = max(1.0, min(60.0, float(req.get("seconds", 5.0))))
        t0 = time.monotonic()
        ages_ms: list[float] = []
        track_ms: list[float] = []
        last_seq = -1

        while (time.monotonic() - t0) < seconds and not self._stop_event.is_set():
            try:
                frame = self._camera.get_latest_frame(
                    wait_fresh=True, min_new_frames=1, timeout_s=0.5
                )
            except TimeoutError:
                continue
            if frame.seq == last_seq:
                continue
            last_seq = frame.seq
            ages_ms.append(frame.age_ms)
            t_tr = time.monotonic()
            with self._tracker_lock:
                self._tracker.observe_frame(frame)
            track_ms.append((time.monotonic() - t_tr) * 1000.0)

        elapsed = max(0.001, time.monotonic() - t0)
        ages_sorted = sorted(ages_ms)
        track_sorted = sorted(track_ms)

        def pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            idx = min(len(vals) - 1, int(round(p * (len(vals) - 1))))
            return round(vals[idx], 2)

        throttled = read_pi_throttled_status()
        self._throttled_status = throttled
        return {
            "ok": True,
            "seconds": round(elapsed, 2),
            "frames_sampled": len(ages_ms),
            "measured_fps": round(len(ages_ms) / elapsed, 1),
            "camera_fps": self._camera.measured_fps,
            "camera_backend": self._camera.backend_name,
            "camera_mode": self._camera.negotiated_mode,
            "frame_age_p50_ms": pct(ages_sorted, 0.50),
            "frame_age_p95_ms": pct(ages_sorted, 0.95),
            "tracker_p50_ms": pct(track_sorted, 0.50),
            "tracker_p95_ms": pct(track_sorted, 0.95),
            "tx_stats": self._controller.tx_stats(),
            "throttled": throttled,
        }

    def _execute_snap(self, req: dict[str, Any]) -> dict[str, Any]:
        if not self.camera_ready or self._camera is None:
            return {
                "ok": False,
                "error": self._camera_error or "Daemon warm camera is not enabled.",
            }
        wait_fresh = bool(req.get("wait_fresh", True))
        include_b64 = bool(req.get("include_base64", False))
        out_path = req.get("path")
        recently_moved = (time.monotonic() - self._last_motion_end_s) < 1.0
        default_flush = (
            1
            if self._camera.backend_name == "opencv"
            else (3 if (wait_fresh and recently_moved) else 1)
        )
        flush_frames = int(req.get("flush_frames", default_flush))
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
                    "frame_age_ms": snap.frame_age_ms,
                    "source": snap.source,
                }
                if include_b64:
                    resp["jpeg_b64"] = base64.b64encode(snap.path.read_bytes()).decode("ascii")
                return resp

            frame = self._camera.get_latest_frame(
                wait_fresh=wait_fresh, min_new_frames=flush_frames
            )
            jpeg = (
                frame.jpeg
                if frame.jpeg is not None
                else _encode_bgr_to_jpeg(frame.bgr, quality=82)
            )
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            resp = {
                "ok": True,
                "size_bytes": len(jpeg),
                "elapsed_ms": elapsed_ms,
                "frame_age_ms": round(frame.age_ms, 1),
                "source": f"warm_camera_{self._camera.backend_name}",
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
        """Non-blocking continuous drive update with automatic 5 ms hold_s safety watchdog."""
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
                self._last_motion_end_s = time.monotonic()
            else:
                self._hold_deadline_s = time.monotonic() + hold_s
        self._move_count += 1
        res = self._status_dict()
        res["applied"] = {"throttle": throttle, "steering": steering, "hold_s": hold_s}
        return res

    def _execute_pulse_rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute one exact 20 ms frame-counted pulse + visual settle."""
        throttle = max(-1.0, min(1.0, float(req.get("throttle", 0.0))))
        steering = max(-1.0, min(1.0, float(req.get("steering", 0.0))))
        n_frames = int(req.get("n_frames", 8))

        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": f"Cannot pulse while state is {self._controller.state.value}.",
                }
            self._abort_action_event.clear()
            obs, settle_s = self._pulse_and_settle(throttle, steering, n_frames)

        res = self._status_dict()
        res["executed"] = {
            "throttle": throttle,
            "steering": steering,
            "n_frames": n_frames,
            "settle_s": settle_s,
        }
        res["observation"] = obs.to_dict() if obs is not None else None
        return res

    def _execute_calibrate(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run exact 4-pulse startup self-calibration inside the daemon and update CarpetKinematics."""
        if not self.camera_ready:
            return {
                "ok": False,
                "error": self._camera_error or "Warm camera is required for calibration.",
            }
        self._configure_tracker(req)
        cal_thr = max(0.5, min(1.0, float(req.get("cal_throttle", 0.85))))
        cal_ste = max(0.5, min(1.0, float(req.get("cal_steering", 0.85))))

        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": (
                        f"Cannot calibrate while state is {self._controller.state.value}. "
                        "Arm drive first."
                    ),
                }
            self._abort_action_event.clear()
            cal = run_startup_calibration(
                self._observe_now,
                self._pulse_and_settle,
                kinematics=self._kinematics,
                cal_throttle=cal_thr,
                cal_steering=cal_ste,
                verbose=False,
            )
            obs = self._observe_now(wait_fresh=False)

        if cal is None:
            return {
                "ok": False,
                "error": "Robot not detected on initial frame — check camera view & marker.",
                "observation": obs.to_dict() if obs is not None else None,
            }
        return {
            "ok": True,
            "calibration": cal.to_dict(),
            "summary": cal.format_for_prompt(),
            "kinematics": self._kinematics.to_dict(),
            "observation": obs.to_dict() if obs is not None else None,
            "tx_stats": self._controller.tx_stats(),
        }

    def _execute_run_skill(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute one closed-loop motion skill inside the daemon."""
        skill = str(req.get("skill", "")).strip().lower()
        args = req.get("args") or {}
        if not isinstance(args, dict):
            return {"ok": False, "error": "`args` must be a JSON object."}

        if skill == "stop_robot":
            # Never blocks on _action_lock!
            reason = str(args.get("reason", "stopped"))
            res = self._skill_engine.stop_robot(reason=reason)
            return {
                "ok": True,
                "skill": skill,
                "result": res.to_dict(),
                "hud_state": self._skill_engine.hud_state(),
            }

        if skill == "locate_robot":
            # Gemini-seeded robot localization (non-blocking vision seed!)
            try:
                x = float(args["x"])
                y = float(args["y"])
                hdg = float(args["heading_deg"]) if args.get("heading_deg") is not None else None
            except (KeyError, TypeError, ValueError) as exc:
                return {"ok": False, "error": f"Invalid arguments for locate_robot: {exc}"}
            res = self._skill_engine.seed_robot(x=x, y=y, heading_deg=hdg)
            return {
                "ok": True,
                "skill": skill,
                "result": res.to_dict(),
                "hud_state": self._skill_engine.hud_state(),
            }

        self._configure_tracker(req)
        with self._action_lock:
            if self._controller.state != SafetyState.ARMED:
                return {
                    "ok": False,
                    "error": (
                        f"Cannot run skill '{skill}' while state is {self._controller.state.value}. "
                        "Arm drive first."
                    ),
                }
            self._abort_action_event.clear()
            with self._hold_lock:
                self._hold_deadline_s = None

            try:
                if skill == "turn_to_heading":
                    result = self._skill_engine.turn_to_heading(
                        target_deg=float(args["target_deg"]),
                        tolerance_deg=float(args.get("tolerance_deg", 12.0)),
                        max_pulses=int(args.get("max_pulses", 8)),
                        timeout_s=float(args.get("timeout_s", 4.0)),
                    )
                elif skill == "turn_by":
                    result = self._skill_engine.turn_by(
                        delta_deg=float(args["delta_deg"]),
                        tolerance_deg=float(args.get("tolerance_deg", 12.0)),
                        max_pulses=int(args.get("max_pulses", 8)),
                        timeout_s=float(args.get("timeout_s", 4.0)),
                    )
                elif skill == "move_relative":
                    result = self._skill_engine.move_relative(
                        distance=float(args["distance"]),
                        allow_contact=bool(args.get("allow_contact", False)),
                        max_pulses=int(args.get("max_pulses", 8)),
                        timeout_s=float(args.get("timeout_s", 4.5)),
                    )
                elif skill == "drive_to":
                    result = self._skill_engine.drive_to(
                        x=float(args["x"]),
                        y=float(args["y"]),
                        arrival_radius=float(args.get("arrival_radius", 0.06)),
                        final_heading_deg=(
                            float(args["final_heading_deg"])
                            if args.get("final_heading_deg") is not None
                            else None
                        ),
                        reverse=bool(args.get("reverse", False)),
                        keepout_circles=args.get("keepout_circles") or (),
                        allow_contact=bool(args.get("allow_contact", False)),
                        max_pulses=int(args.get("max_pulses", 16)),
                        timeout_s=float(args.get("timeout_s", 7.5)),
                    )
                elif skill == "follow_waypoints":
                    result = self._skill_engine.follow_waypoints(
                        waypoints=args.get("waypoints") or (),
                        waypoint_radius=float(args.get("waypoint_radius", 0.07)),
                        keepout_circles=args.get("keepout_circles") or (),
                        max_waypoints=int(args.get("max_waypoints", 4)),
                        total_timeout_s=float(args.get("total_timeout_s", 8.0)),
                    )
                else:
                    return {"ok": False, "error": f"Unknown skill '{skill}'"}
            except (KeyError, TypeError, ValueError) as exc:
                return {"ok": False, "error": f"Invalid arguments for skill '{skill}': {exc}"}

        return {
            "ok": True,
            "skill": skill,
            "result": result.to_dict(),
            "kinematics": self._kinematics.to_dict(),
            "hud_state": self._skill_engine.hud_state(),
            "tx_stats": self._controller.tx_stats(),
        }

    def _execute_move(self, req: dict[str, Any]) -> dict[str, Any]:
        throttle = max(-1.0, min(1.0, float(req.get("throttle", 0.0))))
        steering = max(-1.0, min(1.0, float(req.get("steering", 0.0))))
        raw_seconds = float(req.get("seconds", 0.25))
        seconds = max(0.04, min(self._max_move_s, raw_seconds))
        clamped = abs(raw_seconds - seconds) > 1e-6
        n_frames = max(1, int(round(seconds / max(0.005, self._kinematics.frame_s))))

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
                self._controller.start_pulse(
                    throttle=throttle, steering=steering, n_frames=n_frames
                )
                deadline = time.monotonic() + seconds + 0.5
                while self._controller.pulse_active and time.monotonic() < deadline:
                    if self._abort_action_event.is_set() or self._stop_event.is_set():
                        aborted = True
                        break
                    time.sleep(0.005)
                if self._abort_action_event.is_set() or self._stop_event.is_set():
                    aborted = True
            finally:
                self._controller.cancel_pulse()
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
            "n_frames": n_frames,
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
            dur = max(0.04, min(self._max_move_s, float(item.get("seconds", 0.25))))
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
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Send one JSON command to a running `pc-radio daemon` and return the JSON response."""
    sock_path = Path(socket_path)
    if not sock_path.exists():
        raise RuntimeError(
            f"pc-radio daemon socket not found at {sock_path}. "
            "Start the daemon first: `pc-radio daemon --arm-drive --camera`"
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
