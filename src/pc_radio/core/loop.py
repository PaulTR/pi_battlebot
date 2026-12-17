"""Deterministic background TX loop with clean shutdown and safe-frame flushing."""

from __future__ import annotations

import atexit
import signal
import threading
import time
from typing import Callable

from pc_radio.backends.base import RadioBackend
from pc_radio.core.safety import SafetyController
from pc_radio.core.types import ChannelFrame


class RadioTxLoop:
    """Streams ChannelFrames from SafetyController to a RadioBackend at a steady cadence."""

    def __init__(
        self,
        safety: SafetyController,
        backend: RadioBackend,
        rate_hz: float | None = None,
        on_frame: Callable[[ChannelFrame], None] | None = None,
    ) -> None:
        self._safety = safety
        self._backend = backend
        self._rate_hz = rate_hz or safety.config.ppm.tx_rate_hz
        self._period_s = 1.0 / self._rate_hz
        self._on_frame = on_frame
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_frame: ChannelFrame | None = None
        self._last_error: BaseException | None = None
        self._running = False
        self._atexit_registered = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_frame(self) -> ChannelFrame | None:
        return self._last_frame

    @property
    def last_error(self) -> BaseException | None:
        return self._last_error

    def start(self, install_signal_handlers: bool = False) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._last_error = None
        self._backend.open()
        # Flush an initial safe disarmed frame immediately upon open
        safe_frame = self._safety.step()
        self._backend.send_frame(safe_frame)
        self._last_frame = safe_frame

        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="pc-radio-tx", daemon=True
        )
        self._thread.start()

        if not self._atexit_registered:
            atexit.register(self._emergency_shutdown)
            self._atexit_registered = True

        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._handle_signal)
            signal.signal(signal.SIGTERM, self._handle_signal)

    def stop(self) -> None:
        if not self._running:
            return
        self._safety.disarm()
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._flush_safe_frames_and_close()
        self._running = False

    def _emergency_shutdown(self) -> None:
        if self._running:
            self._safety.estop()
            self.stop()

    def _handle_signal(self, signum: int, _frame: object) -> None:
        self._safety.estop()
        self.stop()
        raise KeyboardInterrupt(f"Received signal {signum}; robot E-stopped.")

    def _flush_safe_frames_and_close(self) -> None:
        try:
            frame = self._safety.step()
            self._backend.flush_safe_frame(frame, repeats=6)
            self._last_frame = frame
        except Exception:
            pass
        finally:
            try:
                self._backend.close()
            except Exception:
                pass

    def _run(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop_event.is_set():
            next_tick += self._period_s
            try:
                frame = self._safety.step()
                self._backend.send_frame(frame)
                self._last_frame = frame
                if self._on_frame is not None:
                    self._on_frame(frame)
            except BaseException as exc:
                self._last_error = exc
                self._safety.estop()
                break

            remaining = next_tick - time.perf_counter()
            if remaining > 0.002:
                self._stop_event.wait(remaining - 0.0015)
            # Short fine-grained wait to minimize scheduling jitter without burning a core
            while not self._stop_event.is_set() and (next_tick - time.perf_counter()) > 0:
                time.sleep(0.0002)
            # Avoid spiral of catch-up ticks if paused by OS
            now = time.perf_counter()
            if now - next_tick > self._period_s * 2:
                next_tick = now
