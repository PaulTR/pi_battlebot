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
        self._frames_sent = 0
        self._max_jitter_ms = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_frame(self) -> ChannelFrame | None:
        return self._last_frame

    @property
    def last_error(self) -> BaseException | None:
        return self._last_error

    def tx_stats(self) -> dict[str, float | int]:
        return {
            "frames_sent": self._frames_sent,
            "tx_max_jitter_ms": round(self._max_jitter_ms, 2),
            "dma_underruns": self._backend.dma_underruns,
        }

    def start(self, install_signal_handlers: bool = False) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._last_error = None
        self._backend.open()
        # Flush an initial safe disarmed burst immediately upon open
        burst_n = max(1, self._backend.burst_size)
        init_frames = [self._safety.step() for _ in range(burst_n)]
        self._backend.send_burst(init_frames)
        self._last_frame = init_frames[-1]
        self._frames_sent = len(init_frames)
        self._max_jitter_ms = 0.0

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
        # Hardware DMA backends (burst_size >= 2) gate timing via ready_for_burst(); poll at 10 ms
        # so the queued slot is topped up promptly. Software/mock backends (burst_size == 1) pace at 50 Hz.
        poll_period_s = min(self._period_s, 0.010) if self._backend.burst_size >= 2 else self._period_s
        next_tick = time.perf_counter()
        last_send_s = next_tick
        expected_burst_s = max(1, self._backend.burst_size) * (
            self._safety.config.ppm.frame_length_us / 1_000_000.0
        )

        while not self._stop_event.is_set():
            next_tick += poll_period_s
            try:
                if self._backend.ready_for_burst():
                    now_perf = time.perf_counter()
                    gap_ms = max(0.0, (now_perf - last_send_s - expected_burst_s) * 1000.0)
                    if self._frames_sent > self._backend.burst_size and gap_ms > self._max_jitter_ms:
                        self._max_jitter_ms = gap_ms
                    last_send_s = now_perf

                    burst_n = max(1, self._backend.burst_size)
                    burst = [self._safety.step() for _ in range(burst_n)]
                    self._backend.send_burst(burst)
                    self._last_frame = burst[-1]
                    self._frames_sent += len(burst)
                    if self._on_frame is not None:
                        for frame in burst:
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
            if now - next_tick > poll_period_s * 2:
                next_tick = now
