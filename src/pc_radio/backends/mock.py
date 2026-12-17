"""Offline mock backend for macOS development, dry runs, and automated tests."""

from __future__ import annotations

import threading

from pc_radio.backends.base import RadioBackend
from pc_radio.backends.ppm_waveform import build_ppm_frame_segments
from pc_radio.core.types import ChannelFrame, PPMConfig


class MockBackend(RadioBackend):
    """In-memory RadioBackend that validates CPPM pulse math and records transmitted frames."""

    def __init__(self, ppm: PPMConfig | None = None, record_history: bool = True) -> None:
        self._ppm = ppm or PPMConfig()
        self._record_history = record_history
        self._lock = threading.Lock()
        self._is_open = False
        self._frames: list[ChannelFrame] = []
        self._last_frame: ChannelFrame | None = None
        self._open_count = 0
        self._close_count = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    @property
    def last_frame(self) -> ChannelFrame | None:
        with self._lock:
            return self._last_frame

    @property
    def frames(self) -> list[ChannelFrame]:
        with self._lock:
            return list(self._frames)

    def open(self) -> None:
        with self._lock:
            self._is_open = True
            self._open_count += 1

    def send_frame(self, frame: ChannelFrame) -> None:
        # Validate exact CPPM pulse geometry on every frame even in mock mode
        build_ppm_frame_segments(frame.channels_us, self._ppm)
        with self._lock:
            if not self._is_open:
                raise RuntimeError("MockBackend must be opened before calling send_frame().")
            self._last_frame = frame
            if self._record_history:
                self._frames.append(frame)

    def close(self) -> None:
        with self._lock:
            if self._is_open:
                self._is_open = False
                self._close_count += 1
