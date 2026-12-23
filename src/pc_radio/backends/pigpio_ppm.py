"""Raspberry Pi Zero W pigpio hardware DMA PPM backend with safe single-queued finite-burst watchdog."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from pc_radio.backends.base import RadioBackend
from pc_radio.backends.ppm_waveform import build_ppm_burst_segments, build_ppm_frame_segments
from pc_radio.core.types import ChannelFrame, PPMConfig


class PigpioPPMBackend(RadioBackend):
    """Generates jitter-free 3.3V CPPM on a Raspberry Pi GPIO using pigpiod DMA waveforms.

    Safety & pigpiod stability design:
      - Uses finite bursts (`burst_frames`, default 2 frames = ~45 ms) via
        `WAVE_MODE_ONE_SHOT_SYNC` so a Python crash/SIGKILL stops PPM naturally
        within <= 2 bursts (~90 ms) instead of looping forever.
      - Strictly enforces at most ONE playing wave (`_playing_wid`) and ONE queued
        sync wave (`_queued_wid`) at any time, and only calls `wave_delete()` once
        `wave_tx_at()` confirms the wave is no longer active. This prevents the
        DMA control-block overwrite that crashes pigpiod (exit 255) when overlapping
        SYNC waves are submitted faster than the wave duration.
    """

    def __init__(
        self,
        ppm: PPMConfig,
        host: str = "localhost",
        port: int = 8888,
        pigpio_module: Any | None = None,
    ) -> None:
        self._ppm = ppm
        self._host = host
        self._port = port
        self._pigpio_mod = pigpio_module
        self._pi: Any | None = None
        self._gpio_mask = 1 << ppm.gpio
        self._playing_wid: int | None = None
        self._queued_wid: int | None = None
        self._is_open = False
        self._had_tx = False
        self._dma_underruns = 0

    @property
    def burst_size(self) -> int:
        return max(1, int(self._ppm.burst_frames))

    @property
    def dma_underruns(self) -> int:
        return self._dma_underruns

    def open(self) -> None:
        if self._is_open:
            return
        if self._pigpio_mod is None:
            try:
                import pigpio  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "pigpio Python module not installed. On Raspberry Pi run "
                    "`scripts/setup_pi.sh` or `pip install pigpio`."
                ) from exc
            self._pigpio_mod = pigpio

        pi = self._pigpio_mod.pi(self._host, self._port)
        if not pi.connected:
            raise RuntimeError(
                f"Cannot connect to pigpiod at {self._host}:{self._port}. "
                "Start the daemon with `sudo systemctl start pigpiod` (or `sudo pigpiod`)."
            )

        self._pi = pi
        idle_level = 0 if self._ppm.positive_polarity else 1
        pi.set_mode(self._ppm.gpio, self._pigpio_mod.OUTPUT)
        pi.write(self._ppm.gpio, idle_level)
        pi.wave_tx_stop()
        pi.wave_clear()
        self._playing_wid = None
        self._queued_wid = None
        self._had_tx = False
        self._dma_underruns = 0
        self._is_open = True

    def _safe_delete(self, wid: int | None) -> None:
        if wid is None or self._pi is None:
            return
        try:
            self._pi.wave_delete(wid)
        except Exception:
            pass

    def _reap_completed_waves(self) -> None:
        """Advance playing/queued wave state based on pigpio.wave_tx_at()."""
        if self._pi is None or self._pigpio_mod is None:
            return
        no_tx = getattr(self._pigpio_mod, "NO_TX_WAVE", 9999)
        active = self._pi.wave_tx_at()

        if active == no_tx or active < 0:
            if self._had_tx and self._playing_wid is not None:
                self._dma_underruns += 1
            # DMA finished all waves cleanly; safe to delete both tracked IDs
            self._safe_delete(self._playing_wid)
            if self._queued_wid != self._playing_wid:
                self._safe_delete(self._queued_wid)
            self._playing_wid = None
            self._queued_wid = None
            return

        if self._queued_wid is not None and active == self._queued_wid:
            # The queued sync wave has seamlessly taken over; retire the old playing wave
            old_playing = self._playing_wid
            self._playing_wid = self._queued_wid
            self._queued_wid = None
            if old_playing != self._playing_wid:
                self._safe_delete(old_playing)

    def ready_for_burst(self) -> bool:
        if not self._is_open or self._pi is None or self._pigpio_mod is None:
            return False
        self._reap_completed_waves()
        return not (self._playing_wid is not None and self._queued_wid is not None)

    def send_burst(self, frames: Sequence[ChannelFrame]) -> None:
        """Pack an ordered burst of individual ChannelFrames into one DMA wave.

        Preserves the full `burst_frames` (40 ms/wave, 80 ms queued cushion) safety margin while
        giving exact 20 ms per-frame pulse resolution (e.g. `[active, neutral]` on odd counts).
        """
        if not self._is_open or self._pi is None or self._pigpio_mod is None:
            raise RuntimeError("PigpioPPMBackend must be opened before calling send_burst().")
        if not frames:
            return

        self._reap_completed_waves()
        if self._playing_wid is not None and self._queued_wid is not None:
            return

        segments = build_ppm_burst_segments([f.channels_us for f in frames], self._ppm)
        pulse_cls = self._pigpio_mod.pulse
        pulses = [
            pulse_cls(self._gpio_mask, 0, seg.duration_us)
            if seg.high
            else pulse_cls(0, self._gpio_mask, seg.duration_us)
            for seg in segments
        ]

        self._pi.wave_add_new()
        self._pi.wave_add_generic(pulses)
        wid = self._pi.wave_create()
        if wid < 0:
            raise RuntimeError(f"pigpio wave_create() failed with code {wid}")

        self._had_tx = True
        if self._playing_wid is None:
            self._pi.wave_send_using_mode(wid, self._pigpio_mod.WAVE_MODE_ONE_SHOT)
            self._playing_wid = wid
        else:
            self._pi.wave_send_using_mode(wid, self._pigpio_mod.WAVE_MODE_ONE_SHOT_SYNC)
            self._queued_wid = wid

    def send_frame(self, frame: ChannelFrame) -> None:
        if not self._is_open or self._pi is None or self._pigpio_mod is None:
            raise RuntimeError("PigpioPPMBackend must be opened before calling send_frame().")
        self.send_burst([frame] * self.burst_size)

    def flush_safe_frame(self, frame: ChannelFrame, repeats: int = 6) -> None:
        """Transmit `repeats` complete safe neutral/weapon-OFF frames and wait until sent."""
        if not self._is_open or self._pi is None or self._pigpio_mod is None:
            return

        segments = build_ppm_frame_segments(frame.channels_us, self._ppm)
        pulse_cls = self._pigpio_mod.pulse
        pulses = []
        for _ in range(max(1, repeats)):
            for seg in segments:
                if seg.high:
                    pulses.append(pulse_cls(self._gpio_mask, 0, seg.duration_us))
                else:
                    pulses.append(pulse_cls(0, self._gpio_mask, seg.duration_us))

        self._pi.wave_tx_stop()
        self._pi.wave_clear()
        self._playing_wid = None
        self._queued_wid = None
        self._pi.wave_add_new()
        self._pi.wave_add_generic(pulses)
        wid = self._pi.wave_create()
        if wid >= 0:
            self._pi.wave_send_using_mode(wid, self._pigpio_mod.WAVE_MODE_ONE_SHOT)
            # Wait for all safe frames to physically clock out into the FS-i6
            deadline = time.monotonic() + (repeats * self._ppm.frame_length_us / 1_000_000.0) + 0.05
            while time.monotonic() < deadline and self._pi.wave_tx_busy():
                time.sleep(0.005)

    def close(self) -> None:
        if not self._is_open or self._pi is None:
            return
        try:
            self._pi.wave_tx_stop()
            self._pi.wave_clear()
            idle_level = 0 if self._ppm.positive_polarity else 1
            self._pi.write(self._ppm.gpio, idle_level)
            self._pi.stop()
        finally:
            self._playing_wid = None
            self._queued_wid = None
            self._pi = None
            self._is_open = False
