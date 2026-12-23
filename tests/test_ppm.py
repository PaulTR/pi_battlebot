"""Unit tests for CPPM pulse math and pigpio finite-burst DMA backend."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pc_radio.backends.pigpio_ppm import PigpioPPMBackend
from pc_radio.backends.ppm_waveform import build_ppm_burst_segments, build_ppm_frame_segments
from pc_radio.core.config import default_malenki_hv_config
from pc_radio.core.safety import SafetyController
from pc_radio.core.types import ChannelFrame, PPMConfig, SafetyState


def test_ppm_frame_total_duration_and_channel_edges() -> None:
    ppm = PPMConfig(
        gpio=18,
        channel_count=6,
        frame_length_us=22500,
        pulse_length_us=300,
        positive_polarity=True,
    )
    channels = (1200, 1800, 1000, 1500, 1500, 2000)
    segments = build_ppm_frame_segments(channels, ppm)

    # 6 channels * 2 segments + closing pulse + sync gap = 14 segments
    assert len(segments) == 14
    assert sum(seg.duration_us for seg in segments) == 22500

    # Verify rising-edge-to-rising-edge widths match every channel exactly
    rising_times: list[int] = []
    t = 0
    for seg in segments:
        if seg.high:
            rising_times.append(t)
        t += seg.duration_us
    assert len(rising_times) == 7  # 6 channels + closing marker
    measured = tuple(rising_times[i + 1] - rising_times[i] for i in range(6))
    assert measured == channels

    # Sync gap must be well above 3000 us
    assert segments[-1].high is False
    assert segments[-1].duration_us == 22500 - (sum(channels) + 300)
    assert segments[-1].duration_us >= 3000


def test_ppm_negative_polarity_inverts_levels() -> None:
    ppm = PPMConfig(channel_count=6, positive_polarity=False)
    segments = build_ppm_frame_segments((1500, 1500, 1000, 1500, 1500, 1500), ppm)
    assert segments[0].high is False  # separator pulse is LOW
    assert segments[-1].high is True  # sync idle is HIGH
    assert sum(s.duration_us for s in segments) == ppm.frame_length_us


def test_ppm_rejects_out_of_range_pulse() -> None:
    ppm = PPMConfig(channel_count=6)
    with pytest.raises(ValueError):
        build_ppm_frame_segments((900, 1500, 1000, 1500, 1500, 1500), ppm)


@dataclass
class _FakePulse:
    gpio_on: int
    gpio_off: int
    delay: int


class _FakePi:
    def __init__(self) -> None:
        self.connected = True
        self.modes: dict[int, int] = {}
        self.writes: list[tuple[int, int]] = []
        self.next_wid = 0
        self.created_waves: dict[int, list[_FakePulse]] = {}
        self.sent_waves: list[tuple[int, int]] = []
        self.deleted_waves: list[int] = []
        self.current_pulses: list[_FakePulse] = []
        self.active_wid = -1
        self.stopped = False

    def set_mode(self, gpio: int, mode: int) -> None:
        self.modes[gpio] = mode

    def write(self, gpio: int, level: int) -> None:
        self.writes.append((gpio, level))

    def wave_tx_stop(self) -> None:
        self.active_wid = -1

    def wave_clear(self) -> None:
        self.created_waves.clear()
        self.current_pulses = []

    def wave_add_new(self) -> None:
        self.current_pulses = []

    def wave_add_generic(self, pulses: list[_FakePulse]) -> None:
        self.current_pulses.extend(pulses)

    def wave_create(self) -> int:
        wid = self.next_wid
        self.next_wid += 1
        self.created_waves[wid] = list(self.current_pulses)
        return wid

    def wave_send_using_mode(self, wid: int, mode: int) -> None:
        self.sent_waves.append((wid, mode))
        self.active_wid = wid

    def wave_tx_at(self) -> int:
        return self.active_wid

    def wave_delete(self, wid: int) -> None:
        self.deleted_waves.append(wid)
        self.created_waves.pop(wid, None)

    def stop(self) -> None:
        self.stopped = True


class _FakePigpioModule:
    OUTPUT = 1
    WAVE_MODE_ONE_SHOT = 0
    WAVE_MODE_ONE_SHOT_SYNC = 2
    NO_TX_WAVE = 9999
    pulse = _FakePulse

    def __init__(self) -> None:
        self.pi_instance = _FakePi()

    def pi(self, _host: str, _port: int) -> _FakePi:
        return self.pi_instance


def test_pigpio_backend_single_queued_finite_burst_and_safe_recycling() -> None:
    fake_mod = _FakePigpioModule()
    ppm = PPMConfig(gpio=18, channel_count=6, burst_frames=2, positive_polarity=False)
    backend = PigpioPPMBackend(ppm, pigpio_module=fake_mod)
    backend.open()

    pi = fake_mod.pi_instance
    pi.active_wid = _FakePigpioModule.NO_TX_WAVE
    assert pi.modes[18] == _FakePigpioModule.OUTPUT
    assert pi.writes[-1] == (18, 1)  # idle HIGH for negative polarity

    frame = ChannelFrame(
        channels_us=(1500, 1500, 1000, 1500, 1500, 1500),
        timestamp_s=1.0,
        safety_state=SafetyState.DISARMED,
        weapon_armed=False,
        seq=1,
    )

    # 1st send starts playing immediately via ONE_SHOT
    backend.send_frame(frame)
    assert pi.sent_waves == [(0, _FakePigpioModule.WAVE_MODE_ONE_SHOT)]
    assert len(pi.created_waves[0]) == 28

    # Simulate wave 0 still playing: 2nd send queues wave 1 via ONE_SHOT_SYNC
    pi.active_wid = 0
    backend.send_frame(frame)
    assert pi.sent_waves[-1] == (1, _FakePigpioModule.WAVE_MODE_ONE_SHOT_SYNC)

    # Simulate wave 0 STILL playing while wave 1 is already queued: 3rd send MUST NOT stack!
    pi.active_wid = 0
    backend.send_frame(frame)
    assert len(pi.sent_waves) == 2

    # Simulate seamless DMA transition to wave 1: wave 0 is safely deleted, wave 2 is queued
    pi.active_wid = 1
    backend.send_frame(frame)
    assert pi.deleted_waves == [0]
    assert pi.sent_waves[-1] == (2, _FakePigpioModule.WAVE_MODE_ONE_SHOT_SYNC)

    backend.close()
    assert pi.stopped is True
    assert pi.writes[-1] == (18, 1)


def test_ppm_burst_packs_distinct_frames_for_exact_20ms_pulse_resolution() -> None:
    """An odd 3-frame pulse with burst_frames=2 packs [active, active] then [active, neutral] -> 0 jitter."""
    cfg = default_malenki_hv_config()
    safety = SafetyController(cfg)
    safety.enable_drive_deadman(False)
    safety.arm_drive()
    safety.start_pulse(throttle=0.0, steering=0.85, n_frames=3)

    t = 10.0
    burst1 = [safety.step(t + i * 0.02) for i in range(2)]
    burst2 = [safety.step(t + (i + 2) * 0.02) for i in range(2)]

    # Frames 1, 2, 3 active (CH1 != 1500), Frame 4 snaps immediately to neutral (1500)!
    assert burst1[0].channels_us[0] > 1800
    assert burst1[1].channels_us[0] > 1800
    assert burst2[0].channels_us[0] > 1800
    assert burst2[1].channels_us[0] == 1500
    assert safety.pulse_active is False

    # Verify packed 2-frame DMA waveform encodes BOTH distinct frames cleanly (40,000 us total)
    segs = build_ppm_burst_segments([f.channels_us for f in burst2], cfg.ppm)
    assert len(segs) == 28  # 14 segments per 6-ch frame * 2 frames
    assert sum(s.duration_us for s in segs) == 2 * cfg.ppm.frame_length_us

    fake_mod = _FakePigpioModule()
    backend = PigpioPPMBackend(cfg.ppm, pigpio_module=fake_mod)
    backend.open()
    pi = fake_mod.pi_instance
    pi.active_wid = _FakePigpioModule.NO_TX_WAVE

    assert backend.ready_for_burst() is True
    backend.send_burst(burst1)
    assert backend.ready_for_burst() is True  # 1 playing, 0 queued
    pi.active_wid = 0
    backend.send_burst(burst2)
    pi.active_wid = 0  # simulate wave 0 still playing while wave 1 is queued via ONE_SHOT_SYNC
    assert backend.ready_for_burst() is False  # 1 playing + 1 queued -> loop waits cleanly (no dropped frames!)
    pi.active_wid = 1
    assert backend.ready_for_burst() is True  # wave 0 finished -> slot free
    assert backend.dma_underruns == 0
    backend.close()
