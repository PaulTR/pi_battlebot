"""Pure-Python CPPM waveform pulse builder (platform-independent & unit-testable)."""

from __future__ import annotations

from dataclasses import dataclass

from pc_radio.core.types import HARD_MAX_US, HARD_MIN_US, PPMConfig


@dataclass(frozen=True)
class PulseSegment:
    """One digital level interval in a CPPM waveform."""

    high: bool
    duration_us: int


def build_ppm_frame_segments(
    channels_us: tuple[int, ...] | list[int],
    ppm: PPMConfig,
) -> list[PulseSegment]:
    """Build exact microsecond pulse segments for one CPPM frame.

    For positive_polarity=True (FlySky FS-i6 default):
      - Separator pulse is HIGH for `pulse_length_us` (300 us)
      - Channel gap is LOW for `(channel_us - pulse_length_us)`
      - Closing separator pulse is HIGH for `pulse_length_us`
      - Sync gap is LOW for the remainder of `frame_length_us` (22,500 us)

    Rising-edge to rising-edge duration for channel i equals `channels_us[i]` exactly,
    and total duration of all segments equals `ppm.frame_length_us` exactly.
    """
    if len(channels_us) != ppm.channel_count:
        raise ValueError(
            f"Expected {ppm.channel_count} channels, got {len(channels_us)}"
        )

    pulse_level = ppm.positive_polarity
    idle_level = not ppm.positive_polarity
    pulse_us = ppm.pulse_length_us

    segments: list[PulseSegment] = []
    elapsed = 0

    for ch_idx, raw_us in enumerate(channels_us, start=1):
        ch_us = int(raw_us)
        if not (HARD_MIN_US <= ch_us <= HARD_MAX_US):
            raise ValueError(
                f"Channel {ch_idx} width {ch_us} us outside [{HARD_MIN_US}, {HARD_MAX_US}]"
            )
        gap_us = ch_us - pulse_us
        if gap_us <= 0:
            raise ValueError(
                f"Channel {ch_idx} width {ch_us} us must exceed pulse_length_us ({pulse_us} us)"
            )
        segments.append(PulseSegment(high=pulse_level, duration_us=pulse_us))
        segments.append(PulseSegment(high=idle_level, duration_us=gap_us))
        elapsed += ch_us

    # Closing marker pulse for the final channel
    segments.append(PulseSegment(high=pulse_level, duration_us=pulse_us))
    elapsed += pulse_us

    sync_us = ppm.frame_length_us - elapsed
    if sync_us < 3000:
        raise ValueError(
            f"Sync gap {sync_us} us is below 3000 us minimum (frame_length_us={ppm.frame_length_us})"
        )
    segments.append(PulseSegment(high=idle_level, duration_us=sync_us))
    return segments


def build_ppm_burst_segments(
    frames_channels_us: list[tuple[int, ...] | list[int]] | tuple[tuple[int, ...], ...],
    ppm: PPMConfig,
) -> list[PulseSegment]:
    """Concatenate exact CPPM segments for an ordered burst of individually stepped frames."""
    if not frames_channels_us:
        raise ValueError("frames_channels_us must contain at least one frame")
    segments: list[PulseSegment] = []
    for channels_us in frames_channels_us:
        segments.extend(build_ppm_frame_segments(channels_us, ppm))
    return segments
