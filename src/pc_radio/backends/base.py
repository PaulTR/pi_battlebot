"""Abstract base class for radio transmitter backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pc_radio.core.types import ChannelFrame


class RadioBackend(ABC):
    """Interface implemented by hardware and mock transmitter backends."""

    @property
    def burst_size(self) -> int:
        """Number of individual ChannelFrames packed into one hardware DMA burst."""
        return 1

    @property
    def dma_underruns(self) -> int:
        """Count of detected hardware TX underruns since open()."""
        return 0

    def ready_for_burst(self) -> bool:
        """Return True if the backend can accept another burst without dropping frames."""
        return True

    @abstractmethod
    def open(self) -> None:
        """Initialize the hardware/driver output in a safe idle state."""

    @abstractmethod
    def send_frame(self, frame: ChannelFrame) -> None:
        """Transmit one ChannelFrame."""

    def send_burst(self, frames: Sequence[ChannelFrame]) -> None:
        """Transmit an ordered burst of individual ChannelFrames (exact per-frame timing)."""
        for frame in frames:
            self.send_frame(frame)

    def flush_safe_frame(self, frame: ChannelFrame, repeats: int = 6) -> None:
        """Synchronously transmit safe neutral/disarm frames before closing."""
        for _ in range(repeats):
            self.send_frame(frame)

    @abstractmethod
    def close(self) -> None:
        """Stop output cleanly and release hardware resources."""
