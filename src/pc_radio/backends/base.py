"""Abstract base class for radio transmitter backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pc_radio.core.types import ChannelFrame


class RadioBackend(ABC):
    """Interface implemented by hardware and mock transmitter backends."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the hardware/driver output in a safe idle state."""

    @abstractmethod
    def send_frame(self, frame: ChannelFrame) -> None:
        """Transmit one ChannelFrame."""

    def flush_safe_frame(self, frame: ChannelFrame, repeats: int = 6) -> None:
        """Synchronously transmit safe neutral/disarm frames before closing."""
        for _ in range(repeats):
            self.send_frame(frame)

    @abstractmethod
    def close(self) -> None:
        """Stop output cleanly and release hardware resources."""
