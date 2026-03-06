# src/ports/audio_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Callable


class AudioInputPort(ABC):
    """Interface cho audio input (microphone)."""

    @abstractmethod
    async def start_recording(self) -> None:
        """Bắt đầu ghi âm từ mic."""
        ...

    @abstractmethod
    async def stop_recording(self) -> None:
        """Dừng ghi âm."""
        ...

    @abstractmethod
    def get_audio_stream(self) -> AsyncIterator[Any]:
        """Stream audio chunks từ mic."""
        ...

    @abstractmethod
    def set_callback(self, callback: Callable[[Any], None]) -> None:
        """Set callback khi có audio chunk mới."""
        ...

    @property
    @abstractmethod
    def is_recording(self) -> bool:
        ...


class AudioOutputPort(ABC):
    """Interface cho audio output (speaker)."""

    @abstractmethod
    async def play(self, audio_Any, sample_rate: int) -> None:
        """Phát audio."""
        ...

    @abstractmethod
    async def play_stream(self, audio_stream: AsyncIterator[Any], sample_rate: int) -> None:
        """Phát audio streaming (từng chunk)."""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Dừng phát ngay (cho barge-in)."""
        ...

    @property
    @abstractmethod
    def is_playing(self) -> bool:
        ...
