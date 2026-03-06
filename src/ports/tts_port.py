# src/ports/tts_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator


class TTSPort(ABC):
    """Interface cho Text-to-Speech service."""

    @abstractmethod
    async def load_model(self, config: Any) -> None:
        ...

    @abstractmethod
    async def synthesize(self, text: str) -> Any:
        """Synthesize text -> audio array (numpy.ndarray)."""
        ...

    @abstractmethod
    async def synthesize_stream(self, text: str) -> AsyncIterator[Any]:
        """
        Streaming synthesis - yield audio chunks.
        📚 Quan trọng cho low latency:
           Thay vì đợi TTS xong toàn bộ câu mới phát,
           yield từng chunk audio -> phát ngay khi có.
        """
        ...

    @abstractmethod
    async def stop(self) -> None:
        """
        Dừng synthesis ngay lập tức.
        📚 Critical cho barge-in: user nói xen -> phải dừng TTS NGAY.
        """
        ...

    @abstractmethod
    async def unload(self) -> None:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...
