# src/ports/stt_port.py
# ═══════════════════════════════════════════════════════════════
# 📚 Port (Hexagonal Architecture):
#    Port = interface/contract mà adapter phải implement.
#    Business logic chỉ biết Port, KHÔNG biết implementation cụ thể.
#    -> Swap Whisper sang Vosk chỉ cần viết adapter mới, không sửa logic.
#
# 📚 ABC (Abstract Base Class):
#    Class có @abstractmethod KHÔNG THỂ tạo instance trực tiếp.
#    Bắt buộc subclass phải implement tất cả abstract methods.
#    Nếu quên implement -> Python raise TypeError ngay khi tạo instance.
#
# 📚 AsyncIterator: cho phép `async for chunk in stream:`
#    Dùng cho streaming - nhận data từng phần thay vì đợi hết.
# ═══════════════════════════════════════════════════════════════

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator


class STTPort(ABC):
    """Interface cho Speech-to-Text service."""

    @abstractmethod
    async def load_model(self, config: Any) -> None:
        """Load model vào memory/GPU."""
        ...

    @abstractmethod
    async def transcribe(self, audio_Any) -> str:
        """
        Transcribe audio array -> text.
        audio_numpy.ndarray (PCM 16kHz mono)
        """
        ...

    @abstractmethod
    def transcribe_stream(self, audio_stream: AsyncIterator) -> AsyncIterator[str]:
        """Streaming transcription - nhận audio chunks, yield text dần."""
        ...

    @abstractmethod
    async def get_supported_languages(self) -> list[str]:
        """Danh sách ngôn ngữ hỗ trợ."""
        ...

    @abstractmethod
    async def unload(self) -> None:
        """Giải phóng model khỏi memory/GPU."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Model đã load chưa."""
        ...
