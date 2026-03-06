# src/ports/llm_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator


@dataclass
class ModelInfo:
    """Thông tin model (để hiển thị UI, logging)."""
    name: str = ""
    parameters: str = ""       # "8B", "70B"
    quantization: str = ""     # "Q4_K_M", "FP16"
    context_length: int = 0
    vram_usage_mb: float = 0.0


class LLMPort(ABC):
    """Interface cho Language Model service."""

    @abstractmethod
    async def load_model(self, config: Any) -> None:
        ...

    @abstractmethod
    async def generate(self, prompt: str, history: list[dict] | None = None) -> str:
        """Generate full response (non-streaming)."""
        ...

    @abstractmethod
    async def generate_stream(
        self, prompt: str, history: list[dict] | None = None
    ) -> AsyncIterator[str]:
        """
        Streaming generation - yield từng token/chunk.
        📚 Tại sao streaming quan trọng?
           Non-streaming: đợi 5s mới thấy response -> UX tệ
           Streaming: thấy từng chữ hiện ra ngay -> UX tốt hơn nhiều
           Đặc biệt quan trọng khi nối với TTS (stream sentence -> TTS ngay)
        """
        ...

    @abstractmethod
    async def get_model_info(self) -> ModelInfo:
        ...

    @abstractmethod
    async def unload(self) -> None:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...
