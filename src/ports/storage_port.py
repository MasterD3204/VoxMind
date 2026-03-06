# src/ports/storage_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from src.core.models import Session


@dataclass
class SessionMeta:
    """Metadata session (không load toàn bộ turns, chỉ info tóm tắt)."""
    session_id: str
    created_at: datetime
    updated_at: datetime
    turn_count: int
    preview: str = ""          # Vài chữ đầu của conversation


class StoragePort(ABC):
    """Interface cho lưu trữ conversation history."""

    @abstractmethod
    async def save_session(self, session: Session) -> None:
        ...

    @abstractmethod
    async def load_session(self, session_id: str) -> Session | None:
        ...

    @abstractmethod
    async def list_sessions(self) -> list[SessionMeta]:
        """Danh sách sessions (metadata only, không load turns)."""
        ...

    @abstractmethod
    async def delete_session(self, session_id: str) -> bool:
        ...
