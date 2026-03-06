# src/core/models.py
# ═══════════════════════════════════════════════════════════════
# 📚 Domain Models: đại diện khái niệm business, KHÔNG phụ thuộc framework.
#    Pydantic cho CONFIG (validation mạnh) | dataclass cho DOMAIN (nhẹ, nhanh)
# ═══════════════════════════════════════════════════════════════

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any
from uuid import uuid4


class Role(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class InputMode(Enum):
    VOICE = "voice"
    TEXT = "text"


class ConversationMode(Enum):
    VOICE_TO_VOICE = auto()
    TEXT_TO_TEXT = auto()


@dataclass
class Message:
    """Một tin nhắn. Mutable vì streaming cần append text dần."""
    role: Role
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    input_mode: InputMode = InputMode.TEXT
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "input_mode": self.input_mode.value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Message:
        return cls(
            role=Role(data["role"]),
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            input_mode=InputMode(data.get("input_mode", "text")),
            metadata=data.get("metadata", {}),
        )


@dataclass
class TurnLatency:
    """
    Latency 1 lượt hội thoại.
    📚 @property: giá trị tính từ fields khác, không lưu riêng.
    """
    vad_ms: float = 0.0
    stt_ms: float = 0.0
    rag_ms: float = 0.0
    llm_first_token_ms: float = 0.0
    llm_total_ms: float = 0.0
    tts_first_audio_ms: float = 0.0
    tts_total_ms: float = 0.0
    e2e_ms: float = 0.0

    @property
    def total_processing_ms(self) -> float:
        return self.stt_ms + self.rag_ms + self.llm_total_ms + self.tts_total_ms

    def to_dict(self) -> dict:
        return {
            "vad_ms": round(self.vad_ms, 2),
            "stt_ms": round(self.stt_ms, 2),
            "rag_ms": round(self.rag_ms, 2),
            "llm_first_token_ms": round(self.llm_first_token_ms, 2),
            "llm_total_ms": round(self.llm_total_ms, 2),
            "tts_first_audio_ms": round(self.tts_first_audio_ms, 2),
            "tts_total_ms": round(self.tts_total_ms, 2),
            "e2e_ms": round(self.e2e_ms, 2),
            "total_processing_ms": round(self.total_processing_ms, 2),
        }

    @classmethod
    def from_dict(cls, data: dict) -> TurnLatency:
        return cls(
            vad_ms=data.get("vad_ms", 0.0),
            stt_ms=data.get("stt_ms", 0.0),
            rag_ms=data.get("rag_ms", 0.0),
            llm_first_token_ms=data.get("llm_first_token_ms", 0.0),
            llm_total_ms=data.get("llm_total_ms", 0.0),
            tts_first_audio_ms=data.get("tts_first_audio_ms", 0.0),
            tts_total_ms=data.get("tts_total_ms", 0.0),
            e2e_ms=data.get("e2e_ms", 0.0),
        )


@dataclass
class Turn:
    """Một lượt hội thoại = user message + assistant response + latency."""
    turn_id: str = field(default_factory=lambda: str(uuid4()))
    user_message: Message | None = None
    assistant_message: Message | None = None
    latency: TurnLatency = field(default_factory=TurnLatency)
    rag_context: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "user_message": self.user_message.to_dict() if self.user_message else None,
            "assistant_message": self.assistant_message.to_dict() if self.assistant_message else None,
            "latency": self.latency.to_dict(),
            "rag_context": self.rag_context,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Turn:
        return cls(
            turn_id=data["turn_id"],
            user_message=Message.from_dict(data["user_message"]) if data.get("user_message") else None,
            assistant_message=Message.from_dict(data["assistant_message"]) if data.get("assistant_message") else None,
            latency=TurnLatency.from_dict(data.get("latency", {})),
            rag_context=data.get("rag_context", []),
            created_at=datetime.fromisoformat(data["created_at"]),
        )


@dataclass
class Session:
    """Một phiên chat = metadata + danh sách turns."""
    session_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    turns: list[Turn] = field(default_factory=list)
    config_snapshot: dict = field(default_factory=dict)

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def add_turn(self, turn: Turn) -> None:
        self.turns.append(turn)
        self.updated_at = datetime.now()

    def get_message_history(self) -> list[Message]:
        """Flat list messages để feed vào LLM."""
        messages = []
        for turn in self.turns:
            if turn.user_message:
                messages.append(turn.user_message)
            if turn.assistant_message:
                messages.append(turn.assistant_message)
        return messages

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "turns": [t.to_dict() for t in self.turns],
            "config_snapshot": self.config_snapshot,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Session:
        return cls(
            session_id=data["session_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            turns=[Turn.from_dict(t) for t in data.get("turns", [])],
            config_snapshot=data.get("config_snapshot", {}),
        )
