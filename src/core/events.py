from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from time import time
from typing import Any


class EventType(Enum):
    APP_STARTED = auto()
    APP_SHUTDOWN = auto()

    STT_STARTED = auto()
    STT_COMPLETED = auto()
    STT_ERROR = auto()

    LLM_STARTED = auto()
    LLM_TOKEN_GENERATED = auto()
    LLM_COMPLETED = auto()
    LLM_ERROR = auto()

    TTS_STARTED = auto()
    TTS_CHUNK_READY = auto()
    TTS_COMPLETED = auto()
    TTS_INTERRUPTED = auto()
    TTS_ERROR = auto()

    AUDIO_INPUT_STARTED = auto()
    AUDIO_INPUT_STOPPED = auto()
    VAD_SPEECH_DETECTED = auto()
    VAD_SILENCE_DETECTED = auto()

    TURN_STARTED = auto()
    TURN_COMPLETED = auto()

    STATE_CHANGED = auto()
    BARGE_IN_TRIGGERED = auto()
    MODE_SWITCHED = auto()


@dataclass(frozen=True)
class Event:
    """Base event. field(default_factory=time) gọi time() mỗi lần tạo instance."""
    event_type: EventType
    timestamp: float = field(default_factory=time)


@dataclass(frozen=True)
class STTCompletedEvent(Event):
    text: str = ""
    language: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class LLMTokenEvent(Event):
    token: str = ""
    is_final: bool = False


@dataclass(frozen=True)
class LLMCompletedEvent(Event):
    full_text: str = ""
    token_count: int = 0


@dataclass(frozen=True)
class TTSChunkReadyEvent(Event):
    audio_data: Any = None
    sample_rate: int = 22050


@dataclass(frozen=True)
class StateChangedEvent(Event):
    old_state: str = ""
    new_state: str = ""


@dataclass(frozen=True)
class BargeInEvent(Event):
    interrupted_text: str = ""


@dataclass(frozen=True)
class TurnCompletedEvent(Event):
    turn_id: int = 0
    user_text: str = ""
    assistant_text: str = ""
    latency_ms: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ModeSwitchedEvent(Event):
    new_mode: str = ""


@dataclass(frozen=True)
class ErrorEvent(Event):
    source: str = ""
    error_message: str = ""
    error_type: str = ""
