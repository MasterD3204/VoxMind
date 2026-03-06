# src/core/state_machine.py
# ═══════════════════════════════════════════════════════════════
# 📚 State Machine (Finite State Machine - FSM):
#    Hệ thống chỉ ở 1 trạng thái tại 1 thời điểm.
#    Chỉ chuyển trạng thái theo các transition hợp lệ đã định nghĩa.
#    -> Tránh bug "trạng thái không hợp lệ" (ví dụ: TTS phát khi chưa STT)
#
# 📚 Tại sao cần State Machine?
#    Không có FSM: dùng if/else lồng nhau -> spaghetti code, khó debug
#    Có FSM: mọi transition rõ ràng, invalid transition -> raise error
# ═══════════════════════════════════════════════════════════════

from __future__ import annotations

from enum import Enum, auto
from typing import Callable

from src.core.exceptions import PipelineError


class ConversationState(Enum):
    IDLE = auto()
    LISTENING = auto()
    TRANSCRIBING = auto()
    THINKING = auto()
    SPEAKING = auto()
    ERROR = auto()


VALID_TRANSITIONS: dict[ConversationState, set[ConversationState]] = {
    ConversationState.IDLE: {
        ConversationState.LISTENING,
        ConversationState.THINKING,
        ConversationState.ERROR,
    },
    ConversationState.LISTENING: {
        ConversationState.TRANSCRIBING,
        ConversationState.IDLE,
        ConversationState.ERROR,
    },
    ConversationState.TRANSCRIBING: {
        ConversationState.THINKING,
        ConversationState.IDLE,
        ConversationState.ERROR,
    },
    ConversationState.THINKING: {
        ConversationState.SPEAKING,
        ConversationState.IDLE,
        ConversationState.ERROR,
    },
    ConversationState.SPEAKING: {
        ConversationState.IDLE,
        ConversationState.LISTENING,   # Barge-in: user nói xen -> quay lại LISTENING
        ConversationState.ERROR,
    },
    ConversationState.ERROR: {
        ConversationState.IDLE,        # Recovery: từ ERROR luôn quay về IDLE
    },
}


# Type alias cho callback
# 📚 Callable[[old_state, new_state], None]: hàm nhận 2 tham số state, không trả gì
StateChangeCallback = Callable[[ConversationState, ConversationState], None]


class ConversationStateMachine:
    """
    Quản lý trạng thái conversation.

    📚 Observer pattern qua _listeners:
       Khi state thay đổi, tất cả listeners được gọi.
       UI, logger, latency tracker... đều có thể subscribe.

    Usage:
        sm = ConversationStateMachine()
        sm.on_state_change(lambda old, new: print(f"{old} -> {new}"))
        sm.transition_to(ConversationState.LISTENING)
    """

    def __init__(self):
        self._state: ConversationState = ConversationState.IDLE
        self._listeners: list[StateChangeCallback] = []
        self._history: list[tuple[ConversationState, ConversationState]] = []
        # ↑ Lưu lịch sử transitions để debug

    @property
    def state(self) -> ConversationState:
        """Trạng thái hiện tại (read-only từ bên ngoài)."""
        return self._state

    @property
    def is_idle(self) -> bool:
        return self._state == ConversationState.IDLE

    @property
    def is_speaking(self) -> bool:
        return self._state == ConversationState.SPEAKING

    @property
    def is_processing(self) -> bool:
        """Đang xử lý (không phải IDLE hoặc ERROR)."""
        return self._state not in (ConversationState.IDLE, ConversationState.ERROR)

    def transition_to(self, new_state: ConversationState) -> None:
        """
        Chuyển sang trạng thái mới.

        📚 Guard clause pattern:
           Kiểm tra điều kiện TRƯỚC, return/raise sớm nếu không hợp lệ.
           Thay vì if valid: ... else: raise -> if invalid: raise ... (tiếp tục)
           Code chính không bị lồng sâu, dễ đọc hơn.
        """
        old_state = self._state

        # Guard: same state -> skip
        if new_state == old_state:
            return

        # Guard: invalid transition -> raise
        valid_targets = VALID_TRANSITIONS.get(old_state, set())
        if new_state not in valid_targets:
            raise PipelineError(
                f"Invalid state transition: {old_state.name} -> {new_state.name}. "
                f"Valid targets: {[s.name for s in valid_targets]}",
                details={"old_state": old_state.name, "new_state": new_state.name},
            )

        # Thực hiện transition
        self._state = new_state
        self._history.append((old_state, new_state))

        # Notify listeners
        for listener in self._listeners:
            try:
                listener(old_state, new_state)
            except Exception:
                # Listener lỗi không được crash state machine
                # 📚 Defensive programming: component quan trọng phải tự bảo vệ
                pass

    def on_state_change(self, callback: StateChangeCallback) -> None:
        """Đăng ký listener khi state thay đổi."""
        self._listeners.append(callback)

    def remove_listener(self, callback: StateChangeCallback) -> None:
        """Gỡ listener."""
        self._listeners = [cb for cb in self._listeners if cb is not callback]

    def reset(self) -> None:
        """Reset về IDLE (dùng khi recovery từ error)."""
        self._state = ConversationState.IDLE

    def get_transition_history(self) -> list[tuple[str, str]]:
        """Trả về lịch sử transitions (để debug)."""
        return [(old.name, new.name) for old, new in self._history]

    def can_transition_to(self, target: ConversationState) -> bool:
        """Kiểm tra có thể chuyển sang target không (không raise)."""
        return target in VALID_TRANSITIONS.get(self._state, set())