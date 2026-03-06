# src/ports/event_bus_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from src.core.events import Event, EventType

# 📚 Type alias: handler nhận Event, không trả gì
EventHandler = Callable[[Event], None]


class EventBusPort(ABC):
    """
    Interface cho Event Bus.
    📚 Pub/Sub pattern: publisher không biết subscriber là ai.
       Giảm coupling giữa các module.
    """

    @abstractmethod
    def publish(self, event: Event) -> None:
        """Phát event đến tất cả subscribers."""
        ...

    @abstractmethod
    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Đăng ký nhận event loại event_type."""
        ...

    @abstractmethod
    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Hủy đăng ký."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Xóa tất cả subscriptions."""
        ...
