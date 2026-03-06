from __future__ import annotations

from collections import defaultdict
from typing import Callable

from loguru import logger

from src.core.events import Event, EventType
from src.ports.event_bus_port import EventBusPort, EventHandler


class InMemoryEventBus(EventBusPort):
    """
    Simple in-memory event bus using callbacks.
    Synchronous publish (handlers called immediately).
    Sufficient for single-user desktop app.
    """

    def __init__(self):
        self._handlers: dict[EventType, list[EventHandler]] = defaultdict(list)
        self._global_handlers: list[EventHandler] = []  # Receive ALL events

    def publish(self, event: Event) -> None:
        """Publish event to all subscribers."""
        # Notify type-specific handlers
        for handler in self._handlers.get(event.event_type, []):
            try:
                handler(event)
            except Exception as e:
                logger.error(f"Event handler error [{event.event_type.name}]: {e}")

        # Notify global handlers (useful for logging/debugging)
        for handler in self._global_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(f"Global event handler error: {e}")

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        if handler not in self._handlers[event_type]:
            self._handlers[event_type].append(handler)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        handlers = self._handlers.get(event_type, [])
        self._handlers[event_type] = [h for h in handlers if h is not handler]

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe to ALL event types (for logging/debugging)."""
        if handler not in self._global_handlers:
            self._global_handlers.append(handler)

    def clear(self) -> None:
        self._handlers.clear()
        self._global_handlers.clear()

    @property
    def subscriber_count(self) -> int:
        total = sum(len(h) for h in self._handlers.values())
        return total + len(self._global_handlers)
