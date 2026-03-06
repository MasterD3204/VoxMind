from src.adapters.event_bus.in_memory_event_bus import InMemoryEventBus
from src.core.events import (
    Event,
    EventType,
    LLMCompletedEvent,
    STTCompletedEvent,
    StateChangedEvent,
    TurnCompletedEvent,
)


def main():
    print("=" * 60)
    print("📡 Event Bus Test")
    print("=" * 60)

    bus = InMemoryEventBus()
    received_events = []

    # ── Subscribe ──
    def on_stt_complete(event: Event):
        print(f"   [Handler] STT completed: '{event.text}'")
        received_events.append(event)

    def on_llm_complete(event: Event):
        print(f"   [Handler] LLM completed: '{event.full_text[:50]}'")
        received_events.append(event)

    def on_any_event(event: Event):
        print(f"   [Global] {event.event_type.name}")

    bus.subscribe(EventType.STT_COMPLETED, on_stt_complete)
    bus.subscribe(EventType.LLM_COMPLETED, on_llm_complete)
    bus.subscribe_all(on_any_event)

    print(f"\n📡 Subscribers: {bus.subscriber_count}")

    # ── Publish events ──
    print(f"\n📤 Publishing events:")

    bus.publish(STTCompletedEvent(
        event_type=EventType.STT_COMPLETED,
        text="Xin chào",
        language="vi",
        confidence=0.95,
    ))

    bus.publish(LLMCompletedEvent(
        event_type=EventType.LLM_COMPLETED,
        full_text="Chào bạn! Tôi có thể giúp gì?",
        token_count=12,
    ))

    bus.publish(StateChangedEvent(
        event_type=EventType.STATE_CHANGED,
        old_state="THINKING",
        new_state="SPEAKING",
    ))

    bus.publish(TurnCompletedEvent(
        event_type=EventType.TURN_COMPLETED,
        turn_id=1,
        user_text="Xin chào",
        assistant_text="Chào bạn!",
        latency_ms={"stt": 340, "llm": 1200, "tts": 800},
    ))

    # ── Verify ──
    print(f"\n✅ Received {len(received_events)} targeted events")
    assert len(received_events) == 2  # STT + LLM (not state/turn)

    # ── Unsubscribe test ──
    bus.unsubscribe(EventType.STT_COMPLETED, on_stt_complete)
    bus.publish(STTCompletedEvent(
        event_type=EventType.STT_COMPLETED,
        text="After unsubscribe",
    ))
    assert len(received_events) == 2  # Should NOT increase

    print(f"   Unsubscribe works ✓")

    # ── Clear test ──
    bus.clear()
    assert bus.subscriber_count == 0
    print(f"   Clear works ✓")

    print(f"\n✅ All Event Bus tests passed!")


if __name__ == "__main__":
    main()
