import asyncio
from datetime import datetime

from src.adapters.storage.json_file_adapter import JsonFileAdapter
from src.core.models import InputMode, Message, Role, Session, Turn, TurnLatency


async def main():
    print("=" * 60)
    print("💾 Storage Adapter Test")
    print("=" * 60)

    adapter = JsonFileAdapter(data_dir="data/history")

    # Create a test session
    session = Session()
    session.config_snapshot = {"llm": "test-model", "stt": "whisper-large"}

    # Add turns
    for i in range(3):
        turn = Turn()
        turn.user_message = Message(
            role=Role.USER,
            content=f"Câu hỏi số {i + 1}: Đây là test message.",
            input_mode=InputMode.TEXT,
        )
        turn.assistant_message = Message(
            role=Role.ASSISTANT,
            content=f"Đây là câu trả lời số {i + 1}.",
        )
        turn.latency = TurnLatency(
            stt_ms=100 + i * 50,
            llm_first_token_ms=80 + i * 10,
            llm_total_ms=500 + i * 100,
            tts_total_ms=200 + i * 30,
            e2e_ms=800 + i * 180,
        )
        session.add_turn(turn)

    # ── Test save ──
    print(f"\n📝 Saving session: {session.session_id[:8]}...")
    await adapter.save_session(session)
    print(f"   ✅ Saved ({session.turn_count} turns)")

    # ── Test load ──
    print(f"\n📂 Loading session...")
    loaded = await adapter.load_session(session.session_id)
    assert loaded is not None
    assert loaded.session_id == session.session_id
    assert loaded.turn_count == 3
    assert loaded.turns[0].user_message.content == "Câu hỏi số 1: Đây là test message."
    assert loaded.turns[2].latency.llm_total_ms == 700.0
    print(f"   ✅ Loaded OK (turns={loaded.turn_count})")

    # ── Test list ──
    print(f"\n📋 Listing sessions...")
    sessions = await adapter.list_sessions()
    print(f"   Found {len(sessions)} session(s)")
    for meta in sessions[:5]:
        print(f"   - {meta.session_id[:8]}... | {meta.turn_count} turns | '{meta.preview[:40]}'")

    # ── Test message history ──
    print(f"\n📜 Message history:")
    history = loaded.get_message_history()
    for msg in history:
        print(f"   [{msg.role.value}] {msg.content[:50]}")

    # ── Test delete ──
    print(f"\n🗑️ Deleting session...")
    deleted = await adapter.delete_session(session.session_id)
    assert deleted is True
    verify = await adapter.load_session(session.session_id)
    assert verify is None
    print(f"   ✅ Deleted OK")

    print(f"\n✅ All Storage tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
