# scripts/test_llm.py
# ═══════════════════════════════════════════════════════════════
# 📚 Script test riêng lẻ: chạy adapter ĐỘC LẬP, không cần app.
# Mục đích: validate model load OK, generate OK, trước khi nối pipeline.
#
# Chạy: python -m scripts.test_llm
# ═══════════════════════════════════════════════════════════════

import asyncio
import time

from src.adapters.llm.llamacpp_adapter import LlamaCppAdapter
from src.core.config import load_config


async def main():
    config = load_config()

    print("=" * 60)
    print("🧠 LLM Adapter Test")
    print("=" * 60)

    adapter = LlamaCppAdapter()

    # ── Test 1: Load model ──
    print("\n📦 Loading model...")
    t0 = time.perf_counter()
    await adapter.load_model(config.llm)
    load_time = (time.perf_counter() - t0) * 1000
    print(f"   ✅ Loaded in {load_time:.0f}ms")

    # ── Test 2: Model info ──
    info = await adapter.get_model_info()
    print(f"   Model: {info.name}")
    print(f"   Context: {info.context_length}")

    # ── Test 3: Non-streaming generate ──
    print("\n💬 Test non-streaming:")
    prompt = "Xin chào, bạn là ai?"
    print(f"   User: {prompt}")

    t0 = time.perf_counter()
    response = await adapter.generate(prompt)
    gen_time = (time.perf_counter() - t0) * 1000
    print(f"   Bot: {response}")
    print(f"   ⏱️ {gen_time:.0f}ms")

    # ── Test 4: Streaming generate ──
    print("\n💬 Test streaming:")
    prompt2 = "Kể cho tôi 1 câu chuyện ngắn."
    print(f"   User: {prompt2}")
    print("   Bot: ", end="", flush=True)

    t0 = time.perf_counter()
    first_token_time = None
    token_count = 0

    async for token in adapter.generate_stream(prompt2):
        if first_token_time is None:
            first_token_time = (time.perf_counter() - t0) * 1000
        print(token, end="", flush=True)
        token_count += 1

    total_time = (time.perf_counter() - t0) * 1000
    print(f"\n   ⏱️ First token: {first_token_time:.0f}ms | Total: {total_time:.0f}ms | Tokens: {token_count}")

    # ── Test 5: With history ──
    print("\n💬 Test with history:")
    history = [
        {"role": "user", "content": "Tên tôi là Dũng"},
        {"role": "assistant", "content": "Chào Dũng! Rất vui được gặp bạn."},
    ]
    prompt3 = "Tên tôi là gì?"
    print(f"   User: {prompt3}")

    response3 = await adapter.generate(prompt3, history=history)
    print(f"   Bot: {response3}")

    # ── Cleanup ──
    await adapter.unload()
    print(f"\n{'=' * 60}")
    print("✅ All LLM tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
