import asyncio
import time
import wave
from pathlib import Path

import numpy as np

from src.adapters.tts.xphonebert_adapter import XPhoneBERTAdapter
from src.core.config import load_config


async def main():
    config = load_config()
    adapter = XPhoneBERTAdapter()

    print("=" * 60)
    print("🔊 TTS Adapter Test (XPhoneBERT)")
    print("=" * 60)

    # ── Load ──
    print("\n📦 Loading model...")
    t0 = time.perf_counter()
    await adapter.load_model(config.tts)
    load_time = (time.perf_counter() - t0) * 1000
    print(f"   ✅ Loaded in {load_time:.0f}ms")

    # ── Test 1: Empty text ──
    print("\n🔇 Empty text test:")
    audio = await adapter.synthesize("")
    assert len(audio) == 0
    print("   ✅ Empty -> empty array")

    # ── Test 2: Short sentence ──
    text1 = "Xin chào, tôi là trợ lý AI."
    print(f"\n💬 Short sentence: '{text1}'")
    t0 = time.perf_counter()
    audio = await adapter.synthesize(text1)
    synth_time = (time.perf_counter() - t0) * 1000
    duration_sec = len(audio) / config.tts.sample_rate
    rtf = (synth_time / 1000) / duration_sec if duration_sec > 0 else 0
    print(f"   ✅ {synth_time:.0f}ms | Audio: {duration_sec:.2f}s | RTF: {rtf:.3f}")
    print(f"   Samples: {len(audio)} | Range: [{audio.min():.3f}, {audio.max():.3f}]")

    # Save to WAV
    out_path = Path("data/test_tts_output.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(config.tts.sample_rate)
        wf.writeframes(audio_int16.tobytes())
    print(f"   Saved: {out_path}")

    # ── Test 3: Longer text ──
    text2 = "Hôm nay trời đẹp quá. Chúng ta nên đi dạo công viên. Bạn nghĩ sao?"
    print(f"\n💬 Longer text: '{text2}'")
    t0 = time.perf_counter()
    audio2 = await adapter.synthesize(text2)
    synth_time2 = (time.perf_counter() - t0) * 1000
    duration2 = len(audio2) / config.tts.sample_rate
    print(f"   ✅ {synth_time2:.0f}ms | Audio: {duration2:.2f}s")

    # ── Test 4: Streaming ──
    text3 = "Đây là câu thứ nhất. Đây là câu thứ hai. Và đây là câu cuối cùng."
    print(f"\n🔄 Streaming test: '{text3}'")
    t0 = time.perf_counter()
    chunks = []
    chunk_idx = 0
    async for chunk in adapter.synthesize_stream(text3):
        chunk_idx += 1
        chunk_dur = len(chunk) / config.tts.sample_rate
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"   Chunk {chunk_idx}: {chunk_dur:.2f}s audio (ready at {elapsed:.0f}ms)")
        chunks.append(chunk)

    if chunks:
        total_audio = np.concatenate(chunks)
        total_dur = len(total_audio) / config.tts.sample_rate
        total_time = (time.perf_counter() - t0) * 1000
        print(f"   ✅ {len(chunks)} chunks | Total: {total_dur:.2f}s in {total_time:.0f}ms")

    # ── Test 5: Stop (barge-in) ──
    print("\n🛑 Stop test:")
    long_text = "Một. Hai. Ba. Bốn. Năm. Sáu. Bảy. Tám. Chín. Mười."
    stopped_count = 0
    async for chunk in adapter.synthesize_stream(long_text):
        stopped_count += 1
        if stopped_count >= 2:
            await adapter.stop()
            print(f"   ✅ Stopped after {stopped_count} chunks")
            break

    # ── Test 6: SSML (if supported) ──
    print("\n📝 SSML test:")
    ssml_text = 'Xin chào. <break time="500ms"/> Tôi là trợ lý.'
    try:
        audio_ssml = await adapter.synthesize(ssml_text)
        ssml_dur = len(audio_ssml) / config.tts.sample_rate
        print(f"   ✅ SSML OK: {ssml_dur:.2f}s audio")
    except Exception as e:
        print(f"   ⚠️ SSML failed: {e}")

    # ── Test 7: Playback ──
    try:
        import sounddevice as sd
        print("\n🔊 Playing audio...")
        sd.play(audio, samplerate=config.tts.sample_rate)
        sd.wait()
        print("   ✅ Playback done")
    except ImportError:
        print("\n⚠️ sounddevice not installed. Skipping playback.")

    # ── Cleanup ──
    await adapter.unload()
    assert not adapter.is_loaded
    print("\n🧹 Unloaded ✓")

    print(f"\n{'=' * 60}")
    print("✅ All TTS tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
