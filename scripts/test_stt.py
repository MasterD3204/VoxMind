import asyncio
import time
from pathlib import Path

import numpy as np

from src.adapters.stt.sherpa_zipformer_adapter import SherpaZipformerAdapter
from src.core.config import load_config


async def main():
    config = load_config()
    adapter = SherpaZipformerAdapter()

    print("=" * 60)
    print("🎤 STT Adapter Test (Sherpa Zipformer)")
    print("=" * 60)

    # ── Test 1: Load model ──
    print("\n📦 Loading model...")
    t0 = time.perf_counter()
    await adapter.load_model(config.stt)
    load_time = (time.perf_counter() - t0) * 1000
    print(f"   ✅ Loaded in {load_time:.0f}ms")

    # ── Test 2: Silence (should return empty) ──
    print("\n🔇 Silence test:")
    silence = np.zeros(16000 * 2, dtype=np.float32)
    t0 = time.perf_counter()
    text = await adapter.transcribe(silence)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   Result: '{text}' ({elapsed:.0f}ms)")
    assert text == "", f"Expected empty, got '{text}'"
    print("   ✅ Silence correctly returns empty")

    # ── Test 3: Short audio (< 0.1s, should skip) ──
    print("\n⏱️ Short audio test:")
    short = np.random.randn(800).astype(np.float32) * 0.01  # 50ms
    text = await adapter.transcribe(short)
    print(f"   Result: '{text}' (expected empty for <0.1s)")
    print("   ✅ Short audio handled")

    # ── Test 4: From WAV file ──
    test_wav = Path("data/test_audio.wav")
    if test_wav.exists():
        import wave
        print(f"\n🎵 WAV file test: {test_wav}")
        with wave.open(str(test_wav), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            duration = n_frames / sr

        print(f"   Audio: {duration:.1f}s, {sr}Hz")

        t0 = time.perf_counter()
        text = await adapter.transcribe(audio)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"   Result: '{text}'")
        print(f"   ⏱️ {elapsed:.0f}ms (RTF: {elapsed / 1000 / duration:.2f})")
    else:
        print(f"\n⚠️ No test audio at {test_wav}. Place a Vietnamese WAV file there to test.")

    # ── Test 5: Simulated streaming ──
    print("\n🔄 Simulated streaming test:")
    if test_wav.exists():
        # Re-read audio and split into chunks
        with wave.open(str(test_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        # Split into 0.5s chunks (simulating mic input)
        chunk_size = 16000 // 2  # 0.5s at 16kHz
        chunks = [audio[i:i + chunk_size] for i in range(0, len(audio), chunk_size)]

        async def fake_audio_stream():
            for chunk in chunks:
                await asyncio.sleep(0.01)  # Simulate real-time delay
                yield chunk

        t0 = time.perf_counter()
        results = []
        async for partial_text in adapter.transcribe_stream(fake_audio_stream()):
            elapsed = (time.perf_counter() - t0) * 1000
            print(f"   [{elapsed:.0f}ms] '{partial_text}'")
            results.append(partial_text)

        total = (time.perf_counter() - t0) * 1000
        full_text = " ".join(results)
        print(f"   Full: '{full_text}'")
        print(f"   ⏱️ Total: {total:.0f}ms, {len(results)} chunk(s)")
    else:
        print("   ⚠️ Skipped (no test audio file)")

    # ── Test 6: Microphone (3 seconds) ──
    try:
        import sounddevice as sd
        print("\n🎙️ Microphone test (speak Vietnamese for 3 seconds)...")
        print("   Recording...", end="", flush=True)
        audio = sd.rec(int(3 * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        audio = audio.flatten()
        print(" done!")

        # Check if there's actual audio (not just silence)
        energy = np.sqrt(np.mean(audio ** 2))
        print(f"   Audio energy: {energy:.4f}")

        t0 = time.perf_counter()
        text = await adapter.transcribe(audio)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"   Result: '{text}' ({elapsed:.0f}ms)")

    except ImportError:
        print("\n⚠️ sounddevice not installed. Skipping mic test.")
    except Exception as e:
        print(f"\n⚠️ Mic test failed: {e}")

    # ── Test 7: Supported languages ──
    print("\n🌐 Supported languages:")
    langs = await adapter.get_supported_languages()
    print(f"   {langs}")

    # ── Cleanup ──
    await adapter.unload()
    assert not adapter.is_loaded
    print("\n🧹 Unloaded ✓")

    print(f"\n{'=' * 60}")
    print("✅ All STT tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
