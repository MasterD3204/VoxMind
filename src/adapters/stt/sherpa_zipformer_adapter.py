from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
from loguru import logger

from src.core.config import STTConfig
from src.core.exceptions import ModelNotLoadedError, STTError
from src.ports.stt_port import STTPort


def _load_model_quiet(func):
    """Suppress C++ warnings from sherpa-onnx during model loading."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        result = func()
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)
    return result


class SherpaZipformerAdapter(STTPort):
    """
    STT adapter using sherpa-onnx Zipformer (offline transducer).
    Non-streaming model -> stream is simulated by chunked transcription.
    """

    def __init__(self):
        self._recognizer = None
        self._config: STTConfig | None = None
        self._loaded = False

    async def load_model(self, config: Any) -> None:
        if not isinstance(config, STTConfig):
            config = STTConfig(**config) if isinstance(config, dict) else config

        self._config = config
        model_dir = Path(config.model_dir)

        # Validate all model files exist
        required_files = {
            "encoder": model_dir / config.encoder,
            "decoder": model_dir / config.decoder,
            "joiner": model_dir / config.joiner,
            "tokens": model_dir / config.tokens,
        }

        for name, path in required_files.items():
            if not path.exists():
                raise STTError(f"STT model file not found: {name} -> {path}")

        logger.info(f"Loading STT: Zipformer from {model_dir} (provider={config.provider})")

        try:
            import sherpa_onnx

            # Load in thread to not block event loop, suppress C++ warnings
            def _load():
                return _load_model_quiet(lambda: sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(required_files["encoder"]),
                    decoder=str(required_files["decoder"]),
                    joiner=str(required_files["joiner"]),
                    tokens=str(required_files["tokens"]),
                    num_threads=config.num_threads,
                    sample_rate=config.sample_rate,
                    feature_dim=config.feature_dim,
                    decoding_method=config.decoding_method,
                    provider=config.provider,
                ))

            self._recognizer = await asyncio.to_thread(_load)
            self._loaded = True
            logger.info("STT loaded: Zipformer ✓")

        except ImportError:
            raise STTError("sherpa-onnx not installed. Run: pip install sherpa-onnx")
        except Exception as e:
            raise STTError(f"Failed to load STT: {e}")

    async def transcribe(self, audio_data: Any) -> str:
        """
        Transcribe audio array -> text.
        Input: numpy float32 array, 16kHz mono, range [-1, 1] or int16.
        """
        self._ensure_loaded()

        if not isinstance(audio_data, np.ndarray):
            raise STTError("audio_data must be numpy.ndarray")

        audio = self._preprocess_audio(audio_data)

        # Skip if audio too short (< 0.1s) or silent
        if len(audio) < self._config.sample_rate * 0.1:
            return ""

        if np.max(np.abs(audio)) < 0.001:
            return ""

        try:
            import sherpa_onnx

            def _transcribe():
                stream = self._recognizer.create_stream()
                stream.accept_waveform(self._config.sample_rate, audio.tolist())
                self._recognizer.decode_stream(stream)
                return stream.result.text.strip()

            text = await asyncio.to_thread(_transcribe)

            logger.debug(f"STT result: '{text}'")
            return text

        except Exception as e:
            raise STTError(f"Transcription failed: {e}")

    async def transcribe_stream(self, audio_stream: AsyncIterator) -> AsyncIterator[str]:
        """
        Simulated streaming: accumulate audio chunks, transcribe periodically.
        Zipformer is offline-only, so we buffer and transcribe in batches.
        """
        self._ensure_loaded()

        buffer = []
        buffer_samples = 0
        # Transcribe every ~2 seconds of audio
        chunk_threshold = self._config.sample_rate * 2

        async for chunk in audio_stream:
            if not isinstance(chunk, np.ndarray):
                continue

            buffer.append(chunk)
            buffer_samples += len(chunk)

            if buffer_samples >= chunk_threshold:
                combined = np.concatenate(buffer)
                text = await self.transcribe(combined)
                if text:
                    yield text
                buffer.clear()
                buffer_samples = 0

        # Flush remaining audio
        if buffer:
            combined = np.concatenate(buffer)
            text = await self.transcribe(combined)
            if text:
                yield text

    async def get_supported_languages(self) -> list[str]:
        # Zipformer model is language-specific (trained on Vietnamese)
        return ["vi"]

    async def unload(self) -> None:
        if self._recognizer is not None:
            del self._recognizer
            self._recognizer = None
        self._loaded = False
        logger.info("STT unloaded")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ─── Private helpers ───

    def _ensure_loaded(self) -> None:
        if not self._loaded or self._recognizer is None:
            raise ModelNotLoadedError("STT not loaded. Call load_model() first.")

    @staticmethod
    def _preprocess_audio(audio: np.ndarray) -> np.ndarray:
        """Normalize: mono, float32, [-1, 1]."""
        # Stereo -> mono
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        # int16 -> float32
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        return np.clip(audio, -1.0, 1.0)