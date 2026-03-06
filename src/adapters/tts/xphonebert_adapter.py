from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
from loguru import logger

from src.core.config import TTSConfig
from src.core.exceptions import ModelNotLoadedError, TTSError
from src.ports.tts_port import TTSPort


class XPhoneBERTAdapter(TTSPort):
    """
    TTS adapter wrapping MISA XPhoneBert class directly.

    Uses XPhoneBert from model_xphonebert.py which handles:
      text -> segment_words -> text_to_phonemes -> VITS infer
      -> silence trim -> time stretch -> encode

    This adapter calls XPhoneBert.process() which returns audio bytes,
    then converts PCM bytes -> numpy float32 for the pipeline.
    """

    def __init__(self):
        self._config: TTSConfig | None = None
        self._engine = None          # XPhoneBert instance
        self._loaded = False
        self._stopped = False

    async def load_model(self, config: Any) -> None:
        if not isinstance(config, TTSConfig):
            config = TTSConfig(**config) if isinstance(config, dict) else config

        self._config = config

        logger.info(
            f"Loading TTS: XPhoneBERT (speaker={config.speaker}, "
            f"lang={config.language})"
        )

        try:
            # Add MISA.TTS to sys.path so imports inside XPhoneBert work
            model_module_dir = config.model_module_dir
            if model_module_dir not in sys.path:
                sys.path.insert(0, model_module_dir)

            from tts_services.core.models.model_xphonebert import XPhoneBert
            from tts_services.core.models.utils.enums import Language

            lang = Language.VI if config.language == "vi" else Language.EN
            checkpoint_path = Path(config.checkpoint_path)

            if not checkpoint_path.exists():
                raise TTSError(f"TTS checkpoint not found: {checkpoint_path}")

            def _load():
                # XPhoneBert.__init__ loads config (params.yaml, config.json)
                # load_model=True triggers load() which loads common models + speaker
                engine = XPhoneBert(verbose=config.verbose, load_model=False)

                # Override checkpoint path in params if needed
                # The engine uses params["speakers"][speaker]["checkpoint"]
                # We need to point it to our custom checkpoint
                speaker = config.speaker
                if speaker in engine.params["speakers"]:
                    engine.params["speakers"][speaker]["checkpoint"] = checkpoint_path.name

                # Ensure checkpoint dir points to our directory
                import tts_services.core.models.model_xphonebert as xpb_module
                xpb_module.xphonebert_checkpoints = str(checkpoint_path.parent) + "/"

                # Load common models (G2P, tokenizer) + speaker model
                engine.load(speaker=speaker, language=lang)
                return engine

            self._engine = await asyncio.to_thread(_load)
            self._loaded = True
            logger.info(f"TTS loaded: XPhoneBERT (speaker={config.speaker}) ✓")

        except ImportError as e:
            raise TTSError(
                f"Cannot import tts_services from {config.model_module_dir}: {e}"
            )
        except Exception as e:
            raise TTSError(f"Failed to load TTS: {e}")

    async def synthesize(self, text: str) -> Any:
        """
        Synthesize text -> numpy float32 array [-1, 1].
        Internally calls XPhoneBert.process() with encode_type="pcm",
        then converts PCM int16 bytes to numpy float32.
        """
        self._ensure_loaded()
        self._stopped = False

        if not text.strip():
            return np.array([], dtype=np.float32)

        try:
            config = self._config

            # Resolve language enum
            from tts_services.core.models.utils.enums import Language
            lang = Language.VI if config.language == "vi" else Language.EN

            def _synth():
                return self._engine.process(
                    text=text,
                    speed=config.speed,
                    voice_type=config.speaker,
                    language=lang,
                    encode_type="pcm",   # Always PCM for numpy conversion
                    chunk_index=0,
                )

            audio_bytes = await asyncio.to_thread(_synth)

            if not audio_bytes:
                return np.array([], dtype=np.float32)

            # PCM int16 bytes -> numpy float32 [-1, 1]
            audio = np.frombuffer(audio_bytes, dtype=np.int16)
            return audio.astype(np.float32) / 32768.0

        except Exception as e:
            raise TTSError(f"TTS synthesis failed: {e}")

    async def synthesize_stream(self, text: str) -> AsyncIterator[Any]:
        """
        Streaming synthesis: split text into sentences,
        synthesize each, yield numpy chunks.
        """
        self._ensure_loaded()
        self._stopped = False

        sentences = self._split_sentences(text)

        for sentence in sentences:
            if self._stopped:
                break
            if not sentence.strip():
                continue

            try:
                audio = await self.synthesize(sentence)
                if audio is not None and len(audio) > 0:
                    yield audio
            except TTSError:
                logger.warning(f"TTS failed for chunk: '{sentence[:30]}...'")
                continue

    async def stop(self) -> None:
        """Stop synthesis (for barge-in)."""
        self._stopped = True

    async def unload(self) -> None:
        if self._engine is not None:
            # Clean up GPU memory
            try:
                import torch
                for model in self._engine.models.values():
                    del model
                self._engine.models.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            del self._engine
            self._engine = None

        self._loaded = False
        logger.info("TTS unloaded")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ─── Private methods ───

    def _ensure_loaded(self) -> None:
        if not self._loaded or self._engine is None:
            raise ModelNotLoadedError("TTS not loaded. Call load_model() first.")

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences for streaming."""
        sentences = re.split(r'(?<=[.!?。！？])\s+', text)
        if len(sentences) <= 1:
            return [text.strip()] if text.strip() else []
        return [s.strip() for s in sentences if s.strip()]
