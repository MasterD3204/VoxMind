from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

from loguru import logger

from src.core.config import LLMConfig
from src.core.exceptions import LLMError, ModelNotLoadedError
from src.ports.llm_port import LLMPort, ModelInfo


class LlamaCppAdapter(LLMPort):
    """LLM adapter using llama-cpp-python (GGUF models)."""

    def __init__(self):
        self._model = None
        self._config: LLMConfig | None = None
        self._loaded = False

    async def load_model(self, config: Any) -> None:
        if not isinstance(config, LLMConfig):
            config = LLMConfig(**config) if isinstance(config, dict) else config

        self._config = config
        model_path = Path(config.model_path)

        if not model_path.exists():
            raise LLMError(f"Model file not found: {model_path}")

        logger.info(f"Loading LLM: {model_path} (n_ctx={config.n_ctx}, gpu_layers={config.n_gpu_layers})")

        try:
            from llama_cpp import Llama

            self._model = await asyncio.to_thread(
                Llama,
                model_path=str(model_path),
                n_ctx=config.n_ctx,
                n_gpu_layers=config.n_gpu_layers,
                verbose=False,
                chat_format="chatml",
            )
            self._loaded = True
            logger.info("LLM loaded ✓")

        except ImportError:
            raise LLMError("llama-cpp-python not installed. Run: pip install llama-cpp-python")
        except Exception as e:
            raise LLMError(f"Failed to load LLM: {e}")

    async def generate(self, prompt: str, history: list[dict] | None = None) -> str:
        self._ensure_loaded()
        messages = self._build_messages(prompt, history)

        try:
            response = await asyncio.to_thread(
                self._model.create_chat_completion,
                messages=messages,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
            )
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            raise LLMError(f"LLM generation failed: {e}")

    async def generate_stream(
        self, prompt: str, history: list[dict] | None = None
    ) -> AsyncIterator[str]:
        self._ensure_loaded()
        messages = self._build_messages(prompt, history)

        try:
            queue: asyncio.Queue = asyncio.Queue()
            sentinel = object()
            loop = asyncio.get_running_loop()

            def _iter_in_thread():
                """Chạy sync stream trong thread, đẩy token vào queue."""
                try:
                    stream = self._model.create_chat_completion(
                        messages=messages,
                        temperature=self._config.temperature,
                        max_tokens=self._config.max_tokens,
                        stream=True,
                    )
                    for chunk in stream:
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            asyncio.run_coroutine_threadsafe(
                                queue.put(content), loop
                            ).result()  # block thread cho đến khi put xong
                except Exception as e:
                    asyncio.run_coroutine_threadsafe(
                        queue.put(e), loop
                    ).result()
                finally:
                    asyncio.run_coroutine_threadsafe(
                        queue.put(sentinel), loop
                    ).result()

            # Chạy sync iterator trong thread
            thread_task = asyncio.ensure_future(
                asyncio.to_thread(_iter_in_thread)
            )

            while True:
                item = await queue.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise LLMError(f"LLM streaming failed: {item}")
                yield item

            await thread_task

        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"LLM streaming failed: {e}")

    async def get_model_info(self) -> ModelInfo:
        self._ensure_loaded()
        return ModelInfo(
            name=Path(self._config.model_path).stem,
            parameters="unknown",
            quantization="unknown",
            context_length=self._config.n_ctx,
        )

    async def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._loaded = False
        logger.info("LLM unloaded")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _ensure_loaded(self) -> None:
        if not self._loaded or self._model is None:
            raise ModelNotLoadedError("LLM not loaded. Call load_model() first.")

    def _build_messages(self, prompt: str, history: list[dict] | None) -> list[dict]:
        messages = []
        if self._config.system_prompt:
            messages.append({"role": "system", "content": self._config.system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})
        return messages
