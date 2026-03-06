from __future__ import annotations
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel, frozen=True):
    mode: Literal["voice", "text"] = "voice"
    language: str = "vi"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    data_dir: str = "data"


class STTConfig(BaseModel, frozen=True):
    backend: str = "sherpa_zipformer"
    model_dir: str = "/home/dev/stt-llm-tts/Zipformer-STT"
    encoder: str = "encoder-epoch-20-avg-10.onnx"
    decoder: str = "decoder-epoch-20-avg-10.onnx"
    joiner: str = "joiner-epoch-20-avg-10.onnx"
    tokens: str = "config.json"
    num_threads: int = 4
    sample_rate: int = 16000
    feature_dim: int = 80
    decoding_method: str = "greedy_search"
    provider: Literal["cuda", "cpu"] = "cuda"


class LLMConfig(BaseModel, frozen=True):
    backend: str = "llamacpp"
    model_path: str = "models/llm/model.gguf"
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = 1024
    system_prompt: str = "Bạn là trợ lý AI thông minh, trả lời bằng tiếng Việt."


class TTSConfig(BaseModel, frozen=True):
    backend: str = "xphonebert"
    model_module_dir: str = "/home/dev/stt-llm-tts/MISA.TTS"
    checkpoint_path: str = "/home/dev/stt-llm-tts/voice-chatbot/models/tts/ckpts/huongly-2025-06-10.pth"
    speaker: str = "hn_female_huongly"
    language: str = "vi"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    sample_rate: int = 22050
    verbose: bool = False



class RAGConfig(BaseModel, frozen=True):
    enabled: bool = False
    backend: str = "chromadb"
    embedding_model: str = "models/embeddings/all-MiniLM-L6-v2"
    collection_name: str = "documents"
    top_k: int = 3
    chunk_size: int = 512
    chunk_overlap: int = 50


class AudioConfig(BaseModel, frozen=True):
    sample_rate: int = 16000
    channels: int = 1
    chunk_duration_ms: int = 30
    playback_sample_rate: int = 22050


class BargeInConfig(BaseModel, frozen=True):
    enabled: bool = False
    energy_threshold: float = 0.01
    confirmation_frames: int = 3


class AppSettings(BaseModel, frozen=True):
    """Root config gom toàn bộ - Composition pattern (SRP)."""
    app: AppConfig = AppConfig()
    stt: STTConfig = STTConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    rag: RAGConfig = RAGConfig()
    audio: AudioConfig = AudioConfig()
    barge_in: BargeInConfig = BargeInConfig()


def load_config(config_path: str | Path = "config/default.yaml") -> AppSettings:
    """
    Factory function: đọc YAML -> tạo AppSettings.
    📚 yaml.safe_load (an toàn) vs yaml.load (có thể execute code nguy hiểm).
    """
    config_path = Path(config_path)

    if not config_path.exists():
        return AppSettings()

    with open(config_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    if raw_data is None:
        return AppSettings()

    return AppSettings(**raw_data)


