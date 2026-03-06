# src/core/exceptions.py
# ═══════════════════════════════════════════════════════════════
# 📚 Custom Exceptions: catch chính xác từng loại lỗi.
#    Hierarchy: VoiceChatbotError -> STTError, LLMError, ...
#    except VoiceChatbotError bắt MỌI lỗi app.
# ═══════════════════════════════════════════════════════════════


class VoiceChatbotError(Exception):
    """Base exception cho toàn bộ app."""
    def __init__(self, message: str = "", details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class STTError(VoiceChatbotError):
    """Lỗi Speech-to-Text."""
    pass


class LLMError(VoiceChatbotError):
    """Lỗi Language Model."""
    pass


class TTSError(VoiceChatbotError):
    """Lỗi Text-to-Speech."""
    pass


class RAGError(VoiceChatbotError):
    """Lỗi Retrieval-Augmented Generation."""
    pass


class AudioError(VoiceChatbotError):
    """Lỗi Audio I/O."""
    pass


class StorageError(VoiceChatbotError):
    """Lỗi đọc/ghi file."""
    pass


class ConfigError(VoiceChatbotError):
    """Lỗi config."""
    pass


class PipelineError(VoiceChatbotError):
    """Lỗi pipeline orchestration."""
    pass


class BargeInError(VoiceChatbotError):
    """Lỗi xử lý barge-in."""
    pass


class ModelNotLoadedError(VoiceChatbotError):
    """Gọi service khi model chưa load."""
    pass


class GPUMemoryError(VoiceChatbotError):
    """Không đủ VRAM."""
    pass
