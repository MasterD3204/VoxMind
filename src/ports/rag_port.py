# src/ports/rag_port.py

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """Tài liệu để index vào RAG."""
    content: str
    metadict: dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""


@dataclass
class RetrievedChunk:
    """Kết quả retrieve từ RAG."""
    content: str
    score: float = 0.0             # Similarity score
    metadict: dict[str, Any] = field(default_factory=dict)
    source: str = ""


class RAGPort(ABC):
    """Interface cho Retrieval-Augmented Generation."""

    @abstractmethod
    async def index_documents(self, documents: list[Document]) -> int:
        """Index documents, trả về số docs đã index."""
        ...

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Tìm chunks liên quan đến query."""
        ...

    @abstractmethod
    async def clear_index(self) -> None:
        """Xóa toàn bộ index."""
        ...

    @property
    @abstractmethod
    def document_count(self) -> int:
        """Số documents đã index."""
        ...
