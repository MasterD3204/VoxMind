from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from loguru import logger

from src.core.exceptions import StorageError
from src.core.models import Session
from src.ports.storage_port import SessionMeta, StoragePort


class JsonFileAdapter(StoragePort):
    """
    Storage adapter: save/load sessions as JSON files.
    Each session = 1 JSON file in data/history/ directory.
    """

    def __init__(self, data_dir: str = "data/history"):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, session_id: str) -> Path:
        """Get file path for a session."""
        # Sanitize session_id to prevent path traversal
        safe_id = session_id.replace("/", "_").replace("\\", "_")
        return self._data_dir / f"{safe_id}.json"

    async def save_session(self, session: Session) -> None:
        try:
            path = self._session_path(session.session_id)
            data = session.to_dict()

            # Write to temp file first, then rename (atomic write)
            # Prevents corruption if app crashes mid-write
            tmp_path = path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            tmp_path.rename(path)
            logger.debug(f"Session saved: {path.name}")

        except Exception as e:
            raise StorageError(f"Failed to save session: {e}")

    async def load_session(self, session_id: str) -> Session | None:
        path = self._session_path(session_id)

        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return Session.from_dict(data)

        except json.JSONDecodeError as e:
            logger.error(f"Corrupted session file: {path} - {e}")
            return None
        except Exception as e:
            raise StorageError(f"Failed to load session: {e}")

    async def list_sessions(self) -> list[SessionMeta]:
        sessions = []

        for path in sorted(self._data_dir.glob("*.json"), reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Extract preview from first user message
                preview = ""
                turns = data.get("turns", [])
                if turns and turns[0].get("user_message"):
                    preview = turns[0]["user_message"].get("content", "")[:80]

                sessions.append(SessionMeta(
                    session_id=data["session_id"],
                    created_at=datetime.fromisoformat(data["created_at"]),
                    updated_at=datetime.fromisoformat(data["updated_at"]),
                    turn_count=len(turns),
                    preview=preview,
                ))
            except Exception as e:
                logger.warning(f"Skipping corrupted file {path.name}: {e}")
                continue

        return sessions

    async def delete_session(self, session_id: str) -> bool:
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()
            logger.debug(f"Session deleted: {path.name}")
            return True
        return False
