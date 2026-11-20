"""Save/load a conversation's message history so sessions can be resumed."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

SESSIONS_DIR = Path.home() / ".coding_agent" / "sessions"


def _session_path(session_id: str) -> Path:
    safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_") or "default"
    return SESSIONS_DIR / f"{safe_id}.json"


def load_history(session_id: str) -> list[ModelMessage]:
    path = _session_path(session_id)
    if not path.exists():
        return []
    return ModelMessagesTypeAdapter.validate_json(path.read_bytes())


def save_history(session_id: str, history: list[ModelMessage]) -> None:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = _session_path(session_id)
    path.write_bytes(ModelMessagesTypeAdapter.dump_json(history, indent=2))


def list_sessions() -> list[str]:
    if not SESSIONS_DIR.exists():
        return []
    return sorted(p.stem for p in SESSIONS_DIR.glob("*.json"))
