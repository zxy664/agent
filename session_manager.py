"""
Session manager — persistent, multi-window session storage.

Each session is a named, independent conversation that persists
across REPL restarts. Two terminal windows pointing at different
session IDs share no state — user A can chat about weather in
window 1 while writing a weekly report in window 2, and each
window sees only its own message history.

Storage layout
  ~/.myagent/sessions/
    index.json          # lightweight index: {id -> {name, created_at, ...}}
    <session_id>.json   # full AgentState serialisation

Atomic writes (write-then-rename) protect against partial writes
when two processes happen to save the same session concurrently.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from state import AgentState


def _default_storage_dir() -> Path:
    """Return the session storage directory, creating it if needed."""
    base = os.environ.get("MYAGENT_HOME", os.path.join(os.path.expanduser("~"), ".myagent"))
    sessions_dir = Path(base) / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    return sessions_dir


class SessionManager:
    """Create, load, persist, list, and delete named agent sessions.

    Usage::

        mgr = SessionManager()

        # Create a new session
        sid = mgr.create("weather-and-todos")

        # Load its state, run the agent, persist back
        state = mgr.load(sid)
        # ... agent loop mutates state ...
        mgr.save(sid, state)

        # List all sessions
        for s in mgr.list_sessions():
            print(s["name"], s["id"])
    """

    def __init__(self, storage_dir: Path | None = None) -> None:
        self._dir = storage_dir or _default_storage_dir()
        self._index_path = self._dir / "index.json"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create(self, name: str) -> str:
        """Create a new named session and return its unique ID.

        The session starts with an empty AgentState using the default
        max_turns.
        """
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()

        # Initialise empty state on disk
        state = AgentState()
        state.session_id = session_id
        state.session_name = name
        self._write_state(session_id, state)

        # Update index
        index = self._read_index()
        index[session_id] = {
            "name": name,
            "created_at": now,
            "last_active_at": now,
            "turn_count": 0,
        }
        self._write_index(index)

        return session_id

    def load(self, session_id: str) -> AgentState:
        """Load the AgentState for an existing session.

        Raises FileNotFoundError if the session does not exist.
        """
        state_path = self._state_path(session_id)
        if not state_path.exists():
            raise FileNotFoundError(
                f"Session '{session_id}' not found. "
                f"Use --list to see available sessions or --new to create one."
            )

        data = self._read_json(state_path)
        state = AgentState.from_dict(data)
        # Ensure session identity is present (backfill for older saves
        # that predate the session_id field).
        if not state.session_id:
            state.session_id = session_id
        if not state.session_name:
            index = self._read_index()
            entry = index.get(session_id, {})
            state.session_name = entry.get("name", "")
        return state

    def save(self, session_id: str, state: AgentState) -> None:
        """Persist the AgentState for a session.

        Also updates the last_active_at timestamp in the index.
        """
        # Write state atomically
        self._write_state(session_id, state)

        # Touch the index entry
        index = self._read_index()
        entry = index.get(session_id)
        if entry is not None:
            entry["last_active_at"] = datetime.now(timezone.utc).isoformat()
            entry["turn_count"] = state.turn
            self._write_index(index)

    def delete(self, session_id: str) -> None:
        """Remove a session and its state file from disk."""
        state_path = self._state_path(session_id)
        if state_path.exists():
            state_path.unlink()

        index = self._read_index()
        index.pop(session_id, None)
        self._write_index(index)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return session summaries ordered by last-active (most recent first)."""
        index = self._read_index()
        entries = []
        for sid, info in index.items():
            entries.append(
                {
                    "id": sid,
                    "name": info.get("name", ""),
                    "created_at": info.get("created_at", ""),
                    "last_active_at": info.get("last_active_at", ""),
                    "turn_count": info.get("turn_count", 0),
                    # Check if state file actually exists
                    "on_disk": self._state_path(sid).exists(),
                }
            )
        entries.sort(key=lambda e: e["last_active_at"], reverse=True)
        return entries

    def get_summary(self, session_id: str) -> dict[str, Any] | None:
        """Return metadata for a single session, or None if unknown."""
        index = self._read_index()
        entry = index.get(session_id)
        if entry is None:
            return None
        return {
            "id": session_id,
            "name": entry.get("name", ""),
            "created_at": entry.get("created_at", ""),
            "last_active_at": entry.get("last_active_at", ""),
            "turn_count": entry.get("turn_count", 0),
            "on_disk": self._state_path(session_id).exists(),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _state_path(self, session_id: str) -> Path:
        """Return the Path for a session's state file."""
        return self._dir / f"{session_id}.json"

    def _read_index(self) -> dict[str, Any]:
        """Read the session index from disk (empty dict if missing)."""
        try:
            return self._read_json(self._index_path)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write_index(self, index: dict[str, Any]) -> None:
        """Write the session index atomically."""
        self._write_json(self._index_path, index)

    def _write_state(self, session_id: str, state: AgentState) -> None:
        """Write a session's state file atomically."""
        self._write_json(self._state_path(session_id), state.to_dict())

    @staticmethod
    def _read_json(path: Path) -> Any:
        """Read and parse a JSON file."""
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Write JSON to *path* atomically (tmp file + rename)."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
        tmp.replace(path)  # atomic on POSIX; near-atomic on Windows


# ------------------------------------------------------------------
# Module-level convenience (shared singleton for most use cases)
# ------------------------------------------------------------------

_default_manager: SessionManager | None = None


def get_session_manager() -> SessionManager:
    """Return the process-wide default SessionManager (lazy singleton)."""
    global _default_manager
    if _default_manager is None:
        _default_manager = SessionManager()
    return _default_manager
