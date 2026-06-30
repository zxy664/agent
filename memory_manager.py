"""
Memory manager — per-session conversational memory storage.

Each session accumulates *memories* — key facts, decisions, preferences,
and context that the agent should retain across turns and across
window switches.  Memories are stored as JSON in a ``memory/``
directory under the project root, keyed by session (window) ID.

Storage layout
  ./memory/
    <session_id>.json   # full memory record for one session window

The memory record includes the session ID and name so that when the
user switches windows the previous window's memories are always
available.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _default_memory_dir() -> Path:
    """Return the memory storage directory, creating it if needed.

    Uses ``./memory/`` relative to the project root by default.
    Can be overridden with the ``MYAGENT_MEMORY_DIR`` env var.
    """
    env_dir = os.environ.get("MYAGENT_MEMORY_DIR")
    if env_dir:
        return Path(env_dir)

    # Project root — this file lives at the project root.
    project_root = Path(__file__).resolve().parent
    memory_dir = project_root / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    return memory_dir


class MemoryEntry:
    """A single memory item within a session.

    Attributes
    ----------
    id:
        Unique identifier for this memory entry.
    content:
        The memory text (key fact, decision, preference, etc.).
    category:
        Optional tag for grouping (e.g. "fact", "preference", "decision").
    importance:
        Subjective importance 1-5 (default 3).  Higher values indicate
        memories the user explicitly asked to remember or those the
        agent deemed critical.  Used as a scoring boost during recall.
    timestamp:
        ISO-8601 timestamp when the memory was recorded.
    turn:
        The conversation turn number when this memory was added (0-indexed).
    """

    def __init__(
        self,
        content: str,
        *,
        category: str = "general",
        importance: int = 3,
        turn: int = 0,
        entry_id: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        self.id = entry_id or f"mem_{uuid.uuid4().hex[:8]}"
        self.content = content
        self.category = category
        self.importance = max(1, min(5, importance))  # clamp 1-5
        self.timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        self.turn = turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category,
            "importance": self.importance,
            "timestamp": self.timestamp,
            "turn": self.turn,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEntry:
        return cls(
            content=data.get("content", ""),
            category=data.get("category", "general"),
            importance=data.get("importance", 3),
            turn=data.get("turn", 0),
            entry_id=data.get("id"),
            timestamp=data.get("timestamp"),
        )


class SessionMemory:
    """Full memory record for one session window.

    Attributes
    ----------
    session_id:
        The session (window) ID this memory belongs to.
    session_name:
        Human-readable name of the session window.
    created_at:
        ISO-8601 timestamp of first memory creation.
    updated_at:
        ISO-8601 timestamp of last memory update.
    entries:
        List of MemoryEntry items in chronological order.
    """

    def __init__(
        self,
        session_id: str,
        session_name: str = "",
        *,
        entries: list[MemoryEntry] | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.session_name = session_name
        now = datetime.now(timezone.utc).isoformat()
        self.created_at = created_at or now
        self.updated_at = updated_at or now
        self.entries: list[MemoryEntry] = entries or []

    def add(
        self,
        content: str,
        *,
        category: str = "general",
        importance: int = 3,
        turn: int = 0,
    ) -> MemoryEntry:
        """Add a new memory entry and bump ``updated_at``."""
        entry = MemoryEntry(content, category=category, importance=importance, turn=turn)
        self.entries.append(entry)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return entry

    def remove(self, entry_id: str) -> bool:
        """Remove a memory entry by ID.  Returns True if found & removed."""
        for i, e in enumerate(self.entries):
            if e.id == entry_id:
                self.entries.pop(i)
                self.updated_at = datetime.now(timezone.utc).isoformat()
                return True
        return False

    def get_summary(self, max_entries: int = 10) -> str:
        """Return a compact text summary of recent memories.

        Useful for injecting into the system prompt when resuming a session.
        """
        if not self.entries:
            return ""

        recent = self.entries[-max_entries:]
        lines = [f"Session memory for '{self.session_name}' ({self.session_id}):"]
        for e in recent:
            lines.append(f"  [{e.category}] {e.content}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionMemory:
        entries = [
            MemoryEntry.from_dict(e) for e in data.get("entries", [])
        ]
        return cls(
            session_id=data.get("session_id", ""),
            session_name=data.get("session_name", ""),
            entries=entries,
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )


class MemoryManager:
    """Manages per-session conversational memories on disk.

    Usage::

        mgr = MemoryManager()

        # Initialise memory for a session window
        mgr.create("abc123", "weather-and-todos")

        # Add a memory
        mgr.add_entry("abc123", "User prefers Celsius for temperature", category="preference")

        # Load and summarise
        mem = mgr.load("abc123")
        print(mem.get_summary())

        # Delete when the session is removed
        mgr.delete("abc123")
    """

    def __init__(self, storage_dir: Path | None = None) -> None:
        self._dir = storage_dir or _default_memory_dir()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create(self, session_id: str, session_name: str = "") -> SessionMemory:
        """Create an empty memory record for a session window.

        If a record already exists for *session_id*, it is returned
        as-is (no overwrite).
        """
        existing = self.load(session_id)
        if existing is not None:
            # Update name in case it changed
            if session_name and existing.session_name != session_name:
                existing.session_name = session_name
                self._write(session_id, existing)
            return existing

        mem = SessionMemory(session_id, session_name)
        self._write(session_id, mem)
        return mem

    def load(self, session_id: str) -> SessionMemory | None:
        """Load the memory record for a session window.

        Returns None if the memory file does not exist.
        """
        path = self._memory_path(session_id)
        if not path.exists():
            return None

        try:
            data = self._read_json(path)
            return SessionMemory.from_dict(data)
        except (json.JSONDecodeError, KeyError):
            return None

    def save(self, session_id: str, memory: SessionMemory) -> None:
        """Persist a SessionMemory record to disk."""
        memory.updated_at = datetime.now(timezone.utc).isoformat()
        self._write(session_id, memory)

    def delete(self, session_id: str) -> bool:
        """Remove the memory file for a session.  Returns True if deleted."""
        path = self._memory_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def add_entry(
        self,
        session_id: str,
        content: str,
        *,
        category: str = "general",
        importance: int = 3,
        turn: int = 0,
        session_name: str = "",
    ) -> MemoryEntry | None:
        """Add a memory entry to a session, creating the record if needed.

        Returns the new MemoryEntry, or None if the operation failed.
        """
        mem = self.load(session_id)
        if mem is None:
            mem = self.create(session_id, session_name)

        entry = mem.add(content, category=category, importance=importance, turn=turn)
        self._write(session_id, mem)
        return entry

    def remove_entry(self, session_id: str, entry_id: str) -> bool:
        """Remove a single memory entry by ID.  Returns True if removed."""
        mem = self.load(session_id)
        if mem is None:
            return False
        removed = mem.remove(entry_id)
        if removed:
            self._write(session_id, mem)
        return removed

    def get_summary(self, session_id: str, max_entries: int = 10) -> str:
        """Return a text summary of recent memories for a session."""
        mem = self.load(session_id)
        if mem is None or not mem.entries:
            return ""
        return mem.get_summary(max_entries)

    def list_all(self) -> list[dict[str, Any]]:
        """List all memory files with basic metadata."""
        result: list[dict[str, Any]] = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = self._read_json(path)
                result.append({
                    "session_id": data.get("session_id", path.stem),
                    "session_name": data.get("session_name", ""),
                    "entry_count": len(data.get("entries", [])),
                    "updated_at": data.get("updated_at", ""),
                })
            except (json.JSONDecodeError, KeyError):
                pass
        return result

    # ------------------------------------------------------------------
    # Cross-session recall queries (Phase 1: rule-based)
    # ------------------------------------------------------------------

    def get_all_entries(self) -> list[tuple[str, str, MemoryEntry]]:
        """Collect every MemoryEntry across all session files.

        Returns a list of ``(session_id, session_name, MemoryEntry)``
        tuples so the recall pipeline can score entries from different
        sessions uniformly.

        Files that fail to parse are silently skipped.
        """
        results: list[tuple[str, str, MemoryEntry]] = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = self._read_json(path)
                mem = SessionMemory.from_dict(data)
                for entry in mem.entries:
                    results.append((mem.session_id, mem.session_name, entry))
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        return results

    def search(
        self,
        query: str,
        *,
        max_results: int = 50,
        current_session_id: str | None = None,
        categories: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rule-based search across all sessions.

        A fast, deterministic keyword + category filter.  Each result is
        scored by a simple Jaccard-like keyword overlap, with bonuses for
        category match, session affinity, and importance.  Results are
        sorted by descending score and trimmed to *max_results*.

        Return shape::

            [
                {
                    "session_id": "...",
                    "session_name": "...",
                    "entry": MemoryEntry(...),
                    "score": 75.0,
                },
                ...
            ]
        """
        query_lower = query.lower()
        query_words: set[str] = set(query_lower.split())

        scored: list[dict[str, Any]] = []
        for sid, sname, entry in self.get_all_entries():
            score = 0.0
            content_lower = entry.content.lower()
            content_words: set[str] = set(content_lower.split())

            # --- keyword overlap (Jaccard-like) ---
            intersection = query_words & content_words
            # Also match substrings when the query word appears inside a
            # longer content word (e.g. "weather" in "weather-report").
            substring_hits = 0
            for qw in query_words:
                if len(qw) >= 3 and qw in content_lower:
                    substring_hits += 1
            keyword_score = max(len(intersection), substring_hits)
            if keyword_score > 0:
                score += min(keyword_score * 8, 40)  # cap at 40

            # --- category match ---
            if categories and entry.category in categories:
                score += 25
            elif categories and entry.category == "general":
                score += 5  # mild boost — general entries might match anything

            # --- session affinity ---
            if current_session_id and sid == current_session_id:
                score += 10

            # --- importance boost ---
            score += (entry.importance - 3) * 6  # range: -12 to +12

            if score > 0:
                scored.append({
                    "session_id": sid,
                    "session_name": sname,
                    "entry": entry,
                    "score": score,
                })

        # Sort descending by score
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:max_results]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _memory_path(self, session_id: str) -> Path:
        """Return the file path for a session's memory record."""
        # Sanitize session_id to prevent path traversal
        safe_id = os.path.basename(session_id) if session_id else "unknown"
        return self._dir / f"{safe_id}.json"

    def _write(self, session_id: str, memory: SessionMemory) -> None:
        """Write a memory record atomically."""
        path = self._memory_path(session_id)
        self._write_json(path, memory.to_dict())

    @staticmethod
    def _read_json(path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Write JSON atomically (tmp file + rename)."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
        tmp.replace(path)


# ------------------------------------------------------------------
# Module-level convenience
# ------------------------------------------------------------------

_default_memory_manager: MemoryManager | None = None


def get_memory_manager() -> MemoryManager:
    """Return the process-wide default MemoryManager (lazy singleton)."""
    global _default_memory_manager
    if _default_memory_manager is None:
        _default_memory_manager = MemoryManager()
    return _default_memory_manager
