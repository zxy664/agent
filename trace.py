"""
Tool-call tracing — full-lifecycle observability for agent tool executions.

Provides a pluggable trace system that records every tool invocation from
start to finish, supporting debugging, performance analysis, and audit replay.

Architecture
------------
The trace system follows a **Span-based** model (inspired by OpenTelemetry):

  TraceSpan       — a single tool invocation record (input, output, timing, status).
  TraceSummary    — aggregated statistics across all spans in a session.
  TraceStore      — abstract storage interface (pluggable backends).
  MemoryTraceStore — in-memory storage (default, fast, session-lifetime only).
  FileTraceStore  — JSON file persistence (survives restarts, stored under traces/).

Integration points
------------------
  - ToolRegistry.execute()  — creates spans around each tool execution.
  - Runtime.run()           — provides trace context (turn, model, session_id).
  - Agent                   — owns the TraceStore instance for the session lifecycle.
  - Session REPL            — exposes /trace commands for inspection.

Usage::

    store = FileTraceStore("traces")
    store.record_span(TraceSpan(...))
    summary = store.get_summary("session-123")
    spans = store.get_spans("session-123")
"""

from __future__ import annotations

import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Span status type
# ---------------------------------------------------------------------------

SpanStatus = Literal["success", "error", "denied"]


# ---------------------------------------------------------------------------
# TraceSpan — a single tool-call record
# ---------------------------------------------------------------------------


@dataclass
class TraceSpan:
    """Complete record of a single tool invocation.

    Captures everything needed for debugging and performance analysis:
    what was called, with what inputs, what happened, and how long it took.

    Attributes:
        span_id: Unique span identifier (e.g. "tool-get_weather-a1b2c3d4").
        parent_span_id: The AgentStep span that triggered this tool call.
        trace_id: Full trace chain ID (session_id + turn).
        tool_name: Name of the tool that was executed.
        tool_input: Arguments passed to the tool executor.
        tool_output: Result string from the executor (truncated if too long).
        status: "success" | "error" | "denied".
        error_message: Exception detail if status is "error".
        risk_level: "low" (auto-execute) or "high" (requires user approval).
        started_at: ISO-8601 timestamp when execution began.
        duration_ms: Wall-clock execution time in milliseconds.
        turn: Which agent turn (1-indexed) this call occurred in.
        model: The LLM model that triggered this tool call.
        metadata: Extension point for future fields (token usage, etc.).
    """

    span_id: str
    parent_span_id: str
    trace_id: str
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: str | None = None
    status: SpanStatus = "success"
    error_message: str | None = None
    risk_level: str = "low"
    started_at: str = ""
    duration_ms: int = 0
    turn: int = 0
    model: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        tool_name: str,
        tool_input: dict[str, Any],
        *,
        session_id: str = "",
        turn: int = 0,
        model: str = "",
        risk_level: str = "low",
        parent_span_id: str = "",
    ) -> "TraceSpan":
        """Create a new span with auto-generated IDs and timestamp."""
        short_id = uuid.uuid4().hex[:8]
        return cls(
            span_id=f"tool-{tool_name}-{short_id}",
            parent_span_id=parent_span_id or f"step-{turn}",
            trace_id=f"{session_id}-turn-{turn}" if session_id else f"turn-{turn}",
            tool_name=tool_name,
            tool_input=tool_input,
            risk_level=risk_level,
            started_at=datetime.now(timezone.utc).isoformat(),
            turn=turn,
            model=model,
        )

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def complete(
        self,
        result: str,
        *,
        status: SpanStatus = "success",
        error_message: str | None = None,
        max_output_length: int = 2000,
    ) -> None:
        """Finalise the span after tool execution.

        Records the result, status, and elapsed wall-clock time.
        Long outputs are silently truncated to *max_output_length*.
        """
        self.tool_output = result[:max_output_length] if result else None
        self.status = status
        self.error_message = error_message

        # Compute elapsed time from the started_at timestamp.
        if self.started_at:
            try:
                started_dt = datetime.fromisoformat(self.started_at)
                elapsed = datetime.now(timezone.utc) - started_dt
                self.duration_ms = int(elapsed.total_seconds() * 1000)
            except (ValueError, TypeError):
                self.duration_ms = -1

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON storage."""
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "trace_id": self.trace_id,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "tool_output": self.tool_output,
            "status": self.status,
            "error_message": self.error_message,
            "risk_level": self.risk_level,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "turn": self.turn,
            "model": self.model,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceSpan":
        """Reconstruct from a dict previously produced by ``to_dict()``."""
        return cls(
            span_id=data.get("span_id", ""),
            parent_span_id=data.get("parent_span_id", ""),
            trace_id=data.get("trace_id", ""),
            tool_name=data.get("tool_name", ""),
            tool_input=data.get("tool_input", {}),
            tool_output=data.get("tool_output"),
            status=data.get("status", "success"),
            error_message=data.get("error_message"),
            risk_level=data.get("risk_level", "low"),
            started_at=data.get("started_at", ""),
            duration_ms=data.get("duration_ms", 0),
            turn=data.get("turn", 0),
            model=data.get("model", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def one_line(self) -> str:
        """Return a compact one-line summary for terminal display."""
        status_icon = {"success": "✓", "error": "✗", "denied": "⊘"}.get(
            self.status, "?"
        )
        output_preview = (
            self.tool_output[:80].replace("\n", " ")
            if self.tool_output
            else "(no output)"
        )
        return (
            f"[{self.turn:02d}] {status_icon} {self.tool_name}"
            f"  ({self.duration_ms}ms)"
            f"  → {output_preview}"
        )


# ---------------------------------------------------------------------------
# TraceSummary — aggregated statistics for a session
# ---------------------------------------------------------------------------


@dataclass
class TraceSummary:
    """Aggregated statistics computed from all spans in a session.

    Attributes:
        total_calls: Total number of tool invocations.
        success_count: How many calls succeeded.
        error_count: How many calls failed with an exception.
        denied_count: How many high-risk calls were denied by the user.
        total_duration_ms: Sum of all tool execution times.
        avg_duration_ms: Mean execution time per tool call.
        min_duration_ms: Fastest tool call.
        max_duration_ms: Slowest tool call.
        tool_stats: Per-tool-name breakdown: {name: {count, errors, denied, avg_ms}}.
        first_call_at: Timestamp of the earliest span.
        last_call_at: Timestamp of the latest span.
        timeline: Chronologically-ordered list of compact span summaries.
    """

    total_calls: int = 0
    success_count: int = 0
    error_count: int = 0
    denied_count: int = 0
    total_duration_ms: int = 0
    avg_duration_ms: float = 0.0
    min_duration_ms: int = 0
    max_duration_ms: int = 0
    tool_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    first_call_at: str = ""
    last_call_at: str = ""
    timeline: list[str] = field(default_factory=list)

    @classmethod
    def from_spans(cls, spans: list[TraceSpan]) -> "TraceSummary":
        """Compute a TraceSummary from a list of TraceSpans."""
        if not spans:
            return cls()

        success = sum(1 for s in spans if s.status == "success")
        errors = sum(1 for s in spans if s.status == "error")
        denied = sum(1 for s in spans if s.status == "denied")
        durations = [s.duration_ms for s in spans if s.duration_ms >= 0]

        # Per-tool statistics
        tool_stats: dict[str, dict[str, Any]] = {}
        for s in spans:
            stats = tool_stats.setdefault(s.tool_name, {
                "count": 0, "errors": 0, "denied": 0, "total_ms": 0,
            })
            stats["count"] += 1
            if s.status == "error":
                stats["errors"] += 1
            if s.status == "denied":
                stats["denied"] += 1
            if s.duration_ms >= 0:
                stats["total_ms"] += s.duration_ms

        for name, stats in tool_stats.items():
            count = stats["count"]
            stats["avg_ms"] = round(stats["total_ms"] / count, 1) if count else 0
            del stats["total_ms"]  # internal only

        # Timeline: compact one-line summaries in chronological order.
        sorted_spans = sorted(spans, key=lambda s: s.started_at)
        timeline = [s.one_line() for s in sorted_spans]

        return cls(
            total_calls=len(spans),
            success_count=success,
            error_count=errors,
            denied_count=denied,
            total_duration_ms=sum(durations),
            avg_duration_ms=round(sum(durations) / len(durations), 1) if durations else 0.0,
            min_duration_ms=min(durations) if durations else 0,
            max_duration_ms=max(durations) if durations else 0,
            tool_stats=tool_stats,
            first_call_at=sorted_spans[0].started_at if sorted_spans else "",
            last_call_at=sorted_spans[-1].started_at if sorted_spans else "",
            timeline=timeline,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict."""
        return {
            "total_calls": self.total_calls,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "denied_count": self.denied_count,
            "total_duration_ms": self.total_duration_ms,
            "avg_duration_ms": self.avg_duration_ms,
            "min_duration_ms": self.min_duration_ms,
            "max_duration_ms": self.max_duration_ms,
            "tool_stats": self.tool_stats,
            "first_call_at": self.first_call_at,
            "last_call_at": self.last_call_at,
            "timeline": self.timeline,
        }


# ---------------------------------------------------------------------------
# TraceStore — abstract storage interface
# ---------------------------------------------------------------------------


class TraceStore(ABC):
    """Abstract interface for trace span storage.

    Implementations can be in-memory (for debugging), file-based (for
    persistence), or remote (for OTLP export in the future).
    """

    @abstractmethod
    def record_span(self, span: TraceSpan) -> None:
        """Persist a single trace span."""
        ...

    @abstractmethod
    def get_spans(
        self,
        session_id: str,
        *,
        tool_name: str | None = None,
        status: SpanStatus | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Retrieve spans for a session, optionally filtered."""
        ...

    @abstractmethod
    def get_summary(self, session_id: str) -> TraceSummary:
        """Return aggregated statistics for a session."""
        ...

    @abstractmethod
    def export(self, session_id: str, format: str = "json") -> str:
        """Export all spans for a session as a formatted string.

        Args:
            session_id: The session to export.
            format: "json" (default) or "text" (human-readable one-liners).

        Returns:
            The export result as a string (JSON or formatted text).
        """
        ...

    @abstractmethod
    def clear(self, session_id: str) -> None:
        """Remove all spans for a session."""
        ...


# ---------------------------------------------------------------------------
# MemoryTraceStore — fast, in-memory storage (session lifetime only)
# ---------------------------------------------------------------------------


class MemoryTraceStore(TraceStore):
    """In-memory trace storage — fast, but lost on process exit.

    Use this when you only need trace data within a single REPL session
    and don't need persistence across restarts.
    """

    def __init__(self) -> None:
        self._spans: dict[str, list[TraceSpan]] = {}

    # ------------------------------------------------------------------
    # TraceStore interface
    # ------------------------------------------------------------------

    def record_span(self, span: TraceSpan) -> None:
        """Store a span in memory, keyed by the session_id embedded in trace_id."""
        session_id = self._extract_session_id(span.trace_id)
        if session_id not in self._spans:
            self._spans[session_id] = []
        self._spans[session_id].append(span)

    def get_spans(
        self,
        session_id: str,
        *,
        tool_name: str | None = None,
        status: SpanStatus | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Return spans for *session_id*, with optional filters."""
        spans = self._spans.get(session_id, [])
        return self._filter(spans, tool_name=tool_name, status=status, turn=turn)

    def get_summary(self, session_id: str) -> TraceSummary:
        """Compute summary from in-memory spans."""
        return TraceSummary.from_spans(self._spans.get(session_id, []))

    def export(self, session_id: str, format: str = "json") -> str:
        """Export all spans for a session as JSON or text."""
        spans = self._spans.get(session_id, [])
        return self._format_export(spans, format=format)

    def clear(self, session_id: str) -> None:
        """Drop all spans for *session_id*."""
        self._spans.pop(session_id, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_session_id(trace_id: str) -> str:
        """Extract session_id from trace_id like 'abc123-turn-3' → 'abc123'."""
        if "-turn-" in trace_id:
            return trace_id.rsplit("-turn-", 1)[0]
        return trace_id

    @staticmethod
    def _filter(
        spans: list[TraceSpan],
        *,
        tool_name: str | None = None,
        status: SpanStatus | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Apply optional filters to a span list."""
        result = spans
        if tool_name is not None:
            result = [s for s in result if s.tool_name == tool_name]
        if status is not None:
            result = [s for s in result if s.status == status]
        if turn is not None:
            result = [s for s in result if s.turn == turn]
        return result

    @staticmethod
    def _format_export(spans: list[TraceSpan], format: str = "json") -> str:
        """Format a list of spans for export."""
        if format == "text":
            if not spans:
                return "(no trace data)"
            lines = []
            for s in sorted(spans, key=lambda x: x.started_at):
                lines.append(s.one_line())
            return "\n".join(lines)

        # JSON (default)
        summary = TraceSummary.from_spans(spans)
        return json.dumps(
            {
                "summary": summary.to_dict(),
                "spans": [s.to_dict() for s in spans],
            },
            ensure_ascii=False,
            indent=2,
        )


# ---------------------------------------------------------------------------
# FileTraceStore — JSON file persistence (survives restarts)
# ---------------------------------------------------------------------------


class FileTraceStore(TraceStore):
    """File-based trace storage — persists across process restarts.

    Each session's spans are stored in a JSON file under *trace_dir*.
    Files are named ``<session_id>.trace.json``.

    File format::

        {
            "session_id": "...",
            "session_name": "...",
            "spans": [...]
        }

    Atomic writes (write-to-temp + rename) protect against corruption
    from crashes during writes.
    """

    def __init__(self, trace_dir: str = "traces") -> None:
        self._trace_dir = os.path.abspath(trace_dir)
        os.makedirs(self._trace_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _path(self, session_id: str) -> str:
        """Return the file path for a session's trace file."""
        safe_id = session_id.replace("/", "_").replace("\\", "_")
        return os.path.join(self._trace_dir, f"{safe_id}.trace.json")

    # ------------------------------------------------------------------
    # Internal load / save
    # ------------------------------------------------------------------

    def _load_spans(self, session_id: str) -> list[TraceSpan]:
        """Load spans from disk, returning [] if the file doesn't exist."""
        path = self._path(session_id)
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [
                TraceSpan.from_dict(s) for s in data.get("spans", [])
            ]
        except (json.JSONDecodeError, OSError, KeyError):
            return []

    def _save_spans(
        self, session_id: str, spans: list[TraceSpan],
        session_name: str = "",
    ) -> None:
        """Atomically persist spans to disk."""
        path = self._path(session_id)
        data = {
            "session_id": session_id,
            "session_name": session_name,
            "spans": [s.to_dict() for s in spans],
        }
        # Atomic write: write to temp file, then rename.
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except OSError:
            # Clean up temp file on failure.
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # TraceStore interface
    # ------------------------------------------------------------------

    def record_span(self, span: TraceSpan) -> None:
        """Append a span to the session's trace file.

        Loads the full span list, appends, and saves atomically.
        For high-throughput scenarios, consider batching.
        """
        session_id = self._extract_session_id(span.trace_id)
        spans = self._load_spans(session_id)
        spans.append(span)
        self._save_spans(session_id, spans)

    def get_spans(
        self,
        session_id: str,
        *,
        tool_name: str | None = None,
        status: SpanStatus | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Load and filter spans from disk."""
        spans = self._load_spans(session_id)
        return self._filter(spans, tool_name=tool_name, status=status, turn=turn)

    def get_summary(self, session_id: str) -> TraceSummary:
        """Compute summary from persisted spans."""
        return TraceSummary.from_spans(self._load_spans(session_id))

    def export(self, session_id: str, format: str = "json") -> str:
        """Export persisted spans as JSON or text."""
        spans = self._load_spans(session_id)
        summary = TraceSummary.from_spans(spans)
        if format == "text":
            if not spans:
                return "(no trace data)"
            lines = [f"Session: {session_id}"]
            lines.append(f"Summary: {summary.total_calls} calls, "
                         f"{summary.success_count} success, "
                         f"{summary.error_count} errors, "
                         f"{summary.denied_count} denied, "
                         f"{summary.total_duration_ms}ms total")
            lines.append("-" * 55)
            for s in sorted(spans, key=lambda x: x.started_at):
                lines.append(s.one_line())
            return "\n".join(lines)

        # JSON
        return json.dumps(
            {
                "session_id": session_id,
                "summary": summary.to_dict(),
                "spans": [s.to_dict() for s in spans],
            },
            ensure_ascii=False,
            indent=2,
        )

    def clear(self, session_id: str) -> None:
        """Delete the trace file for *session_id*."""
        path = self._path(session_id)
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        # Also clean up any leftover temp file.
        tmp_path = path + ".tmp"
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_session_id(trace_id: str) -> str:
        """Extract session_id from trace_id like 'abc123-turn-3' → 'abc123'."""
        if "-turn-" in trace_id:
            return trace_id.rsplit("-turn-", 1)[0]
        return trace_id

    @staticmethod
    def _filter(
        spans: list[TraceSpan],
        *,
        tool_name: str | None = None,
        status: SpanStatus | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Apply optional filters to a span list."""
        result = spans
        if tool_name is not None:
            result = [s for s in result if s.tool_name == tool_name]
        if status is not None:
            result = [s for s in result if s.status == status]
        if turn is not None:
            result = [s for s in result if s.turn == turn]
        return result


# ---------------------------------------------------------------------------
# Convenience: create a default trace store
# ---------------------------------------------------------------------------


def create_trace_store(
    backend: Literal["memory", "file"] = "memory",
    trace_dir: str = "traces",
) -> TraceStore:
    """Factory for creating a TraceStore instance.

    Args:
        backend: "memory" for in-memory (default) or "file" for persistent.
        trace_dir: Directory for file-based storage (only used by FileTraceStore).

    Returns:
        A TraceStore instance ready to use.
    """
    if backend == "file":
        return FileTraceStore(trace_dir=trace_dir)
    return MemoryTraceStore()
