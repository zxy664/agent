"""
Minimal Agent Loop — a from-scratch agent implementation.

Zero framework dependencies (no LangChain, LangGraph, OpenHands, etc.).
Uses only the Anthropic Python SDK for LLM calls.

Core loop (matching the four steps):
  1. Receive user input
  2. LLM decides: respond directly (text) OR call a tool (tool_use)
  3. If tool_use → execute the tool, collect results
  4. Feed tool results back to LLM → decide: continue loop or return final answer

Usage:
  python agent_loop.py          # interactive REPL
  python agent_loop.py "query"  # single query

Dependencies: pip install anthropic
Environment:  set ANTHROPIC_API_KEY (or ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY_HEADER)
"""

from __future__ import annotations

from runtime import Runtime
from session_manager import SessionManager
from memory_manager import MemoryManager, get_memory_manager
from state import AgentState
from context_manager import ContextManager
from trace import TraceStore, FileTraceStore, TraceSummary, TraceSpan


class Agent:
    """Minimal agent — thin orchestrator over Runtime + AgentState.

    Delegates LLM interaction to Runtime and conversation state to AgentState.

    Supports two modes:

    *Ephemeral* (no session_id)
        Each ``run()`` call creates a fresh AgentState — no history is kept.
        This is the default and matches the original behaviour.

    *Persistent session* (with session_id)
        The AgentState is loaded from disk at the start of ``run()``,
        mutated during the loop, and persisted back after the final
        response.  Two processes using different session IDs are
        completely independent — they share no state.
    """

    def __init__(
        self,
        model: str | None = None,
        max_turns: int = 10,
        verbose: bool = True,
        enable_thinking: bool = True,
        max_context_tokens: int = 100_000,
        trace_store: TraceStore | None = None,
    ) -> None:
        # Trace store — persists to traces/ by default so tool-call history
        # survives restarts alongside session state (sessions/) and memory
        # (memory/).  Pass MemoryTraceStore() for ephemeral-only tracing.
        self.trace_store: TraceStore = trace_store or FileTraceStore("traces")

        self._context_manager = ContextManager(
            max_context_tokens=max_context_tokens
        )
        self._runtime = Runtime(
            model=model,
            max_turns=max_turns,
            verbose=verbose,
            enable_thinking=enable_thinking,
            context_manager=self._context_manager,
            trace_store=self.trace_store,
        )
        self.model = self._runtime.model
        self.max_turns = max_turns
        self._session_manager = SessionManager()
        self._memory_manager = get_memory_manager()

    # ------------------------------------------------------------------
    # Main entry point: run the loop for a single user input
    # ------------------------------------------------------------------

    def run(
        self,
        user_input: str,
        *,
        session_id: str | None = None,
        state: AgentState | None = None,
    ) -> str:
        """Execute the full agent loop for *user_input*.

        Parameters
        ----------
        user_input:
            The user's message.
        session_id:
            If provided, load conversation history from the named
            persistent session, append the user message, run the loop,
            and persist the updated state back to disk.
        state:
            An in-memory AgentState to use for this turn.  When
            provided (e.g. by the REPL for ephemeral mode), the
            state is mutated in place across turns — history is
            retained within the REPL session but NOT persisted to
            disk.  Takes precedence over *session_id*.
        """
        if state is not None:
            # --- In-memory state (REPL ephemeral or explicit) ---
            state.max_turns = self.max_turns
            state.begin_query()
            return self._runtime.run(state, user_input, reset=False)

        if session_id is not None:
            # --- Persistent session path ---
            try:
                state = self._session_manager.load(session_id)
            except FileNotFoundError:
                return (
                    f"Session '{session_id}' not found. "
                    f"Use --list to see available sessions."
                )
            state.max_turns = self.max_turns
            state.begin_query()
            # Sync context budget from persisted state
            self._context_manager.max_context_tokens = getattr(
                state, "max_context_tokens", self._context_manager.max_context_tokens
            )

            # Inject session memory as context on the first turn of a session
            # (when there is no prior conversation history).
            if not state.messages:
                memory_context = self._memory_manager.get_summary(
                    session_id, max_entries=10
                )
                if memory_context:
                    augmented_input = (
                        f"[Session memory — use this context for the conversation]\n"
                        f"{memory_context}\n\n"
                        f"[User message]\n{user_input}"
                    )
                else:
                    augmented_input = user_input
            else:
                augmented_input = user_input

            result = self._runtime.run(state, augmented_input, reset=False)
            # Persist after every user turn so a crash / Ctrl-C
            # only loses the very last response at worst.
            self._session_manager.save(session_id, state)
            return result

        # --- One-shot path (no state, no session — fresh every time) ---
        state = AgentState(max_turns=self.max_turns)
        state.begin_query()
        return self._runtime.run(state, user_input)

    # ------------------------------------------------------------------
    # Session management helpers (exposed for the REPL / CLI)
    # ------------------------------------------------------------------

    def create_session(self, name: str) -> str:
        """Create a new persistent session and return its ID."""
        sid = self._session_manager.create(name)
        # Initialise an empty memory record for this session window
        self._memory_manager.create(sid, name)
        return sid

    def list_sessions(self) -> list[dict]:
        """Return summaries of all persistent sessions."""
        return self._session_manager.list_sessions()

    def delete_session(self, session_id: str) -> None:
        """Delete a persistent session and its memory from disk."""
        self._session_manager.delete(session_id)
        self._memory_manager.delete(session_id)

    def get_session_summary(self, session_id: str) -> dict | None:
        """Return metadata for *session_id*, or None."""
        return self._session_manager.get_summary(session_id)

    # ------------------------------------------------------------------
    # Memory helpers — exposed for the REPL / CLI
    # ------------------------------------------------------------------

    def get_memory_summary(self, session_id: str) -> str:
        """Return a text summary of memories for *session_id*."""
        return self._memory_manager.get_summary(session_id)

    def add_memory(self, session_id: str, content: str,
                   category: str = "general", turn: int = 0,
                   session_name: str = "") -> dict | None:
        """Add a memory entry and return its dict representation."""
        entry = self._memory_manager.add_entry(
            session_id, content,
            category=category, turn=turn, session_name=session_name,
        )
        if entry is None:
            return None
        return entry.to_dict()

    def remove_memory(self, session_id: str, entry_id: str) -> bool:
        """Remove a memory entry by ID."""
        return self._memory_manager.remove_entry(session_id, entry_id)

    def list_memories(self, session_id: str) -> list[dict]:
        """List all memory entries for *session_id*."""
        mem = self._memory_manager.load(session_id)
        if mem is None:
            return []
        return [e.to_dict() for e in mem.entries]

    def get_memory_manager(self) -> MemoryManager:
        """Return the underlying MemoryManager (for direct access)."""
        return self._memory_manager

    # ------------------------------------------------------------------
    # Step history helpers — exposed for callers that want to inspect
    # what the agent did during a run.
    # ------------------------------------------------------------------

    def get_steps(self, state: AgentState) -> list[dict]:
        """Return all recorded steps as dicts (JSON-serialisable)."""
        return [s.to_dict() for s in state.steps]

    def get_step_summary(self, state: AgentState, turn: int) -> dict | None:
        """Return a compact human-readable summary of step *turn*."""
        step = state.get_step(turn)
        if step is None:
            return None
        return step.summary()

    # ------------------------------------------------------------------
    # Trace helpers — exposed for the REPL / CLI
    # ------------------------------------------------------------------

    def get_trace_summary(self, session_id: str) -> TraceSummary:
        """Return aggregated trace statistics for *session_id*."""
        return self.trace_store.get_summary(session_id)

    def get_trace_spans(
        self,
        session_id: str,
        *,
        tool_name: str | None = None,
        turn: int | None = None,
    ) -> list[TraceSpan]:
        """Return trace spans for *session_id*, with optional filters."""
        return self.trace_store.get_spans(
            session_id, tool_name=tool_name, turn=turn,
        )

    def export_trace(self, session_id: str, format: str = "json") -> str:
        """Export all trace spans for *session_id* as JSON or text."""
        return self.trace_store.export(session_id, format=format)

    def clear_trace(self, session_id: str) -> None:
        """Remove all trace data for *session_id*."""
        self.trace_store.clear(session_id)

    # ------------------------------------------------------------------
    # Interactive REPL
    # ------------------------------------------------------------------

    def repl(self, *, session_id: str | None = None) -> None:
        """Run an interactive read-eval-print loop.

        If *session_id* is provided, the REPL operates on that
        persistent session — each turn's history is saved to disk.
        """
        from session import Session

        session = Session(self, session_id=session_id)
        session.repl()


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == "__main__":
    from session import main

    main()
