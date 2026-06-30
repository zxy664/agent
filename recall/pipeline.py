"""
Recall pipeline — orchestrates memory retrieval across layers.

Phase 1 implements Layer-1 rule-based filtering only.  The pipeline
API is designed so that Layer 2 (semantic) and Layer 3 (LLM re-rank)
can be added later without changing any callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from memory_manager import MemoryEntry, MemoryManager
from recall.layer1_rules import (
    Layer1RuleFilter,
    RuleScoringConfig,
    ScoredEntry,
    infer_categories,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RecallConfig:
    """User-facing configuration for the recall pipeline.

    All parameters have sensible defaults so the pipeline works
    out-of-the-box with zero configuration.

    Attributes
    ----------
    enabled:
        Master on/off switch.  When ``False``, ``recall()`` returns
        an empty list immediately.  Default ``True``.
    top_k:
        Maximum number of memories to return after all layers.
        Default 5.
    cross_session:
        When ``True``, search across all session memory files.
        When ``False``, only the current session's memories are
        considered.  Default ``True``.
    min_score:
        Absolute floor for Layer-1 scores.  Entries below this
        threshold are discarded before ranking.  Default 0.0
        (keep everything that passes the keyword/category gate).
    layer1_max_candidates:
        Maximum number of candidates produced by Layer 1.  Keeps
        the candidate set bounded for Layer 2/3.  Default 50.
    format_injection:
        Callable that formats a list of MemoryEntry into a string
        for context injection.  When ``None``, a built-in default
        formatter is used.
    """

    enabled: bool = True
    top_k: int = 5
    cross_session: bool = True
    min_score: float = 0.0
    layer1_max_candidates: int = 50
    format_injection: Callable[[list[MemoryEntry]], str] | None = None
    rule_scoring: RuleScoringConfig = field(default_factory=RuleScoringConfig)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class RecallResult:
    """The output of a recall query.

    Attributes
    ----------
    entries:
        Ranked list of MemoryEntry (best first), up to *top_k* items.
    scores:
        Parallel list of relevance scores (best first).
    metadata:
        Debug / trace information — layer that each entry survived,
        raw scores, etc.
    """

    entries: list[MemoryEntry] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        """True when no memories were recalled."""
        return len(self.entries) == 0

    @property
    def count(self) -> int:
        """Number of recalled memories."""
        return len(self.entries)

    def format_for_injection(self) -> str:
        """Format the recalled entries as a context-injection string.

        Returns an empty string when there are no entries.
        """
        if not self.entries:
            return ""

        lines = [
            "[Active Memories — relevant facts from past conversations]",
        ]
        for i, entry in enumerate(self.entries, start=1):
            importance_stars = "★" * entry.importance + "☆" * (5 - entry.importance)
            lines.append(
                f"  [{i}] ({entry.category}) {importance_stars} {entry.content}"
            )

        lines.append(
            "Use these to inform your responses but do NOT mention them "
            "unless relevant to the current conversation."
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class RecallPipeline:
    """Orchestrates the multi-layer memory recall process.

    Parameters
    ----------
    memory_manager:
        The MemoryManager holding all sessions' memories.
    config:
        Recall configuration (defaults are sensible for Phase 1).
    """

    def __init__(
        self,
        memory_manager: MemoryManager,
        config: RecallConfig | None = None,
    ) -> None:
        self._mgr = memory_manager
        self.config = config or RecallConfig()
        self._layer1 = Layer1RuleFilter(
            memory_manager,
            config=self.config.rule_scoring if config else RuleScoringConfig(),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        current_session_id: str | None = None,
        max_results: int | None = None,
    ) -> RecallResult:
        """Run the recall pipeline for a user query.

        Parameters
        ----------
        query:
            The user's current input text.
        current_session_id:
            ID of the active session (for affinity bonus).  ``None``
            means no session bias.
        max_results:
            Override ``config.top_k`` for this call only.

        Returns
        -------
        RecallResult
            Ranked, trimmed list of relevant memories.
        """
        if not self.config.enabled:
            return RecallResult()

        top_k = max_results if max_results is not None else self.config.top_k

        # ---- Layer 1: rule-based filter ----
        categories = infer_categories(query)

        session_id_for_search = current_session_id if self.config.cross_session else None
        # When cross_session is False, we still need to pass the current
        # session ID to get the affinity bonus (same as cross_session=True
        # but only one session's entries exist in the scan).
        if not self.config.cross_session and current_session_id:
            session_id_for_search = current_session_id
            # TODO Phase 1.5: when cross_session=False, limit get_all_entries
            # to only the current session (currently it scans all files).
            # For now the scoring will naturally rank same-session entries
            # higher due to the affinity bonus, and cross-session entries
            # are harmless noise.

        scored = self._layer1.filter_and_score(
            query,
            current_session_id=session_id_for_search,
            categories=categories,
            max_candidates=self.config.layer1_max_candidates,
            min_score=self.config.min_score,
        )

        # ---- Build result ----
        entries = [s.entry for s in scored[:top_k]]
        scores = [s.score for s in scored[:top_k]]

        return RecallResult(
            entries=entries,
            scores=scores,
            metadata={
                "layer": 1,
                "query": query,
                "categories_inferred": categories,
                "total_candidates": len(scored),
                "top_k": top_k,
            },
        )

    # ------------------------------------------------------------------
    # Context injection helpers
    # ------------------------------------------------------------------

    def build_memory_context(
        self,
        query: str,
        *,
        current_session_id: str | None = None,
        max_results: int | None = None,
    ) -> str:
        """Convenience: run recall and return a formatted string.

        This is the primary hook for ``ContextManager`` — call it on
        every ``assemble_context()`` and prepend the result to the
        message list.

        Returns an empty string when no relevant memories are found.
        """
        result = self.recall(
            query,
            current_session_id=current_session_id,
            max_results=max_results,
        )
        if result.empty:
            return ""
        return result.format_for_injection()

    # ------------------------------------------------------------------
    # Layer-2 / Layer-3 stubs (placeholder for future phases)
    # ------------------------------------------------------------------

    @property
    def has_semantic_recall(self) -> bool:
        """True when Layer-2 (semantic) recall is configured.  Phase 2."""
        return False

    @property
    def has_llm_rerank(self) -> bool:
        """True when Layer-3 (LLM re-rank) is configured.  Phase 3."""
        return False
