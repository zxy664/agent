"""
Layer 1 — Rule-based memory filtering.

Fast, deterministic pre-filter that reduces the full memory corpus to a
ranked candidate set before more expensive semantic scoring runs.  Uses
only Python standard-library string operations — no network, no GPU, no
external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from memory_manager import MemoryEntry, MemoryManager


# ---------------------------------------------------------------------------
# Scoring configuration
# ---------------------------------------------------------------------------


@dataclass
class RuleScoringConfig:
    """Weights and thresholds for the Layer-1 rule scorer.

    Attributes
    ----------
    keyword_weight:
        Weight multiplier for keyword-overlap score (0-40 → multiplied).
        Default 1.0.
    category_match_bonus:
        Bonus added when entry.category appears in the user's category
        hint list.  Default 25.
    category_general_boost:
        Smaller bonus for "general" category entries when categories are
        specified (they're weakly relevant).  Default 5.
    session_affinity_bonus:
        Bonus for entries belonging to the *current* session.  Default 10.
    importance_weight:
        Each point above / below 3 adds this many points.  Default 6
        (range -12 to +12).
    time_decay_lambda:
        Exponential decay coefficient.  0 = no decay; larger values make
        older memories drop faster.  ``score *= exp(-lambda * age_days)``.
        Default 0.01 (half-life ≈ 69 days).
    time_decay_enabled:
        When False, time decay is entirely skipped.  Default True.
    keyword_cap:
        Hard ceiling for the raw keyword score component.  Default 40.
    substring_min_len:
        Minimum query-word length for substring matching.  Shorter words
        cause too many false positives.  Default 3.
    """

    keyword_weight: float = 1.0
    category_match_bonus: float = 25.0
    category_general_boost: float = 5.0
    session_affinity_bonus: float = 10.0
    importance_weight: float = 6.0
    time_decay_lambda: float = 0.01
    time_decay_enabled: bool = True
    keyword_cap: float = 40.0
    substring_min_len: int = 3


# ---------------------------------------------------------------------------
# Layer-1 filter
# ---------------------------------------------------------------------------


@dataclass
class ScoredEntry:
    """A memory entry with its Layer-1 relevance score and metadata.

    Used as the intermediate representation between Layer 1 and downstream
    layers.
    """

    session_id: str
    session_name: str
    entry: MemoryEntry
    score: float
    score_breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "entry": self.entry.to_dict(),
            "score": self.score,
            "score_breakdown": self.score_breakdown,
        }


class Layer1RuleFilter:
    """Rule-based memory pre-filter with scoring.

    Parameters
    ----------
    memory_manager:
        The MemoryManager instance that holds all sessions' memories.
    config:
        Tunable weights and thresholds.
    """

    def __init__(
        self,
        memory_manager: MemoryManager,
        config: RuleScoringConfig | None = None,
    ) -> None:
        self._mgr = memory_manager
        self.config = config or RuleScoringConfig()
        self._now = datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter_and_score(
        self,
        query: str,
        *,
        current_session_id: str | None = None,
        categories: list[str] | None = None,
        max_candidates: int = 50,
        min_score: float = 1.0,
    ) -> list[ScoredEntry]:
        """Run rule-based filtering on all sessions' memories.

        Parameters
        ----------
        query:
            The user's current input text.
        current_session_id:
            If set, entries from this session get an affinity bonus.
        categories:
            Category hints derived from the query (e.g. "preference").
            If ``None``, no category bonus is applied.
        max_candidates:
            Maximum number of candidates to return.
        min_score:
            Drop entries scoring below this absolute floor.

        Returns
        -------
        list[ScoredEntry]
            Candidates sorted by descending ``score``, trimmed to
            *max_candidates*.
        """
        query_lower = query.lower()
        query_words = self._tokenize(query_lower)

        scored: list[ScoredEntry] = []
        for sid, sname, entry in self._mgr.get_all_entries():
            result = self._score_one(
                query_words,
                query_lower,
                entry,
                sid,
                sname,
                current_session_id,
                categories,
            )
            if result is None:
                continue
            if result.score < min_score:
                continue
            scored.append(result)

        # Sort descending by score
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:max_candidates]

    # ------------------------------------------------------------------
    # Per-entry scoring
    # ------------------------------------------------------------------

    def _score_one(
        self,
        query_words: set[str],
        query_lower: str,
        entry: MemoryEntry,
        session_id: str,
        session_name: str,
        current_session_id: str | None,
        categories: list[str] | None,
    ) -> ScoredEntry | None:
        """Score a single memory entry against the query.

        Returns ``None`` when the entry has zero relevance (no keyword
        match and no category hint).
        """
        cfg = self.config
        breakdown: dict[str, float] = {}
        content_lower = entry.content.lower()

        # ---- keyword overlap ----
        keyword_score = self._keyword_score(query_words, content_lower, cfg)
        breakdown["keyword"] = keyword_score

        # ---- category match ----
        cat_score = self._category_score(categories, entry.category, cfg)
        breakdown["category"] = cat_score

        # If neither keywords nor category hints connect, skip this entry
        # entirely — it saves downstream work and reduces noise.
        if keyword_score == 0.0 and cat_score == 0.0:
            return None

        # ---- session affinity ----
        aff_score = 0.0
        if current_session_id and session_id == current_session_id:
            aff_score = cfg.session_affinity_bonus
        breakdown["session_affinity"] = aff_score

        # ---- importance ----
        imp_score = (entry.importance - 3) * cfg.importance_weight
        breakdown["importance"] = imp_score

        # ---- time decay (multiplicative) ----
        raw_score = keyword_score + cat_score + aff_score + imp_score
        decay = self._time_decay(entry.timestamp, cfg)
        breakdown["time_decay"] = decay
        final_score = raw_score * decay

        return ScoredEntry(
            session_id=session_id,
            session_name=session_name,
            entry=entry,
            score=final_score,
            score_breakdown=breakdown,
        )

    # ------------------------------------------------------------------
    # Scoring sub-functions
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Split *text* into a set of tokens (min length 2).

        Handles both Latin (whitespace-split) and CJK (character-bigram)
        text so that Chinese / Japanese / Korean queries match correctly.
        """
        tokens: set[str] = set()

        # --- Latin / whitespace-delimited tokens ---
        for w in text.split():
            w = w.strip(".,;:!?()[]{}\"'/\\-_*#@")
            if len(w) >= 2:
                tokens.add(w.lower())

        # --- CJK character bigrams ---
        cjk_run: list[str] = []
        for ch in text:
            if '一' <= ch <= '鿿' or '぀' <= ch <= 'ヿ' or '가' <= ch <= '힯':
                cjk_run.append(ch)
            else:
                # Flush accumulated CJK run
                if len(cjk_run) >= 2:
                    for i in range(len(cjk_run) - 1):
                        tokens.add(''.join(cjk_run[i:i + 2]))
                elif len(cjk_run) == 1:
                    # Single CJK char — still useful for matching
                    tokens.add(cjk_run[0])
                cjk_run.clear()
        # Flush trailing CJK run
        if len(cjk_run) >= 2:
            for i in range(len(cjk_run) - 1):
                tokens.add(''.join(cjk_run[i:i + 2]))
        elif len(cjk_run) == 1:
            tokens.add(cjk_run[0])

        return tokens

    @staticmethod
    def _keyword_score(
        query_words: set[str],
        content_lower: str,
        cfg: RuleScoringConfig,
    ) -> float:
        """Compute keyword-relevance score (0 .. keyword_cap)."""
        # Tokenize content the same way as query (CJK-aware).
        content_words = Layer1RuleFilter._tokenize(content_lower)
        exact_hits = len(query_words & content_words)

        # Substring hits — each query word appears somewhere in the content.
        # Only applies to words ≥ substring_min_len to avoid noise.
        substring_hits = 0
        for qw in query_words:
            if len(qw) >= cfg.substring_min_len and qw in content_lower:
                substring_hits += 1

        # Dedup: don't double-count words that matched both ways
        effective_hits = max(exact_hits, substring_hits)

        raw = effective_hits * 8.0 * cfg.keyword_weight
        return min(raw, cfg.keyword_cap)

    @staticmethod
    def _category_score(
        hint_categories: list[str] | None,
        entry_category: str,
        cfg: RuleScoringConfig,
    ) -> float:
        """Compute the category-match bonus."""
        if not hint_categories:
            return 0.0
        if entry_category in hint_categories:
            return cfg.category_match_bonus
        if entry_category == "general":
            return cfg.category_general_boost
        return 0.0

    @staticmethod
    def _time_decay(timestamp: str | None, cfg: RuleScoringConfig) -> float:
        """Compute the multiplicative time-decay factor (0..1)."""
        if not cfg.time_decay_enabled or not timestamp:
            return 1.0

        try:
            # Support ISO-8601 with and without timezone
            ts = timestamp.replace("Z", "+00:00")
            entry_time = datetime.fromisoformat(ts)
            if entry_time.tzinfo is None:
                entry_time = entry_time.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            age_days = (now - entry_time).total_seconds() / 86400.0
            if age_days < 0:
                return 1.0  # clock skew — don't penalize
            return math.exp(-cfg.time_decay_lambda * age_days)
        except (ValueError, TypeError):
            return 1.0  # unparseable timestamp — no decay


# ---------------------------------------------------------------------------
# Category hint inference
# ---------------------------------------------------------------------------

# Simple keyword-to-category mapping.  When the query contains a word in
# the keys below, the corresponding categories are activated as hints for
# the layer-1 scorer.
#
# This can be extended or replaced by an LLM-based classifier in Phase 3
# for higher accuracy.

CATEGORY_HINT_MAP: dict[str, list[str]] = {
    "偏好": ["preference"],
    "prefer": ["preference"],
    "喜欢": ["preference"],
    "习惯": ["preference"],
    "记住": ["preference", "decision"],
    "remember": ["preference", "decision"],
    "决定": ["decision"],
    "decide": ["decision"],
    "decision": ["decision"],
    "事实": ["fact"],
    "fact": ["fact"],
    "数据": ["fact", "data"],
    "data": ["fact", "data"],
    "代码": ["code"],
    "code": ["code"],
    "编程": ["code"],
    "python": ["code"],
    "天气": ["weather"],
    "weather": ["weather"],
    "任务": ["task"],
    "task": ["task"],
    "todo": ["task"],
    "配置": ["config"],
    "config": ["config"],
    "会议": ["meeting"],
    "meeting": ["meeting"],
}


def infer_categories(query: str) -> list[str]:
    """Infer category hints from the user query via keyword lookup.

    Returns a deduplicated list of category tags, or an empty list when
    no keywords match.
    """
    query_lower = query.lower()
    found: set[str] = set()
    # Check Chinese keywords
    for keyword, cats in CATEGORY_HINT_MAP.items():
        if keyword in query_lower:
            found.update(cats)
    return list(found)
