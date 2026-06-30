"""
Memory recall — multi-layer retrieval pipeline for conversational memory.

Layers
------
1. **Rule-based filtering** — fast, deterministic keyword + category + time-decay.
2. **Semantic recall** (Phase 2) — embedding-based vector similarity.
3. **LLM re-rank** (Phase 3) — fine-grained relevance discrimination.

The pipeline is exposed through :class:`RecallPipeline`, which orchestrates
the layers and returns a ranked list of :class:`MemoryEntry` results ready
for context injection.
"""

from recall.pipeline import RecallPipeline, RecallConfig, RecallResult

__all__ = ["RecallPipeline", "RecallConfig", "RecallResult"]
