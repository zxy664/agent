"""
Context management for the agent — system prompt, message building, and compression.

Responsible for constructing the conversation context that is sent to the LLM on
each turn.  When the estimated token count exceeds a configurable limit, applies
deterministic compression (truncation of old tool results, dropping old thinking
blocks, hard windowing of oldest turns) to keep the context within budget.

The raw ``AgentState.messages`` are *never* mutated — compression produces a
filtered view for the current LLM call only.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from recall.pipeline import RecallPipeline

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a helpful AI assistant with access to tools.

Available tools:
  - calculator: evaluate math expressions (+, -, *, /, **, %, //)
  - search: search the web for factual or up-to-date information
  - get_weather: look up current weather by city name
  - read_file / write_file / list_directory: file system access
  - get_current_time: current date and time in ISO-8601
  - add_memory: remember a fact, preference, or decision for future recall
  - recall_memories: search past conversation memories for relevant context

Follow these rules for every response:
1. If you can answer the user directly with your own knowledge, reply with plain text — no tool calls needed.
2. If answering requires real-time data, computation, or file access, call the appropriate tool.
3. If the user asks about weather, current events, or facts you're unsure about, use the search or get_weather tools.
4. After receiving tool results, decide your next step:
   - Have enough information? -> write a final text response answering the user.
   - Need more data from another tool? -> call the next tool and continue the loop.
5. Always explain what you're doing. When a tool returns an error, tell the user clearly.
6. Be concise. Don't narrate tool results verbatim unless the user asks for details.
7. When the user shares a preference, decision, or important fact, use add_memory to remember it.
8. When you need context from past conversations, use recall_memories to search for relevant memories."""


def make_initial_messages(user_input: str) -> list[dict]:
    """Build the initial message list for a new user query."""
    return [{"role": "user", "content": user_input}]


def make_tool_result_block(tool_use_id: str, result_str: str) -> dict:
    """Build a single tool_result content block."""
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": result_str,
    }


# ============================================================================
# ContextManager
# ============================================================================


class ContextManager:
    """Assembles and compresses conversation context for LLM calls.

    Determines what messages to include in the context window on each turn.
    When the estimated token count exceeds *max_context_tokens*, applies
    deterministic compression in phases:

    1. Truncate tool results in old turns.
    2. Drop thinking blocks from old turns.
    3. Hard window — remove oldest turn-pairs until under budget.

    Tool_use / tool_result pairing is always preserved: when a turn is
    removed, both the assistant message (with its tool_use blocks) and the
    following user message (with the corresponding tool_result blocks) are
    removed together.

    Parameters
    ----------
    max_context_tokens:
        Soft ceiling for the context window.  Compression triggers when
        the estimated token count exceeds this value.  Default 100 000.
    recent_turns_full:
        Number of most-recent turns to keep entirely unmodified.
        Default 3.
    max_tool_result_chars:
        Maximum characters for a truncated tool result in old turns.
        The first *max_tool_result_chars* characters are kept, and
        ``"... [truncated]"`` is appended.  Default 2 000.
    keep_thinking_turns:
        Number of most-recent turns for which thinking blocks are kept.
        Thinking in older turns is dropped.  Default 3.
    token_estimate_chars_per_token:
        Character-to-token ratio used for rough token estimation.
        A slightly conservative value (e.g. 3.5) overestimates token
        counts so compression triggers early — safer than hitting a
        real context limit.  Default 3.5.
    max_single_block_chars:
        Safety cap for any single block (even in recent turns).
        Blocks longer than this are always truncated to prevent a
        single huge result from blowing the budget.  Default 50 000.
    """

    def __init__(
        self,
        max_context_tokens: int = 100_000,
        recent_turns_full: int = 3,
        max_tool_result_chars: int = 2_000,
        keep_thinking_turns: int = 3,
        token_estimate_chars_per_token: float = 3.5,
        max_single_block_chars: int = 50_000,
        enable_summarization: bool = True,
        summarize_max_turns_per_batch: int = 5,
        min_summarize_turns: int = 4,
        recall_pipeline: RecallPipeline | None = None,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.recent_turns_full = recent_turns_full
        self.max_tool_result_chars = max_tool_result_chars
        self.keep_thinking_turns = keep_thinking_turns
        self.token_estimate_chars_per_token = token_estimate_chars_per_token
        self.max_single_block_chars = max_single_block_chars
        # Progressive summarization
        self.enable_summarization = enable_summarization
        self.summarize_max_turns_per_batch = summarize_max_turns_per_batch
        self.min_summarize_turns = min_summarize_turns
        self._summarize_callback: Callable[[str], str] | None = None
        # Memory recall pipeline
        self.recall_pipeline = recall_pipeline

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assemble_context(
        self, state: Any, *, user_query: str = ""
    ) -> list[dict[str, Any]]:
        """Build the message list to send to the LLM for the current turn.

        Takes an ``AgentState`` and returns a (possibly compressed) list
        of messages.  The raw ``state.messages`` are never mutated —
        compression produces a filtered copy.

        When *state* carries a non-empty ``summary`` (progressive context
        summarization), it is prepended as a system-level context message
        so the LLM retains awareness of older conversations without their
        full raw history.

        When *user_query* is provided and a recall pipeline is configured,
        relevant memories are recalled and injected as an early context
        message.
        """
        messages: list[dict[str, Any]] = list(state.messages)
        if not messages:
            return []

        # Always apply safety cap to individual blocks first.
        messages = [self._cap_single_block_limits(m) for m in messages]

        # ---- inject progressive summary if available ----
        summary = getattr(state, "summary", "") or ""
        result = self._build_summary_context(messages, summary)

        # ---- inject recalled memories ----
        if user_query and self.recall_pipeline is not None:
            session_id = getattr(state, "session_id", None) or None
            memory_context = self.recall_pipeline.build_memory_context(
                user_query,
                current_session_id=session_id,
            )
            if memory_context:
                # Insert recalled memories right after the first user
                # message (or at position 0 if there isn't one).
                mem_msg = {
                    "role": "user",
                    "content": memory_context,
                }
                if (
                    result
                    and result[0]["role"] == "user"
                    and self._is_text_only_user(result[0])
                ):
                    result.insert(1, mem_msg)
                else:
                    result.insert(0, mem_msg)

        total = self.estimate_tokens(result)
        if total <= self.max_context_tokens:
            return result

        return self._assemble_compressed(result, state, summary)

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Estimate the total token count for a list of messages.

        Uses a character-based heuristic (``len(text) / chars_per_token``)
        plus fixed overhead per message and per tool block.  This is a
        rough estimate — it errs on the side of overcounting so that
        compression triggers conservatively.
        """
        total = 0
        for msg in messages:
            total += self._estimate_message_tokens(msg)
        return total

    # ------------------------------------------------------------------
    # Summarization callback
    # ------------------------------------------------------------------

    def set_summarize_callback(self, callback: Callable[[str], str]) -> None:
        """Set the LLM callback used for context summarization.

        The callback receives a prompt string and must return the
        summarized text.  Typically wired to ``Runtime.summarize()``.
        """
        self._summarize_callback = callback

    # ------------------------------------------------------------------
    # Summary context helpers
    # ------------------------------------------------------------------

    def _build_summary_context(
        self,
        messages: list[dict[str, Any]],
        summary: str,
    ) -> list[dict[str, Any]]:
        """Prepend the progressive summary as a context message if non-empty."""
        if not summary.strip():
            return list(messages)

        context_msg = {
            "role": "user",
            "content": (
                "[Prior conversation context — this is a summary of earlier "
                "turns that have been compressed to save context space. "
                "Use this context to inform your responses but do NOT "
                "repeat or narrate this summary to the user unless asked.]\n\n"
                f"{summary.strip()}"
            ),
        }
        # Insert after the initial user message (if one exists) so that
        # the summary sits early in the context but doesn't displace the
        # very first user query.
        result = list(messages)
        if (
            result
            and result[0]["role"] == "user"
            and self._is_text_only_user(result[0])
        ):
            result.insert(1, context_msg)
        else:
            result.insert(0, context_msg)
        return result


    def _turns_to_text(
        self, turn_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]]
    ) -> str:
        """Convert turn-pairs to a compact text representation for summarization."""
        lines: list[str] = []
        for i, (asst_msg, user_msg) in enumerate(turn_pairs):
            lines.append(f"--- Turn {i + 1} ---")

            # Assistant content
            content = asst_msg.get("content", "")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type", "")
                    if btype == "text":
                        lines.append(f"Assistant: {block.get('text', '')}")
                    elif btype == "tool_use":
                        lines.append(
                            f"[Called tool: {block.get('name', '')} "
                            f"with {json.dumps(block.get('input', {}), ensure_ascii=False)}]"
                        )
                    elif btype in ("thinking", "redacted_thinking"):
                        pass  # Skip thinking in summaries
            elif isinstance(content, str):
                lines.append(f"Assistant: {content}")

            # User (tool result) content
            if user_msg is not None:
                ucontent = user_msg.get("content", "")
                if isinstance(ucontent, list):
                    for block in ucontent:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "tool_result":
                            result_text = str(block.get("content", ""))
                            # Truncate long results in the summary prompt
                            if len(result_text) > 500:
                                result_text = result_text[:500] + "... [truncated]"
                            lines.append(f"Tool result: {result_text}")
                        elif block.get("type") == "text":
                            lines.append(f"User: {block.get('text', '')}")
                elif isinstance(ucontent, str):
                    lines.append(f"User: {ucontent}")

        return "\n".join(lines)

    def _summarize_old_turns(
        self,
        state: Any,
        old_turn_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]],
    ) -> str | None:
        """Summarize old turn-pairs and merge into the running summary.

        Returns the new combined summary string, or ``None`` if
        summarization is unavailable or fails.
        """
        if not self._summarize_callback or not old_turn_pairs:
            return None

        conversation_text = self._turns_to_text(old_turn_pairs)
        if not conversation_text.strip():
            return None

        existing_summary = getattr(state, "summary", "") or ""

        if existing_summary.strip():
            prompt = (
                "You are a conversation summarizer. Below is an EXISTING summary of "
                "older conversations, followed by NEW conversation turns that need to "
                "be merged in.\n\n"
                f"=== EXISTING SUMMARY ===\n{existing_summary.strip()}\n\n"
                f"=== NEW TURNS ===\n{conversation_text}\n\n"
                "Update the existing summary by incorporating key new information "
                "from the new turns. Keep the combined summary concise (max 500 words). "
                "Focus on:\n"
                "- User preferences, background, and explicit requests\n"
                "- Decisions made and tasks completed\n"
                "- Important facts, code, or data shared\n"
                "- Ongoing tasks or unresolved items\n\n"
                "Updated summary:"
            )
        else:
            prompt = (
                "You are a conversation summarizer. Summarize the following "
                "conversation turns concisely (max 500 words). Focus on:\n"
                "- User preferences, background, and explicit requests\n"
                "- Decisions made and tasks completed\n"
                "- Important facts, code, or data shared\n"
                "- Ongoing tasks or unresolved items\n\n"
                f"=== CONVERSATION ===\n{conversation_text}\n\n"
                "Summary:"
            )

        try:
            new_summary = self._summarize_callback(prompt)
            if new_summary and new_summary.strip():
                return new_summary.strip()
            return None
        except Exception:
            return None

    def _assemble_compressed(
        self, messages: list[dict[str, Any]], state: Any, _summary: str = ""
    ) -> list[dict[str, Any]]:
        """Build a compressed message list when over budget.

        Phases:
        1. Identify turn boundaries.
        2. For old turns, truncate tool results and drop thinking.
        3. If still over budget AND summarization is enabled, summarize
           the oldest turns and merge into state.summary instead of
           dropping them blindly.
        4. Re-estimate; if still over budget, apply hard window as last
           resort.
        """
        # ---- identify turn boundaries ----
        initial_user_msg: dict[str, Any] | None = None
        turn_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

        i = 0
        if (
            messages
            and messages[0]["role"] == "user"
            and self._is_text_only_user(messages[0])
        ):
            initial_user_msg = messages[0]
            i = 1

        trailing_msgs: list[dict[str, Any]] = []
        while i < len(messages):
            if messages[i]["role"] == "assistant":
                asst_msg = messages[i]
                user_msg: dict[str, Any] | None = None
                if (
                    i + 1 < len(messages)
                    and messages[i + 1]["role"] == "user"
                ):
                    user_msg = messages[i + 1]
                    i += 1
                turn_pairs.append((asst_msg, user_msg))
            else:
                trailing_msgs.append(messages[i])
            i += 1

        N = len(turn_pairs)

        # ---- build result with soft compression on old turns ----
        result: list[dict[str, Any]] = []
        if initial_user_msg is not None:
            result.append(initial_user_msg)

        old_turn_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

        for idx, (asst_msg, user_msg) in enumerate(turn_pairs):
            turn_num = idx + 1  # 1-indexed
            is_recent = turn_num > N - self.recent_turns_full

            if is_recent:
                result.append(asst_msg)
                if user_msg is not None:
                    result.append(user_msg)
            else:
                compressed_asst = self._compress_assistant_message(asst_msg, idx)
                compressed_user = (
                    self._compress_user_message(user_msg)
                    if user_msg is not None
                    else None
                )
                old_turn_pairs.append((compressed_asst, compressed_user))
                result.append(compressed_asst)
                if compressed_user is not None:
                    result.append(compressed_user)

        result.extend(trailing_msgs)

        # ---- Phase 3: summarize oldest turns if still over budget ----
        if (
            self.estimate_tokens(result) > self.max_context_tokens
            and self.enable_summarization
            and self._summarize_callback is not None
            and len(old_turn_pairs) >= self.min_summarize_turns
        ):
            batch = old_turn_pairs[: self.summarize_max_turns_per_batch]
            new_summary = self._summarize_old_turns(state, batch)
            if new_summary is not None:
                try:
                    state.summary = new_summary
                except AttributeError:
                    pass

                # Rebuild result: remove summarized turns, inject summary.
                kept_old = old_turn_pairs[self.summarize_max_turns_per_batch:]
                result = []
                if initial_user_msg is not None:
                    result.append(initial_user_msg)
                result = self._build_summary_context(result, new_summary)
                for asst_msg, user_msg in kept_old:
                    result.append(asst_msg)
                    if user_msg is not None:
                        result.append(user_msg)
                for idx, (asst_msg, user_msg) in enumerate(turn_pairs):
                    turn_num = idx + 1
                    if turn_num > N - self.recent_turns_full:
                        result.append(asst_msg)
                        if user_msg is not None:
                            result.append(user_msg)
                # Filter out old summary-context messages to avoid duplicates.
                result.extend(
                    m for m in trailing_msgs
                    if not self._is_summary_context_msg(m)
                )

        # ---- Phase 4: hard window if still over budget ----
        if self.estimate_tokens(result) > self.max_context_tokens:
            result = self._apply_hard_window(result, initial_user_msg is not None)

        return result

    def _apply_hard_window(
        self,
        messages: list[dict[str, Any]],
        has_initial_user: bool,
    ) -> list[dict[str, Any]]:
        """Remove oldest turn-pairs from the front until under budget.

        A turn-pair is an assistant message optionally followed by a
        user (tool_result) message.  The initial user message (if any)
        is removed last — it is the most important anchor.
        """
        start = 1 if has_initial_user else 0

        # Work on a copy so we can mutate indices.
        result = list(messages)

        while self.estimate_tokens(result) > self.max_context_tokens:
            # Must have at least one turn-pair remaining.
            if len(result) - start < 1:
                break

            # Find the next assistant message (start of a turn-pair).
            removed = False
            for i in range(start, len(result)):
                if result[i]["role"] == "assistant":
                    # Remove the assistant message.
                    del result[i]
                    # If the next message is a user with tool results,
                    # remove it as well (maintains tool_use/tool_result
                    # pairing).
                    if i < len(result) and result[i]["role"] == "user":
                        del result[i]
                    removed = True
                    break

            if not removed:
                # No more turn-pairs to remove — give up.
                break

        return result

    # ------------------------------------------------------------------
    # Per-message compressors
    # ------------------------------------------------------------------

    def _compress_assistant_message(
        self, msg: dict[str, Any], _turn_index: int
    ) -> dict[str, Any]:
        """Return a copy of an assistant message with thinking blocks dropped."""
        content = msg.get("content", "")
        if not isinstance(content, list):
            return msg

        filtered_blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                filtered_blocks.append(block)
                continue
            btype = block.get("type", "")
            if btype in ("thinking", "redacted_thinking"):
                # Drop thinking from old turns.
                continue
            filtered_blocks.append(block)

        return {**msg, "content": filtered_blocks}

    def _compress_user_message(
        self, msg: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a copy of a user message with tool results truncated."""
        content = msg.get("content", "")
        if not isinstance(content, list):
            return msg

        truncated_blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                truncated_blocks.append(block)
                continue
            btype = block.get("type", "")
            if btype == "tool_result":
                truncated_blocks.append(self._truncate_tool_result(block))
            else:
                truncated_blocks.append(block)

        return {**msg, "content": truncated_blocks}

    def _truncate_tool_result(self, block: dict[str, Any]) -> dict[str, Any]:
        """Truncate a tool_result block to max_tool_result_chars."""
        content = str(block.get("content", ""))
        if len(content) <= self.max_tool_result_chars:
            return block

        truncated = (
            content[: self.max_tool_result_chars]
            + f"\n... [truncated — {len(content) - self.max_tool_result_chars} more chars]"
        )
        return {**block, "content": truncated}

    def _cap_single_block_limits(
        self, msg: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply the safety cap to every block in a message.

        Even in recent turns, a single enormous block (e.g. a 10 MB log
        file read) could exceed the budget on its own.  This safeguard
        truncates it regardless of recency.
        """
        content = msg.get("content", "")
        if not isinstance(content, list):
            return msg

        capped_blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                capped_blocks.append(block)
                continue
            btype = block.get("type", "")
            if btype == "tool_result":
                capped_blocks.append(
                    self._truncate_tool_result_safety(block)
                )
            elif btype == "text":
                text = str(block.get("text", ""))
                if len(text) > self.max_single_block_chars:
                    capped_blocks.append({
                        **block,
                        "text": (
                            text[: self.max_single_block_chars]
                            + f"\n... [truncated — {len(text) - self.max_single_block_chars} more chars]"
                        ),
                    })
                else:
                    capped_blocks.append(block)
            else:
                capped_blocks.append(block)

        return {**msg, "content": capped_blocks}

    def _truncate_tool_result_safety(
        self, block: dict[str, Any]
    ) -> dict[str, Any]:
        """Safety-truncate a tool_result to max_single_block_chars."""
        content = str(block.get("content", ""))
        if len(content) <= self.max_single_block_chars:
            return block
        truncated = (
            content[: self.max_single_block_chars]
            + f"\n... [safety truncation — {len(content) - self.max_single_block_chars} more chars]"
        )
        return {**block, "content": truncated}

    # ------------------------------------------------------------------
    # Turn identification helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_text_only_user(msg: dict[str, Any]) -> bool:
        """Return True if the user message contains only text (no tool results)."""
        content = msg.get("content", "")
        if isinstance(content, str):
            return True
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    return False
            return True
        return False

    @staticmethod
    def _is_summary_context_msg(msg: dict[str, Any]) -> bool:
        """Return True if *msg* is a summary-context injection message."""
        if msg.get("role") != "user":
            return False
        content = msg.get("content", "")
        return isinstance(content, str) and content.startswith(
            "[Prior conversation context"
        )

    # ------------------------------------------------------------------
    # Token estimation
    # ------------------------------------------------------------------

    def _estimate_message_tokens(self, message: dict[str, Any]) -> int:
        """Estimate tokens for a single message (role overhead + content)."""
        total = 4  # role overhead, e.g. {"role":"user","content":...}
        content = message.get("content", "")
        if isinstance(content, str):
            total += max(1, int(len(content) / self.token_estimate_chars_per_token))
        elif isinstance(content, list):
            for block in content:
                total += self._estimate_block_tokens(block)
        return total

    def _estimate_block_tokens(self, block: Any) -> int:
        """Estimate tokens for a single content block."""
        if not isinstance(block, dict):
            return 0

        btype = block.get("type", "")
        ratio = self.token_estimate_chars_per_token

        if btype == "text":
            text = str(block.get("text", ""))
            return max(1, int(len(text) / ratio))

        elif btype == "tool_use":
            # Structural overhead (~20 tokens) + input JSON
            try:
                input_json = json.dumps(
                    block.get("input", {}), ensure_ascii=False
                )
            except (TypeError, ValueError):
                input_json = str(block.get("input", ""))
            return 20 + max(1, int(len(input_json) / ratio))

        elif btype == "tool_result":
            # Overhead (~15 tokens) + result content
            content = str(block.get("content", ""))
            return 15 + max(1, int(len(content) / ratio))

        elif btype in ("thinking", "redacted_thinking"):
            text = str(block.get("thinking", ""))
            return max(1, int(len(text) / ratio))

        # Unknown block type — minimal estimate.
        return 1
