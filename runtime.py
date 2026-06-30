"""
Runtime — LLM interaction and the core agent loop.

Orchestrates the multi-turn tool-use conversation:
  1. Call the LLM with the current message history.
  2. Parse the response into thinking / text / tool_calls via ParsedResponse.
  3. If the LLM returns text only -> done (return to user).
  4. If the LLM calls tools -> execute them, feed results back, loop.

Supports both Anthropic and OpenAI-compatible APIs.  Message history is
stored in Anthropic-format (content blocks) internally and converted
on-the-fly for OpenAI calls.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agent_step import AgentStep, TaskPlan, ToolCall, ToolCallResult
from context_manager import ContextManager, SYSTEM_PROMPT, make_tool_result_block
from memory_manager import MemoryManager, get_memory_manager
from provider import Provider, ProtocolType
from recall.pipeline import RecallPipeline, RecallConfig
from state import AgentState
from tools import tool_registry
from tool_execute import register_all_tools, set_memory_tool_context
from trace import TraceSpan, TraceStore, MemoryTraceStore, TraceSummary

# Ensure tools are registered before the first API call.
register_all_tools()


# ============================================================================
# Structured response types
# ============================================================================


@dataclass
class ParsedResponse:
    """Structured result of parsing an LLM response.

    Attributes:
        thinking: Thinking / reasoning blocks (extended thinking feature).
        text: Plain text blocks (the model's "spoken" response).
        tool_calls: Parsed tool_use requests from the model.
        is_final_answer: True when there are no tool calls — the model is
                         answering the user directly.
        raw: The raw Anthropic API response object.
    """

    thinking: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    is_final_answer: bool = True
    raw: Any = None

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON.

        The ``raw`` SDK response object is intentionally excluded — it
        contains non-serialisable types (HTTP connections, typed objects).
        """
        return {
            "thinking": self.thinking,
            "text": self.text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "is_final_answer": self.is_final_answer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedResponse":
        """Reconstruct from a dict.  ``raw`` is set to None on reload."""
        return cls(
            thinking=data.get("thinking", []),
            text=data.get("text", []),
            tool_calls=[
                ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])
            ],
            is_final_answer=data.get("is_final_answer", True),
            raw=None,
        )


# ============================================================================
# Response parsers
# ============================================================================


def _parse_anthropic_response(response: Any) -> ParsedResponse:
    """Parse a raw Anthropic API response into a structured ParsedResponse.

    Handles content block types: text, tool_use, thinking, redacted_thinking.
    """
    parsed = ParsedResponse(raw=response)

    for block in response.content:
        block_type = getattr(block, "type", "")

        if block_type == "text":
            parsed.text.append(block.text)

        elif block_type == "tool_use":
            parsed.tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    input=dict(block.input),
                )
            )

        elif block_type == "thinking":
            parsed.thinking.append(block.thinking)

        elif block_type == "redacted_thinking":
            parsed.thinking.append("[redacted thinking block]")

    parsed.is_final_answer = len(parsed.tool_calls) == 0
    return parsed


def _parse_openai_response(response: Any) -> ParsedResponse:
    """Parse a raw OpenAI / OpenAI-compatible response into ParsedResponse.

    Extracts ``reasoning_content`` from reasoning-capable models
    (DeepSeek-R1, Qwen-QwQ, GLM, etc.) and stores it in
    ``parsed.thinking`` for human trace.  This field is intentionally
    excluded from ``state.messages`` — the LLM never sees old
    reasoning when resuming a session.
    """
    parsed = ParsedResponse(raw=response)
    choice = response.choices[0]
    msg = choice.message

    # --- reasoning / thinking content (DeepSeek-R1, Qwen-QwQ, etc.) ---
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning:
        parsed.thinking.append(reasoning)

    if msg.content:
        parsed.text.append(msg.content)

    if msg.tool_calls:
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                args = {}
            parsed.tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    input=args,
                )
            )

    parsed.is_final_answer = len(parsed.tool_calls) == 0
    return parsed


# ============================================================================
# OpenAI message / tool format converters
# ============================================================================


def _anthropic_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-format tool defs to OpenAI function-calling format.

    Anthropic: {"name":..., "description":..., "input_schema":...}
    OpenAI:    {"type":"function", "function":{"name":..., "description":..., "parameters":...}}
    """
    result: list[dict[str, Any]] = []
    for t in tools:
        result.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return result


def _messages_to_openai(
    messages: list[dict[str, Any]], system_prompt: str
) -> list[dict[str, Any]]:
    """Convert Anthropic-format message history to OpenAI chat format.

    Anthropic stores content as lists of typed blocks (text, tool_use,
    tool_result).  OpenAI expects flat strings and tool_calls / tool roles.
    """
    openai_msgs: list[dict[str, Any]] = []

    if system_prompt:
        openai_msgs.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            if isinstance(content, str):
                openai_msgs.append({"role": "user", "content": content})
            elif isinstance(content, list):
                text_parts: list[str] = []
                for block in content:
                    b = block if isinstance(block, dict) else _block_to_dict(block)
                    if b.get("type") == "text":
                        text_parts.append(str(b.get("text", "")))
                    elif b.get("type") == "tool_result":
                        openai_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": b.get("tool_use_id", ""),
                                "content": str(b.get("content", "")),
                            }
                        )
                if text_parts:
                    openai_msgs.append({"role": "user", "content": "\n".join(text_parts)})

        elif role == "assistant":
            if isinstance(content, list):
                text_parts = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    b = block if isinstance(block, dict) else _block_to_dict(block)
                    if b.get("type") == "text":
                        text_parts.append(str(b.get("text", "")))
                    elif b.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": b.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": b.get("name", ""),
                                    "arguments": json.dumps(b.get("input", {}), ensure_ascii=False),
                                },
                            }
                        )
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "\n".join(text_parts) if text_parts else None,
                }
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                openai_msgs.append(oai_msg)

    return openai_msgs


def _block_to_dict(block: Any) -> dict[str, Any]:
    """Convert a single content block (SDK object or dict) to a plain dict."""
    if isinstance(block, dict):
        return block
    d: dict[str, Any] = {"type": getattr(block, "type", "unknown")}
    if d["type"] == "text":
        d["text"] = getattr(block, "text", "")
    elif d["type"] == "tool_use":
        d["id"] = getattr(block, "id", "")
        d["name"] = getattr(block, "name", "")
        d["input"] = dict(getattr(block, "input", {}))
    elif d["type"] == "tool_result":
        d["tool_use_id"] = getattr(block, "tool_use_id", "")
        d["content"] = getattr(block, "content", "")
    elif d["type"] in ("thinking", "redacted_thinking"):
        d["thinking"] = getattr(block, "thinking", "")
    return d


def _openai_response_to_blocks(response: Any) -> list[dict[str, Any]]:
    """Convert an OpenAI response to Anthropic-format content blocks.

    This is needed to store the assistant's response in AgentState, which
    uses Anthropic-style block arrays internally.
    """
    blocks: list[dict[str, Any]] = []
    choice = response.choices[0]
    msg = choice.message

    if msg.content:
        blocks.append({"type": "text", "text": msg.content})

    if msg.tool_calls:
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                args = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": args,
                }
            )

    return blocks


# ============================================================================
# Token usage helpers
# ============================================================================


def _extract_usage(response: Any, protocol: str) -> tuple[int | None, int | None]:
    """Extract (input_tokens, output_tokens) from an API response.

    Works for both Anthropic and OpenAI response shapes.  Returns
    ``(None, None)`` when usage data is not available (e.g. the raw
    response was lost after JSON deserialisation).
    """
    if response is None:
        return None, None

    try:
        if protocol == "openai":
            usage = response.usage
            input_tokens = getattr(usage, "prompt_tokens", None)
            output_tokens = getattr(usage, "completion_tokens", None)
        else:
            usage = response.usage
            input_tokens = getattr(usage, "input_tokens", None)
            output_tokens = getattr(usage, "output_tokens", None)
        return input_tokens, output_tokens
    except Exception:
        return None, None


# ============================================================================
# Runtime
# ============================================================================


class Runtime:
    """Handles LLM API calls and executes the agent tool-use loop."""

    def __init__(
        self,
        model: str | None = None,
        max_turns: int = 10,
        verbose: bool = True,
        enable_thinking: bool = True,
        context_manager: ContextManager | None = None,
        recall_pipeline: RecallPipeline | None = None,
        memory_manager: MemoryManager | None = None,
        recall_enabled: bool = True,
        trace_store: TraceStore | None = None,
    ) -> None:
        self.client = Provider.get_client()
        self.model = model or Provider.get_model()
        self.protocol: ProtocolType = Provider.get_protocol()
        self.max_turns = max_turns
        self.verbose = verbose
        # Extended thinking (Anthropic API "thinking" budget).
        # Only the Anthropic protocol passes a ``thinking`` block to the API.
        # OpenAI-compatible reasoning models (DeepSeek-R1, Qwen-QwQ) emit
        # ``reasoning_content`` natively — no API parameter needed.
        self._api_enable_thinking = enable_thinking and self.protocol == "anthropic"
        # Always capture thinking when the model provides it (both protocols).
        self.enable_thinking = enable_thinking

        # Trace store (pluggable — defaults to in-memory if not provided).
        self.trace_store: TraceStore = trace_store or MemoryTraceStore()

        # Memory recall pipeline (Phase 1: rule-based)
        self._memory_manager = memory_manager
        if recall_pipeline is not None:
            self.recall_pipeline = recall_pipeline
        elif recall_enabled:
            mgr = memory_manager or get_memory_manager()
            self.recall_pipeline = RecallPipeline(
                mgr,
                config=RecallConfig(enabled=True),
            )
            self._memory_manager = mgr
        else:
            self.recall_pipeline = None

        # Context manager — wire recall pipeline into it.
        self.context_manager = context_manager or ContextManager(
            recall_pipeline=self.recall_pipeline,
        )
        if self.recall_pipeline is not None and self.context_manager.recall_pipeline is None:
            self.context_manager.recall_pipeline = self.recall_pipeline

        # Wire summarization callback so ContextManager can use the LLM
        # to compress old conversation turns into a running summary.
        if self.context_manager._summarize_callback is None:
            self.context_manager.set_summarize_callback(self.summarize)

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def call_llm(
        self, messages: list[dict[str, Any]]
    ) -> ParsedResponse:
        """Call the LLM and return a structured ParsedResponse.

        Dispatches to the appropriate API based on the detected protocol.
        """
        if self.protocol == "openai":
            return self._call_openai(messages)
        else:
            return self._call_anthropic(messages)

    def summarize(self, prompt: str) -> str:
        """Make a lightweight LLM call for text summarization.

        No tools, no thinking, no system prompt — just a simple
        text-in / text-out completion.  Used by ContextManager to
        produce progressive summaries of old conversation turns.
        """
        messages = [{"role": "user", "content": prompt}]
        try:
            if self.protocol == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content or ""
            else:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    messages=messages,
                )
                text_blocks = [
                    block.text
                    for block in response.content
                    if getattr(block, "type", "") == "text"
                ]
                return "\n".join(text_blocks) if text_blocks else ""
        except Exception:
            return ""

    def _call_anthropic(
        self, messages: list[dict[str, Any]]
    ) -> ParsedResponse:
        """Call the Anthropic Messages API."""
        api_params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "system": SYSTEM_PROMPT,
            "messages": messages,
            "tools": tool_registry.get_anthropic_format(),
        }

        if self._api_enable_thinking:
            api_params["thinking"] = {
                "type": "enabled",
                "budget_tokens": 1024,
            }

        response = self.client.messages.create(**api_params)
        return _parse_anthropic_response(response)

    def _call_openai(
        self, messages: list[dict[str, Any]]
    ) -> ParsedResponse:
        """Call the OpenAI Chat Completions API (or compatible endpoint)."""
        openai_messages = _messages_to_openai(messages, SYSTEM_PROMPT)
        openai_tools = _anthropic_tools_to_openai(
            tool_registry.get_anthropic_format()
        )

        api_params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": openai_messages,
        }
        if openai_tools:
            api_params["tools"] = openai_tools

        response = self.client.chat.completions.create(**api_params)
        return _parse_openai_response(response)

    # ------------------------------------------------------------------
    # User approval for high-risk tools
    # ------------------------------------------------------------------

    @staticmethod
    def _prompt_user_approval(
        tool_name: str, tool_input: dict[str, Any]
    ) -> bool:
        """Prompt the user to approve a high-risk tool execution.

        Returns True if approved, False if denied.
        """
        # Build a compact, human-readable representation of the input
        input_summary = ", ".join(
            f"{k}={json.dumps(v, ensure_ascii=False)}"
            for k, v in tool_input.items()
        )
        # Show a prominent warning banner
        print(
            f"\n{'=' * 55}\n"
            f"  ⚠️  HIGH-RISK TOOL: {tool_name}\n"
            f"  {input_summary}\n"
            f"{'=' * 55}",
            file=sys.stderr,
        )
        while True:
            try:
                answer = input("  Approve execution? [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("  Denied (EOF/interrupt).", file=sys.stderr)
                return False
            if answer in ("y", "yes"):
                return True
            if answer in ("", "n", "no"):
                return False
            print("  Please answer y or n.", file=sys.stderr)

    # ------------------------------------------------------------------
    # Traced tool execution
    # ------------------------------------------------------------------

    def _execute_tool_traced(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        *,
        turn: int,
        session_id: str = "",
        risk_level: str = "low",
    ) -> tuple[str, str]:
        """Execute a tool and record a TraceSpan.

        Parameters
        ----------
        tool_name: Name of the tool to execute.
        tool_input: Arguments for the tool executor.
        turn: Current agent turn number.
        session_id: Session identifier for trace attribution.
        risk_level: "low" or "high" — informational for the trace record.

        Returns
        -------
        (result_string, span_id)
            The tool's output string and the trace span ID that was created.
            The span is recorded to ``self.trace_store`` regardless of success
            or failure.
        """
        span = TraceSpan.create(
            tool_name=tool_name,
            tool_input=tool_input,
            session_id=session_id,
            turn=turn,
            model=self.model,
            risk_level=risk_level,
            parent_span_id=f"step-{turn}",
        )
        try:
            result = tool_registry.execute(tool_name, tool_input)
            span.complete(result, status="success")
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            span.complete(error_msg, status="error", error_message=error_msg)
            result = f"Error executing tool '{tool_name}': {exc}"
        # Always record — failures here must not propagate.
        try:
            self.trace_store.record_span(span)
        except Exception:
            pass
        return result, span.span_id

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def run(
        self, state: AgentState, user_input: str, *, reset: bool = True
    ) -> str:
        """Execute the full agent loop for a single user input.

        Parameters
        ----------
        state:
            The AgentState holding the conversation history.
        user_input:
            The user's latest message.
        reset:
            If True (default), clear any previous conversation before
            starting.  Set to False when continuing an existing session
            (e.g. a persistent session loaded from disk).
        """
        if reset:
            state.reset()
        state.add_user_message(user_input)

        # Wire memory tool context so add_memory / recall_memories can
        # access the current session and recall pipeline.
        if self.recall_pipeline is not None:
            set_memory_tool_context(
                recall_pipeline=self.recall_pipeline,
                memory_manager=self._memory_manager,
                session_id=getattr(state, "session_id", ""),
                session_name=getattr(state, "session_name", ""),
            )

        while not state.turns_exhausted:
            state.advance_turn()

            # --- Step 2: LLM decides ---
            context_messages = self.context_manager.assemble_context(
                state, user_query=user_input
            )

            # ---- inject plan step context (Layer 3) ----
            plan_step = state.current_plan_step
            if plan_step is not None:
                n_steps = len(state.plan.steps)  # type: ignore[union-attr]
                step_idx = state.plan.current_index + 1  # type: ignore[union-attr]
                plan_prompt = (
                    f"[EXECUTION PLAN — step {step_idx} of {n_steps}]\n"
                    f"Overall goal: {state.plan.goal}\n"  # type: ignore[union-attr]
                    f"Your ONLY task right now: {plan_step.description}\n"
                    f"Focus exclusively on this single step. "
                    f"Do NOT work on other steps yet. "
                    f"When this step is finished, report what you accomplished."
                )
                context_messages = list(context_messages) + [
                    {"role": "user", "content": plan_prompt}
                ]

            started_at = datetime.now(timezone.utc).isoformat()
            t0 = time.perf_counter()
            parsed = self.call_llm(context_messages)
            duration_ms = int((time.perf_counter() - t0) * 1000)
            input_tokens, output_tokens = _extract_usage(
                parsed.raw, self.protocol
            )

            # --- Build the AgentStep for this iteration ---
            step = AgentStep(
                turn=state.turn,
                thinking=list(parsed.thinking),
                text=list(parsed.text),
                tool_calls=list(parsed.tool_calls),
                is_final_answer=parsed.is_final_answer,
                started_at=started_at,
                duration_ms=duration_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

            # Show thinking in verbose mode
            if self.verbose and parsed.thinking:
                for i, thought in enumerate(parsed.thinking):
                    prefix = f"  [{state.turn}] think" if i == 0 else "  " + " " * (len(str(state.turn)) + 8)
                    # Truncate long thinking for display
                    snippet = thought[:200] + "..." if len(thought) > 200 else thought
                    print(f"{prefix} {snippet}", file=sys.stderr)

            # --- Decision: no tool calls -> return text directly ---
            if parsed.is_final_answer:
                # Record the assistant's text response in history so that
                # subsequent turns can see the full conversation context.
                assistant_blocks: list[dict[str, Any]] = []
                for text in parsed.text:
                    assistant_blocks.append({"type": "text", "text": text})
                state.add_assistant_message(assistant_blocks)
                state.record_step(step)

                # ---- plan advancement (Layer 3) ----
                if state.has_active_plan and state.plan is not None:
                    step_text = "\n".join(parsed.text)
                    # Snapshot before advancing — advance_plan_step sets
                    # state.plan = None when the plan finishes.
                    plan = state.plan  # local ref, not yet None
                    completed = plan.current_index
                    total = len(plan.steps)
                    has_more = state.advance_plan_step(step_text)
                    if self.verbose:
                        print(
                            f"  [plan] step {completed}/{total} done, "
                            f"{'next step →' if has_more else 'plan complete ✓'}",
                            file=sys.stderr,
                        )
                    if has_more:
                        # Reset turn budget for the next plan step so that
                        # each step gets a fresh tool-calling allowance.
                        state._turn = 0
                        continue  # ← back to the top of the while loop

                return "\n".join(parsed.text)

            # --- Step 3: Record assistant turn & execute tools ---
            # Store the full assistant response in history (normalised to
            # Anthropic-style content blocks regardless of provider).
            if self.protocol == "openai":
                assistant_blocks = _openai_response_to_blocks(parsed.raw)
            else:
                # Exclude thinking blocks from messages — they belong in
                # AgentStep (for human trace), NOT in the LLM context.
                # When resuming a session the LLM sees only stable facts:
                # text, tool_use, and tool_results.
                assistant_blocks = [
                    b for b in parsed.raw.content
                    if getattr(b, "type", "") not in ("thinking", "redacted_thinking")
                ]
            state.add_assistant_message(assistant_blocks)

            tool_result_blocks: list[dict[str, Any]] = []
            for tc in parsed.tool_calls:
                if self.verbose:
                    print(
                        f"  [{state.turn}] tool {tc.name}"
                        f"({json.dumps(tc.input, ensure_ascii=False)})",
                        file=sys.stderr,
                    )

                # --- Risk-level gate: prompt user for high-risk tools ---
                risk_level = tool_registry.get_risk_level(tc.name)
                if risk_level == "high":
                    approved = self._prompt_user_approval(tc.name, tc.input)
                    if not approved:
                        result_str = (
                            f"Tool '{tc.name}' requires user approval — "
                            f"execution was denied by the user."
                        )
                        tool_result_blocks.append(
                            make_tool_result_block(tc.id, result_str)
                        )
                        # Record a denial trace span
                        denied_span = TraceSpan.create(
                            tool_name=tc.name,
                            tool_input=tc.input,
                            session_id=getattr(state, "session_id", ""),
                            turn=state.turn,
                            model=self.model,
                            risk_level=risk_level,
                            parent_span_id=f"step-{state.turn}",
                        )
                        denied_span.complete(
                            result_str, status="denied",
                        )
                        try:
                            self.trace_store.record_span(denied_span)
                        except Exception:
                            pass
                        # Record the denied tool call (with span_id link)
                        step.tool_results.append(
                            ToolCallResult(
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                tool_input=tc.input,
                                result=result_str,
                                was_approved=False,
                                span_id=denied_span.span_id,
                            )
                        )
                        if self.verbose:
                            print(
                                f"       -> DENIED by user",
                                file=sys.stderr,
                            )
                        continue

                # --- Traced tool execution ---
                session_id = getattr(state, "session_id", "")
                result_str, span_id = self._execute_tool_traced(
                    tc.name,
                    tc.input,
                    turn=state.turn,
                    session_id=session_id,
                    risk_level=risk_level,
                )

                # ---- intercept plan_task result (Layer 3) ----
                if tc.name == "plan_task":
                    try:
                        result_data = json.loads(result_str)
                        if result_data.get("plan_created"):
                            plan = TaskPlan.from_dict(result_data["plan"])
                            state.set_plan(plan)
                            if self.verbose:
                                print(
                                    f"       -> plan: {len(plan.steps)} steps",
                                    file=sys.stderr,
                                )
                    except (json.JSONDecodeError, KeyError, TypeError):
                        pass

                tool_result_blocks.append(
                    make_tool_result_block(tc.id, result_str)
                )
                # Record the successful tool call (with span_id link)
                step.tool_results.append(
                    ToolCallResult(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        tool_input=tc.input,
                        result=result_str,
                        was_approved=True,
                        span_id=span_id,
                    )
                )

            # --- Step 4: Feed results back, loop continues ---
            state.add_user_message(tool_result_blocks)
            state.record_step(step)

        # Turn budget exhausted — record final error step
        error_msg = (
            f"(Agent reached the {self.max_turns}-turn limit without finishing. "
            f"You can simply continue — just reply with your next message "
            f"and I'll pick up where I left off. "
            f"Or use --max-turns to increase the budget.)"
        )
        # Record the interruption in message history so that:
        # 1. The LLM sees a clean boundary — it knows the previous task was
        #    cut off and won't try to resume it when the user sends a new
        #    message.
        # 2. Message role alternation (user/assistant) is preserved: the
        #    last message before this was user[tool_result]; adding an
        #    assistant message means the next user message will correctly
        #    follow an assistant message.
        state.add_assistant_message([{"type": "text", "text": error_msg}])
        state.record_step(
            AgentStep(
                turn=state.turn,
                error=error_msg,
            )
        )
        return error_msg
