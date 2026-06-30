"""
Conversation state management for the agent loop.

Tracks the message history and turn counter across
the multi-turn tool-use loop. Supports serialization
so session state can be persisted to disk and resumed later.
"""

from __future__ import annotations

from typing import Any

from agent_step import AgentStep, TaskPlan, PlanStep


class AgentState:
    """Holds the mutable conversation state for a single agent run.

    Supports to_dict() / from_dict() for disk persistence so that
    independent windows (each a separate process) can load, continue,
    and save the same named session without cross-contamination.
    """

    def __init__(self, max_turns: int = 10, max_context_tokens: int = 100_000) -> None:
        self.max_turns = max_turns
        self.max_context_tokens = max_context_tokens
        self._messages: list[dict[str, Any]] = []
        self._steps: list[AgentStep] = []
        self._turn: int = 0
        self._summary: str = ""
        # Plan-and-execute state (Layer 3)
        self._plan: TaskPlan | None = None
        self._completed_plans: list[TaskPlan] = []
        # Session identity (for cross-session memory recall)
        self.session_id: str = ""
        self.session_name: str = ""

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Return a reference to the internal message list."""
        return self._messages

    @property
    def turn(self) -> int:
        """Current turn number (1-indexed)."""
        return self._turn

    @property
    def turns_exhausted(self) -> bool:
        """True when the turn budget has been consumed."""
        return self._turn >= self.max_turns

    @property
    def steps(self) -> list[AgentStep]:
        """Return the recorded step history for the current run."""
        return self._steps

    @property
    def summary(self) -> str:
        """Return the progressive context summary of older conversation turns."""
        return self._summary

    @summary.setter
    def summary(self, value: str) -> None:
        """Set the progressive context summary."""
        self._summary = value

    # ------------------------------------------------------------------
    # Plan (Layer 3 — Plan-and-Execute)
    # ------------------------------------------------------------------

    @property
    def plan(self) -> TaskPlan | None:
        """The currently-active execution plan, or None."""
        return self._plan

    @property
    def completed_plans(self) -> list[TaskPlan]:
        """Plans that have been fully executed in this session."""
        return self._completed_plans

    @property
    def has_active_plan(self) -> bool:
        """True when a plan is active and has remaining steps."""
        return self._plan is not None and not self._plan.is_complete

    @property
    def current_plan_step(self) -> PlanStep | None:
        """The step currently being executed, or None."""
        if self._plan is None:
            return None
        return self._plan.current_step

    def set_plan(self, plan: TaskPlan) -> None:
        """Activate a new execution plan.  Replaces any existing plan."""
        # Archive current plan if it exists
        if self._plan is not None:
            self._completed_plans.append(self._plan)
        self._plan = plan
        # Mark the first step as in-progress
        if plan.steps:
            plan.steps[0].status = "in_progress"

    def advance_plan_step(self, result_summary: str = "") -> bool:
        """Mark the current step completed and advance to the next.

        Returns True if there are more steps to execute, False if the
        plan is now complete (and automatically archived).
        """
        if self._plan is None:
            return False
        # Record result on the current step
        step = self._plan.current_step
        if step is not None:
            step.status = "completed"
            step.result_summary = result_summary
        # Advance
        has_more = self._plan.advance()
        if has_more:
            next_step = self._plan.current_step
            if next_step is not None:
                next_step.status = "in_progress"
        else:
            # Plan finished — archive it
            self._completed_plans.append(self._plan)
            self._plan = None
        return has_more

    def clear_plan(self) -> None:
        """Discard the active plan (e.g. when the user interrupts)."""
        if self._plan is not None:
            self._completed_plans.append(self._plan)
        self._plan = None

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def record_step(self, step: AgentStep) -> None:
        """Append a completed AgentStep to the step history."""
        self._steps.append(step)

    def add_user_message(self, content: str | list[dict[str, Any]]) -> None:
        """Append a user message to the history."""
        self._messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: list[Any]) -> None:
        """Append an assistant message (raw response.content blocks)."""
        self._messages.append({"role": "assistant", "content": content})

    def advance_turn(self) -> None:
        """Increment the turn counter."""
        self._turn += 1

    def reset(self) -> None:
        """Clear all state for a fresh conversation."""
        self._messages.clear()
        self._steps.clear()
        self._summary = ""
        self._plan = None
        self._completed_plans.clear()
        self._turn = 0

    def begin_query(self) -> None:
        """Prepare state for a new user query.

        Resets the turn counter so each user input gets a fresh
        tool-calling budget.  Does NOT clear message history or
        step history — both accumulate across queries so that
        timing and token usage are preserved for every step.
        """
        self._turn = 0

    # ------------------------------------------------------------------
    # Step query methods
    # ------------------------------------------------------------------

    def get_step(self, turn: int) -> AgentStep | None:
        """Return the step for a specific turn number, or None."""
        for step in self._steps:
            if step.turn == turn:
                return step
        return None

    def get_final_answer(self) -> str | None:
        """Return the final answer text from the last concluding step."""
        for step in reversed(self._steps):
            if step.is_final_answer:
                return "\n".join(step.text) if step.text else None
        return None

    def get_tools_called(self, turn: int) -> list[str]:
        """Return tool names called during a specific turn."""
        step = self.get_step(turn)
        if step is None:
            return []
        return step.tool_names

    def get_all_tool_calls(self) -> list[dict[str, Any]]:
        """Return all tool calls across all steps, with turn context."""
        result: list[dict[str, Any]] = []
        for step in self._steps:
            for tc in step.tool_calls:
                result.append({
                    "turn": step.turn,
                    "tool_name": tc.name,
                    "tool_input": tc.input,
                })
        return result

    # ------------------------------------------------------------------
    # Serialization — for disk persistence across processes
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to a plain dict suitable for JSON storage.

        Assistant message content blocks from the Anthropic SDK are
        converted via ``_block_to_dict`` so they can be round-tripped
        through JSON.
        """
        return {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "max_turns": self.max_turns,
            "max_context_tokens": self.max_context_tokens,
            "turn": self._turn,
            "summary": self._summary,
            "messages": [
                {
                    "role": m["role"],
                    "content": (
                        [self._block_to_dict(b) for b in m["content"]]
                        if isinstance(m["content"], list)
                        else m["content"]
                    ),
                }
                for m in self._messages
            ],
            "steps": [step.to_dict() for step in self._steps],
            "plan": self._plan.to_dict() if self._plan else None,
            "completed_plans": [p.to_dict() for p in self._completed_plans],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentState:
        """Reconstruct an AgentState from a dict previously produced by to_dict()."""
        state = cls(
            max_turns=data.get("max_turns", 10),
            max_context_tokens=data.get("max_context_tokens", 100_000),
        )
        state.session_id = data.get("session_id", "")
        state.session_name = data.get("session_name", "")
        state._turn = data.get("turn", 0)
        state._summary = data.get("summary", "")
        # Restore plan state
        plan_data = data.get("plan")
        state._plan = TaskPlan.from_dict(plan_data) if plan_data else None
        state._completed_plans = [
            TaskPlan.from_dict(p) for p in data.get("completed_plans", [])
        ]
        state._messages = [
            {
                "role": m["role"],
                "content": (
                    [cls._block_from_dict(b) for b in m["content"]]
                    if isinstance(m["content"], list)
                    else m["content"]
                ),
            }
            for m in data.get("messages", [])
        ]
        state._steps = [
            AgentStep.from_dict(s) for s in data.get("steps", [])
        ]
        return state

    # ------------------------------------------------------------------
    # Block serialization helpers (internal)
    # ------------------------------------------------------------------

    @staticmethod
    def _block_to_dict(block: Any) -> dict[str, Any]:
        """Convert a content block (SDK object or plain dict) to a plain dict.

        Handles both Anthropic SDK typed objects and plain dicts that may
        already be in serialised form (from a previous round-trip through
        JSON, or from *make_tool_result_block*).
        """
        # Already a dict — return a shallow copy so we don't mutate originals.
        if isinstance(block, dict):
            return dict(block)

        # SDK typed object — extract fields via getattr.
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
        elif d["type"] == "thinking":
            d["thinking"] = getattr(block, "thinking", "")
        elif d["type"] == "redacted_thinking":
            d["thinking"] = "[redacted thinking block]"

        return d

    @staticmethod
    def _block_from_dict(d: dict[str, Any]) -> dict[str, Any]:
        """Reconstruct a content block dict from its serialised form.

        Returns a plain dict that mimics the shape the Anthropic SDK
        expects.  The SDK accepts either its own typed objects or
        plain dicts for message content blocks.
        """
        # Return a normalised copy — the caller may mutate it.
        btype = d.get("type", "")
        result: dict[str, Any] = {"type": btype}

        if btype == "text":
            result["text"] = d.get("text", "")
        elif btype == "tool_use":
            result["id"] = d.get("id", "")
            result["name"] = d.get("name", "")
            result["input"] = d.get("input", {})
        elif btype == "tool_result":
            result["tool_use_id"] = d.get("tool_use_id", "")
            result["content"] = d.get("content", "")
        elif btype == "thinking":
            result["thinking"] = d.get("thinking", "")
        elif btype == "redacted_thinking":
            result["thinking"] = d.get("thinking", "[redacted]")
        else:
            # Unknown type — pass through as-is (forward-compatible).
            result.update(d)

        return result
