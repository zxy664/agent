"""
Agent step tracking — structured records of each agent loop iteration.

Three dataclasses capture the lifecycle of one agent turn:

  ToolCall        — the LLM's request to call a tool (name + input schema).
  ToolCallResult  — the outcome after the tool executor runs.
  AgentStep       — one complete iteration: think → decide → execute → observe.

All types support ``to_dict()`` / ``from_dict()`` for JSON serialisation,
so step history can be persisted alongside conversation state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ============================================================================
# ToolCall — a single tool-use request from the LLM
# ============================================================================


@dataclass
class ToolCall:
    """A parsed tool-use request from the LLM.

    Attributes:
        id: Unique tool-use ID assigned by the model.
        name: Tool name (e.g. "calculator", "search").
        input: The arguments for the tool call (from the model's JSON).
    """

    id: str
    name: str
    input: dict[str, Any]

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON."""
        return {"id": self.id, "name": self.name, "input": self.input}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        """Reconstruct from a dict previously produced by ``to_dict()``."""
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            input=data.get("input", {}),
        )


# ============================================================================
# ToolCallResult — outcome of executing a single tool
# ============================================================================


@dataclass
class ToolCallResult:
    """Records the result of executing one tool call.

    Attributes:
        tool_call_id: Matches ``ToolCall.id`` from the LLM's request.
        tool_name: Tool that was executed.
        tool_input: The arguments that were passed to the executor.
        result: The string returned by the executor (or an error message).
        was_approved: False when a high-risk tool was denied by the user.
        span_id: Trace span ID that links this result to a TraceSpan record.
    """

    tool_call_id: str
    tool_name: str
    tool_input: dict[str, Any]
    result: str
    was_approved: bool = True
    span_id: str = ""

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON."""
        d: dict[str, Any] = {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "result": self.result,
            "was_approved": self.was_approved,
        }
        if self.span_id:
            d["span_id"] = self.span_id
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCallResult":
        """Reconstruct from a dict previously produced by ``to_dict()``."""
        return cls(
            tool_call_id=data.get("tool_call_id", ""),
            tool_name=data.get("tool_name", ""),
            tool_input=data.get("tool_input", {}),
            result=data.get("result", ""),
            was_approved=data.get("was_approved", True),
            span_id=data.get("span_id", ""),
        )


# ============================================================================
# AgentStep — one complete iteration of the agent loop
# ============================================================================


@dataclass
class AgentStep:
    """Captures everything the agent did in one turn of the tool-use loop.

    Attributes:
        turn: 1-indexed turn number within the current run.
        thinking: Thinking / reasoning blocks from the LLM (may be empty).
        text: Plain-text blocks from the LLM in this step.
        tool_calls: Tools the LLM decided to call (empty for final answers).
        tool_results: Execution results for each tool call (in order).
        is_final_answer: True when the LLM responded directly to the user.
        error: Set when the turn budget is exhausted or an unrecoverable
               error occurred (None otherwise).
        started_at: ISO-8601 timestamp when the LLM call began.
        duration_ms: Wall-clock duration of the LLM call in milliseconds.
        input_tokens: Number of input tokens consumed (None if unavailable).
        output_tokens: Number of output tokens consumed (None if unavailable).
    """

    turn: int
    thinking: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolCallResult] = field(default_factory=list)
    is_final_answer: bool = False
    error: str | None = None
    # Timing & token usage
    started_at: str | None = None
    duration_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        """Return the names of tools called in this step."""
        return [tc.name for tc in self.tool_calls]

    @property
    def has_tool_calls(self) -> bool:
        """True when the LLM called at least one tool in this step."""
        return len(self.tool_calls) > 0

    @property
    def has_error(self) -> bool:
        """True when this step ended with an error."""
        return self.error is not None

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON."""
        d: dict[str, Any] = {
            "turn": self.turn,
            "thinking": self.thinking,
            "text": self.text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_results": [tr.to_dict() for tr in self.tool_results],
            "is_final_answer": self.is_final_answer,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
        if self.error is not None:
            d["error"] = self.error
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentStep":
        """Reconstruct from a dict previously produced by ``to_dict()``."""
        return cls(
            turn=data.get("turn", 0),
            thinking=data.get("thinking", []),
            text=data.get("text", []),
            tool_calls=[
                ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])
            ],
            tool_results=[
                ToolCallResult.from_dict(tr)
                for tr in data.get("tool_results", [])
            ],
            is_final_answer=data.get("is_final_answer", False),
            error=data.get("error"),
            started_at=data.get("started_at"),
            duration_ms=data.get("duration_ms"),
            input_tokens=data.get("input_tokens"),
            output_tokens=data.get("output_tokens"),
        )

    # ------------------------------------------------------------------
    # Summary (human-readable)
    # ------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a compact human-readable summary of this step."""
        return {
            "turn": self.turn,
            "thinking_count": len(self.thinking),
            "text": self.text,
            "tools_called": self.tool_names,
            "tool_results": [
                {
                    "tool": r.tool_name,
                    "output_snippet": r.result[:200] if r.result else "",
                }
                for r in self.tool_results
            ],
            "is_final_answer": self.is_final_answer,
            "error": self.error,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


# ============================================================================
# PlanStep — a single item in a task execution plan
# ============================================================================


@dataclass
class PlanStep:
    """One step in a :class:`TaskPlan`.

    Attributes:
        id: Stable step identifier within the plan (e.g. "step-1").
        description: What this step should accomplish.
        status: ``"pending"`` | ``"in_progress"`` | ``"completed"`` | ``"failed"``.
        result_summary: Short summary written after the step finishes.
    """

    id: str
    description: str
    status: str = "pending"
    result_summary: str = ""

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status,
            "result_summary": self.result_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            status=data.get("status", "pending"),
            result_summary=data.get("result_summary", ""),
        )


# ============================================================================
# TaskPlan — a goal decomposed into ordered steps
# ============================================================================


@dataclass
class TaskPlan:
    """Structured plan for a complex task.

    Generated by the agent via the ``plan_task`` tool and tracked by the
    runtime.  Execution proceeds step-by-step; each step's outcome feeds
    into the next.

    Attributes:
        goal: The user's original request (the task being planned).
        steps: Ordered list of :class:`PlanStep` items.
        current_index: Index into *steps* for the currently-active step.
    """

    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    current_index: int = 0

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def is_complete(self) -> bool:
        """True when all steps have been processed."""
        return self.current_index >= len(self.steps)

    @property
    def current_step(self) -> PlanStep | None:
        """The step currently being executed, or None."""
        if 0 <= self.current_index < len(self.steps):
            return self.steps[self.current_index]
        return None

    @property
    def progress(self) -> str:
        """Human-readable progress indicator like '2 / 5'."""
        return f"{self.current_index} / {len(self.steps)}"

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def advance(self) -> bool:
        """Move to the next step.  Returns False when the plan is finished."""
        if self.current_index < len(self.steps):
            self.current_index += 1
        return not self.is_complete

    # ------------------------------------------------------------------
    # JSON serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "current_index": self.current_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskPlan":
        steps = [PlanStep.from_dict(s) for s in data.get("steps", [])]
        return cls(
            goal=data.get("goal", ""),
            steps=steps,
            current_index=data.get("current_index", 0),
        )
