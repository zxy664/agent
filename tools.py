"""
Tool definitions and registration mechanism.

Each tool is described by a ToolDefinition (name, description, input_schema,
risk_level) and registered with an executor callback. The ToolRegistry holds
all registered tools and can produce the Anthropic API-compatible tool list
on demand.

Adding a new tool requires:
  1. Define its ToolDefinition and register it via tool_registry.register().
  2. Provide the executor function (in tool_execute.py).

Risk levels:
  - "low"  — read-only / safe operations; executed automatically.
  - "high" — destructive / sensitive operations; require user approval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

# ---------------------------------------------------------------------------
# Risk level type
# ---------------------------------------------------------------------------

RiskLevel = Literal["low", "high"]

# ---------------------------------------------------------------------------
# ToolDefinition — describes a single tool
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """Complete description of a tool available to the agent.

    Attributes:
        name: Unique tool identifier (e.g. "calculator").
        description: Human-readable description for the LLM.
        input_schema: JSON Schema for the tool's parameters.
        risk_level: "low" (auto-execute) or "high" (requires user approval).
        executor: Callable that executes the tool (set after registration).
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    risk_level: RiskLevel = "low"
    executor: Callable[..., str] | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# ToolRegistry — central registration + dispatch
# ---------------------------------------------------------------------------


class ToolRegistry:
    """Holds all registered tools and handles dispatch.

    Usage:
        registry = ToolRegistry()
        registry.register(
            ToolDefinition("my_tool", "Does a thing.", {"type": "object", "properties": {}}),
            my_executor_function,
        )
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self, tool_def: ToolDefinition, executor: Callable[..., str]
    ) -> None:
        """Register a tool definition and its executor callback."""
        tool_def.executor = executor
        self._tools[tool_def.name] = tool_def

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a tool definition by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """Return the names of all registered tools."""
        return list(self._tools.keys())

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def get_risk_level(self, name: str) -> str:
        """Return the risk level of a tool ("low" or "high")."""
        td = self._tools.get(name)
        return td.risk_level if td else "low"

    def execute(self, name: str, tool_input: dict[str, Any]) -> str:
        """Execute a registered tool by name and return its result."""
        tool_def = self._tools.get(name)
        if tool_def is None or tool_def.executor is None:
            return f"Error: unknown tool '{name}'."
        return tool_def.executor(tool_input)

    # ------------------------------------------------------------------
    # Anthropic API format
    # ------------------------------------------------------------------

    def get_anthropic_format(self) -> list[dict[str, Any]]:
        """Return all registered tools in Anthropic tool-use JSON Schema format."""
        return [
            {
                "name": td.name,
                "description": td.description,
                "input_schema": td.input_schema,
            }
            for td in self._tools.values()
        ]


# ============================================================================
# Singleton registry instance
# ============================================================================

tool_registry = ToolRegistry()

# ============================================================================
# Backward-compatible TOOLS export (derived from registry at call time)
# ============================================================================


def _get_tools() -> list[dict[str, Any]]:
    """Lazy accessor for backward compatibility — prefer tool_registry directly."""
    return tool_registry.get_anthropic_format()


# Module-level TOOLS for existing importers (runtime.py references this).
# It's a list that gets refreshed on each access via the registry.
# For fresh code, use tool_registry.get_anthropic_format() directly.
TOOLS: list[dict[str, Any]] = tool_registry.get_anthropic_format()
