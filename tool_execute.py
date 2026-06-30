"""
Tool execution — dispatches tool calls to their implementations.

Each tool defined in tools.py has a corresponding executor here.
Call register_all_tools() to wire executors into the global tool_registry.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

from tools import ToolDefinition, tool_registry

# ============================================================================
# Allowed characters for the safe calculator evaluator
# ============================================================================

_ALLOWED_EVAL_CHARS = set("0123456789+-*/().%^eij p")

# ============================================================================
# Individual tool handlers
# ============================================================================


# --- calculator -----------------------------------------------------------

def _safe_eval(expression: str) -> str:
    """Evaluate a math expression with minimal allowed characters."""
    allowed = _ALLOWED_EVAL_CHARS
    sanitized = "".join(c for c in expression if c in allowed or c.isspace())
    if sanitized != expression.strip():
        return (
            "Error: expression contains disallowed characters "
            "(only math operators and numbers are permitted)."
        )
    if not sanitized:
        return "Error: empty expression."
    try:
        # Restricted eval: no builtins, no locals
        result = eval(sanitized, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


def _execute_calculator(tool_input: dict[str, Any]) -> str:
    return _safe_eval(str(tool_input.get("expression", "")))


# --- get_current_time -----------------------------------------------------

def _execute_get_current_time(_tool_input: dict[str, Any]) -> str:
    return datetime.now().isoformat()


# --- read_file ------------------------------------------------------------

def _execute_read_file(tool_input: dict[str, Any]) -> str:
    file_path = str(tool_input.get("file_path", ""))
    if not file_path:
        return "Error: file_path is required."
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: file not found -> {file_path}"
    except PermissionError:
        return f"Error: permission denied -> {file_path}"
    except Exception as e:
        return f"Error reading file: {e}"


# --- write_file -----------------------------------------------------------

def _execute_write_file(tool_input: dict[str, Any]) -> str:
    file_path = str(tool_input.get("file_path", ""))
    content = str(tool_input.get("content", ""))
    if not file_path:
        return "Error: file_path is required."
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} bytes to {file_path}."
    except Exception as e:
        return f"Error writing file: {e}"


# --- list_directory -------------------------------------------------------

def _execute_list_directory(tool_input: dict[str, Any]) -> str:
    path = str(tool_input.get("path", ".")) or "."
    try:
        entries = os.listdir(path)
        lines = []
        for name in sorted(entries):
            full = os.path.join(path, name)
            tag = "[DIR] " if os.path.isdir(full) else "[FILE]"
            lines.append(f"  {tag} {name}")
        return "\n".join(lines) if lines else f"(empty directory: {path})"
    except FileNotFoundError:
        return f"Error: directory not found -> {path}"
    except Exception as e:
        return f"Error listing directory: {e}"


# ============================================================================
# New mock tools — search, weather
# ============================================================================

# --- search (mock) --------------------------------------------------------

_MOCK_SEARCH_INDEX: dict[str, str] = {
    "python": (
        "Python is a high-level, interpreted programming language known for "
        "its readability and versatility. Latest stable version: 3.12. "
        "Official site: https://www.python.org"
    ),
    "anthropic": (
        "Anthropic is an AI safety company that builds Claude, a family of "
        "large language models. Claude Code is their CLI agent tool. "
        "Official site: https://www.anthropic.com"
    ),
    "claude": (
        "Claude is Anthropic's family of AI models. Current models include "
        "Claude Opus 4.8, Claude Sonnet 4.6, and Claude Haiku 4.5. "
        "Claude supports tool use, extended thinking, and vision."
    ),
    "agent": (
        "An AI agent is an autonomous system that perceives its environment, "
        "makes decisions, and takes actions to achieve goals. Key patterns: "
        "tool-use loop, ReAct, plan-and-execute, multi-agent orchestration."
    ),
}


def _execute_search(tool_input: dict[str, Any]) -> str:
    """Mock web search — returns canned results for known queries."""
    query = str(tool_input.get("query", "")).strip().lower()
    if not query:
        return "Error: search query is required."

    # Check for exact / partial matches in our mock index
    for key, result in _MOCK_SEARCH_INDEX.items():
        if key in query or query in key:
            return f"[MOCK SEARCH RESULT for '{tool_input.get('query','')}']\n{result}"

    return (
        f"[MOCK SEARCH] No results found for '{tool_input.get('query','')}'. "
        f"This is a mock search tool. Try queries about: "
        f"{', '.join(sorted(_MOCK_SEARCH_INDEX.keys()))}."
    )


# --- weather (real, via Open-Meteo) ---------------------------------------

# WMO weather code -> human-readable description
_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _wind_direction(degrees: float) -> str:
    """Convert wind direction in degrees to a compass abbreviation."""
    directions = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                   "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = round(degrees / 22.5) % 16
    return directions[idx]


def _execute_weather(tool_input: dict[str, Any]) -> str:
    """Real weather lookup via Open-Meteo (free, no API key required).

    Two-step process:
      1. Geocode city name -> latitude/longitude.
      2. Fetch current weather for those coordinates.
    """
    import json
    import urllib.request

    city = str(tool_input.get("city", "")).strip()
    if not city:
        return "Error: city name is required."

    # --- Step 1: geocode the city ------------------------------------------
    geocode_url = (
        "https://geocoding-api.open-meteo.com/v1/search"
        f"?name={urllib.request.quote(city)}&count=1&language=en&format=json"
    )
    try:
        with urllib.request.urlopen(geocode_url, timeout=10) as resp:
            geo_data = json.loads(resp.read().decode())
    except urllib.request.URLError as e:
        return f"Error: network request failed while geocoding '{city}': {e}"
    except json.JSONDecodeError:
        return f"Error: invalid response from geocoding API for '{city}'."

    results = geo_data.get("results")
    if not results:
        return (
            f"No location found for '{tool_input.get('city','')}'. "
            f"Try a more specific city name (e.g. 'Shanghai, China')."
        )

    location = results[0]
    lat = location["latitude"]
    lon = location["longitude"]
    display_name = (
        f"{location.get('name', city)}, "
        f"{location.get('admin1', '')}, "
        f"{location.get('country', '')}"
    ).rstrip(", ")

    # --- Step 2: fetch current weather ------------------------------------
    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,"
        "wind_direction_10m,weather_code,apparent_temperature"
        "&timezone=auto"
    )
    try:
        with urllib.request.urlopen(weather_url, timeout=10) as resp:
            weather_data = json.loads(resp.read().decode())
    except urllib.request.URLError as e:
        return f"Error: network request failed while fetching weather: {e}"
    except json.JSONDecodeError:
        return f"Error: invalid response from weather API."

    current = weather_data.get("current")
    if not current:
        return f"Error: no current weather data available for {display_name}."

    # --- Step 3: format the result -----------------------------------------
    temp = current.get("temperature_2m", "?")
    feels_like = current.get("apparent_temperature", "?")
    humidity = current.get("relative_humidity_2m", "?")
    wind_speed = current.get("wind_speed_10m", "?")
    wind_dir = current.get("wind_direction_10m", 0)
    weather_code = current.get("weather_code", -1)
    condition = _WMO_WEATHER_CODES.get(weather_code, f"Unknown (code {weather_code})")

    parts = [
        f"Weather for {display_name}:",
        f"  Condition:   {condition}",
        f"  Temperature: {temp}°C (feels like {feels_like}°C)",
        f"  Humidity:    {humidity}%",
        f"  Wind:        {wind_speed} km/h {_wind_direction(wind_dir)}",
    ]
    return "\n".join(parts)


# ============================================================================
# plan_task — decompose a complex task into ordered steps (Layer 3)
# ============================================================================


def _execute_plan_task(tool_input: dict[str, Any]) -> str:
    """Create a structured execution plan for a complex task.

    The agent passes in the user's goal and a list of step descriptions.
    The executor validates, builds a :class:`TaskPlan`, and returns it
    as JSON.  The runtime intercepts this result and stores the plan on
    :class:`AgentState` so that subsequent turns are plan-guided.

    Input::
        {
            "goal": "Compare weather in Beijing and Nanchang",
            "steps": [
                {"description": "Fetch Beijing weather"},
                {"description": "Fetch Nanchang weather"},
                {"description": "Compare and give travel advice"}
            ]
        }
    """
    from agent_step import PlanStep, TaskPlan

    goal = str(tool_input.get("goal", "")).strip()
    raw_steps = tool_input.get("steps", [])

    if not goal:
        return json.dumps({"plan_created": False, "error": "goal is required."})
    if not raw_steps or not isinstance(raw_steps, list):
        return json.dumps({"plan_created": False, "error": "steps array is required."})

    plan_steps: list[PlanStep] = []
    for i, s in enumerate(raw_steps):
        if isinstance(s, dict):
            desc = str(s.get("description", f"Step {i + 1}")).strip()
        else:
            desc = str(s).strip()
        if not desc:
            desc = f"Step {i + 1}"
        plan_steps.append(PlanStep(id=f"step-{i + 1}", description=desc))

    plan = TaskPlan(goal=goal, steps=plan_steps)
    plan.steps[0].status = "in_progress"

    # Return as JSON so the runtime can parse and store it.
    return json.dumps({
        "plan_created": True,
        "plan": plan.to_dict(),
    }, ensure_ascii=False)


# ============================================================================
# Memory tools — add_memory / recall_memories (Phase 1)
# ============================================================================


def _execute_add_memory(tool_input: dict[str, Any]) -> str:
    """Add a fact, preference, or decision to the current session's memory.

    Input::

        {
            "content": "The user prefers Celsius for temperature.",
            "category": "preference",
            "importance": 4
        }
    """
    content = str(tool_input.get("content", "")).strip()
    if not content:
        return "Error: 'content' is required to add a memory."

    category = str(tool_input.get("category", "general")).strip() or "general"
    importance_raw = tool_input.get("importance", 3)
    try:
        importance = max(1, min(5, int(importance_raw)))
    except (ValueError, TypeError):
        importance = 3

    session_id = _current_memory_session_id or "default"
    session_name = _current_memory_session_name or ""

    # Use the same MemoryManager as the recall pipeline so that
    # add + recall operate on the same storage.
    mgr = _current_memory_manager
    if mgr is None:
        from memory_manager import get_memory_manager
        mgr = get_memory_manager()

    entry = mgr.add_entry(
        session_id,
        content,
        category=category,
        importance=importance,
        session_name=session_name,
    )
    if entry is None:
        return "Error: failed to add memory."

    return (
        f"Memory saved (id={entry.id}, category={entry.category}, "
        f"importance={entry.importance})."
    )


def _execute_recall_memories(tool_input: dict[str, Any]) -> str:
    """Search the agent's memory for relevant facts from past conversations.

    Input::

        {
            "query": "user temperature preference",
            "max_results": 5
        }
    """
    query = str(tool_input.get("query", "")).strip()
    if not query:
        return "Error: 'query' is required to recall memories."

    max_results_raw = tool_input.get("max_results", 5)
    try:
        max_results = max(1, min(20, int(max_results_raw)))
    except (ValueError, TypeError):
        max_results = 5

    pipeline = _current_recall_pipeline
    if pipeline is None:
        return (
            "Error: memory recall is not configured. "
            "The recall pipeline must be initialized by the Runtime."
        )

    result = pipeline.recall(
        query,
        current_session_id=_current_memory_session_id or None,
        max_results=max_results,
    )

    if result.empty:
        return "No relevant memories found."

    return result.format_for_injection()


# Module-level references set by Runtime so memory tools can access
# the current session context without threading it through every
# tool-call input.
_current_recall_pipeline: "RecallPipeline | None" = None  # type: ignore[name-defined]  # noqa: F821
_current_memory_manager: "MemoryManager | None" = None  # type: ignore[name-defined]  # noqa: F821
_current_memory_session_id: str = ""
_current_memory_session_name: str = ""


def set_memory_tool_context(
    recall_pipeline: "RecallPipeline | None" = None,  # type: ignore[name-defined]  # noqa: F821
    memory_manager: "MemoryManager | None" = None,  # type: ignore[name-defined]  # noqa: F821
    session_id: str = "",
    session_name: str = "",
) -> None:
    """Set the global context for memory tools (called by Runtime).

    This avoids passing state through tool input schemas.
    """
    global _current_recall_pipeline, _current_memory_manager, _current_memory_session_id, _current_memory_session_name
    _current_recall_pipeline = recall_pipeline
    _current_memory_manager = memory_manager
    _current_memory_session_id = session_id
    _current_memory_session_name = session_name


# ============================================================================
# Tool registration — wires definitions -> executors
# ============================================================================

# Cached flag so register_all_tools() is idempotent across imports.
_registered = False


def register_all_tools() -> None:
    """Register every tool with the global tool_registry (idempotent)."""
    global _registered
    if _registered:
        return
    _registered = True

    # -- existing tools ----------------------------------------------------
    tool_registry.register(
        ToolDefinition(
            name="calculator",
            description=(
                "Evaluate a mathematical expression. "
                "Supports +, -, *, /, **, %, // and parentheses. "
                "Example expression: '(3 + 5) * 2'"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate.",
                    }
                },
                "required": ["expression"],
            },
        ),
        _execute_calculator,
    )

    tool_registry.register(
        ToolDefinition(
            name="get_current_time",
            description="Return the current date and time in ISO-8601 format.",
            input_schema={"type": "object", "properties": {}},
        ),
        _execute_get_current_time,
    )

    tool_registry.register(
        ToolDefinition(
            name="read_file",
            description="Read the entire contents of a file and return it as text.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file (absolute or relative).",
                    }
                },
                "required": ["file_path"],
            },
        ),
        _execute_read_file,
    )

    tool_registry.register(
        ToolDefinition(
            name="write_file",
            description="Write text content to a file. Creates or overwrites the file.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write.",
                    },
                },
                "required": ["file_path", "content"],
            },
            risk_level="high",
        ),
        _execute_write_file,
    )

    tool_registry.register(
        ToolDefinition(
            name="list_directory",
            description="List files and subdirectories in a directory.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path. Defaults to current directory.",
                    }
                },
            },
        ),
        _execute_list_directory,
    )

    # -- planning tool (Layer 3) -------------------------------------------
    tool_registry.register(
        ToolDefinition(
            name="plan_task",
            description=(
                "Decompose a complex, multi-step request into an ordered "
                "execution plan.  Use this when the user's task requires "
                "multiple independent tool calls or stages that must be "
                "done in sequence.  Each step should be a single, clear goal. "
                "After creating the plan, I will execute one step at a time "
                "and report progress."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The user's original request, restated clearly.",
                    },
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of steps to execute.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {
                                    "type": "string",
                                    "description": "What this step needs to accomplish.",
                                }
                            },
                            "required": ["description"],
                        },
                    },
                },
                "required": ["goal", "steps"],
            },
        ),
        _execute_plan_task,
    )

    # -- new mock tools ----------------------------------------------------
    tool_registry.register(
        ToolDefinition(
            name="search",
            description=(
                "Search the web for information on a topic. "
                "Returns a summary of relevant results. "
                "Use this when the user asks a question that requires "
                "up-to-date or factual information beyond your knowledge cutoff."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    }
                },
                "required": ["query"],
            },
        ),
        _execute_search,
    )

    tool_registry.register(
        ToolDefinition(
            name="get_weather",
            description=(
                "Get real-time weather for a city via Open-Meteo (free API). "
                "Returns temperature, humidity, wind speed/direction, and conditions. "
                "Works worldwide — try any city name like 'Tokyo', 'Paris', or 'San Francisco'."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Beijing' or 'London'. Supports most cities worldwide.",
                    }
                },
                "required": ["city"],
            },
        ),
        _execute_weather,
    )

    # -- memory tools (Phase 1) ---------------------------------------------
    tool_registry.register(
        ToolDefinition(
            name="add_memory",
            description=(
                "Remember an important fact, preference, or decision from the "
                "current conversation for future recall.  Use this when the "
                "user explicitly asks you to remember something, or when you "
                "detect a preference/decision worth persisting across sessions.\n"
                "Categories: 'preference' (user likes/dislikes), 'fact' "
                "(factual information), 'decision' (agreed approach), "
                "'code' (code-related), 'task' (ongoing work), 'general'.\n"
                "Importance: 1 (trivial) to 5 (critical)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The fact, preference, or decision to remember (1-2 sentences).",
                    },
                    "category": {
                        "type": "string",
                        "description": "Memory category. One of: preference, fact, decision, code, task, config, meeting, general.",
                    },
                    "importance": {
                        "type": "integer",
                        "description": "Importance 1-5. 3=default, 5=user explicitly asked to remember.",
                    },
                },
                "required": ["content"],
            },
        ),
        _execute_add_memory,
    )

    tool_registry.register(
        ToolDefinition(
            name="recall_memories",
            description=(
                "Search the agent's memory for relevant facts, preferences, "
                "or decisions from past conversations (including other sessions). "
                "Use this when you need context that might have been discussed "
                "before, or when the user asks about something they mentioned earlier."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for — a few keywords or a short question.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of memories to return (1-20, default 5).",
                    },
                },
                "required": ["query"],
            },
        ),
        _execute_recall_memories,
    )


# ============================================================================
# Backward-compatible dispatch function
# ============================================================================


def execute_tool(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Execute a single tool by name and return its result as a string.

    Kept for backward compatibility — delegates to tool_registry.
    """
    return tool_registry.execute(tool_name, tool_input)


def get_available_tools() -> list[str]:
    """Return the names of all registered tool executors."""
    return tool_registry.list_tools()
