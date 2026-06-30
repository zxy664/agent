"""
Session — interactive REPL and CLI argument parsing.

Provides the user-facing interface for the agent:

  - Interactive read-eval-print loop (ephemeral or persistent session).
  - Single-query CLI mode (optionally against a named session).
  - Session management commands within the REPL.

Session workflow (two independent windows)::

    # Window 1 — weather & todos
    python agent_loop.py --new "window-1"
    You [window-1]> What's the weather in Beijing?

    # Window 2 — weekly report
    python agent_loop.py --new "window-2"
    You [window-2]> Help me write a weekly report.

    # Later, resume either window:
    python agent_loop.py --session <id>
"""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from tools import tool_registry
from tool_execute import register_all_tools

if TYPE_CHECKING:
    from agent_loop import Agent

# Ensure tools are registered before the REPL starts.
register_all_tools()


# ============================================================================
# REPL
# ============================================================================


class Session:
    """Interactive REPL session wrapping an Agent instance.

    Parameters
    ----------
    agent:
        The Agent that handles LLM interaction.
    session_id:
        If provided, all turns are persisted to this session on disk.
        If None, the REPL runs in ephemeral mode — conversation history
        is kept in memory for the lifetime of this REPL process, but
        is lost on exit.
    """

    def __init__(
        self, agent: Agent, *, session_id: str | None = None
    ) -> None:
        self.agent = agent
        self.session_id = session_id
        self._session_name: str | None = None

        if session_id:
            summary = agent.get_session_summary(session_id)
            if summary:
                self._session_name = summary.get("name", "") or session_id
        else:
            # Ephemeral mode: create an in-memory state that lives for
            # the duration of this REPL process.  Turns accumulate in
            # memory so the agent remembers previous exchanges within
            # the same REPL session.
            from state import AgentState

            self._ephemeral_state = AgentState(max_turns=agent.max_turns)

    def repl(self) -> None:
        """Run an interactive read-eval-print loop."""
        tool_names = tool_registry.list_tools()

        # --- Header ---
        print("=" * 55)
        if self.session_id:
            print(
                f"  Session: {self._session_name}  ({self.session_id})"
            )
            # Show memory summary on start
            mem_summary = self.agent.get_memory_summary(self.session_id)
            if mem_summary:
                print("  --- Memories ---")
                mem = self.agent.get_memory_manager().load(self.session_id)
                if mem:
                    for e in mem.entries[-5:]:  # last 5 memories
                        print(f"    [{e.category}] {e.content}")
                print("  ---------------")
        print("  Minimal Agent  |  model:", self.agent.model)
        print(f"  Max turns: {self.agent.max_turns}")
        print(f"  Tools ({len(tool_names)}): {', '.join(tool_names)}")
        print("  Type 'exit' / 'quit' to stop, '/help' for commands")
        print("=" * 55)

        while True:
            try:
                prompt = self._build_prompt()
                raw = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if raw.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if not raw:
                continue

            # --- Slash commands ---
            if raw.startswith("/"):
                handled = self._dispatch_command(raw)
                if handled is True:
                    continue  # command was handled
                if handled is False:
                    return  # command requested exit
                # None → not a command, fall through to agent

            print()  # blank line before response
            if self.session_id:
                result = self.agent.run(raw, session_id=self.session_id)
            else:
                result = self.agent.run(raw, state=self._ephemeral_state)
            print(f"\nAgent> {result}")

    # ------------------------------------------------------------------
    # Slash commands
    # ------------------------------------------------------------------

    def _dispatch_command(self, raw: str) -> bool | None:
        """Handle a slash command.

        Returns
        -------
        True     command was handled, continue REPL.
        False    command requested REPL exit.
        None     not a recognized command (fall through to agent).
        """
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd == "/help":
            self._cmd_help()
            return True

        if cmd == "/tools":
            self._cmd_tools()
            return True

        if cmd == "/sessions" or cmd == "/list":
            self._cmd_list_sessions()
            return True

        if cmd == "/new":
            self._cmd_new_session(arg)
            return True

        if cmd == "/switch":
            self._cmd_switch_session(arg)
            return True

        if cmd == "/delete":
            self._cmd_delete_session(arg)
            return True

        if cmd == "/info":
            self._cmd_info()
            return True

        if cmd == "/memory":
            self._cmd_memory(arg)
            return True

        if cmd == "/trace":
            self._cmd_trace(arg)
            return True

        return None  # not a slash command we handle

    def _cmd_help(self) -> None:
        print()
        print("  Commands:")
        print("    /help              This help text")
        print("    /tools             List available tools with descriptions")
        print("    /sessions, /list   List all persistent sessions")
        print("    /new <name>        Create a new named session")
        print("    /switch <id>       Switch to a different session")
        print("    /delete <id>       Delete a session from disk")
        print("    /info              Show current session details")
        print("    /memory [list|add <text>|rm <id>]")
        print("                       Manage session memories")
        print("    /trace [summary|list|export [file]|clear]")
        print("                       Inspect tool-call trace data")
        print("    exit, quit         Exit the REPL")
        print()

    def _cmd_tools(self) -> None:
        print()
        for name in sorted(tool_registry.list_tools()):
            td = tool_registry.get(name)
            if td:
                risk_badge = (
                    "⚠️  HIGH RISK" if td.risk_level == "high"
                    else "✓ low risk"
                )
                print(f"  {td.name}  [{risk_badge}]")
                print(f"    {td.description}")
                required = td.input_schema.get("required", [])
                props = td.input_schema.get("properties", {})
                if props:
                    for pname, pinfo in props.items():
                        req = " (required)" if pname in required else ""
                        desc = pinfo.get("description", "")
                        print(f"    - {pname}: {desc}{req}")
                    print()
        print()

    def _cmd_list_sessions(self) -> None:
        sessions = self.agent.list_sessions()
        print()
        if not sessions:
            print("  (no saved sessions)")
        else:
            for s in sessions:
                marker = " *" if s["id"] == self.session_id else "  "
                print(
                    f"  {marker} [{s['id']}] {s['name']}"
                    f"  ({s['turn_count']} turns,"
                    f" last active: {self._fmt_ts(s['last_active_at'])})"
                )
        print()

    def _cmd_new_session(self, name: str) -> None:
        if not name:
            print("\n  Usage: /new <name>\n")
            return
        sid = self.agent.create_session(name)
        self.session_id = sid
        self._session_name = name
        print(f"\n  Created session [{sid}] '{name}'. You are now in this session.\n")

    def _cmd_switch_session(self, session_id: str) -> None:
        if not session_id:
            print("\n  Usage: /switch <session-id>\n")
            return
        summary = self.agent.get_session_summary(session_id)
        if summary is None:
            print(f"\n  Session '{session_id}' not found. Use /list to see available sessions.\n")
            return
        self.session_id = session_id
        self._session_name = summary.get("name", "") or session_id
        print(
            f"\n  Switched to session [{session_id}]"
            f" '{self._session_name}'"
            f" ({summary['turn_count']} turns)."
        )
        # Show memories for this session
        mem = self.agent.get_memory_manager().load(session_id)
        if mem and mem.entries:
            print(f"  Memories ({len(mem.entries)}):")
            for e in mem.entries[-5:]:
                print(f"    [{e.category}] {e.content}")
        print()

    def _cmd_delete_session(self, session_id: str) -> None:
        if not session_id:
            print("\n  Usage: /delete <session-id>\n")
            return
        summary = self.agent.get_session_summary(session_id)
        if summary is None:
            print(f"\n  Session '{session_id}' not found.\n")
            return
        self.agent.delete_session(session_id)
        print(f"\n  Deleted session [{session_id}] '{summary['name']}'.\n")
        if self.session_id == session_id:
            self.session_id = None
            self._session_name = None
            print("  You are now in ephemeral mode (no session).\n")

    def _cmd_info(self) -> None:
        print()
        if self.session_id:
            summary = self.agent.get_session_summary(self.session_id)
            if summary:
                print(f"  Session ID:   {summary['id']}")
                print(f"  Name:         {summary['name']}")
                print(f"  Created:      {self._fmt_ts(summary['created_at'])}")
                print(f"  Last active:  {self._fmt_ts(summary['last_active_at'])}")
                print(f"  Turn count:   {summary['turn_count']}")
                # Memory info
                mem = self.agent.get_memory_manager().load(self.session_id)
                mem_count = len(mem.entries) if mem else 0
                print(f"  Memories:     {mem_count}")
            else:
                print(f"  Session ID:   {self.session_id}  (not found on disk)")
        else:
            print("  Mode: ephemeral (no session — history lost on exit)")
        print()

    def _cmd_memory(self, arg: str) -> None:
        """Handle /memory commands: list, add <text>, rm <id>."""
        if not self.session_id:
            print("\n  No active session. Create or switch to a session first.\n")
            return

        parts = arg.split(maxsplit=1)
        subcmd = parts[0].lower() if parts else "list"
        subarg = parts[1] if len(parts) > 1 else ""

        if subcmd == "list" or not subcmd:
            entries = self.agent.list_memories(self.session_id)
            print()
            if not entries:
                print("  (no memories for this session)")
            else:
                print(f"  Memories for '{self._session_name}' ({len(entries)}):")
                for e in entries:
                    ts = self._fmt_ts(e["timestamp"])
                    print(
                        f"    [{e['id']}] [{e['category']}] turn {e['turn']} ({ts})"
                    )
                    print(f"      {e['content']}")
            print()

        elif subcmd == "add":
            if not subarg:
                print("\n  Usage: /memory add <text>\n")
                return
            entry = self.agent.add_memory(
                self.session_id, subarg,
                session_name=self._session_name or "",
            )
            if entry:
                print(f"\n  Memory added [{entry['id']}]: {entry['content']}\n")

        elif subcmd == "rm":
            if not subarg:
                print("\n  Usage: /memory rm <memory-id>\n")
                return
            removed = self.agent.remove_memory(self.session_id, subarg)
            if removed:
                print(f"\n  Memory [{subarg}] removed.\n")
            else:
                print(f"\n  Memory '{subarg}' not found.\n")

        else:
            print(f"\n  Unknown /memory subcommand: '{subcmd}'")
            print("  Usage: /memory [list|add <text>|rm <id>]\n")

    def _cmd_trace(self, arg: str) -> None:
        """Handle /trace commands: summary, list, export, clear."""
        if not self.session_id:
            print("\n  No active session. Create or switch to a session first.\n")
            return

        parts = arg.split(maxsplit=1)
        subcmd = parts[0].lower() if parts else "summary"
        subarg = parts[1] if len(parts) > 1 else ""

        if subcmd == "summary" or not subcmd:
            summary = self.agent.get_trace_summary(self.session_id)
            print()
            if summary.total_calls == 0:
                print("  (no trace data for this session)")
            else:
                print(f"  Trace Summary for '{self._session_name}':")
                print(f"    Total calls:    {summary.total_calls}")
                print(f"    Success:        {summary.success_count}")
                print(f"    Errors:         {summary.error_count}")
                print(f"    Denied:         {summary.denied_count}")
                print(f"    Total time:     {summary.total_duration_ms}ms")
                print(f"    Avg time:       {summary.avg_duration_ms}ms")
                print(f"    Fastest:        {summary.min_duration_ms}ms")
                print(f"    Slowest:        {summary.max_duration_ms}ms")
                if summary.tool_stats:
                    print(f"    Per-tool stats:")
                    for tname, tstats in sorted(summary.tool_stats.items()):
                        print(
                            f"      {tname}: {tstats['count']} calls, "
                            f"{tstats['errors']} errors, "
                            f"{tstats['denied']} denied, "
                            f"{tstats['avg_ms']}ms avg"
                        )
                if summary.timeline:
                    print(f"    Timeline:")
                    for line in summary.timeline:
                        print(f"      {line}")
            print()

        elif subcmd == "list":
            tool_filter = subarg if subarg else None
            spans = self.agent.get_trace_spans(
                self.session_id, tool_name=tool_filter,
            )
            print()
            if not spans:
                filt_msg = f" for '{tool_filter}'" if tool_filter else ""
                print(f"  (no trace spans{filt_msg})")
            else:
                label = f" for '{tool_filter}'" if tool_filter else ""
                print(f"  Trace spans{label} ({len(spans)}):")
                for s in sorted(spans, key=lambda x: x.started_at):
                    print(f"    {s.one_line()}")
            print()

        elif subcmd == "export":
            if subarg == "file":
                # Export to a JSON file in the traces/ directory
                exported = self.agent.export_trace(self.session_id, format="json")
                import os
                os.makedirs("traces", exist_ok=True)
                path = f"traces/{self.session_id}.trace.json"
                with open(path, "w", encoding="utf-8") as f:
                    f.write(exported)
                print(f"\n  Trace data exported to {path}\n")
            else:
                # Print to console
                exported = self.agent.export_trace(self.session_id, format="text")
                print()
                print(exported)
                print()

        elif subcmd == "clear":
            self.agent.clear_trace(self.session_id)
            print(f"\n  Trace data cleared for session '{self._session_name}'.\n")

        else:
            print(f"\n  Unknown /trace subcommand: '{subcmd}'")
            print("  Usage: /trace [summary|list [tool]|export [file]|clear]\n")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_prompt(self) -> str:
        """Build the REPL prompt string."""
        if self.session_id:
            label = self._session_name or self.session_id
            return f"\nYou [{label}]> "
        return "\nYou> "

    @staticmethod
    def _fmt_ts(ts: str) -> str:
        """Format an ISO timestamp for display (short form)."""
        if not ts:
            return "unknown"
        # "2026-06-29T12:34:56+00:00" → "2026-06-29 12:34"
        return ts[:16].replace("T", " ")


# ============================================================================
# CLI argument parsing
# ============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Minimal Agent Loop — with persistent session support"
    )

    # Query (positional)
    p.add_argument(
        "query", nargs="*", help="Single query (omit for REPL mode)"
    )

    # Model / behaviour
    p.add_argument(
        "--model", default=None, help="Model ID (default: claude-sonnet-4-6)"
    )
    p.add_argument(
        "--max-turns", type=int, default=10, help="Max tool-calling turns"
    )
    p.add_argument(
        "--quiet", action="store_true", help="Suppress tool-call logging"
    )
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable extended thinking",
    )
    p.add_argument(
        "--max-context-tokens",
        type=int,
        default=100_000,
        help="Soft token limit that triggers context compression (default: 100000)",
    )

    # --- Session management ---
    p.add_argument(
        "--session",
        default=None,
        metavar="ID",
        help="Resume a persistent session by ID",
    )
    p.add_argument(
        "--new",
        default=None,
        dest="new_session",
        metavar="NAME",
        help="Create a new persistent session with the given name",
    )
    p.add_argument(
        "--list",
        action="store_true",
        dest="list_sessions",
        help="List all persistent sessions and exit",
    )
    p.add_argument(
        "--delete",
        default=None,
        dest="delete_session",
        metavar="ID",
        help="Delete a persistent session by ID and exit",
    )

    return p.parse_args(argv)


# ============================================================================
# Main entry
# ============================================================================


def main(argv: list[str] | None = None) -> None:
    """CLI entry point — REPL, single query, or session management."""
    from agent_loop import Agent

    args = parse_args(argv)
    agent = Agent(
        model=args.model,
        max_turns=args.max_turns,
        verbose=not args.quiet,
        enable_thinking=not args.no_thinking,
        max_context_tokens=args.max_context_tokens,
    )

    # --list: show sessions and exit
    if args.list_sessions:
        sessions = agent.list_sessions()
        if not sessions:
            print("(no saved sessions)")
        else:
            print(f"{'ID':<14} {'Name':<20} {'Turns':<7} Last active")
            print("-" * 65)
            for s in sessions:
                ts = s["last_active_at"][:16].replace("T", " ") if s["last_active_at"] else "unknown"
                print(
                    f"{s['id']:<14} {s['name']:<20}"
                    f" {s['turn_count']:<7} {ts}"
                )
        return

    # --delete <id>: remove a session and exit
    if args.delete_session:
        summary = agent.get_session_summary(args.delete_session)
        if summary is None:
            print(f"Session '{args.delete_session}' not found.", file=sys.stderr)
            sys.exit(1)
        agent.delete_session(args.delete_session)
        print(f"Deleted session [{args.delete_session}] '{summary['name']}'.")
        return

    # Resolve session_id (--new takes precedence over --session)
    session_id: str | None = None

    if args.new_session:
        session_id = agent.create_session(args.new_session)
        print(f"Created session [{session_id}] '{args.new_session}'.")
    elif args.session:
        summary = agent.get_session_summary(args.session)
        if summary is None:
            print(
                f"Session '{args.session}' not found. "
                f"Use --list to see available sessions.",
                file=sys.stderr,
            )
            sys.exit(1)
        session_id = args.session

    # Single query mode
    if args.query:
        result = agent.run(" ".join(args.query), session_id=session_id)
        print(result)
    else:
        # REPL mode — auto-create a session if none was specified so that
        # conversation history is always persisted.
        if session_id is None:
            import uuid
            auto_name = f"auto-{uuid.uuid4().hex[:8]}"
            session_id = agent.create_session(auto_name)
            print(f"Auto-created session [{session_id}] '{auto_name}'.")
            print(f"Resume later with: python session.py --session {session_id}")
            print()

        session = Session(agent, session_id=session_id)
        session.repl()


if __name__ == "__main__":
    main()
