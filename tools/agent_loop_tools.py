"""Dispatch rules shared with plugin setup, which must not import the tool execution stack."""

from session_rules.tool_call_entries import LEGACY_TOOL_ALIASES

AGENT_LOOP_TOOLS = frozenset({"todo_list", "memory", "session_search", "delegate_task"})


def requires_agent_loop(name: str) -> bool:
    """Match the name after the same alias resolution as handle_function_call."""
    return LEGACY_TOOL_ALIASES.get(name, name) in AGENT_LOOP_TOOLS
