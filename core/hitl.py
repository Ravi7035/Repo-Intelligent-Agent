"""Human-in-the-loop tool approval via LangGraph interrupts.

Each tool is wrapped so that, before executing, it raises an interrupt with
the tool name and arguments. The caller (CLI) resumes the graph with a
decision: approve, reject (the agent is told and carries on), or edit args.

Important LangGraph behavior (verified by spike): resuming an interrupt
replays the tools node, so a previously approved tool in the same batch
would run again. An execution cache keyed by tool_call_id prevents any
tool from executing more than once per call.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Annotated, Any

from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.types import interrupt

_EXEC_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_EXEC_CACHE_MAX = 128
_LOCK = threading.Lock()


def build_approval_payload(tool_name: str, args: dict) -> dict:
    return {"type": "tool_approval", "tool": tool_name, "args": dict(args or {})}


def _reject_message(reason: str = "") -> str:
    suffix = f" Reason: {reason.strip()}" if reason and reason.strip() else ""
    return (
        f"Rejected by user.{suffix} Do not retry this tool in this turn; "
        "answer with the information you already have and acknowledge the rejection."
    )


def apply_decision(tool: Any, decision: Any, original_args: dict) -> str:
    """Execute (or skip) a tool according to the human's decision."""
    if not isinstance(decision, dict):
        return _reject_message("invalid approval decision")
    action = decision.get("action")
    if action == "reject":
        reason = decision.get("reason", "")
        return _reject_message(str(reason) if reason else "")
    if action == "edit":
        edited = decision.get("args")
        if not isinstance(edited, dict):
            return "Error: edited arguments were not a valid object; tool not executed."
        args = {**(original_args or {}), **edited}
    elif action == "approve":
        args = dict(original_args or {})
    else:
        return _reject_message(f"unknown approval action: {action!r}")
    try:
        return tool.invoke(args)
    except Exception as exc:  # e.g. schema validation of edited args
        return f"Error: tool execution failed after approval: {exc}"


def _cached_result(tool_call_id: str | None):
    if not tool_call_id:
        return None, False
    with _LOCK:
        if tool_call_id in _EXEC_CACHE:
            _EXEC_CACHE.move_to_end(tool_call_id)
            return _EXEC_CACHE[tool_call_id], True
    return None, False


def _store_result(tool_call_id: str | None, result: Any) -> None:
    if not tool_call_id:
        return
    with _LOCK:
        _EXEC_CACHE[tool_call_id] = result
        _EXEC_CACHE.move_to_end(tool_call_id)
        while len(_EXEC_CACHE) > _EXEC_CACHE_MAX:
            _EXEC_CACHE.popitem(last=False)


def wrap_tool(original: Any) -> StructuredTool:
    """Wrap a tool so it requests human approval (via interrupt) first."""

    def _wrapper(tool_call_id: Annotated[str, InjectedToolCallId], **kwargs):
        decision = interrupt(build_approval_payload(original.name, kwargs))
        cached, hit = _cached_result(tool_call_id)
        if hit:
            return cached
        result = apply_decision(original, decision, kwargs)
        # Only cache real executions; rejections are cheap to reproduce.
        if not (isinstance(decision, dict) and decision.get("action") == "reject"):
            _store_result(tool_call_id, result)
        return result

    return StructuredTool.from_function(
        func=_wrapper,
        name=original.name,
        description=original.description,
        args_schema=original.args_schema,
    )
