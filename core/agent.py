"""LangGraph agent. LangSmith tracing is opt-in via environment configuration."""
import logging
import warnings

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

from core.config import (
    GROQ_API_KEY,
    LANGSMITH_PROJECT,
    LANGSMITH_TRACING_ENABLED,
    MAX_RESPONSE_TOKENS,
    MODEL_FALLBACK,
    MODEL_PRIMARY,
)
from core.prompts import SYSTEM_PROMPT
from core.tools import TOOLS, TOOLS_WITH_APPROVAL

logger = logging.getLogger(__name__)


class TokenUsageLogger(BaseCallbackHandler):
    """Log an estimated token size for each Groq request (no content logged)."""

    def on_chat_model_start(self, serialized, messages, **kwargs):
        count = 0
        chars = 0
        for batch in messages or []:
            for msg in batch or []:
                count += 1
                content = getattr(msg, "content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(p.get("text", "")) if isinstance(p, dict) else str(p)
                        for p in content
                    )
                chars += len(str(content))
                for call in getattr(msg, "tool_calls", None) or []:
                    chars += len(str(call))
        logger.info(
            "Groq request estimate: %d messages, %d chars (~%d tokens, excl. tool schemas)",
            count, chars, chars // 4,
        )


token_usage_logger = TokenUsageLogger()

CONDENSED_TOOL_CHARS = 400


def prune_messages(messages):
    """Condense stale tool results in the model's view (state is untouched).

    Tool results from turns before the latest user message are replaced with
    a short digest; the current turn's tool results, and all user/assistant
    messages, are kept verbatim. This bounds context growth across a long
    CLI session without deleting any conversation history.
    """
    messages = list(messages or [])
    last_human = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=None,
    )
    if last_human is None:
        return messages
    out = []
    for i, msg in enumerate(messages):
        if i < last_human and isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if len(content) > CONDENSED_TOOL_CHARS:
                name = getattr(msg, "name", None) or "tool"
                digest = (
                    f"[Condensed {name} result from an earlier turn: "
                    f"{content[:300]} ...]"
                )
                out.append(msg.model_copy(update={"content": digest}))
                continue
        out.append(msg)
    return out


def _pre_model_hook(state):
    messages = state["messages"] if isinstance(state, dict) else getattr(state, "messages", [])
    return {"llm_input_messages": prune_messages(messages)}


def build_agent(hitl: bool = True, checkpointer=None):
    """Create the LangGraph ReAct agent with in-memory conversation state.

    With ``hitl`` (default), every tool call pauses for human approval via a
    LangGraph interrupt. Pass a shared ``checkpointer`` to preserve history
    when rebuilding (e.g. toggling HITL in the CLI).
    """
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not set in .env")
    primary = ChatGroq(
        model=MODEL_PRIMARY,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_tokens=MAX_RESPONSE_TOKENS,
    )
    fallback = ChatGroq(
        model=MODEL_FALLBACK,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_tokens=MAX_RESPONSE_TOKENS,
    )
    # If the primary model fails (rate limit / model error), retry on fallback.
    llm = primary.with_fallbacks([fallback])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")
        return create_react_agent(
            llm, TOOLS_WITH_APPROVAL if hitl else TOOLS,
            prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer if checkpointer is not None else MemorySaver(),
            pre_model_hook=_pre_model_hook,
        )


def _repo_from_message(message: str) -> str | None:
    prefix = "[Current repository: "
    if message.startswith(prefix):
        end = message.find("]", len(prefix))
        if end > len(prefix):
            return message[len(prefix):end].strip() or None
    return None


def _trace_config(thread_id: str, message: str) -> dict:
    repo = _repo_from_message(message)
    metadata = {
        "thread_id": thread_id,
        "langsmith_project": LANGSMITH_PROJECT,
        "langsmith_tracing_enabled": LANGSMITH_TRACING_ENABLED,
    }
    tags = ["repo-intel-agent", "cli", thread_id]
    if repo:
        metadata["repo"] = repo
        tags.append(repo)
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 25,
        "callbacks": [token_usage_logger],
        "run_name": "repo-intel-agent",
        "metadata": metadata,
        "tags": tags,
    }


def _interrupt_payload(result) -> dict | None:
    interrupts = (result or {}).get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"value": value}


def chat(agent, message: str, thread_id: str = "cli", approval_handler=None) -> tuple[str, list[str]]:
    """Send one message; return (reply_text, tool_calls_made_this_turn).

    If the agent pauses for tool approval (HITL interrupt), ``approval_handler``
    is called with the approval payload and must return a decision dict
    ({"action": "approve"/"reject"/"edit", ...}). Without a handler, pending
    tools are auto-rejected so non-interactive callers never hang.
    """
    config = _trace_config(thread_id, message)
    try:
        before = len(agent.get_state(config).values.get("messages", []))
    except Exception:
        before = 0
    result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config)
    while (payload := _interrupt_payload(result)) is not None:
        if approval_handler is not None:
            try:
                decision = approval_handler(payload)
            except Exception as exc:  # a broken/EOF prompt must not hang the graph
                logger.warning("Approval handler failed (%s); rejecting tool", exc)
                decision = {"action": "reject", "reason": "approval prompt unavailable"}
        else:
            decision = {"action": "reject", "reason": "approval required but no handler provided"}
        logger.info("Approval decision for %s: %s", payload.get("tool"), decision)
        resume_config = dict(config)
        resume_config["metadata"] = {
            **config.get("metadata", {}),
            "hitl_tool": payload.get("tool"),
            "hitl_action": decision.get("action") if isinstance(decision, dict) else None,
        }
        result = agent.invoke(Command(resume=decision), resume_config)
    messages = result["messages"]
    tool_calls: list[str] = []
    for msg in messages[before:]:
        for call in getattr(msg, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
            if name:
                tool_calls.append(f"{name}({args})")
                logger.info("Tool call: %s(%s)", name, args)
    reply = messages[-1].content if messages else ""
    if isinstance(reply, list):  # some models return content blocks
        reply = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in reply
        )
    return str(reply).strip(), tool_calls
