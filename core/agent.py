"""LangGraph agent (Phase 2). LangSmith tracing is intentionally NOT used."""
import logging
import warnings

from langchain_core.callbacks import BaseCallbackHandler
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from core.config import GROQ_API_KEY, MAX_RESPONSE_TOKENS, MODEL_FALLBACK, MODEL_PRIMARY
from core.prompts import SYSTEM_PROMPT
from core.tools import TOOLS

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


def build_agent():
    """Create the LangGraph ReAct agent with in-memory conversation state."""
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
            llm, TOOLS, prompt=SYSTEM_PROMPT, checkpointer=MemorySaver()
        )


def chat(agent, message: str, thread_id: str = "cli") -> tuple[str, list[str]]:
    """Send one message; return (reply_text, tool_calls_made_this_turn)."""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 25,
        "callbacks": [token_usage_logger],
    }
    try:
        before = len(agent.get_state(config).values.get("messages", []))
    except Exception:
        before = 0
    result = agent.invoke({"messages": [{"role": "user", "content": message}]}, config)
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
