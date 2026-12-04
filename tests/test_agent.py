"""Phase 2 agent tests (mocked LLM/graph, no internet, no API calls).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import core.agent as agent_module
from core.agent import build_agent, chat
from core.config import MODEL_FALLBACK, MODEL_PRIMARY


def msg(content, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


class StubAgent:
    def __init__(self, prior, new):
        self._prior, self._new = prior, new
        self.invoke_config = None

    def get_state(self, config):
        return SimpleNamespace(values={"messages": self._prior})

    def invoke(self, payload, config):
        self.invoke_config = config
        return {"messages": self._prior + self._new}


class InterruptStubAgent:
    """First invoke pauses for approval; resume returns the final reply."""

    def __init__(self):
        self.resume_inputs = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": []})

    def invoke(self, payload, config):
        from langgraph.types import Command

        if isinstance(payload, Command):
            self.resume_inputs.append(payload)
            return {"messages": [msg("done after approval")]}
        interrupt_obj = SimpleNamespace(
            value={"type": "tool_approval", "tool": "get_repo_info", "args": {"repo": "a/b"}}
        )
        return {"messages": [msg("working")], "__interrupt__": [interrupt_obj]}


class TestChatInterrupts(unittest.TestCase):
    def test_handler_decision_resumed_via_command(self):
        from langgraph.types import Command

        stub = InterruptStubAgent()
        seen = []

        def handler(payload):
            seen.append(payload)
            return {"action": "approve"}

        reply, _ = chat(stub, "hi", approval_handler=handler)
        self.assertEqual(reply, "done after approval")
        self.assertEqual(seen[0]["tool"], "get_repo_info")
        self.assertEqual(len(stub.resume_inputs), 1)
        self.assertIsInstance(stub.resume_inputs[0], Command)
        self.assertEqual(stub.resume_inputs[0].resume, {"action": "approve"})

    def test_no_handler_auto_rejects(self):
        stub = InterruptStubAgent()
        reply, _ = chat(stub, "hi")
        self.assertEqual(reply, "done after approval")
        self.assertEqual(stub.resume_inputs[0].resume["action"], "reject")

    def test_handler_exception_auto_rejects(self):
        stub = InterruptStubAgent()

        def boom(payload):
            raise EOFError

        reply, _ = chat(stub, "hi", approval_handler=boom)
        self.assertEqual(reply, "done after approval")
        self.assertEqual(stub.resume_inputs[0].resume["action"], "reject")


class TestChat(unittest.TestCase):
    def test_reply_and_tool_calls_reported(self):
        prior = [msg("old")]
        new = [
            msg("", [{"name": "get_repo_info", "args": {"repo": "pallets/flask"}}]),
            msg("Flask has many stars."),
        ]
        stub = StubAgent(prior, new)
        reply, tools = chat(stub, "overview?")
        self.assertEqual(reply, "Flask has many stars.")
        self.assertEqual(tools, ["get_repo_info({'repo': 'pallets/flask'})"])
        self.assertEqual(stub.invoke_config["configurable"]["thread_id"], "cli")
        self.assertEqual(stub.invoke_config["recursion_limit"], 25)

    def test_content_blocks_joined(self):
        stub = StubAgent([], [msg([{"text": "line1"}, {"text": "line2"}])])
        reply, tools = chat(stub, "hi")
        self.assertEqual(reply, "line1\nline2")
        self.assertEqual(tools, [])

    def test_thread_id_passed_through(self):
        stub = StubAgent([], [msg("ok")])
        chat(stub, "hi", thread_id="cli-3")
        self.assertEqual(stub.invoke_config["configurable"]["thread_id"], "cli-3")


class TestTokenUsageLogger(unittest.TestCase):
    def test_logs_estimated_size_without_content(self):
        handler = agent_module.TokenUsageLogger()
        messages = [[msg("hello world"), msg("x" * 400)]]
        with self.assertLogs("core.agent", level="INFO") as logs:
            handler.on_chat_model_start({}, messages)
        self.assertIn("2 messages", logs.output[0])
        self.assertIn("411 chars", logs.output[0])
        self.assertNotIn("hello world", logs.output[0])


class TestPruneMessages(unittest.TestCase):
    def _messages(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        return [
            HumanMessage(content="first question"),
            AIMessage(content="", tool_calls=[{"name": "get_repo_info", "args": {}, "id": "1"}]),
            ToolMessage(content="z" * 5000, tool_call_id="1", name="get_repo_info"),
            AIMessage(content="first answer"),
            HumanMessage(content="second question"),
            AIMessage(content="", tool_calls=[{"name": "get_repo_info", "args": {}, "id": "2"}]),
            ToolMessage(content="y" * 5000, tool_call_id="2", name="get_repo_info"),
        ]

    def test_stale_tool_result_condensed_current_turn_kept(self):
        msgs = self._messages()
        pruned = agent_module.prune_messages(msgs)
        self.assertLess(len(pruned[2].content), 500)
        self.assertIn("Condensed get_repo_info result", pruned[2].content)
        self.assertEqual(len(pruned[6].content), 5000)  # current turn intact
        self.assertEqual(pruned[0].content, "first question")
        self.assertEqual(pruned[3].content, "first answer")

    def test_original_state_not_mutated(self):
        msgs = self._messages()
        agent_module.prune_messages(msgs)
        self.assertEqual(len(msgs[2].content), 5000)

    def test_pre_model_hook_returns_llm_input(self):
        out = agent_module._pre_model_hook({"messages": self._messages()})
        self.assertIn("llm_input_messages", out)
        self.assertEqual(len(out["llm_input_messages"]), 7)


class TestPromptGuidance(unittest.TestCase):
    def test_issue_and_pr_guidance_present(self):
        prompt = agent_module.SYSTEM_PROMPT
        self.assertIn("analyze_repo_issues", prompt)
        self.assertIn("get_pull_request_info", prompt)
        self.assertIn("potential", prompt)  # duplicate candidates wording
        for section in ("Summary", "Risk", "Correctness", "Security", "Verdict"):
            self.assertIn(section, prompt)
        self.assertIn("never invent line numbers", prompt)

    def test_activity_health_guidance_present(self):
        prompt = agent_module.SYSTEM_PROMPT
        self.assertIn("get_repo_activity", prompt)
        self.assertIn("generate_health_report", prompt)
        self.assertIn("EXACTLY as given", prompt)
        self.assertIn("markdown_path", prompt)

    def test_rejection_guidance_present(self):
        prompt = agent_module.SYSTEM_PROMPT
        self.assertIn("rejected by the user", prompt)
        self.assertIn("do NOT retry that tool", prompt)


class TestBuildAgent(unittest.TestCase):
    def test_missing_key_raises(self):
        with patch.object(agent_module, "GROQ_API_KEY", ""):
            with self.assertRaises(RuntimeError):
                build_agent()

    def test_primary_with_fallback_and_react_agent(self):
        primary, fallback = MagicMock(), MagicMock()
        llm_chain = MagicMock()
        primary.with_fallbacks.return_value = llm_chain
        sentinel = object()
        with (
            patch.object(agent_module, "GROQ_API_KEY", "test-key"),
            patch.object(agent_module, "ChatGroq", side_effect=[primary, fallback]) as mock_groq,
            patch.object(agent_module, "create_react_agent", return_value=sentinel) as mock_create,
            patch.object(agent_module, "MemorySaver", return_value=MagicMock()) as mock_saver,
        ):
            result = build_agent()
        self.assertIs(result, sentinel)
        models = [c.kwargs["model"] for c in mock_groq.call_args_list]
        self.assertEqual(models, [MODEL_PRIMARY, MODEL_FALLBACK])
        self.assertTrue(all(c.kwargs["temperature"] == 0 for c in mock_groq.call_args_list))
        # Groq counts requested output against the 8k TPM limit: keep it small.
        self.assertTrue(
            all(c.kwargs["max_tokens"] == agent_module.MAX_RESPONSE_TOKENS
                for c in mock_groq.call_args_list)
        )
        self.assertLessEqual(agent_module.MAX_RESPONSE_TOKENS, 1500)
        primary.with_fallbacks.assert_called_once_with([fallback])
        args, kwargs = mock_create.call_args
        self.assertIs(args[0], llm_chain)
        self.assertIs(args[1], agent_module.TOOLS_WITH_APPROVAL)  # HITL default on
        self.assertEqual(kwargs["prompt"], agent_module.SYSTEM_PROMPT)
        self.assertIn("checkpointer", kwargs)
        self.assertIs(kwargs["pre_model_hook"], agent_module._pre_model_hook)
        mock_saver.assert_called_once_with()

    def test_hitl_off_uses_plain_tools_and_shared_checkpointer(self):
        from unittest.mock import MagicMock as _MM

        sentinel, saver = object(), _MM()
        with (
            patch.object(agent_module, "GROQ_API_KEY", "test-key"),
            patch.object(agent_module, "ChatGroq", side_effect=[_MM(), _MM()]),
            patch.object(agent_module, "create_react_agent", return_value=sentinel) as mock_create,
            patch.object(agent_module, "MemorySaver") as mock_saver,
        ):
            result = build_agent(hitl=False, checkpointer=saver)
        self.assertIs(result, sentinel)
        args, kwargs = mock_create.call_args
        self.assertIs(args[1], agent_module.TOOLS)
        self.assertIs(kwargs["checkpointer"], saver)
        mock_saver.assert_not_called()


if __name__ == "__main__":
    unittest.main()
