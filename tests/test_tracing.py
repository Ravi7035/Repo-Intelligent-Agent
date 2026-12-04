"""LangSmith tracing tests (offline; no LangSmith network calls).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import core.agent as agent_module
from core import config
from core.agent import _trace_config, chat
from core.analysis import _default_model_call


def msg(content, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


class TestTracingConfig(unittest.TestCase):
    def test_env_bool_parsing(self):
        for value in ("true", "True", "1", "yes", "on"):
            with patch.dict(os.environ, {"X_TEST": value}):
                self.assertTrue(config._env_bool("X_TEST"))
        for value in ("false", "0", "no", "off", "", "anything"):
            with patch.dict(os.environ, {"X_TEST": value}):
                self.assertFalse(config._env_bool("X_TEST"))

    def test_enabled_requires_request_and_key(self):
        self.assertEqual(
            config.LANGSMITH_TRACING_ENABLED,
            config.LANGSMITH_TRACING_REQUESTED and bool(config.LANGSMITH_API_KEY),
        )
        self.assertIsInstance(config.LANGSMITH_PROJECT, str)

    def test_auto_tracer_disabled_when_not_enabled(self):
        if not config.LANGSMITH_TRACING_ENABLED:
            self.assertEqual(os.environ.get("LANGCHAIN_TRACING_V2"), "false")


class TestTraceConfig(unittest.TestCase):
    def test_run_name_metadata_and_tags(self):
        cfg = _trace_config("cli-7", "[Current repository: pallets/flask]\nhello")
        self.assertEqual(cfg["run_name"], "repo-intel-agent")
        self.assertEqual(cfg["configurable"]["thread_id"], "cli-7")
        self.assertEqual(cfg["metadata"]["repo"], "pallets/flask")
        self.assertEqual(cfg["metadata"]["thread_id"], "cli-7")
        self.assertIn("pallets/flask", cfg["tags"])
        self.assertIn("cli", cfg["tags"])

    def test_no_repo_prefix_omits_repo(self):
        cfg = _trace_config("cli", "hello")
        self.assertNotIn("repo", cfg["metadata"])


class TraceStubAgent:
    def __init__(self):
        self.configs = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": []})

    def invoke(self, payload, config):
        self.configs.append(config)
        from langgraph.types import Command

        if isinstance(payload, Command):
            return {"messages": [msg("done")]}
        interrupt = SimpleNamespace(
            value={"type": "tool_approval", "tool": "get_repo_info", "args": {"repo": "a/b"}}
        )
        return {"messages": [msg("working")], "__interrupt__": [interrupt]}


class TestChatTracing(unittest.TestCase):
    def test_initial_config_has_trace_metadata(self):
        stub = TraceStubAgent()
        reply, _ = chat(stub, "[Current repository: pallets/flask]\nhi",
                        thread_id="cli-9", approval_handler=lambda p: {"action": "approve"})
        self.assertEqual(reply, "done")
        first = stub.configs[0]
        self.assertEqual(first["run_name"], "repo-intel-agent")
        self.assertEqual(first["metadata"]["repo"], "pallets/flask")
        self.assertEqual(first["metadata"]["thread_id"], "cli-9")
        self.assertIn("pallets/flask", first["tags"])

    def test_hitl_decision_added_to_resume_metadata(self):
        stub = TraceStubAgent()
        chat(stub, "hi", approval_handler=lambda p: {"action": "reject", "reason": "no"})
        resume_cfg = stub.configs[-1]
        self.assertEqual(resume_cfg["metadata"]["hitl_tool"], "get_repo_info")
        self.assertEqual(resume_cfg["metadata"]["hitl_action"], "reject")


class TestNestedAnalysisTracing(unittest.TestCase):
    def test_default_model_call_passes_trace_config(self):
        primary, fallback, chain = MagicMock(), MagicMock(), MagicMock()
        chain.invoke.return_value = SimpleNamespace(content="[]")
        primary.with_fallbacks.return_value = chain
        with patch("langchain_groq.ChatGroq", side_effect=[primary, fallback]):
            out = _default_model_call("categorize please")
        self.assertEqual(out, "[]")
        _, kwargs = chain.invoke.call_args
        cfg = kwargs["config"]
        self.assertEqual(cfg["run_name"], "issue-categorization")
        self.assertEqual(cfg["metadata"]["component"], "issue_analysis")
        self.assertIn("issue-analysis", cfg["tags"])


if __name__ == "__main__":
    unittest.main()
