"""HITL approval tests (interrupt mocked; no graph, no network).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.tools import tool

from core.hitl import apply_decision, build_approval_payload, wrap_tool
from core.tools import TOOLS, TOOLS_WITH_APPROVAL


@tool
def dummy_lookup(query: str, limit: int = 5) -> str:
    """Look something up."""
    return f"{query}:{limit}"


class TestPayloadAndDecision(unittest.TestCase):
    def test_payload_shape(self):
        p = build_approval_payload("get_repo_info", {"repo": "a/b"})
        self.assertEqual(p, {"type": "tool_approval", "tool": "get_repo_info",
                             "args": {"repo": "a/b"}})

    def test_approve_invokes_with_original_args(self):
        fake = MagicMock()
        fake.invoke.return_value = "done"
        out = apply_decision(fake, {"action": "approve"}, {"repo": "a/b"})
        self.assertEqual(out, "done")
        fake.invoke.assert_called_once_with({"repo": "a/b"})

    def test_reject_does_not_invoke(self):
        fake = MagicMock()
        out = apply_decision(fake, {"action": "reject", "reason": "not now"}, {"repo": "a/b"})
        fake.invoke.assert_not_called()
        self.assertIn("Rejected by user", out)
        self.assertIn("not now", out)
        self.assertIn("Do not retry", out)

    def test_edit_merges_args(self):
        fake = MagicMock()
        fake.invoke.return_value = "ok"
        apply_decision(fake, {"action": "edit", "args": {"limit": 3}},
                       {"repo": "a/b", "limit": 10})
        fake.invoke.assert_called_once_with({"repo": "a/b", "limit": 3})

    def test_edit_invalid_args_object(self):
        fake = MagicMock()
        out = apply_decision(fake, {"action": "edit", "args": "nope"}, {"repo": "a/b"})
        fake.invoke.assert_not_called()
        self.assertTrue(out.startswith("Error:"))

    def test_unknown_and_non_dict_decisions_reject(self):
        fake = MagicMock()
        self.assertIn("Rejected by user", apply_decision(fake, {"action": "dance"}, {}))
        self.assertIn("Rejected by user", apply_decision(fake, "approve", {}))
        fake.invoke.assert_not_called()

    def test_invoke_failure_becomes_error_string(self):
        fake = MagicMock()
        fake.invoke.side_effect = ValueError("bad schema")
        out = apply_decision(fake, {"action": "approve"}, {})
        self.assertTrue(out.startswith("Error:"))


class TestWrapTool(unittest.TestCase):
    def test_preserves_name_description_schema(self):
        wrapped = wrap_tool(dummy_lookup)
        self.assertEqual(wrapped.name, dummy_lookup.name)
        self.assertEqual(wrapped.description, dummy_lookup.description)
        self.assertIs(wrapped.args_schema, dummy_lookup.args_schema)

    def test_approve_executes_underlying(self):
        wrapped = wrap_tool(dummy_lookup)
        with patch("core.hitl.interrupt", return_value={"action": "approve"}) as mock_int:
            out = wrapped.func(tool_call_id="call-a", query="flask", limit=2)
        self.assertEqual(out, "flask:2")
        payload = mock_int.call_args.args[0]
        self.assertEqual(payload["tool"], "dummy_lookup")
        self.assertEqual(payload["args"], {"query": "flask", "limit": 2})

    def test_reject_skips_underlying(self):
        wrapped = wrap_tool(dummy_lookup)
        with patch("core.hitl.interrupt", return_value={"action": "reject", "reason": "no"}):
            out = wrapped.func(tool_call_id="call-b", query="flask")
        self.assertIn("Rejected by user", out)

    def test_edit_via_wrapper(self):
        wrapped = wrap_tool(dummy_lookup)
        decision = {"action": "edit", "args": {"limit": 9}}
        with patch("core.hitl.interrupt", return_value=decision):
            out = wrapped.func(tool_call_id="call-c", query="flask", limit=1)
        self.assertEqual(out, "flask:9")

    def test_replay_uses_execution_cache(self):
        wrapped = wrap_tool(dummy_lookup)
        with patch("core.hitl.interrupt", return_value={"action": "approve"}) as mock_int:
            first = wrapped.func(tool_call_id="call-replay", query="one")
            # Simulate LangGraph replaying the node on a second interrupt resume:
            # same tool_call_id must not re-derive a different result.
            second = wrapped.func(tool_call_id="call-replay", query="two")
        self.assertEqual(first, "one:5")
        self.assertEqual(second, "one:5")

    def test_all_tools_wrapped_with_same_names(self):
        self.assertEqual([t.name for t in TOOLS_WITH_APPROVAL], [t.name for t in TOOLS])
        self.assertEqual(len(TOOLS_WITH_APPROVAL), 14)


if __name__ == "__main__":
    unittest.main()
