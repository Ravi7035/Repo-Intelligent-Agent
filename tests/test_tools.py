"""Phase 2 tool tests (mocked GitHub client, no internet).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from core.github_client import GitHubError
from core.prompts import SYSTEM_PROMPT
from core.tools import MAX_TOOL_CHARS, TOOLS, get_repo_info


def make_client_mock(**methods):
    client = MagicMock()
    for name, value in methods.items():
        getattr(client, name).return_value = value
    ctx = MagicMock()
    ctx.__enter__.return_value = client
    ctx.__exit__.return_value = False
    return ctx


class TestTools(unittest.TestCase):
    def test_tool_returns_json(self):
        ctx = make_client_mock(get_repo={"full_name": "pallets/flask", "stars": 10})
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_repo_info.invoke({"repo": "pallets/flask"})
        self.assertEqual(json.loads(out), {"full_name": "pallets/flask", "stars": 10})

    def test_tool_error_becomes_string_not_exception(self):
        ctx = MagicMock()
        ctx.__enter__.side_effect = GitHubError("boom")
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_repo_info.invoke({"repo": "nope/nope"})
        self.assertTrue(out.startswith("Error:"), out)

    def test_tool_invalid_repo_becomes_string(self):
        with patch(
            "core.tools.GitHubClient.from_full_name",
            side_effect=ValueError("Expected 'owner/repo'"),
        ):
            out = get_repo_info.invoke({"repo": "badformat"})
        self.assertTrue(out.startswith("Error:"), out)

    def test_tool_output_truncated(self):
        ctx = make_client_mock(get_repo={"data": "x" * (MAX_TOOL_CHARS + 5000)})
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_repo_info.invoke({"repo": "pallets/flask"})
        self.assertLessEqual(len(out), MAX_TOOL_CHARS)

    def test_client_closed_after_call(self):
        ctx = make_client_mock(get_repo={"ok": True})
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            get_repo_info.invoke({"repo": "pallets/flask"})
        ctx.__exit__.assert_called_once()

    def test_tool_names_match_system_prompt(self):
        names = {t.name for t in TOOLS}
        self.assertEqual(
            names,
            {
                "get_repo_info",
                "get_repo_languages",
                "get_repo_structure",
                "get_repo_dependencies",
                "get_file_content",
                "list_repo_issues",
                "list_repo_pull_requests",
                "get_pull_request_changes",
                "get_recent_commits",
                "get_repo_contributors",
            },
        )
        for name in names:
            self.assertIn(name, SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
