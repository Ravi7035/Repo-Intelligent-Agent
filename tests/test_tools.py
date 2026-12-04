"""Phase 2 tool tests (mocked GitHub client, no internet).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from core.github_client import GitHubError
from core.prompts import SYSTEM_PROMPT
from core.tools import (
    MAX_TOOL_CHARS,
    TOOLS,
    analyze_repo_issues,
    generate_health_report,
    get_pull_request_info,
    get_repo_activity,
    get_repo_info,
)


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

    def test_analyze_repo_issues_tool(self):
        ctx = make_client_mock(list_issues=[{"number": 1, "title": "Crash", "body": "", "labels": []}])
        fake = {"count": 1, "category_counts": {"bug": 1}, "issues": [], "duplicate_candidates": []}
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.analyze_issues", return_value=fake) as mock_analyze,
        ):
            out = analyze_repo_issues.invoke({"repo": "pallets/flask", "limit": 5})
        self.assertEqual(json.loads(out), fake)
        mock_analyze.assert_called_once()

    def test_get_pull_request_info_tool(self):
        ctx = make_client_mock(
            get_pull_request={"number": 42, "title": "Fix"},
            get_pr_files={"number": 42, "files_changed": 1, "files": [], "combined_patch": ""},
        )
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_pull_request_info.invoke({"repo": "pallets/flask", "pr_number": 42})
        data = json.loads(out)
        self.assertEqual(data["details"]["number"], 42)
        self.assertEqual(data["changes"]["files_changed"], 1)

    def test_new_tools_error_becomes_string(self):
        with patch(
            "core.tools.GitHubClient.from_full_name", side_effect=ValueError("bad repo")
        ):
            self.assertTrue(analyze_repo_issues.invoke({"repo": "x"}).startswith("Error:"))
            self.assertTrue(
                get_pull_request_info.invoke({"repo": "x", "pr_number": 1}).startswith("Error:")
            )

    def test_get_repo_activity_tool(self):
        ctx = make_client_mock()
        fake = {"repo": {"full_name": "pallets/flask"}, "health": {"total": 80}}
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.build_snapshot", return_value=fake) as mock_build,
        ):
            out = get_repo_activity.invoke({"repo": "pallets/flask", "days": 7})
        self.assertEqual(json.loads(out), fake)
        self.assertEqual(mock_build.call_args.kwargs["days"], 7)

    def test_generate_health_report_tool_saves_and_returns_paths(self):
        ctx = make_client_mock()
        fake_snapshot = {"repo": {"full_name": "pallets/flask"}, "health": {"total": 80}}
        fake_saved = {"trend": None, "markdown_path": "reports/x.md", "json_path": "reports/x.json"}
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.build_snapshot", return_value=fake_snapshot),
            patch("core.tools.save_report", return_value=fake_saved) as mock_save,
        ):
            out = generate_health_report.invoke({"repo": "pallets/flask"})
        data = json.loads(out)
        self.assertEqual(data["markdown_path"], "reports/x.md")
        self.assertEqual(data["health"]["total"], 80)
        mock_save.assert_called_once_with(fake_snapshot)

    def test_health_tools_error_becomes_string(self):
        with patch(
            "core.tools.GitHubClient.from_full_name", side_effect=ValueError("bad repo")
        ):
            self.assertTrue(get_repo_activity.invoke({"repo": "x"}).startswith("Error:"))
            self.assertTrue(generate_health_report.invoke({"repo": "x"}).startswith("Error:"))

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
                "analyze_repo_issues",
                "get_pull_request_info",
                "get_repo_activity",
                "generate_health_report",
                "get_recent_commits",
                "get_repo_contributors",
            },
        )
        for name in names:
            self.assertIn(name, SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
