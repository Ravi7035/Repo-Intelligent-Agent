"""Phase 2 tool tests (mocked GitHub client, no internet).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from core.analysis import analyze_issues as real_analyze_issues
from core.github_client import GitHubError
from core.prompts import SYSTEM_PROMPT
from core.tools import (
    MAX_TOOL_CHARS,
    TOOLS,
    _dump,
    analyze_repo_issues,
    generate_health_report,
    get_pull_request_changes,
    get_pull_request_info,
    download_repo_pdf,
    get_repo_activity,
    get_repo_info,
    get_repo_structure,
    list_repo_issues,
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

    def test_dump_trims_structure_and_stays_valid_json(self):
        big = {"items": [{"n": i, "body": "x" * 1000} for i in range(30)]}
        out = _dump(big, max_chars=2000)
        self.assertLessEqual(len(out), 2000)
        parsed = json.loads(out)  # must not be cut mid-string
        self.assertTrue(parsed["truncated"])
        self.assertLess(len(parsed["items"]), 30)

    def test_structure_tool_returns_paths_only(self):
        ctx = make_client_mock(get_tree={
            "branch": "main", "total_entries": 2, "truncated": False,
            "entries": [{"path": "a.py", "type": "blob", "size": 10},
                        {"path": "src", "type": "tree", "size": None}],
        })
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_repo_structure.invoke({"repo": "pallets/flask"})
        self.assertEqual(json.loads(out)["paths"], ["a.py", "src"])

    def test_list_issues_tool_uses_body_excerpt(self):
        ctx = make_client_mock(list_issues=[
            {"number": 1, "title": "t", "body": "y" * 1000, "labels": []}])
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = list_repo_issues.invoke({"repo": "pallets/flask"})
        item = json.loads(out)[0]
        self.assertNotIn("body", item)
        self.assertEqual(len(item["body_excerpt"]), 300)

    def test_pr_changes_drop_duplicated_combined_patch(self):
        ctx = make_client_mock(get_pr_files={
            "number": 7, "files_changed": 1,
            "files": [{"filename": "a.py", "status": "modified", "additions": 1,
                       "deletions": 0, "patch": "p" * 5000}],
            "combined_patch": "p" * 5000,
        })
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = get_pull_request_changes.invoke({"repo": "pallets/flask", "pr_number": 7})
        data = json.loads(out)
        self.assertNotIn("combined_patch", data)
        self.assertNotIn("combined_patch", json.dumps(data))
        self.assertEqual(len(data["files"][0]["patch"]), 1200)
        self.assertTrue(data["files"][0]["patch_truncated"])

    def test_health_report_tool_returns_summary_not_full_snapshot(self):
        ctx = make_client_mock()
        fake_snapshot = {"repo": {"full_name": "pallets/flask"}, "health": {"total": 80},
                         "metrics": {}, "activity": {"recent_commits": [1, 2, 3]},
                         "languages": {"Python": 99}}
        fake_saved = {"trend": None, "markdown_path": "reports/x.md", "json_path": "reports/x.json"}
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.build_snapshot", return_value=fake_snapshot),
            patch("core.tools.save_report", return_value=fake_saved),
        ):
            out = generate_health_report.invoke({"repo": "pallets/flask"})
        data = json.loads(out)
        self.assertNotIn("activity", data)
        self.assertNotIn("languages", data)
        self.assertEqual(data["markdown_path"], "reports/x.md")

    def test_download_commits_pdf_tool(self):
        ctx = make_client_mock()
        ctx.__enter__.return_value.list_all_commits.return_value = (
            [{"sha": "abc1234", "date": "2026-12-01", "author": "dev", "message": "fix"}],
            False,
        )
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.save_pdf", return_value={
                "pdf_path": "C:/Users/x/Downloads/a-b-commits-1.pdf",
                "kind": "commits", "row_count": 1, "truncated": False,
            }) as mock_save,
        ):
            out = download_repo_pdf.invoke({"repo": "a/b", "kind": "commits", "limit": 50})
        data = json.loads(out)
        self.assertEqual(data["pdf_path"], "C:/Users/x/Downloads/a-b-commits-1.pdf")
        self.assertEqual(data["row_count"], 1)
        self.assertFalse(data["truncated"])
        mock_save.assert_called_once()
        saved_data = mock_save.call_args.args[1]
        self.assertEqual(saved_data["commits"][0]["sha"], "abc1234")

    def test_download_unknown_kind_is_error_string(self):
        ctx = make_client_mock()
        with patch("core.tools.GitHubClient.from_full_name", return_value=ctx):
            out = download_repo_pdf.invoke({"repo": "a/b", "kind": "bogus"})
        self.assertTrue(out.startswith("Error:"), out)

    def test_download_error_becomes_string(self):
        with patch(
            "core.tools.GitHubClient.from_full_name", side_effect=ValueError("bad repo")
        ):
            out = download_repo_pdf.invoke({"repo": "x", "kind": "commits"})
        self.assertTrue(out.startswith("Error:"), out)

    def test_download_issues_uses_no_llm(self):
        ctx = make_client_mock(list_issues=[
            {"number": 1, "title": "Crash", "body": "", "labels": [], "url": "u"}])
        with (
            patch("core.tools.GitHubClient.from_full_name", return_value=ctx),
            patch("core.tools.save_pdf", return_value={
                "pdf_path": "p.pdf", "kind": "issues", "row_count": 1, "truncated": False}),
            patch("core.tools.analyze_issues", wraps=real_analyze_issues) as spy,
        ):
            out = download_repo_pdf.invoke({"repo": "a/b", "kind": "issues"})
        self.assertEqual(json.loads(out)["kind"], "issues")
        # model_call must be the no-op lambda, not None (which would hit Groq).
        self.assertIsNotNone(spy.call_args.kwargs.get("model_call"))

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
                "download_repo_pdf",
            },
        )
        for name in names:
            self.assertIn(name, SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
