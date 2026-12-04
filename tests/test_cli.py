"""Phase 2 CLI tests (mocked agent, scripted stdin, no API calls).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import io
import sys
import unittest
from unittest.mock import MagicMock, patch

from interfaces.cli.main import is_valid_repo, main


class TestIsValidRepo(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(is_valid_repo("pallets/flask"))
        self.assertTrue(is_valid_repo("a/b"))

    def test_invalid(self):
        for bad in (None, "", "flask", "a/b/c", "/flask", "pallets/", "a b/c", "a/b c"):
            self.assertFalse(is_valid_repo(bad), bad)


def run_cli(argv, stdin_text):
    chat_mock = MagicMock(return_value=("mock reply", ["get_repo_info({'repo': 'x/y'})"]))
    with (
        patch.object(sys, "argv", argv),
        patch("interfaces.cli.main.build_agent", return_value=object()),
        patch("interfaces.cli.main.chat", chat_mock) as chat_fn,
        patch.object(sys, "stdin", io.StringIO(stdin_text)),
        patch.object(sys, "stdout", new_callable=io.StringIO) as out,
    ):
        code = main()
    return code, out.getvalue(), chat_fn


class TestCli(unittest.TestCase):
    def test_invalid_argv_repo_exits_2(self):
        with patch.object(sys, "argv", ["main", "badformat"]), patch.object(
            sys, "stdout", new_callable=io.StringIO
        ):
            self.assertEqual(main(), 2)

    def test_help_repo_switch_and_exit(self):
        code, out, chat_fn = run_cli(
            ["main", "pallets/flask"],
            "/help\n/repo octocat/hello-world\nTell me about it\n/exit\n",
        )
        self.assertEqual(code, 0)
        self.assertIn("Current repository: octocat/hello-world", out)
        self.assertIn("mock reply", out)
        self.assertIn("[tools used: get_repo_info]", out)
        self.assertIn("Bye.", out)
        # Message prefixed with the *new* repo, on a fresh thread.
        _, kwargs = chat_fn.call_args
        args = chat_fn.call_args.args
        message = args[1]
        self.assertTrue(message.startswith("[Current repository: octocat/hello-world]"), message)
        self.assertEqual(kwargs.get("thread_id"), "cli-2")

    def test_repo_switch_changes_thread_each_time(self):
        _, _, chat_fn = run_cli(
            ["main"],
            "/repo a/b\nq1\n/repo c/d\nq2\n/exit\n",
        )
        threads = [c.kwargs["thread_id"] for c in chat_fn.call_args_list]
        self.assertEqual(threads, ["cli-2", "cli-3"])

    def test_bad_repo_command_shows_usage(self):
        code, out, chat_fn = run_cli(["main"], "/repo badformat\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("Usage: /repo owner/repo", out)
        chat_fn.assert_not_called()

    def test_issues_command_dispatches_analysis(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/issues 5\n/exit\n")
        self.assertEqual(code, 0)
        message = chat_fn.call_args.args[1]
        self.assertIn("analyze_repo_issues", message)
        self.assertIn("limit 5", message)
        self.assertTrue(message.startswith("[Current repository: pallets/flask]"))

    def test_review_command_dispatches_pr_review(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/review 42\n/exit\n")
        self.assertEqual(code, 0)
        message = chat_fn.call_args.args[1]
        self.assertIn("pull request #42", message)
        self.assertIn("get_pull_request_info", message)

    def test_issues_and_review_require_repo(self):
        code, out, chat_fn = run_cli(["main"], "/issues\n/review 3\n/exit\n")
        self.assertEqual(code, 0)
        # 1 from the startup banner (no repo) + 1 per rejected command.
        self.assertEqual(out.count("No repository selected"), 3)
        chat_fn.assert_not_called()

    def test_review_invalid_number_shows_usage(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/review abc\n/review 0\n/issues 99\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("Usage: /review <pr-number>", out)
        self.assertIn("Usage: /issues [limit 1-30]", out)
        chat_fn.assert_not_called()

    def test_activity_command_dispatches_snapshot(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/activity 7\n/exit\n")
        self.assertEqual(code, 0)
        message = chat_fn.call_args.args[1]
        self.assertIn("get_repo_activity", message)
        self.assertIn("last 7 days", message)

    def test_health_command_dispatches_report(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/health\n/exit\n")
        self.assertEqual(code, 0)
        message = chat_fn.call_args.args[1]
        self.assertIn("generate_health_report", message)
        self.assertIn("last 30 days", message)

    def test_activity_health_require_repo_and_valid_days(self):
        code, out, chat_fn = run_cli(["main"], "/activity\n/health 0\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("No repository selected", out)
        chat_fn.assert_not_called()
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/health 999\n/activity abc\n/exit\n")
        self.assertIn("Usage: /health [days 1-365]", out)
        self.assertIn("Usage: /activity [days 1-365]", out)
        chat_fn.assert_not_called()

    def test_agent_error_does_not_crash(self):
        with (
            patch.object(sys, "argv", ["main", "pallets/flask"]),
            patch("interfaces.cli.main.build_agent", return_value=object()),
            patch("interfaces.cli.main.chat", side_effect=RuntimeError("llm down")),
            patch.object(sys, "stdin", io.StringIO("hello\n/exit\n")),
            patch.object(sys, "stdout", new_callable=io.StringIO) as out,
        ):
            code = main()
        self.assertEqual(code, 0)
        self.assertIn("Agent error: llm down", out.getvalue())


if __name__ == "__main__":
    unittest.main()
