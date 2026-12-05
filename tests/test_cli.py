"""Phase 2 CLI tests (mocked agent, scripted stdin, no API calls).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import io
import sys
import unittest
from unittest.mock import MagicMock, patch

from interfaces.cli.main import is_valid_repo, main, prompt_approval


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


def scripted_input(lines):
    iterator = iter(lines)

    def _input(prompt=""):
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError

    return _input


class TestPromptApproval(unittest.TestCase):
    PAYLOAD = {"type": "tool_approval", "tool": "get_recent_commits",
               "args": {"repo": "a/b", "limit": 10}}

    def ask(self, lines):
        with patch.object(sys, "stdout", new_callable=io.StringIO):
            return prompt_approval(self.PAYLOAD, input_fn=scripted_input(lines))

    def test_approve(self):
        self.assertEqual(self.ask(["a"]), {"action": "approve"})

    def test_reject_with_reason(self):
        self.assertEqual(self.ask(["r", "too slow"]),
                         {"action": "reject", "reason": "too slow"})

    def test_edit_coerces_types_and_keeps_blank(self):
        out = self.ask(["e", "", "3"])
        self.assertEqual(out, {"action": "edit", "args": {"limit": 3}})

    def test_invalid_then_approve(self):
        self.assertEqual(self.ask(["x", "a"]), {"action": "approve"})

    def test_eof_rejects(self):
        out = self.ask([])
        self.assertEqual(out["action"], "reject")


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

    def test_download_command_dispatches_pdf(self):
        code, out, chat_fn = run_cli(["main", "pallets/flask"], "/download commits 200\n/exit\n")
        self.assertEqual(code, 0)
        message = chat_fn.call_args.args[1]
        self.assertIn("download_repo_pdf", message)
        self.assertIn("commits", message)
        self.assertIn("limit 200", message)
        self.assertIn("pdf_path", message)

    def test_download_requires_repo_and_valid_kind_limit(self):
        code, out, chat_fn = run_cli(["main"], "/download commits\n/exit\n")
        self.assertIn("No repository selected", out)
        chat_fn.assert_not_called()
        code, out, chat_fn = run_cli(
            ["main", "pallets/flask"], "/download bogus\n/download commits 9999\n/exit\n")
        self.assertEqual(out.count("Usage: /download"), 2)
        chat_fn.assert_not_called()

    def test_hitl_toggle_rebuilds_with_same_checkpointer(self):
        build_mock = MagicMock(return_value=object())
        with (
            patch.object(sys, "argv", ["main", "pallets/flask"]),
            patch("interfaces.cli.main.build_agent", build_mock),
            patch("interfaces.cli.main.chat", return_value=("ok", [])),
            patch.object(sys, "stdin", io.StringIO("/hitl off\n/hitl\n/exit\n")),
            patch.object(sys, "stdout", new_callable=io.StringIO) as out,
        ):
            code = main()
        self.assertEqual(code, 0)
        hitl_values = [c.kwargs["hitl"] for c in build_mock.call_args_list]
        self.assertEqual(hitl_values, [True, False])
        checkpointers = [c.kwargs["checkpointer"] for c in build_mock.call_args_list]
        self.assertIs(checkpointers[0], checkpointers[1])  # history preserved
        self.assertIn("approvals are OFF", out.getvalue())

    def test_no_hitl_startup_flag(self):
        build_mock = MagicMock(return_value=object())
        with (
            patch.object(sys, "argv", ["main", "--no-hitl", "pallets/flask"]),
            patch("interfaces.cli.main.build_agent", build_mock),
            patch.object(sys, "stdin", io.StringIO("/exit\n")),
            patch.object(sys, "stdout", new_callable=io.StringIO),
        ):
            self.assertEqual(main(), 0)
        self.assertFalse(build_mock.call_args.kwargs["hitl"])

    def test_chat_receives_approval_handler(self):
        _, _, chat_fn = run_cli(["main", "pallets/flask"], "hello\n/exit\n")
        self.assertTrue(callable(chat_fn.call_args.kwargs["approval_handler"]))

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
