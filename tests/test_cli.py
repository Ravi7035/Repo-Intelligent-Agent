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
