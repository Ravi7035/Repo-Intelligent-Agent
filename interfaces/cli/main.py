r"""CLI chat for the Repository Intelligence Agent (Phase 2).

Run from project root:
    .venv\Scripts\python.exe -m interfaces.cli.main [owner/repo]
    .venv\Scripts\python.exe -m interfaces.cli.main pallets/flask

Commands inside chat: /repo owner/repo, /issues [limit], /review <pr>, /activity [days], /health [days], /download <kind> [limit], /hitl [on|off], /help, /exit
Start with --no-hitl to disable tool approval prompts.
"""
import json
import logging
import sys

# Windows consoles default to cp1252 and crash on unicode (stars, arrows)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from core.agent import build_agent, chat  # noqa: E402

BANNER = """Repository Intelligence Agent (Groq: gpt-oss-120b, LangGraph)
Commands: /repo owner/repo  switch repository | /issues [limit]  categorize issues | /review <pr>  review a PR | /activity [days]  activity snapshot | /health [days]  save health report | /download <kind> [limit]  save PDF to Downloads (commits|issues|pull_requests|contributors|overview|health) | /hitl [on|off]  tool approvals | /help | /exit
Example questions:
  - Give me an overview and health summary of this repo
  - What languages and dependencies does it use?
  - Show open issues and categorize them as bug vs feature
  - Show recent commits and recent activity
"""


def is_valid_repo(name: str | None) -> bool:
    if not name:
        return False
    parts = name.strip().split("/")
    return len(parts) == 2 and all(p.strip() and not any(c.isspace() for c in p) for p in parts)


def _coerce_value(raw: str, original):
    """Coerce an edited argument string back to the original's type."""
    if isinstance(original, bool):
        return raw.strip().lower() in ("true", "yes", "1", "on")
    if isinstance(original, int):
        try:
            return int(raw)
        except ValueError:
            return raw
    if isinstance(original, float):
        try:
            return float(raw)
        except ValueError:
            return raw
    if isinstance(original, (list, dict)):
        try:
            return json.loads(raw)
        except ValueError:
            return original
    return raw


def prompt_approval(payload: dict, input_fn=input) -> dict:
    """Ask the human to approve, reject, or edit one pending tool call."""
    tool = payload.get("tool", "?")
    args = payload.get("args") or {}
    print(f"\n[Approval required] Tool: {tool}")
    print(f"Arguments: {json.dumps(args, indent=2, default=str)}")
    try:
        while True:
            choice = input_fn("Approve this tool call? [a]pprove / [r]eject / [e]dit: ").strip().lower()
            if choice in ("a", "approve", "y", "yes"):
                return {"action": "approve"}
            if choice in ("r", "reject", "n", "no"):
                reason = input_fn("Reason (optional): ").strip()
                return {"action": "reject", "reason": reason}
            if choice in ("e", "edit"):
                edited = {}
                for key, value in args.items():
                    raw = input_fn(f"  {key} [{value}]: ")
                    if raw.strip() == "":
                        continue
                    edited[key] = _coerce_value(raw, value)
                print(f"Edited arguments: {json.dumps(edited, default=str)}")
                return {"action": "edit", "args": edited}
            print("Please enter a, r, or e.")
    except (EOFError, KeyboardInterrupt):
        print("\nApproval prompt closed; rejecting tool call.")
        return {"action": "reject", "reason": "approval prompt closed by user"}


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    argv = sys.argv[1:]
    hitl_enabled = "--no-hitl" not in argv
    positional = [a for a in argv if not a.startswith("--")]
    repo = positional[0] if positional else None
    if repo and not is_valid_repo(repo):
        print(f"Invalid repo format: {repo!r} (expected owner/repo)")
        return 2
    thread_id = "cli-1"
    thread_counter = 1
    print(BANNER)
    if repo:
        print(f"Current repository: {repo}\n")
    else:
        print("No repository selected. Start with: /repo owner/repo\n")
    print(f"Human-in-the-loop tool approvals: {'ON' if hitl_enabled else 'OFF'} (/hitl to toggle)\n")

    # Shared checkpointer: rebuilding the agent (HITL toggle) keeps history.
    checkpointer = MemorySaver()
    try:
        agent = build_agent(hitl=hitl_enabled, checkpointer=checkpointer)
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1

    def approval_handler(payload):
        return prompt_approval(payload)

    while True:
        try:
            user = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if user.lower() == "/help":
            print(BANNER)
            continue
        if user.lower().split(maxsplit=1)[0] == "/hitl":
            parts = user.lower().split()
            if len(parts) == 1 or (len(parts) == 2 and parts[1] == "status"):
                print(f"Human-in-the-loop tool approvals are {'ON' if hitl_enabled else 'OFF'}.")
                continue
            if len(parts) == 2 and parts[1] in ("on", "off"):
                want = parts[1] == "on"
                if want == hitl_enabled:
                    print(f"HITL approvals already {'ON' if want else 'OFF'}.")
                    continue
                try:
                    agent = build_agent(hitl=want, checkpointer=checkpointer)
                except Exception as exc:
                    print(f"Could not toggle HITL: {exc}")
                    continue
                hitl_enabled = want
                print(f"Human-in-the-loop tool approvals: {'ON' if want else 'OFF'} "
                      "(conversation history preserved)")
                continue
            print("Usage: /hitl [on|off]")
            continue
        if user.lower().startswith("/repo"):
            parts = user.split(maxsplit=1)
            if len(parts) == 2 and is_valid_repo(parts[1]):
                repo = parts[1].strip()
                # Fresh thread so prior repo's history doesn't bleed in.
                thread_counter += 1
                thread_id = f"cli-{thread_counter}"
                print(f"Current repository: {repo}")
            else:
                print("Usage: /repo owner/repo")
            continue
        first_token = user.lower().split(maxsplit=1)[0]
        if first_token == "/issues":
            parts = user.split()
            limit = 10
            if len(parts) == 2:
                try:
                    limit = int(parts[1])
                    if not 1 <= limit <= 30:
                        raise ValueError
                except ValueError:
                    print("Usage: /issues [limit 1-30]")
                    continue
            elif len(parts) > 2:
                print("Usage: /issues [limit 1-30]")
                continue
            if not repo:
                print("No repository selected. Start with: /repo owner/repo")
                continue
            user = (
                f"Analyze the open issues of this repository (limit {limit}). "
                "Use analyze_repo_issues, group the results by category, and "
                "list any potential duplicate candidates."
            )
        elif first_token == "/review":
            parts = user.split()
            pr_number = None
            if len(parts) == 2:
                try:
                    pr_number = int(parts[1])
                    if pr_number <= 0:
                        raise ValueError
                except ValueError:
                    pr_number = None
            if pr_number is None:
                print("Usage: /review <pr-number>")
                continue
            if not repo:
                print("No repository selected. Start with: /repo owner/repo")
                continue
            user = (
                f"Review pull request #{pr_number} of this repository. "
                "Use get_pull_request_info and follow the PR review structure "
                "from your instructions."
            )
        elif first_token == "/download":
            parts = user.split()
            kinds = ("commits", "issues", "pull_requests", "contributors", "overview", "health")
            kind = parts[1] if len(parts) >= 2 else None
            limit = 100
            valid = kind in kinds
            if valid and len(parts) == 3:
                try:
                    limit = int(parts[2])
                    if not 1 <= limit <= 500:
                        raise ValueError
                except ValueError:
                    valid = False
            elif valid and len(parts) != 2:
                valid = False
            if not valid:
                print("Usage: /download <commits|issues|pull_requests|contributors|overview|health> [limit 1-500]")
                continue
            if not repo:
                print("No repository selected. Start with: /repo owner/repo")
                continue
            user = (
                f"Download the {kind} of this repository as a PDF (limit {limit}). "
                "Use download_repo_pdf, then tell me the exact saved pdf_path, "
                "the row count, and whether it was truncated."
            )
        elif first_token in ("/activity", "/health"):
            parts = user.split()
            days = 30
            valid = True
            if len(parts) == 2:
                try:
                    days = int(parts[1])
                    if not 1 <= days <= 365:
                        raise ValueError
                except ValueError:
                    valid = False
            elif len(parts) > 2:
                valid = False
            if not valid:
                print(f"Usage: {first_token} [days 1-365]")
                continue
            if not repo:
                print("No repository selected. Start with: /repo owner/repo")
                continue
            if first_token == "/activity":
                user = (
                    f"Show the activity of this repository over the last {days} days. "
                    "Use get_repo_activity, quote its metrics and health subscores "
                    "exactly, and cite recent commit SHAs."
                )
            else:
                user = (
                    f"Generate a health report for this repository over the last {days} days. "
                    "Use generate_health_report, quote its score, subscores, strengths "
                    "and concerns exactly, summarize any trend, and give the saved file paths."
                )

        message = f"[Current repository: {repo}]\n{user}" if repo else user
        try:
            reply, tool_calls = chat(
                agent, message, thread_id=thread_id, approval_handler=approval_handler
            )
        except Exception as exc:
            print(f"Agent error: {exc}\n")
            continue
        if tool_calls:
            print(f"[tools used: {', '.join(t.split('(')[0] for t in tool_calls)}]")
        print(f"Agent> {reply}\n")
    print("Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
