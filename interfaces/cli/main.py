r"""CLI chat for the Repository Intelligence Agent (Phase 2).

Run from project root:
    .venv\Scripts\python.exe -m interfaces.cli.main [owner/repo]
    .venv\Scripts\python.exe -m interfaces.cli.main pallets/flask

Commands inside chat: /repo owner/repo, /help, /exit
"""
import logging
import sys

# Windows consoles default to cp1252 and crash on unicode (stars, arrows)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from core.agent import build_agent, chat  # noqa: E402

BANNER = """Repository Intelligence Agent (Groq: gpt-oss-120b, LangGraph)
Commands: /repo owner/repo  switch repository | /help | /exit
Example questions:
  - Give me an overview and health summary of this repo
  - What languages and dependencies does it use?
  - Show open issues and categorize them as bug vs feature
  - Show recent commits and recent activity
"""


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    repo = sys.argv[1] if len(sys.argv) > 1 else None
    if repo and "/" not in repo:
        print(f"Invalid repo format: {repo!r} (expected owner/repo)")
        return 2
    print(BANNER)
    if repo:
        print(f"Current repository: {repo}\n")
    else:
        print("No repository selected. Start with: /repo owner/repo\n")

    try:
        agent = build_agent()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1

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
        if user.lower().startswith("/repo"):
            parts = user.split(maxsplit=1)
            if len(parts) == 2 and "/" in parts[1]:
                repo = parts[1].strip()
                print(f"Current repository: {repo}")
            else:
                print("Usage: /repo owner/repo")
            continue

        message = f"[Current repository: {repo}]\n{user}" if repo else user
        try:
            reply, tool_calls = chat(agent, message)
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
