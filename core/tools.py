"""LangChain tools wrapping the Phase 1 GitHub client."""
import json

from langchain_core.tools import tool

from core.analysis import analyze_issues
from core.github_client import GitHubClient, GitHubError
from core.health import build_snapshot
from core.reports import save_report

MAX_TOOL_CHARS = 12000


def _run(repo: str, fn_name: str, **kwargs) -> str:
    try:
        with GitHubClient.from_full_name(repo) as client:
            result = getattr(client, fn_name)(**kwargs)
        text = json.dumps(result, indent=2, default=str)
        return text[:MAX_TOOL_CHARS]
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def get_repo_info(repo: str) -> str:
    """Get overview of a GitHub repository (owner/repo): description, stars, forks, open issues, default branch, license, activity dates."""
    return _run(repo, "get_repo")


@tool
def get_repo_languages(repo: str) -> str:
    """Get programming languages used in a GitHub repository (owner/repo), as bytes per language."""
    return _run(repo, "get_languages")


@tool
def get_repo_structure(repo: str) -> str:
    """Get file/directory structure of a GitHub repository (owner/repo). Truncated to 200 entries."""
    return _run(repo, "get_tree")


@tool
def get_repo_dependencies(repo: str) -> str:
    """Get dependencies parsed from package.json, requirements.txt, pyproject.toml, go.mod, or Cargo.toml in a repository (owner/repo)."""
    return _run(repo, "get_dependencies")


@tool
def get_file_content(repo: str, path: str) -> str:
    """Read a source file from a repository (owner/repo) by its path, e.g. 'src/app.py'. Use this to investigate code and bugs."""
    return _run(repo, "get_file_content", path=path)


@tool
def list_repo_issues(repo: str, state: str = "open", limit: int = 10) -> str:
    """List issues (excluding pull requests) of a repository (owner/repo). state: open/closed/all. Use to find unresolved issues, categorize bugs vs features."""
    return _run(repo, "list_issues", state=state, limit=limit)


@tool
def list_repo_pull_requests(repo: str, state: str = "open", limit: int = 10) -> str:
    """List pull requests of a repository (owner/repo). state: open/closed/all."""
    return _run(repo, "list_pull_requests", state=state, limit=limit)


@tool
def get_pull_request_changes(repo: str, pr_number: int) -> str:
    """Get files changed and code diff (patch) for a pull request number in a repository (owner/repo). Use to review PRs for bugs."""
    return _run(repo, "get_pr_files", number=pr_number)


@tool
def analyze_repo_issues(repo: str, state: str = "open", limit: int = 10) -> str:
    """Analyze issues of a repository (owner/repo): categorize each as bug/feature/question/documentation/performance/other with severity and confidence, and detect potential duplicate pairs. Use for issue triage requests."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            issues = client.list_issues(state=state, limit=limit)
        result = analyze_issues(issues)
        return json.dumps(result, indent=2, default=str)[:MAX_TOOL_CHARS]
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def get_pull_request_info(repo: str, pr_number: int) -> str:
    """Get full details of one pull request in a repository (owner/repo): description, author, draft/merged state, additions/deletions, changed files, plus per-file diffs. Use to review a specific PR."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            details = client.get_pull_request(pr_number)
            files = client.get_pr_files(pr_number)
        result = {"details": details, "changes": files}
        return json.dumps(result, indent=2, default=str)[:MAX_TOOL_CHARS]
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def get_repo_activity(repo: str, days: int = 30) -> str:
    """Get a deterministic activity and health snapshot of a repository (owner/repo) over the last N days (default 30): commit activity, stale issues, PR flow, contributors, and a 0-100 health score with subscores. Does NOT save any files. Use for activity/health questions."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            snapshot = build_snapshot(client, days=days)
        return json.dumps(snapshot, indent=2, default=str)[:MAX_TOOL_CHARS]
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def generate_health_report(repo: str, days: int = 30) -> str:
    """Generate and SAVE a full health report for a repository (owner/repo) over the last N days (default 30): deterministic health score, metrics, strengths/concerns, comparison with the previous saved report, written as Markdown + JSON files in the reports folder. Returns the snapshot plus the exact saved file paths. Use when the user asks for a health report."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            snapshot = build_snapshot(client, days=days)
        saved = save_report(snapshot)
        result = {**snapshot, **saved}
        return json.dumps(result, indent=2, default=str)[:MAX_TOOL_CHARS]
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def get_recent_commits(repo: str, limit: int = 10) -> str:
    """List recent commits of a repository (owner/repo): SHA, message, author, date."""
    return _run(repo, "list_commits", limit=limit)


@tool
def get_repo_contributors(repo: str, limit: int = 10) -> str:
    """List top contributors of a repository (owner/repo) by contribution count."""
    return _run(repo, "get_contributors", limit=limit)


TOOLS = [
    get_repo_info,
    get_repo_languages,
    get_repo_structure,
    get_repo_dependencies,
    get_file_content,
    list_repo_issues,
    list_repo_pull_requests,
    get_pull_request_changes,
    analyze_repo_issues,
    get_pull_request_info,
    get_repo_activity,
    generate_health_report,
    get_recent_commits,
    get_repo_contributors,
]
