"""LangChain tools wrapping the Phase 1 GitHub client."""
import json

from langchain_core.tools import tool

from core.analysis import analyze_issues
from core.github_client import GitHubClient, GitHubError
from core.health import build_snapshot
from core.hitl import wrap_tool
from core.pdf import clamp_limit, save_pdf
from core.reports import save_report

MAX_TOOL_CHARS = 8000
MAX_PATCH_CHARS_PER_FILE = 1200
MAX_BODY_EXCERPT_CHARS = 300


def _dump(result, max_chars: int = MAX_TOOL_CHARS) -> str:
    """Serialize to JSON, trimming structure (never mid-string) if oversized.

    Lists are shortened and long strings shortened, with a ``truncated``
    marker, so the model always receives valid JSON.
    """
    text = json.dumps(result, indent=2, default=str)
    if len(text) <= max_chars or not isinstance(result, (dict, list)):
        return text[:max_chars]
    import copy

    trimmed = copy.deepcopy(result)
    if isinstance(trimmed, dict):
        trimmed["truncated"] = True
    for _ in range(60):
        text = json.dumps(trimmed, indent=2, default=str)
        if len(text) <= max_chars:
            return text
        # Shorten the longest list or string value in the structure.
        target_list, target_key, target_parent = None, None, None
        longest_str, str_key, str_parent = 0, None, None

        def scan(parent, key, value):
            nonlocal target_list, target_key, target_parent
            nonlocal longest_str, str_key, str_parent
            if isinstance(value, list) and len(value) > 1:
                if target_list is None or len(value) > len(target_list):
                    target_list, target_key, target_parent = value, key, parent
            elif isinstance(value, str) and len(value) > longest_str and len(value) > 200:
                longest_str, str_key, str_parent = len(value), key, parent
            if isinstance(value, dict):
                for k, v in value.items():
                    scan(value, k, v)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, (dict, list)):
                        scan(None, None, item)

        if isinstance(trimmed, dict):
            for k, v in trimmed.items():
                scan(trimmed, k, v)
        else:
            scan(None, None, trimmed)
        if target_list is not None:
            del target_list[max(1, len(target_list) // 2):]
        elif str_parent is not None and str_key is not None:
            current = str_parent[str_key]
            str_parent[str_key] = current[: max(200, len(current) // 2)] + " [truncated]"
        elif isinstance(trimmed, list) and len(trimmed) > 1:
            del trimmed[max(1, len(trimmed) // 2):]
        else:
            break
    return text[:max_chars]


def _run(repo: str, fn_name: str, **kwargs) -> str:
    try:
        with GitHubClient.from_full_name(repo) as client:
            result = getattr(client, fn_name)(**kwargs)
        return _dump(result)
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


def _compact_pr_files(files_result: dict) -> dict:
    """Per-file diffs only; the client's combined_patch duplicates them."""
    files = []
    for f in files_result.get("files", []):
        patch = f.get("patch", "") or ""
        files.append({
            "filename": f.get("filename"), "status": f.get("status"),
            "additions": f.get("additions"), "deletions": f.get("deletions"),
            "patch": patch[:MAX_PATCH_CHARS_PER_FILE],
            "patch_truncated": len(patch) > MAX_PATCH_CHARS_PER_FILE,
        })
    return {"number": files_result.get("number"),
            "files_changed": files_result.get("files_changed", len(files)),
            "files": files}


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
    """Get file/directory structure of a GitHub repository (owner/repo) as a compact list of paths. Truncated to 200 entries."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            tree = client.get_tree()
        result = {
            "branch": tree.get("branch"), "total_entries": tree.get("total_entries"),
            "truncated": tree.get("truncated"),
            "paths": [e.get("path") for e in tree.get("entries", [])],
        }
        return _dump(result)
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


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
    """List issues (excluding pull requests) of a repository (owner/repo) with a short body excerpt. state: open/closed/all. Use to find unresolved issues; use analyze_repo_issues for full categorization."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            issues = client.list_issues(state=state, limit=limit)
        result = []
        for i in issues:
            item = {k: v for k, v in i.items() if k != "body"}
            item["body_excerpt"] = (i.get("body") or "")[:MAX_BODY_EXCERPT_CHARS]
            result.append(item)
        return _dump(result)
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def list_repo_pull_requests(repo: str, state: str = "open", limit: int = 10) -> str:
    """List pull requests of a repository (owner/repo). state: open/closed/all."""
    return _run(repo, "list_pull_requests", state=state, limit=limit)


@tool
def get_pull_request_changes(repo: str, pr_number: int) -> str:
    """Get files changed and per-file code diffs for a pull request number in a repository (owner/repo). Use to review PRs for bugs."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            files = client.get_pr_files(pr_number)
        return _dump(_compact_pr_files(files))
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


@tool
def analyze_repo_issues(repo: str, state: str = "open", limit: int = 10) -> str:
    """Analyze issues of a repository (owner/repo): categorize each as bug/feature/question/documentation/performance/other with severity and confidence, and detect potential duplicate pairs. Use for issue triage requests."""
    try:
        with GitHubClient.from_full_name(repo) as client:
            issues = client.list_issues(state=state, limit=limit)
        result = analyze_issues(issues)
        return _dump(result)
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
        result = {"details": details, "changes": _compact_pr_files(files)}
        return _dump(result)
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
        return _dump(snapshot)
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
        # The full snapshot is in the saved JSON file; the agent only needs
        # the summary fields plus the exact paths.
        result = {
            "repo": snapshot.get("repo"), "generated_at": snapshot.get("generated_at"),
            "window_days": snapshot.get("window_days"), "metrics": snapshot.get("metrics"),
            "health": snapshot.get("health"), "sample_sizes": snapshot.get("sample_sizes"),
            "caveats": snapshot.get("caveats"), **saved,
        }
        return _dump(result)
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


@tool
def download_repo_pdf(
    repo: str, kind: str = "commits", limit: int = 100, state: str = "open", days: int = 30
) -> str:
    """Download repository data as a PDF saved to the user's local Downloads folder.

    Use whenever the user asks to download, export, or save-as-PDF anything
    about a repository (e.g. "download the overall commit history as PDF").
    kind is one of: commits (paginated commit history, up to 500 rows),
    issues, pull_requests, contributors, overview, health.
    limit caps row count (default 100, max 500); state applies to
    issues/pull_requests (open/closed/all); days applies to health.
    Returns the exact saved pdf_path, row_count, and whether results were
    truncated at the cap. Never invent PDF contents.
    """
    try:
        limit = clamp_limit(limit)
        with GitHubClient.from_full_name(repo) as client:
            if kind == "commits":
                commits, truncated = client.list_all_commits(limit=limit)
                data: dict = {
                    "repo": {"full_name": repo},
                    "commits": commits,
                    "row_count": len(commits),
                    "truncated": truncated,
                    "caveats": [
                        f"Commit history capped at {limit} rows for this download.",
                        "Use a smaller limit or the GitHub web UI for the full history.",
                    ],
                }
            elif kind == "issues":
                issues = client.list_issues(state=state, limit=limit)
                # Heuristic-only categorization for exports: no LLM call, so
                # downloads stay fast and work offline/without a Groq key.
                analyzed = analyze_issues(issues, model_call=lambda prompt: "")
                data = {
                    "repo": {"full_name": repo},
                    "issues": analyzed.get("issues", issues),
                    "category_counts": analyzed.get("category_counts", {}),
                    "row_count": len(issues),
                    "truncated": len(issues) >= limit,
                    "caveats": [f"Issues capped at {limit} rows (state={state})."],
                }
            elif kind == "pull_requests":
                prs = client.list_pull_requests(state=state, limit=limit)
                data = {
                    "repo": {"full_name": repo},
                    "pull_requests": prs,
                    "row_count": len(prs),
                    "truncated": len(prs) >= limit,
                    "caveats": [f"Pull requests capped at {limit} rows (state={state})."],
                }
            elif kind == "contributors":
                contributors = client.get_contributors(limit=limit)
                data = {
                    "repo": {"full_name": repo},
                    "contributors": contributors,
                    "row_count": len(contributors),
                    "truncated": len(contributors) >= limit,
                    "caveats": [f"Contributors capped at {limit} rows."],
                }
            elif kind == "overview":
                data = {
                    "repo": client.get_repo(),
                    "languages": client.get_languages(),
                    "row_count": 0,
                    "truncated": False,
                    "caveats": [],
                }
            elif kind == "health":
                snapshot = build_snapshot(client, days=days)
                data = {
                    "repo": snapshot.get("repo"),
                    "health": snapshot.get("health"),
                    "metrics": snapshot.get("metrics"),
                    "row_count": 0,
                    "truncated": False,
                    "caveats": snapshot.get("caveats", []),
                }
            else:
                return (
                    "Error: unknown kind "
                    f"{kind!r}. Valid kinds: commits, issues, pull_requests, "
                    "contributors, overview, health."
                )
        saved = save_pdf(kind, data)
        return _dump({**saved, "repo": repo, "limit": limit, "truncated": data["truncated"]})
    except (GitHubError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # tool errors must reach the model, not crash the agent
        return f"Error: unexpected failure: {exc}"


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
    download_repo_pdf,
]

# Same tools wrapped with human approval (LangGraph interrupt before each
# execution). Names, descriptions, and argument schemas are preserved.
TOOLS_WITH_APPROVAL = [wrap_tool(t) for t in TOOLS]
