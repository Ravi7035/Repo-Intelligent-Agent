"""Health report rendering and persistence (Markdown + JSON snapshots).

Reports are fully deterministic: rendered from a core.health snapshot with
no LLM involvement. JSON snapshots enable trend comparison between runs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from core.config import REPORTS_DIR
from core.health import compare_snapshots


def repo_slug(full_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(full_name).replace("/", "-")).strip("-")


def _fmt(value: Any) -> str:
    return "n/a" if value is None else str(value)


def _delta_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"+{value}" if isinstance(value, (int, float)) and value > 0 else str(value)


def render_markdown(snapshot: dict, trend: dict | None = None) -> str:
    repo = snapshot.get("repo", {})
    metrics = snapshot.get("metrics", {})
    health = snapshot.get("health", {})
    activity = snapshot.get("activity", {})
    samples = snapshot.get("sample_sizes", {})
    sub = health.get("subscores", {})

    lines = [
        f"# Repository Health Report: {repo.get('full_name')}",
        "",
        f"Generated: {snapshot.get('generated_at')} UTC | "
        f"Activity window: last {snapshot.get('window_days')} days | "
        f"Default branch: {_fmt(repo.get('default_branch'))}",
        "",
        "## Health Score",
        "",
        f"**{health.get('total')}/100 — {health.get('rating')}**",
        "",
        "| Component | Score |",
        "|---|---|",
    ]
    labels = {"activity": "Activity", "issue_management": "Issue management",
              "pr_flow": "PR flow", "community": "Community & basics"}
    for key, label in labels.items():
        entry = sub.get(key, {})
        lines.append(f"| {label} | {entry.get('score')}/{entry.get('max')} |")

    lines += [
        "",
        "## Repository",
        "",
        f"- Description: {_fmt(repo.get('description'))}",
        f"- Stars: {_fmt(repo.get('stars'))} | Forks: {_fmt(repo.get('forks'))} | "
        f"Open issues (incl. PRs): {_fmt(repo.get('open_issues'))}",
        f"- Primary language: {_fmt(repo.get('language'))} | License: {_fmt(repo.get('license'))} | "
        f"Archived: {_fmt(repo.get('archived'))}",
        f"- Last push: {_fmt(repo.get('pushed_at'))}",
        "",
        "## Key Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Commits in window | {_fmt(metrics.get('commits_in_window'))} "
        f"by {_fmt(metrics.get('commit_authors_in_window'))} authors |",
        f"| Days since last push | {_fmt(metrics.get('days_since_last_push'))} |",
        f"| Stale open issues (>90d without update) | {_fmt(metrics.get('stale_issue_count'))} "
        f"of {_fmt(metrics.get('open_issues_sampled'))} sampled |",
        f"| Oldest open issue age (days) | {_fmt(metrics.get('oldest_open_issue_age_days'))} |",
        f"| Open PRs sampled | {_fmt(metrics.get('open_prs_sampled'))} "
        f"(draft: {_fmt(metrics.get('draft_pr_count'))}) |",
        f"| Oldest open PR age (days) | {_fmt(metrics.get('oldest_open_pr_age_days'))} |",
        f"| PRs merged / closed in window | {_fmt(metrics.get('prs_merged_in_window'))} / "
        f"{_fmt(metrics.get('prs_closed_in_window'))} (ratio {_fmt(metrics.get('pr_merge_ratio'))}) |",
        f"| Contributors sampled | {_fmt(metrics.get('contributors_sampled'))} "
        f"(top: {_fmt(metrics.get('top_contributor'))}, share {_fmt(metrics.get('top_contributor_share'))}) |",
        "",
        "## Strengths",
        "",
    ]
    lines += [f"- {s}" for s in health.get("strengths", [])] or ["- None identified."]
    lines += ["", "## Concerns", ""]
    lines += [f"- {c}" for c in health.get("concerns", [])] or ["- None identified."]

    if trend:
        lines += [
            "",
            "## Trend vs Previous Report",
            "",
            f"Previous report: {_fmt(trend.get('previous_generated_at'))} UTC",
            "",
            "| Metric | Change |",
            "|---|---|",
            f"| Health score | {_delta_text(trend.get('score_delta'))} |",
            f"| Stars | {_delta_text(trend.get('stars_delta'))} |",
            f"| Forks | {_delta_text(trend.get('forks_delta'))} |",
            f"| Open issues | {_delta_text(trend.get('open_issues_delta'))} |",
            f"| Commits in window | {_delta_text(trend.get('commits_in_window_delta'))} |",
            f"| Contributors | {_delta_text(trend.get('contributors_delta'))} |",
        ]

    lines += ["", "## Recent Commits", ""]
    commits = activity.get("recent_commits", [])
    if commits:
        for c in commits:
            lines.append(f"- `{c.get('sha')}` {c.get('date')} — {c.get('message')} ({c.get('author')})")
    else:
        lines.append("- No commits in the sampled window.")

    lines += ["", "## Stale Issues", ""]
    stale = activity.get("stale_issues", [])
    if stale:
        for i in stale:
            lines.append(f"- #{i.get('number')} {i.get('title')} (last update {i.get('updated_at')})")
    else:
        lines.append("- No stale issues in the sampled backlog.")

    lines += ["", "## Oldest Open Pull Requests", ""]
    oldest = activity.get("oldest_open_prs", [])
    if oldest:
        for p in oldest:
            lines.append(f"- #{p.get('number')} {p.get('title')} (opened {p.get('created_at')})")
    else:
        lines.append("- No open pull requests sampled.")

    lines += [
        "",
        "## Sample Sizes & Caveats",
        "",
        f"- Sampled: {samples.get('commits')} commits, {samples.get('open_issues')} open issues, "
        f"{samples.get('open_prs')} open PRs, {samples.get('closed_prs')} closed PRs, "
        f"{samples.get('contributors')} contributors.",
    ]
    lines += [f"- {c}" for c in snapshot.get("caveats", [])]
    lines.append("")
    return "\n".join(lines)


def find_previous_snapshot(full_name: str, reports_dir: Path | None = None) -> dict | None:
    """Load the most recent prior JSON snapshot for a repo, if any."""
    directory = reports_dir or REPORTS_DIR
    slug = repo_slug(full_name)
    try:
        candidates = sorted(directory.glob(f"{slug}-health-*.json"))
    except OSError:
        return None
    for path in reversed(candidates):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "metrics" in data:
                return data
        except (OSError, ValueError):
            continue
    return None


def save_report(
    snapshot: dict, reports_dir: Path | None = None
) -> dict[str, Any]:
    """Compare with the previous snapshot, write MD+JSON, return summary."""
    directory = reports_dir or REPORTS_DIR
    full_name = (snapshot.get("repo") or {}).get("full_name") or "unknown"
    previous = find_previous_snapshot(full_name, reports_dir=directory)
    trend = compare_snapshots(snapshot, previous)

    directory.mkdir(parents=True, exist_ok=True)
    stamp = str(snapshot.get("generated_at", "")).replace(":", "").replace("-", "")
    base = f"{repo_slug(full_name)}-health-{stamp}"
    json_path = directory / f"{base}.json"
    md_path = directory / f"{base}.md"

    payload = dict(snapshot)
    payload["trend"] = trend
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(snapshot, trend), encoding="utf-8")
    return {"trend": trend, "markdown_path": str(md_path), "json_path": str(json_path)}
