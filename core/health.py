"""Deterministic repository activity metrics and health scoring.

Every number here is computed in code (never by the LLM) from GitHub client
data, with an injectable clock so results are reproducible and testable.
The LLM's only job is to narrate these results.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

STALE_DAYS = 90


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _days_ago(now: datetime, value: str | None) -> float | None:
    dt = parse_dt(value)
    if dt is None:
        return None
    return max(0.0, (now - dt).total_seconds() / 86400.0)


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def compute_metrics(
    repo: dict,
    commits: list[dict],
    open_issues: list[dict],
    open_prs: list[dict],
    closed_prs: list[dict],
    contributors: list[dict],
    now: datetime,
    days: int = 30,
) -> dict[str, Any]:
    cutoff = now - timedelta(days=days)

    in_window_commits = [
        c for c in commits if (d := parse_dt(c.get("date"))) is not None and d >= cutoff
    ]
    authors = {c.get("author") for c in in_window_commits if c.get("author")}
    last_commit_days = min(
        (v for c in commits if (v := _days_ago(now, c.get("date"))) is not None),
        default=None,
    )

    stale = [
        i for i in open_issues
        if (v := _days_ago(now, i.get("updated_at"))) is not None and v > STALE_DAYS
    ]
    update_ages = [v for i in open_issues if (v := _days_ago(now, i.get("updated_at"))) is not None]
    create_ages = [v for i in open_issues if (v := _days_ago(now, i.get("created_at"))) is not None]
    labelled = sum(1 for i in open_issues if i.get("labels"))

    def _in_window_prs(prs: list[dict]) -> list[dict]:
        out = []
        for p in prs:
            stamp = p.get("merged_at") or p.get("closed_at") or p.get("updated_at")
            dt = parse_dt(stamp)
            if dt is not None and dt >= cutoff:
                out.append(p)
        return out

    closed_window = _in_window_prs(closed_prs)
    merged_window = [p for p in closed_window if p.get("merged_at")]
    pr_create_ages = [v for p in open_prs if (v := _days_ago(now, p.get("created_at"))) is not None]

    total_contrib = sum(c.get("contributions", 0) for c in contributors)
    top = max(contributors, key=lambda c: c.get("contributions", 0), default=None)

    return {
        "window_days": days,
        "commits_in_window": len(in_window_commits),
        "commit_authors_in_window": len(authors),
        "days_since_last_commit": _round(last_commit_days),
        "days_since_last_push": _round(_days_ago(now, repo.get("pushed_at"))),
        "open_issues_reported": repo.get("open_issues"),
        "open_issues_sampled": len(open_issues),
        "stale_issue_count": len(stale),
        "stale_issue_ratio": _round(len(stale) / len(open_issues), 2) if open_issues else 0.0,
        "oldest_open_issue_age_days": _round(max(create_ages)) if create_ages else None,
        "avg_days_since_issue_update": _round(sum(update_ages) / len(update_ages)) if update_ages else None,
        "labelled_issue_ratio": _round(labelled / len(open_issues), 2) if open_issues else 0.0,
        "avg_issue_comments": _round(
            sum(i.get("comments", 0) for i in open_issues) / len(open_issues)
        ) if open_issues else 0.0,
        "open_prs_sampled": len(open_prs),
        "draft_pr_count": sum(1 for p in open_prs if p.get("draft")),
        "oldest_open_pr_age_days": _round(max(pr_create_ages)) if pr_create_ages else None,
        "prs_closed_in_window": len(closed_window),
        "prs_merged_in_window": len(merged_window),
        "pr_merge_ratio": _round(len(merged_window) / len(closed_window), 2) if closed_window else None,
        "contributors_sampled": len(contributors),
        "top_contributor": (top or {}).get("login"),
        "top_contributor_share": _round(
            (top.get("contributions", 0) / total_contrib) if top and total_contrib else 0.0, 2
        ),
    }


def _band(value: float | None, bands: list[tuple[float, int]], default: int = 0) -> int:
    if value is None:
        return default
    for threshold, points in bands:
        if value <= threshold:
            return points
    return default


def score_health(metrics: dict, repo: dict) -> dict[str, Any]:
    strengths: list[str] = []
    concerns: list[str] = []

    # Activity /30: commit volume (15) + push recency (10) + author spread (5)
    commits = metrics["commits_in_window"]
    volume = 15 if commits >= 20 else 12 if commits >= 10 else 9 if commits >= 5 else 5 if commits >= 1 else 0
    recency = _band(metrics["days_since_last_push"],
                    [(7, 10), (30, 8), (90, 5), (180, 2)], default=0)
    n_authors = metrics["commit_authors_in_window"]
    spread = 5 if n_authors >= 5 else 4 if n_authors >= 3 else 2 if n_authors == 2 else 1 if n_authors == 1 else 0
    activity = volume + recency + spread
    if commits >= 10:
        strengths.append(f"active development: {commits} commits in the last {metrics['window_days']} days")
    if commits == 0:
        concerns.append(f"no commits in the last {metrics['window_days']} days")
    if (metrics["days_since_last_push"] or 0) > 90:
        concerns.append(f"last push was {metrics['days_since_last_push']} days ago")

    # Issue management /25
    if metrics["open_issues_sampled"] == 0:
        issues_score = 15
        strengths.append("no open issues in the sampled backlog")
    else:
        stale_pts = round(10 * (1 - (metrics["stale_issue_ratio"] or 0)))
        fresh_pts = _band(metrics["avg_days_since_issue_update"],
                          [(30, 8), (90, 6), (180, 3)], default=1)
        label_pts = round(4 * (metrics["labelled_issue_ratio"] or 0))
        engage_pts = 3 if (metrics["avg_issue_comments"] or 0) >= 2 else 2 if (metrics["avg_issue_comments"] or 0) >= 1 else 1 if (metrics["avg_issue_comments"] or 0) > 0 else 0
        issues_score = min(25, stale_pts + fresh_pts + label_pts + engage_pts)
        if (metrics["stale_issue_ratio"] or 0) > 0.5:
            concerns.append(
                f"{metrics['stale_issue_count']} of {metrics['open_issues_sampled']} sampled open issues "
                f"have had no update in over {STALE_DAYS} days")
        elif metrics["stale_issue_count"] == 0:
            strengths.append("no stale open issues in the sampled backlog")

    # PR flow /25
    merge_ratio = metrics["pr_merge_ratio"]
    merge_pts = 8 if merge_ratio is None else round(12 * merge_ratio)
    age_pts = 8 if metrics["open_prs_sampled"] == 0 else _band(
        metrics["oldest_open_pr_age_days"], [(30, 8), (90, 6), (180, 3)], default=1)
    closed_w = metrics["prs_closed_in_window"]
    flow_pts = 5 if closed_w >= 10 else 4 if closed_w >= 5 else 2 if closed_w >= 1 else 0
    if metrics["open_prs_sampled"] == 0 and closed_w == 0:
        flow_pts = 3  # neutral: no PR activity to judge
    pr_score = min(25, merge_pts + age_pts + flow_pts)
    if merge_ratio is not None and merge_ratio >= 0.7:
        strengths.append(f"healthy PR merge ratio ({merge_ratio}) in the window")
    if merge_ratio is not None and merge_ratio < 0.4 and closed_w >= 3:
        concerns.append(f"low PR merge ratio ({merge_ratio}) in the window")
    if (metrics["oldest_open_pr_age_days"] or 0) > 180:
        concerns.append(f"oldest open PR is {metrics['oldest_open_pr_age_days']} days old")

    # Community & basics /20
    n_contrib = metrics["contributors_sampled"]
    contrib_pts = 8 if n_contrib >= 20 else 6 if n_contrib >= 10 else 4 if n_contrib >= 5 else 2 if n_contrib >= 2 else 1 if n_contrib == 1 else 0
    share = metrics["top_contributor_share"] or 0
    conc_pts = _band(share, [(0.3, 7), (0.5, 5), (0.7, 3)], default=1) if n_contrib else 0
    basics_pts = (3 if repo.get("license") else 0) + (2 if repo.get("description") else 0)
    community = min(20, contrib_pts + conc_pts + basics_pts)
    if n_contrib >= 10:
        strengths.append(f"{n_contrib} contributors sampled")
    if n_contrib > 1 and share > 0.7:
        concerns.append(
            f"contributions concentrated in one person ({metrics['top_contributor']}, share {share})")
    if not repo.get("license"):
        concerns.append("no license detected")

    total = activity + issues_score + pr_score + community
    if repo.get("archived"):
        concerns.append("repository is archived (read-only on GitHub)")
    rating = ("Healthy" if total >= 80 else "Fair" if total >= 60
              else "Needs attention" if total >= 40 else "Inactive / at-risk")
    return {
        "total": total,
        "rating": rating,
        "subscores": {
            "activity": {"score": activity, "max": 30},
            "issue_management": {"score": issues_score, "max": 25},
            "pr_flow": {"score": pr_score, "max": 25},
            "community": {"score": community, "max": 20},
        },
        "strengths": strengths,
        "concerns": concerns,
    }


def compare_snapshots(current: dict, previous: dict | None) -> dict | None:
    if not previous:
        return None
    cur_m, prev_m = current.get("metrics", {}), previous.get("metrics", {})
    cur_r, prev_r = current.get("repo", {}), previous.get("repo", {})

    def delta(key: str, source_cur: dict, source_prev: dict):
        a, b = source_cur.get(key), source_prev.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return round(a - b, 2)
        return None

    return {
        "previous_generated_at": previous.get("generated_at"),
        "score_delta": delta("total", current.get("health", {}), previous.get("health", {})),
        "stars_delta": delta("stars", cur_r, prev_r),
        "forks_delta": delta("forks", cur_r, prev_r),
        "open_issues_delta": delta("open_issues", cur_r, prev_r),
        "commits_in_window_delta": delta("commits_in_window", cur_m, prev_m),
        "contributors_delta": delta("contributors_sampled", cur_m, prev_m),
    }


def build_snapshot(client: Any, days: int = 30, now: datetime | None = None) -> dict[str, Any]:
    """Collect a full health snapshot from a GitHubClient-like object."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    days = max(1, min(int(days), 365))
    cutoff_iso = (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    repo = client.get_repo()
    commits = client.list_commits(limit=100, since=cutoff_iso)
    open_issues = client.list_issues(state="open", limit=30)
    open_prs = client.list_pull_requests(state="open", limit=30)
    closed_prs = client.list_pull_requests(state="closed", limit=30)
    contributors = client.get_contributors(limit=30)
    try:
        languages = client.get_languages()
    except Exception:
        languages = {}

    metrics = compute_metrics(repo, commits, open_issues, open_prs, closed_prs,
                              contributors, now, days=days)
    if metrics["days_since_last_commit"] is None:
        # Window fetch is since-filtered; ask for the newest commit overall.
        try:
            latest = client.list_commits(limit=1)
        except Exception:
            latest = []
        if latest:
            metrics["days_since_last_commit"] = _round(_days_ago(now, latest[0].get("date")))
    health = score_health(metrics, repo)

    stale_sorted = sorted(
        open_issues, key=lambda i: parse_dt(i.get("updated_at")) or now)
    oldest_prs = sorted(
        open_prs, key=lambda p: parse_dt(p.get("created_at")) or now)

    return {
        "repo": {
            "full_name": repo.get("full_name"), "description": repo.get("description"),
            "stars": repo.get("stars"), "forks": repo.get("forks"),
            "open_issues": repo.get("open_issues"), "language": repo.get("language"),
            "license": repo.get("license"), "archived": repo.get("archived"),
            "pushed_at": repo.get("pushed_at"), "default_branch": repo.get("default_branch"),
        },
        "languages": languages,
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_days": days,
        "metrics": metrics,
        "health": health,
        "activity": {
            "recent_commits": commits[:5],
            "stale_issues": [
                {"number": i["number"], "title": i.get("title"),
                 "updated_at": i.get("updated_at"), "url": i.get("url")}
                for i in stale_sorted
                if (v := _days_ago(now, i.get("updated_at"))) is not None and v > STALE_DAYS
            ][:5],
            "oldest_open_prs": [
                {"number": p["number"], "title": p.get("title"),
                 "created_at": p.get("created_at"), "url": p.get("url")}
                for p in oldest_prs
            ][:5],
            "top_contributors": contributors[:5],
        },
        "sample_sizes": {
            "commits": len(commits), "open_issues": len(open_issues),
            "open_prs": len(open_prs), "closed_prs": len(closed_prs),
            "contributors": len(contributors),
        },
        "caveats": [
            "Issue/PR metrics are based on the most recently updated 30 items per category.",
            "The reported open-issue count from GitHub includes open pull requests.",
            "Health score excludes popularity (stars/forks) by design.",
        ],
    }
