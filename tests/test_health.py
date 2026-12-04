"""Health metrics/scoring tests (pure functions, frozen clock, no network).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import unittest
from datetime import datetime, timezone

from core.health import build_snapshot, compare_snapshots, compute_metrics, score_health

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)


def commit(sha, author, date):
    return {"sha": sha, "message": "m", "author": author, "date": date, "url": "u"}


def issue(number, created, updated, labels=None, comments=0):
    return {"number": number, "title": f"issue {number}", "created_at": created,
            "updated_at": updated, "labels": labels or [], "comments": comments, "url": "u"}


def pr(number, created, merged_at=None, closed_at=None, draft=False):
    return {"number": number, "title": f"pr {number}", "created_at": created,
            "updated_at": created, "closed_at": closed_at, "merged_at": merged_at,
            "draft": draft, "url": "u"}


REPO = {"full_name": "a/b", "description": "d", "stars": 100, "forks": 10,
        "open_issues": 5, "license": "MIT", "archived": False,
        "pushed_at": "2026-12-03T00:00:00Z", "language": "Python"}


def active_inputs():
    commits = [commit(f"s{i}", f"dev{i % 4}", "2026-11-20T00:00:00Z") for i in range(12)]
    issues = [issue(1, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z", ["bug"], 3)]
    open_prs = [pr(1, "2026-11-25T00:00:00Z")]
    closed_prs = [pr(2, "2026-11-01T00:00:00Z", merged_at="2026-11-20T00:00:00Z",
                     closed_at="2026-11-20T00:00:00Z"),
                  pr(3, "2026-11-01T00:00:00Z", closed_at="2026-11-21T00:00:00Z")]
    contribs = [{"login": f"u{i}", "contributions": 10} for i in range(12)]
    return commits, issues, open_prs, closed_prs, contribs


class TestMetrics(unittest.TestCase):
    def test_active_metrics(self):
        m = compute_metrics(REPO, *active_inputs(), NOW, days=30)
        self.assertEqual(m["commits_in_window"], 12)
        self.assertEqual(m["commit_authors_in_window"], 4)
        self.assertEqual(m["stale_issue_count"], 0)
        self.assertEqual(m["prs_merged_in_window"], 1)
        self.assertEqual(m["pr_merge_ratio"], 0.5)
        self.assertEqual(m["contributors_sampled"], 12)

    def test_old_commits_excluded_from_window(self):
        commits = [commit("old", "a", "2026-01-01T00:00:00Z")]
        m = compute_metrics(REPO, commits, [], [], [], [], NOW, days=30)
        self.assertEqual(m["commits_in_window"], 0)
        self.assertGreater(m["days_since_last_commit"], 300)

    def test_stale_issue_detection(self):
        issues = [issue(1, "2025-01-01T00:00:00Z", "2025-06-01T00:00:00Z"),
                  issue(2, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z")]
        m = compute_metrics(REPO, [], issues, [], [], [], NOW)
        self.assertEqual(m["stale_issue_count"], 1)
        self.assertEqual(m["stale_issue_ratio"], 0.5)

    def test_top_contributor_share(self):
        contribs = [{"login": "solo", "contributions": 90},
                    {"login": "other", "contributions": 10}]
        m = compute_metrics(REPO, [], [], [], [], contribs, NOW)
        self.assertEqual(m["top_contributor"], "solo")
        self.assertEqual(m["top_contributor_share"], 0.9)


class TestScoring(unittest.TestCase):
    def test_active_repo_scores_healthy_band(self):
        m = compute_metrics(REPO, *active_inputs(), NOW, days=30)
        h = score_health(m, REPO)
        self.assertGreaterEqual(h["total"], 60)
        self.assertEqual(set(h["subscores"]),
                         {"activity", "issue_management", "pr_flow", "community"})
        self.assertLessEqual(h["total"], 100)

    def test_inactive_repo_scores_low(self):
        old_repo = dict(REPO, pushed_at="2025-01-01T00:00:00Z", license=None)
        m = compute_metrics(old_repo, [], [], [], [], [], NOW, days=30)
        h = score_health(m, old_repo)
        self.assertLess(h["total"], 40)
        self.assertTrue(any("no commits" in c for c in h["concerns"]))

    def test_zero_open_issues_is_neutral_not_zero(self):
        m = compute_metrics(REPO, *active_inputs(), NOW, days=30)
        m0 = dict(m, open_issues_sampled=0)
        h = score_health(m0, REPO)
        self.assertGreater(h["subscores"]["issue_management"]["score"], 0)

    def test_archived_flagged_as_concern(self):
        m = compute_metrics(REPO, *active_inputs(), NOW, days=30)
        h = score_health(m, dict(REPO, archived=True))
        self.assertTrue(any("archived" in c for c in h["concerns"]))

    def test_concentrated_contributions_flagged(self):
        contribs = [{"login": "solo", "contributions": 95},
                    {"login": "other", "contributions": 5}]
        commits, issues, open_prs, closed_prs, _ = active_inputs()
        m = compute_metrics(REPO, commits, issues, open_prs, closed_prs, contribs, NOW)
        h = score_health(m, REPO)
        self.assertTrue(any("concentrated" in c for c in h["concerns"]))


class TestCompare(unittest.TestCase):
    def test_deltas(self):
        cur = {"generated_at": "2026-12-04T00:00:00Z", "health": {"total": 80},
               "repo": {"stars": 120, "forks": 11, "open_issues": 4},
               "metrics": {"commits_in_window": 12, "contributors_sampled": 12}}
        prev = {"generated_at": "2026-11-04T00:00:00Z", "health": {"total": 70},
                "repo": {"stars": 100, "forks": 10, "open_issues": 5},
                "metrics": {"commits_in_window": 5, "contributors_sampled": 10}}
        d = compare_snapshots(cur, prev)
        self.assertEqual(d["score_delta"], 10)
        self.assertEqual(d["stars_delta"], 20)
        self.assertEqual(d["open_issues_delta"], -1)

    def test_no_previous(self):
        self.assertIsNone(compare_snapshots({"metrics": {}, "repo": {}}, None))


class FakeClient:
    def get_repo(self):
        return dict(REPO)

    def list_commits(self, limit=100, since=None):
        return active_inputs()[0]

    def list_issues(self, state="open", limit=30):
        return active_inputs()[1]

    def list_pull_requests(self, state="open", limit=30):
        return active_inputs()[2] if state == "open" else active_inputs()[3]

    def get_contributors(self, limit=30):
        return active_inputs()[4]

    def get_languages(self):
        return {"Python": 1000}


class TestBuildSnapshot(unittest.TestCase):
    def test_snapshot_shape(self):
        snap = build_snapshot(FakeClient(), days=30, now=NOW)
        self.assertEqual(snap["repo"]["full_name"], "a/b")
        self.assertEqual(snap["window_days"], 30)
        self.assertIn("total", snap["health"])
        self.assertEqual(snap["sample_sizes"]["open_issues"], 1)
        self.assertTrue(snap["caveats"])
        self.assertEqual(len(snap["activity"]["recent_commits"]), 5)

    def test_last_commit_known_when_window_empty(self):
        class EmptyWindowClient(FakeClient):
            def list_commits(self, limit=100, since=None):
                if since:
                    return []
                return [commit("old1", "dev", "2026-10-30T00:00:00Z")]

        snap = build_snapshot(EmptyWindowClient(), days=30, now=NOW)
        self.assertEqual(snap["metrics"]["commits_in_window"], 0)
        self.assertEqual(snap["metrics"]["days_since_last_commit"], 35.0)

    def test_days_clamped(self):
        snap = build_snapshot(FakeClient(), days=9999, now=NOW)
        self.assertEqual(snap["window_days"], 365)


if __name__ == "__main__":
    unittest.main()
