"""Report rendering/persistence tests (tmp dirs, no network).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from core.reports import find_previous_snapshot, render_markdown, repo_slug, save_report

SNAPSHOT = {
    "repo": {"full_name": "pallets/flask", "description": "Web framework", "stars": 100,
             "forks": 10, "open_issues": 4, "language": "Python", "license": "BSD-3-Clause",
             "archived": False, "pushed_at": "2026-12-01T00:00:00Z", "default_branch": "main"},
    "generated_at": "2026-12-04T10:00:00Z",
    "window_days": 30,
    "metrics": {"commits_in_window": 12, "commit_authors_in_window": 4,
                "days_since_last_push": 3.0, "stale_issue_count": 1, "open_issues_sampled": 5,
                "oldest_open_issue_age_days": 100.0, "open_prs_sampled": 2, "draft_pr_count": 0,
                "oldest_open_pr_age_days": 20.0, "prs_merged_in_window": 3,
                "prs_closed_in_window": 4, "pr_merge_ratio": 0.75,
                "contributors_sampled": 12, "top_contributor": "dev", "top_contributor_share": 0.2},
    "health": {"total": 78, "rating": "Fair",
               "subscores": {"activity": {"score": 25, "max": 30},
                             "issue_management": {"score": 18, "max": 25},
                             "pr_flow": {"score": 20, "max": 25},
                             "community": {"score": 15, "max": 20}},
               "strengths": ["active development"], "concerns": ["1 stale issue"]},
    "activity": {"recent_commits": [{"sha": "abc1234", "date": "2026-12-01", "message": "fix", "author": "dev"}],
                 "stale_issues": [{"number": 9, "title": "old bug", "updated_at": "2026-01-01"}],
                 "oldest_open_prs": [{"number": 3, "title": "wip", "created_at": "2026-11-01"}]},
    "sample_sizes": {"commits": 12, "open_issues": 5, "open_prs": 2, "closed_prs": 4, "contributors": 12},
    "caveats": ["sample caveat"],
}


class TestRender(unittest.TestCase):
    def test_markdown_contains_key_sections(self):
        md = render_markdown(SNAPSHOT)
        self.assertIn("# Repository Health Report: pallets/flask", md)
        self.assertIn("**78/100 — Fair**", md)
        self.assertIn("| Activity | 25/30 |", md)
        self.assertIn("abc1234", md)
        self.assertIn("#9 old bug", md)
        self.assertIn("sample caveat", md)
        self.assertNotIn("Trend vs Previous", md)

    def test_markdown_with_trend(self):
        trend = {"previous_generated_at": "2026-11-04T10:00:00Z", "score_delta": 5,
                 "stars_delta": 10, "forks_delta": 1, "open_issues_delta": -1,
                 "commits_in_window_delta": 2, "contributors_delta": 0}
        md = render_markdown(SNAPSHOT, trend)
        self.assertIn("## Trend vs Previous Report", md)
        self.assertIn("| Health score | +5 |", md)

    def test_repo_slug(self):
        self.assertEqual(repo_slug("pallets/flask"), "pallets-flask")


class TestSave(unittest.TestCase):
    def test_save_writes_md_and_json_then_trend_on_second_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = save_report(SNAPSHOT, reports_dir=directory)
            self.assertIsNone(first["trend"])  # no previous snapshot yet
            self.assertTrue(Path(first["markdown_path"]).exists())
            self.assertTrue(Path(first["json_path"]).exists())
            saved = json.loads(Path(first["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["health"]["total"], 78)

            newer = dict(SNAPSHOT, generated_at="2026-12-05T10:00:00Z")
            newer["health"] = dict(SNAPSHOT["health"], total=83)
            second = save_report(newer, reports_dir=directory)
            self.assertIsNotNone(second["trend"])
            self.assertEqual(second["trend"]["score_delta"], 5)
            md = Path(second["markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Trend vs Previous Report", md)

    def test_find_previous_skips_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "pallets-flask-health-20260101T000000Z.json").write_text(
                "not json", encoding="utf-8")
            self.assertIsNone(find_previous_snapshot("pallets/flask", reports_dir=directory))
            save_report(SNAPSHOT, reports_dir=directory)
            found = find_previous_snapshot("pallets/flask", reports_dir=directory)
            self.assertIsNotNone(found)
            self.assertEqual(found["health"]["total"], 78)


if __name__ == "__main__":
    unittest.main()
