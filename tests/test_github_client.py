"""Phase 1 unit tests (mocked GitHub API, no internet / no pytest needed).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import base64
import json
import unittest

import httpx

from core.github_client import GitHubClient, RateLimitError, RepoNotFoundError, parse_dependencies


def make_client(handler) -> GitHubClient:
    transport = httpx.MockTransport(handler)
    return GitHubClient("pallets", "flask", token="test-token",
                        cache_enabled=False, transport=transport)


def json_resp(obj, status=200, headers=None):
    return httpx.Response(status, json=obj, headers=headers or {})


class TestGitHubClient(unittest.TestCase):
    def test_get_repo_normalizes(self):
        def handler(req):
            self.assertTrue(req.url.path.endswith("/repos/pallets/flask"))
            return json_resp({"full_name": "pallets/flask", "description": "Web framework",
                              "stargazers_count": 10, "forks_count": 2, "open_issues_count": 3,
                              "default_branch": "main", "language": "Python",
                              "license": {"spdx_id": "BSD-3-Clause"}})
        repo = make_client(handler).get_repo()
        self.assertEqual(repo["stars"], 10)
        self.assertEqual(repo["license"], "BSD-3-Clause")

    def test_list_issues_excludes_prs(self):
        def handler(req):
            return json_resp([
                {"number": 1, "title": "Bug", "state": "open", "labels": [{"name": "bug"}],
                 "user": {"login": "a"}, "created_at": "2024-01-01", "updated_at": "2024-01-02",
                 "comments": 1, "html_url": "u1"},
                {"number": 2, "title": "PR as issue", "state": "open", "labels": [],
                 "user": {"login": "b"}, "created_at": "2024-01-01", "updated_at": "2024-01-02",
                 "comments": 0, "html_url": "u2", "pull_request": {"url": "x"}},
            ])
        issues = make_client(handler).list_issues()
        self.assertEqual([i["number"] for i in issues], [1])
        self.assertEqual(issues[0]["labels"], ["bug"])

    def test_404_raises_not_found(self):
        client = make_client(lambda req: json_resp({"message": "Not Found"}, status=404))
        with self.assertRaises(RepoNotFoundError):
            client.get_repo()

    def test_rate_limit_raises(self):
        client = make_client(lambda req: json_resp({"message": "rate"}, status=403,
                                                   headers={"x-ratelimit-remaining": "0"}))
        with self.assertRaises(RateLimitError):
            client.get_repo()

    def test_get_file_content_decodes_base64(self):
        payload = base64.b64encode(b"hello world").decode()
        client = make_client(lambda req: json_resp({"encoding": "base64", "content": payload}))
        self.assertEqual(client.get_file_content("README.md")["content"], "hello world")

    def test_list_issues_fetches_full_page_to_fill_limit_after_pr_filter(self):
        seen = {}

        def handler(req):
            seen["per_page"] = req.url.params.get("per_page")
            return json_resp([
                {"number": 1, "title": "PR as issue", "state": "open", "labels": [],
                 "user": {"login": "b"}, "created_at": "2024-01-01", "updated_at": "2024-01-02",
                 "comments": 0, "html_url": "u1", "pull_request": {"url": "x"}},
                {"number": 2, "title": "Real issue", "state": "open", "labels": [],
                 "user": {"login": "a"}, "created_at": "2024-01-01", "updated_at": "2024-01-02",
                 "comments": 0, "html_url": "u2"},
            ])
        issues = make_client(handler).list_issues(limit=1)
        self.assertEqual(seen["per_page"], "100")
        self.assertEqual([i["number"] for i in issues], [2])

    def test_list_issues_includes_truncated_body(self):
        def handler(req):
            return json_resp([
                {"number": 7, "title": "Crash", "state": "open", "body": "x" * 5000,
                 "labels": [], "user": {"login": "a"}, "created_at": "2024-01-01",
                 "updated_at": "2024-01-02", "comments": 0, "html_url": "u7"},
            ])
        issues = make_client(handler).list_issues()
        self.assertEqual(len(issues[0]["body"]), 2000)

    def test_get_pull_request_normalizes(self):
        def handler(req):
            self.assertTrue(req.url.path.endswith("/repos/pallets/flask/pulls/42"))
            return json_resp({"number": 42, "title": "Fix bug", "state": "open",
                              "body": "desc", "user": {"login": "dev"},
                              "created_at": "2024-01-01", "updated_at": "2024-01-02",
                              "draft": True, "merged": False, "html_url": "u42",
                              "head": {"ref": "fix"}, "base": {"ref": "main"},
                              "additions": 10, "deletions": 3, "changed_files": 2,
                              "commits": 1, "mergeable": True})
        pr = make_client(handler).get_pull_request(42)
        self.assertEqual(pr["additions"], 10)
        self.assertEqual(pr["changed_files"], 2)
        self.assertTrue(pr["draft"])
        self.assertEqual(pr["head"], "fix")

    def test_list_pull_requests_includes_merge_timestamps(self):
        def handler(req):
            return json_resp([
                {"number": 5, "title": "Merged work", "state": "closed",
                 "user": {"login": "dev"}, "created_at": "2024-01-01",
                 "updated_at": "2024-01-03", "closed_at": "2024-01-03",
                 "merged_at": "2024-01-03", "draft": False, "html_url": "u5",
                 "head": {"ref": "f"}, "base": {"ref": "main"}},
            ])
        prs = make_client(handler).list_pull_requests(state="closed")
        self.assertEqual(prs[0]["merged_at"], "2024-01-03")
        self.assertEqual(prs[0]["closed_at"], "2024-01-03")

    def test_get_pull_request_404(self):
        client = make_client(lambda req: json_resp({"message": "Not Found"}, status=404))
        with self.assertRaises(RepoNotFoundError):
            client.get_pull_request(999)

    def test_list_all_commits_paginates_and_flags_truncation(self):
        def commit(i):
            return {"sha": f"s{i}", "html_url": f"u{i}",
                    "commit": {"message": f"m{i}", "author": {"name": "dev", "date": "2024-01-01"}}}

        def handler(req):
            page = int(req.url.params.get("page", "1"))
            per_page = int(req.url.params.get("per_page", "100"))
            # 250 commits total, served in pages of per_page.
            start = (page - 1) * per_page
            end = min(start + per_page, 250)
            return json_resp([commit(i) for i in range(start, end)])

        client = make_client(handler)
        commits, truncated = client.list_all_commits(limit=200)
        self.assertEqual(len(commits), 200)
        self.assertTrue(truncated)  # 50 more exist beyond the cap

        commits, truncated = client.list_all_commits(limit=500)
        self.assertEqual(len(commits), 250)
        self.assertFalse(truncated)

    def test_invalid_full_name(self):
        with self.assertRaises(ValueError):
            GitHubClient.from_full_name("badformat")


class TestParseDependencies(unittest.TestCase):
    def test_requirements(self):
        self.assertEqual(parse_dependencies("requirements.txt", "flask==3.0\nrequests>=2\n# c\n"),
                         ["flask", "requests"])

    def test_package_json(self):
        content = json.dumps({"dependencies": {"react": "^18"}, "devDependencies": {"vite": "5"}})
        self.assertEqual(parse_dependencies("package.json", content), ["react", "vite"])

    def test_pyproject(self):
        content = '[project]\ndependencies = ["httpx>=0.27", "groq"]\n'
        self.assertEqual(parse_dependencies("pyproject.toml", content), ["groq", "httpx"])


if __name__ == "__main__":
    unittest.main()
