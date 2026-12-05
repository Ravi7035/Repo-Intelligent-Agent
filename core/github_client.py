r"""GitHub REST API client (Phase 1: data layer, no AI).

Usage:
    .venv\Scripts\python.exe -m core.github_client pallets/flask
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import httpx

from core.config import (
    CACHE_DIR,
    CACHE_TTL_SECONDS,
    GITHUB_API_BASE,
    GITHUB_TOKEN,
    MAX_BODY_CHARS,
    MAX_DIFF_CHARS,
    MAX_FILE_CHARS,
    MAX_LIST_ITEMS,
    MAX_TREE_ENTRIES,
)


class GitHubError(Exception):
    """Base error for GitHub API failures."""


class RepoNotFoundError(GitHubError):
    pass


class RateLimitError(GitHubError):
    pass


DEPENDENCY_FILES = ("package.json", "requirements.txt", "pyproject.toml", "go.mod", "Cargo.toml")


def parse_dependencies(filename: str, content: str) -> list[str]:
    """Extract dependency names from a manifest file's text."""
    try:
        if filename == "package.json":
            data = json.loads(content)
            deps = list(data.get("dependencies", {})) + list(data.get("devDependencies", {}))
            return sorted(deps)
        if filename == "requirements.txt":
            out = []
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                for sep in ("==", ">=", "<=", "~=", "!=", "[", ";", " "):
                    line = line.split(sep)[0]
                if line:
                    out.append(line.strip())
            return sorted(set(out))
        if filename in ("pyproject.toml", "Cargo.toml"):
            data = tomllib.loads(content)
            if filename == "pyproject.toml":
                deps = data.get("project", {}).get("dependencies", [])
                names = []
                for d in deps:
                    for sep in ("==", ">=", "<=", "~=", "!=", "[", ";", " ", "<", ">"):
                        d = d.split(sep)[0]
                    if d.strip():
                        names.append(d.strip())
                return sorted(names)
            return sorted(data.get("dependencies", {}))
        if filename == "go.mod":
            out, in_require = [], False
            for line in content.splitlines():
                line = line.strip()
                if line.startswith("require ("):
                    in_require = True
                    continue
                if in_require and line == ")":
                    in_require = False
                    continue
                if line.startswith("require ") or in_require:
                    parts = line.replace("require ", "").split()
                    if parts:
                        out.append(parts[0])
            return sorted(set(out))
    except Exception:
        return []
    return []


class GitHubClient:
    def __init__(
        self,
        owner: str,
        repo: str,
        token: str | None = None,
        cache_enabled: bool = True,
        transport: httpx.BaseTransport | None = None,
    ):
        if "/" in owner or "/" in repo or not owner or not repo:
            raise ValueError("owner and repo must be separate, non-empty names (e.g. 'pallets', 'flask')")
        self.owner, self.repo = owner, repo
        self.cache_enabled = cache_enabled
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "repo-intel-agent/0.1",
        }
        tok = GITHUB_TOKEN if token is None else token
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        self._http = httpx.Client(
            base_url=GITHUB_API_BASE, headers=headers, timeout=15.0, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "GitHubClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @classmethod
    def from_full_name(cls, full_name: str, **kwargs: Any) -> "GitHubClient":
        parts = full_name.strip().strip("/").split("/")
        if len(parts) != 2:
            raise ValueError(f"Expected 'owner/repo', got: {full_name!r}")
        return cls(parts[0], parts[1], **kwargs)

    # ---- internal -------------------------------------------------
    def _cache_path(self, path: str, params: dict | None) -> Path:
        raw = f"{self.owner}/{self.repo}:{path}:{json.dumps(params or {}, sort_keys=True)}"
        return CACHE_DIR / f"{hashlib.sha256(raw.encode()).hexdigest()[:24]}.json"

    def _get(self, path: str, params: dict | None = None) -> Any:
        cache_file = self._cache_path(path, params)
        if self.cache_enabled and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if time.time() - cached["ts"] < CACHE_TTL_SECONDS:
                    return cached["data"]
            except Exception:
                pass
        try:
            resp = self._http.get(path, params=params)
        except httpx.HTTPError as exc:
            raise GitHubError(f"Network error calling GitHub API: {exc}") from exc
        if resp.status_code == 404:
            raise RepoNotFoundError(f"Not found: {self.owner}/{self.repo} ({path})")
        if resp.status_code in (403, 429):
            remaining = resp.headers.get("x-ratelimit-remaining", "?")
            if remaining == "0" or resp.status_code == 429:
                raise RateLimitError(
                    f"GitHub rate limit exhausted (remaining={remaining}). "
                    "Set GITHUB_TOKEN in .env or wait for reset."
                )
            raise GitHubError(f"GitHub API forbidden (403): {resp.text[:200]}")
        if resp.status_code >= 400:
            raise GitHubError(f"GitHub API error {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        if self.cache_enabled:
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps({"ts": time.time(), "data": data}), encoding="utf-8"
                )
            except Exception:
                pass
        return data

    def _repo_path(self, suffix: str = "") -> str:
        return f"/repos/{self.owner}/{self.repo}{suffix}"

    # ---- public API ------------------------------------------------
    def get_repo(self) -> dict:
        d = self._get(self._repo_path())
        return {
            "full_name": d.get("full_name"),
            "description": d.get("description"),
            "stars": d.get("stargazers_count"),
            "forks": d.get("forks_count"),
            "open_issues": d.get("open_issues_count"),
            "default_branch": d.get("default_branch"),
            "language": d.get("language"),
            "license": (d.get("license") or {}).get("spdx_id"),
            "created_at": d.get("created_at"),
            "updated_at": d.get("updated_at"),
            "pushed_at": d.get("pushed_at"),
            "topics": d.get("topics", []),
            "archived": d.get("archived"),
        }

    def get_languages(self) -> dict:
        return self._get(self._repo_path("/languages"))

    def get_tree(self, branch: str | None = None) -> dict:
        branch = branch or self.get_repo()["default_branch"] or "main"
        d = self._get(self._repo_path(f"/git/trees/{branch}"), {"recursive": "1"})
        tree = d.get("tree", [])
        entries = [
            {"path": e["path"], "type": e["type"], "size": e.get("size")}
            for e in tree[:MAX_TREE_ENTRIES]
        ]
        return {"branch": branch, "total_entries": len(tree),
                "truncated": len(tree) > MAX_TREE_ENTRIES, "entries": entries}

    def _file_text(self, path: str, max_chars: int | None = None) -> str | None:
        try:
            d = self._get(self._repo_path(f"/contents/{path}"))
        except RepoNotFoundError:
            return None
        if isinstance(d, list) or d.get("encoding") != "base64":
            return None
        text = base64.b64decode(d["content"]).decode("utf-8", errors="replace")
        return text if max_chars is None else text[:max_chars]

    def get_file_content(self, path: str) -> dict:
        text = self._file_text(path, max_chars=MAX_FILE_CHARS)
        if text is None:
            raise RepoNotFoundError(f"File not found: {path} in {self.owner}/{self.repo}")
        return {"path": path, "content": text, "truncated": len(text) >= MAX_FILE_CHARS}

    def get_dependencies(self) -> dict:
        found = {}
        for name in DEPENDENCY_FILES:
            text = self._file_text(name)
            if text is not None:
                found[name] = parse_dependencies(name, text)
        return found

    def list_issues(self, state: str = "open", limit: int = MAX_LIST_ITEMS) -> list[dict]:
        # Fetch a full page: the endpoint interleaves PRs, which are filtered
        # out below, so per_page=limit would under-fill the requested limit.
        d = self._get(self._repo_path("/issues"),
                      {"state": state, "per_page": 100, "sort": "updated"})
        out = []
        for i in d:
            if "pull_request" in i:  # GitHub issues endpoint also returns PRs
                continue
            out.append({
                "number": i["number"], "title": i["title"], "state": i["state"],
                "body": (i.get("body") or "")[:MAX_BODY_CHARS],
                "labels": [l["name"] for l in i.get("labels", [])],
                "author": (i.get("user") or {}).get("login"),
                "created_at": i["created_at"], "updated_at": i["updated_at"],
                "comments": i.get("comments", 0), "url": i["html_url"],
            })
            if len(out) >= limit:
                break
        return out

    def list_pull_requests(self, state: str = "open", limit: int = MAX_LIST_ITEMS) -> list[dict]:
        d = self._get(self._repo_path("/pulls"),
                      {"state": state, "per_page": min(limit, 100), "sort": "updated"})
        return [{
            "number": p["number"], "title": p["title"], "state": p["state"],
            "author": (p.get("user") or {}).get("login"),
            "created_at": p["created_at"], "updated_at": p["updated_at"],
            "closed_at": p.get("closed_at"), "merged_at": p.get("merged_at"),
            "draft": p.get("draft", False), "url": p["html_url"],
            "head": (p.get("head") or {}).get("ref"), "base": (p.get("base") or {}).get("ref"),
        } for p in d[:limit]]

    def get_pull_request(self, number: int) -> dict:
        d = self._get(self._repo_path(f"/pulls/{number}"))
        return {
            "number": d["number"], "title": d["title"], "state": d["state"],
            "body": (d.get("body") or "")[:MAX_BODY_CHARS],
            "author": (d.get("user") or {}).get("login"),
            "created_at": d.get("created_at"), "updated_at": d.get("updated_at"),
            "draft": d.get("draft", False), "merged": d.get("merged", False),
            "url": d["html_url"],
            "head": (d.get("head") or {}).get("ref"), "base": (d.get("base") or {}).get("ref"),
            "additions": d.get("additions", 0), "deletions": d.get("deletions", 0),
            "changed_files": d.get("changed_files", 0), "commits": d.get("commits", 0),
            "mergeable": d.get("mergeable"),
        }

    def get_pr_files(self, number: int) -> dict:
        d = self._get(self._repo_path(f"/pulls/{number}/files"), {"per_page": 100})
        files, total_patch = [], []
        for f in d:
            patch = f.get("patch", "") or ""
            total_patch.append(patch)
            files.append({"filename": f["filename"], "status": f["status"],
                          "additions": f["additions"], "deletions": f["deletions"],
                          "patch": patch[:2000]})
        return {"number": number, "files_changed": len(files), "files": files,
                "combined_patch": "\n".join(total_patch)[:MAX_DIFF_CHARS]}

    def list_commits(
        self, limit: int = 20, since: str | None = None, page: int = 1
    ) -> list[dict]:
        params: dict[str, Any] = {"per_page": min(limit, 100), "page": page}
        if since:
            params["since"] = since
        d = self._get(self._repo_path("/commits"), params)
        out = []
        for c in d[:limit]:
            commit = c.get("commit", {})
            out.append({
                "sha": c["sha"][:7],
                "message": (commit.get("message", "") or "").splitlines()[0][:120],
                "author": (commit.get("author") or {}).get("name"),
                "date": (commit.get("author") or {}).get("date"),
                "url": c["html_url"],
            })
        return out

    def list_all_commits(
        self, limit: int = 100, since: str | None = None
    ) -> tuple[list[dict], bool]:
        """Fetch up to ``limit`` commits across pages.

        Returns ``(commits, truncated)`` where ``truncated`` is True when
        the repository has more commits beyond ``limit`` (so callers can
        state this in exports). Stops early on a short/empty page.
        """
        commits: list[dict] = []
        page = 1
        truncated = False
        while len(commits) < limit:
            batch = self.list_commits(limit=100, since=since, page=page)
            if not batch:
                break
            commits.extend(batch)
            if len(batch) < 100:
                break
            page += 1
            if len(commits) >= limit:
                # One more probe page tells us whether more exist.
                truncated = bool(self.list_commits(limit=1, since=since, page=page))
                break
        return commits[:limit], truncated

    def get_contributors(self, limit: int = MAX_LIST_ITEMS) -> list[dict]:
        d = self._get(self._repo_path("/contributors"), {"per_page": min(limit, 100)})
        if not isinstance(d, list):
            return []
        return [{"login": c["login"], "contributions": c["contributions"]}
                for c in d[:limit]]


def _demo(full_name: str) -> int:
    try:
        client = GitHubClient.from_full_name(full_name)
        repo = client.get_repo()
        print(f"\n=== {repo['full_name']} ===")
        print(f"Description : {repo['description']}")
        print(f"Stars/Forks : {repo['stars']} / {repo['forks']}  Open issues: {repo['open_issues']}")
        print(f"Languages   : {client.get_languages()}")
        tree = client.get_tree()
        print(f"Structure   : {tree['total_entries']} entries (showing {len(tree['entries'])}, truncated={tree['truncated']})")
        for e in tree["entries"][:15]:
            print(f"  - {e['path']}")
        print(f"Dependencies: {json.dumps(client.get_dependencies(), indent=2)[:800]}")
        issues = client.list_issues(limit=5)
        print(f"Open issues (excl. PRs, top {len(issues)}):")
        for i in issues:
            print(f"  #{i['number']} {i['title']} {i['labels']}")
        commits = client.list_commits(limit=5)
        print("Recent commits:")
        for c in commits:
            print(f"  {c['sha']} {c['date']} {c['message']}")
        return 0
    except (GitHubError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m core.github_client owner/repo", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(_demo(sys.argv[1]))
