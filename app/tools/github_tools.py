
import os
import re

from urllib.parse import quote

import requests

from dotenv import load_dotenv


load_dotenv()


class GitHubTools:

    BASE_URL = "https://api.github.com"

    MAX_LIMIT = 20
    MAX_PATCH_CHARS = 2000
    MAX_BODY_CHARS = 3000
    MAX_CHANGED_FILES = 10

    def __init__(
        self,
        repository,
        branch="main",
        token=None,
    ):

        if not isinstance(repository, str):

            raise ValueError(
                "Invalid repository."
            )

        if not re.fullmatch(
            r"[A-Za-z0-9-]+/"
            r"[A-Za-z0-9_.-]+",
            repository,
        ):

            raise ValueError(
                "Repository must use owner/name format."
            )

        owner, name = repository.split("/")

        if name in {".", ".."}:

            raise ValueError(
                "Invalid repository name."
            )

        self.repository = repository
        self.branch = branch

        self.repository_url = (
            f"{self.BASE_URL}/repos/"
            f"{quote(owner, safe='')}/"
            f"{quote(name, safe='')}"
        )

        self.session = requests.Session()

        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "User-Agent": "github-ai-assistant",
        })

        token = (
            token
            if token is not None
            else os.getenv("GITHUB_TOKEN")
        )

        if token:

            self.session.headers.update({
                "Authorization": f"Bearer {token}"
            })

        self.public_verified = False

    # --------------------------------------------------
    # HTTP request helper
    # --------------------------------------------------

    def _request(self, endpoint="", params=None):

        response = self.session.get(
            self.repository_url + endpoint,
            params=params,
            timeout=30,
            allow_redirects=False,
        )

        if 300 <= response.status_code < 400:

            raise RuntimeError(
                "Unexpected GitHub API redirect."
            )

        if response.status_code == 404:

            raise RuntimeError(
                "GitHub resource was not found "
                "or is inaccessible."
            )

        if response.status_code in {403, 429}:

            raise RuntimeError(
                "GitHub access denied or API "
                "rate limit reached."
            )

        response.raise_for_status()

        return response.json()

    def _verify_public_repository(self):

        if not self.public_verified:

            data = self._request()

            if data.get("private", True):

                raise PermissionError(
                    "Private repositories are "
                    "not supported."
                )

            self.public_verified = True

    @classmethod
    def _validate_limit(cls, limit):

        if type(limit) is not int:

            raise ValueError(
                "Limit must be an integer."
            )

        return max(
            1,
            min(limit, cls.MAX_LIMIT),
        )

    @staticmethod
    def _validate_state(state):

        if state not in {
            "open",
            "closed",
            "all",
        }:

            raise ValueError(
                "Invalid GitHub resource state."
            )

        return state

    @staticmethod
    def _validate_number(number):

        if type(number) is not int or number < 1:

            raise ValueError(
                "Resource number must be positive."
            )

    @staticmethod
    def _user_login(data):

        return (
            (data or {}).get("login")
            or "Unknown"
        )

    # --------------------------------------------------
    # Repository metadata
    # --------------------------------------------------

    def get_repository_metadata(self):

        data = self._request()

        if data.get("private", True):

            raise PermissionError(
                "Private repositories are not supported."
            )

        self.public_verified = True

        return {
            "repository": data["full_name"],
            "description": data.get("description"),
            "language": data.get("language"),
            "default_branch": data.get(
                "default_branch"
            ),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "watchers": data.get(
                "subscribers_count"
            ),
            "open_issues_and_prs": data.get(
                "open_issues_count", 0
            ),
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "pushed_at": data.get("pushed_at"),
            "license": (
                data.get("license") or {}
            ).get("name"),
            "url": data.get("html_url"),
        }

    # --------------------------------------------------
    # Commit history
    # --------------------------------------------------

    def list_commits(self, limit=5):

        self._verify_public_repository()

        limit = self._validate_limit(limit)

        data = self._request(
            "/commits",
            params={
                "sha": self.branch,
                "per_page": limit,
            },
        )

        commits = []

        for item in data[:limit]:

            commit = item.get("commit", {})

            author = (
                commit.get("author") or {}
            )

            commits.append({
                "sha": item["sha"],
                "message": (
                    commit.get("message") or ""
                )[:self.MAX_BODY_CHARS],
                "author": author.get("name"),
                "date": author.get("date"),
                "url": item.get("html_url"),
            })

        return {
            "repository": self.repository,
            "branch": self.branch,
            "commits": commits,
            "returned_count": len(commits),
        }

    # --------------------------------------------------
    # Changed file formatting
    # --------------------------------------------------

    def _format_changed_files(self, files):

        return [
            {
                "filename": item.get("filename"),
                "status": item.get("status"),
                "additions": item.get("additions", 0),
                "deletions": item.get("deletions", 0),
                "changes": item.get("changes", 0),
                "patch": (
                    item.get("patch") or ""
                )[:self.MAX_PATCH_CHARS],
                "patch_truncated": (
                    len(item.get("patch") or "")
                    > self.MAX_PATCH_CHARS
                ),
                "url": item.get("blob_url"),
            }
            for item in files[
                :self.MAX_CHANGED_FILES
            ]
        ]

    # --------------------------------------------------
    # Individual commit details
    # --------------------------------------------------

    def get_commit(self, sha):

        self._verify_public_repository()

        if not re.fullmatch(
            r"[a-fA-F0-9]{7,40}",
            sha,
        ):

            raise ValueError(
                "Invalid commit SHA."
            )

        data = self._request(
            f"/commits/{sha}"
        )

        commit = data.get("commit", {})
        author = commit.get("author") or {}

        files = data.get("files", [])

        return {
            "sha": data["sha"],
            "message": (
                commit.get("message") or ""
            )[:self.MAX_BODY_CHARS],
            "author": author.get("name"),
            "date": author.get("date"),
            "statistics": data.get("stats", {}),
            "changed_files": (
                self._format_changed_files(files)
            ),
            "returned_file_count": min(
                len(files),
                self.MAX_CHANGED_FILES,
            ),
            "url": data.get("html_url"),
            "note": (
                "Changed file details and patches "
                "may be incomplete or truncated."
            ),
        }

    # --------------------------------------------------
    # Issue formatting
    # --------------------------------------------------

    def _format_issue(self, item):

        return {
            "number": item["number"],
            "title": item.get("title"),
            "body": (
                item.get("body") or ""
            )[:self.MAX_BODY_CHARS],
            "state": item.get("state"),
            "author": self._user_login(
                item.get("user")
            ),
            "labels": [
                label.get("name")
                for label in item.get("labels", [])
            ],
            "comments": item.get("comments", 0),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
            "url": item.get("html_url"),
        }

    # --------------------------------------------------
    # List issues
    # --------------------------------------------------

    def list_issues(
        self,
        state="open",
        limit=5,
    ):

        self._verify_public_repository()

        state = self._validate_state(state)
        limit = self._validate_limit(limit)

        issues = []

        # GitHub's issues endpoint also returns PRs.
        # Scan a bounded number of pages and exclude PRs.

        for page in range(1, 4):

            data = self._request(
                "/issues",
                params={
                    "state": state,
                    "per_page": 30,
                    "page": page,
                    "sort": "updated",
                    "direction": "desc",
                },
            )

            for item in data:

                if "pull_request" in item:
                    continue

                issues.append(
                    self._format_issue(item)
                )

                if len(issues) >= limit:
                    break

            if (
                len(issues) >= limit
                or len(data) < 30
            ):
                break

        return {
            "repository": self.repository,
            "state": state,
            "issues": issues,
            "returned_count": len(issues),
            "note": (
                "Issue search is limited to "
                "three API pages."
            ),
        }

    # --------------------------------------------------
    # Individual issue
    # --------------------------------------------------

    def get_issue(self, number):

        self._verify_public_repository()
        self._validate_number(number)

        data = self._request(
            f"/issues/{number}"
        )

        if "pull_request" in data:

            raise ValueError(
                "This number refers to a pull "
                "request rather than an issue."
            )

        return self._format_issue(data)

    # --------------------------------------------------
    # Pull request formatting
    # --------------------------------------------------

    def _format_pull_request(self, item):

        return {
            "number": item["number"],
            "title": item.get("title"),
            "body": (
                item.get("body") or ""
            )[:self.MAX_BODY_CHARS],
            "state": item.get("state"),
            "author": self._user_login(
                item.get("user")
            ),
            "base_branch": (
                item.get("base") or {}
            ).get("ref"),
            "head_branch": (
                item.get("head") or {}
            ).get("ref"),
            "draft": item.get("draft", False),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
            "url": item.get("html_url"),
        }

    # --------------------------------------------------
    # List pull requests
    # --------------------------------------------------

    def list_pull_requests(
        self,
        state="open",
        limit=5,
    ):

        self._verify_public_repository()

        state = self._validate_state(state)
        limit = self._validate_limit(limit)

        data = self._request(
            "/pulls",
            params={
                "state": state,
                "per_page": limit,
                "sort": "updated",
                "direction": "desc",
            },
        )

        pull_requests = [
            self._format_pull_request(item)
            for item in data[:limit]
        ]

        return {
            "repository": self.repository,
            "state": state,
            "pull_requests": pull_requests,
            "returned_count": len(pull_requests),
        }

    # --------------------------------------------------
    # Individual pull request details
    # --------------------------------------------------

    def get_pull_request(self, number):

        self._verify_public_repository()
        self._validate_number(number)

        data = self._request(
            f"/pulls/{number}"
        )

        files = self._request(
            f"/pulls/{number}/files",
            params={
                "per_page": self.MAX_CHANGED_FILES
            },
        )

        result = self._format_pull_request(data)

        result.update({
            "merged": data.get("merged", False),
            "mergeable": data.get("mergeable"),
            "additions": data.get("additions", 0),
            "deletions": data.get("deletions", 0),
            "changed_file_count": data.get(
                "changed_files", 0
            ),
            "changed_files": (
                self._format_changed_files(files)
            ),
            "note": (
                "Analysis is limited to the returned "
                "files and available patch excerpts."
            ),
        })

        return result

    # --------------------------------------------------
    # Resource cleanup
    # --------------------------------------------------

    def close(self):

        self.session.close()
