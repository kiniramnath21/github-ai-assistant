
import re


class IntentRouter:

    @staticmethod
    def normalize(question):

        if (
            not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError(
                "Question must not be empty."
            )

        return " ".join(
            question.strip().lower().split()
        )

    @staticmethod
    def extract_number(query, pattern):

        match = re.search(
            pattern,
            query,
            flags=re.IGNORECASE,
        )

        if match:
            return int(match.group(1))

        return None

    @staticmethod
    def extract_limit(query, default=5):

        match = re.search(
            r"\b(?:latest|last|recent|first|top)"
            r"\s+(\d+)\b",
            query,
        )

        if not match:
            return default

        return max(
            1,
            min(int(match.group(1)), 20),
        )

    @staticmethod
    def extract_state(query):

        if re.search(r"\bclosed\b", query):
            return "closed"

        if re.search(r"\ball\b", query):
            return "all"

        return "open"

    @staticmethod
    def build_result(
        intent,
        tool_name,
        reason,
        arguments=None,
    ):

        return {
            "intent": intent,
            "tool_name": tool_name,
            "routing_reason": reason,
            "tool_arguments": arguments or {},
        }

    def route(self, question):

        query = self.normalize(question)

        limit = self.extract_limit(query)

        # ----------------------------------------------
        # Pull request details
        # ----------------------------------------------

        pr_number = self.extract_number(
            query,
            r"\b(?:pull\s+request|pr)"
            r"\s*#?\s*(\d+)\b",
        )

        if pr_number is not None:

            return self.build_result(
                "pull_request_detail",
                "get_pull_request",
                "Specific pull request requested.",
                {"number": pr_number},
            )

        # ----------------------------------------------
        # Issue details
        # ----------------------------------------------

        issue_number = self.extract_number(
            query,
            r"\bissue\s*#?\s*(\d+)\b",
        )

        if issue_number is not None:

            return self.build_result(
                "issue_detail",
                "get_issue",
                "Specific GitHub issue requested.",
                {"number": issue_number},
            )

        # ----------------------------------------------
        # Commit details
        # ----------------------------------------------

        commit_match = re.search(
            r"\bcommit\s+([a-f0-9]{7,40})\b",
            query,
        )

        if commit_match:

            return self.build_result(
                "commit_detail",
                "get_commit",
                "Specific commit SHA requested.",
                {
                    "sha": commit_match.group(1)
                },
            )

        # ----------------------------------------------
        # Unit test generation
        # ----------------------------------------------

        if re.search(
            r"\b(?:generate|write|create|suggest)"
            r"\b.*\b(?:tests?|test cases?)\b",
            query,
        ):

            return self.build_result(
                "test_generation",
                "generate_unit_tests",
                "User requested test generation.",
            )

        # ----------------------------------------------
        # Bug analysis
        # ----------------------------------------------

        if re.search(
            r"\b(?:bugs?|vulnerabilities|"
            r"code review|review code|"
            r"potential errors|edge cases)\b",
            query,
        ) and not re.search(
            r"\b(?:issues?|pull requests?|prs?)\b",
            query,
        ):

            return self.build_result(
                "bug_analysis",
                "analyze_code",
                "User requested code analysis.",
            )

        # ----------------------------------------------
        # Pull request listing
        # ----------------------------------------------

        if re.search(
            r"\b(?:pull requests?|prs)\b",
            query,
        ):

            return self.build_result(
                "pull_requests",
                "list_pull_requests",
                "Pull request information requested.",
                {
                    "state": self.extract_state(query),
                    "limit": limit,
                },
            )

        # ----------------------------------------------
        # Issue listing
        # ----------------------------------------------

        if re.search(
            r"\b(?:issues|github issue)\b",
            query,
        ):

            return self.build_result(
                "issues",
                "list_issues",
                "GitHub issue information requested.",
                {
                    "state": self.extract_state(query),
                    "limit": limit,
                },
            )

        # ----------------------------------------------
        # Commit listing
        # ----------------------------------------------

        if re.search(
            r"\b(?:commits|commit history|"
            r"latest commit|last commit)\b",
            query,
        ):

            return self.build_result(
                "commits",
                "list_commits",
                "Commit history requested.",
                {"limit": limit},
            )

        # ----------------------------------------------
        # Repository metadata
        # ----------------------------------------------

        if re.search(
            r"\b(?:stars|forks|watchers|"
            r"repository metadata|"
            r"repository information|"
            r"repository details|"
            r"default branch|"
            r"repository statistics)\b",
            query,
        ):

            return self.build_result(
                "repository_metadata",
                "get_repository_metadata",
                "Repository metadata requested.",
            )

        # ----------------------------------------------
        # Semantic code search
        # ----------------------------------------------

        if re.search(
            r"^(?:find|locate|search|show me where)"
            r"\b",
            query,
        ) or re.search(
            r"\bwhere is\b.*"
            r"\b(?:defined|implemented|declared)\b",
            query,
        ):

            return self.build_result(
                "code_search",
                "search_code",
                "Source code location requested.",
                {"top_k": limit},
            )

        # ----------------------------------------------
        # Architecture explanation
        # ----------------------------------------------

        if re.search(
            r"\b(?:architecture|project structure|"
            r"repository structure|system design|"
            r"data flow)\b",
            query,
        ):

            return self.build_result(
                "architecture",
                "explain_repository",
                "Repository architecture requested.",
            )

        # ----------------------------------------------
        # Default repository question answering
        # ----------------------------------------------

        return self.build_result(
            "repository_qa",
            "answer_repository_question",
            "General repository question.",
        )


def main():

    router = IntentRouter()

    tests = [
        (
            "How does get_recommendations work?",
            "repository_qa",
        ),
        (
            "Find the apply_pca function",
            "code_search",
        ),
        (
            "Show the latest 5 commits",
            "commits",
        ),
        (
            "Explain commit abc1234",
            "commit_detail",
        ),
        (
            "List open issues",
            "issues",
        ),
        (
            "Explain issue #12",
            "issue_detail",
        ),
        (
            "Show closed pull requests",
            "pull_requests",
        ),
        (
            "Explain PR #7",
            "pull_request_detail",
        ),
        (
            "How many stars does this repository have?",
            "repository_metadata",
        ),
        (
            "Generate unit tests for load_data",
            "test_generation",
        ),
        (
            "Identify potential bugs in app.py",
            "bug_analysis",
        ),
        (
            "Explain the project architecture",
            "architecture",
        ),
    ]

    passed = 0

    print("=" * 70)
    print("AGENT ROUTER TESTS")
    print("=" * 70)

    for question, expected in tests:

        result = router.route(question)

        actual = result["intent"]

        success = actual == expected

        passed += int(success)

        print(f"\nQuestion: {question}")
        print(f"Expected: {expected}")
        print(f"Actual: {actual}")
        print(f"Passed: {success}")

    print(
        f"\nTests passed: {passed}/{len(tests)}"
    )

    if passed != len(tests):
        raise RuntimeError(
            "Intent router tests failed."
        )


if __name__ == "__main__":

    main()
