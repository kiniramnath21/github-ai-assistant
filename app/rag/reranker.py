
import math
import re

from pathlib import PurePosixPath

from app.rag.tokenizer import CodeTokenizer


DEFAULT_TOP_K = 5

DEFAULT_WEIGHTS = {
    "symbol": 0.030,
    "filename": 0.025,
    "identifier": 0.015,
    "intent": 0.005,
    "coverage": 0.005
}


class CodeAwareReranker:

    DOCUMENTATION_EXTENSIONS = {
        ".md",
        ".rst",
        ".adoc"
    }

    SOURCE_LANGUAGES = {
        "python",
        "java",
        "javascript",
        "typescript",
        "c",
        "cpp",
        "csharp",
        "go",
        "rust",
        "ruby",
        "php",
        "kotlin",
        "swift",
        "sql",
        "shell",
        "bash"
    }

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was",
        "were", "be", "been", "being", "to",
        "of", "in", "on", "at", "for", "from",
        "with", "by", "and", "or", "as",
        "it", "its", "this", "that", "these",
        "those", "how", "what", "which",
        "where", "when", "why", "does",
        "do", "did", "can", "could",
        "would", "should", "please",
        "me", "you", "about"
    }

    DOCUMENTATION_PATTERN = re.compile(
        r"\b("
        r"install|installation|setup|"
        r"getting started|readme|documentation|"
        r"deploy|deployment|prerequisites|"
        r"usage instructions|run locally"
        r")\b",
        re.IGNORECASE
    )

    IMPLEMENTATION_PATTERN = re.compile(
        r"\b("
        r"implement|implemented|implementation|"
        r"function|method|class|algorithm|"
        r"logic|source code|bug|"
        r"works?|computed?|calculates?|"
        r"generates?|loads?|determined"
        r")\b",
        re.IGNORECASE
    )

    DEPENDENCY_PATTERN = re.compile(
        r"\b("
        r"dependencies|dependency|"
        r"libraries|packages|requirements"
        r")\b",
        re.IGNORECASE
    )

    DEPENDENCY_FILES = {
        "requirements.txt",
        "pyproject.toml",
        "package.json",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "cargo.toml",
        "go.mod",
        "pipfile",
        "environment.yml",
        "environment.yaml",
        "gemfile",
        "composer.json"
    }

    IDENTIFIER_PATTERN = re.compile(
        r"\b[A-Za-z_][A-Za-z0-9_]*"
        r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b"
    )

    FILE_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(?:[\w.-]+/)*"
        r"[\w.-]+\."
        r"(?:py|java|js|ts|jsx|tsx|"
        r"cpp|c|h|hpp|cs|go|rs|rb|php|"
        r"kt|swift|sql|sh|md|rst|txt|"
        r"json|yaml|yml|toml|xml|"
        r"ini|html|css|scss|csv)"
        r"(?![\w.])",
        re.IGNORECASE
    )

    def __init__(
        self,
        weights: dict | None = None
    ):

        self.tokenizer = CodeTokenizer()

        self.weights = dict(DEFAULT_WEIGHTS)

        if weights is not None:

            for name, value in weights.items():

                if name not in self.weights:

                    raise ValueError(
                        f"Unknown reranking weight: {name}"
                    )

                if (
                    not math.isfinite(value)
                    or value < 0
                ):

                    raise ValueError(
                        f"Invalid reranking weight: {name}"
                    )

                self.weights[name] = float(value)

    # --------------------------------------------------
    # Query analysis
    # --------------------------------------------------

    def _extract_filenames(
        self,
        query: str
    ) -> set[str]:

        normalized_query = query.replace("\\", "/")

        return {
            match.group().lower()
            for match in self.FILE_PATTERN.finditer(
                normalized_query
            )
        }

    def _extract_identifiers(
        self,
        query: str
    ) -> set[str]:

        normalized_query = query.replace("\\", "/")

        # Remove filenames so that app.py is not
        # incorrectly interpreted as an API identifier.
        normalized_query = self.FILE_PATTERN.sub(
            " ",
            normalized_query
        )

        identifiers = set()

        for match in self.IDENTIFIER_PATTERN.finditer(
            normalized_query
        ):

            token = match.group()

            is_snake_case = "_" in token

            is_dotted_identifier = "." in token

            is_camel_case = bool(
                re.search(r"[a-z0-9][A-Z]", token)
            )

            is_acronym = (
                token.isupper()
                and len(token) >= 2
            )

            is_function_call = (
                normalized_query[match.end():]
                .lstrip()
                .startswith("(")
            )

            if (
                is_snake_case
                or is_dotted_identifier
                or is_camel_case
                or is_acronym
                or is_function_call
            ):

                identifiers.add(token.lower())

        return identifiers

    def _detect_intent(
        self,
        query: str
    ) -> str:

        if self.DEPENDENCY_PATTERN.search(query):

            return "dependency"

        if self.DOCUMENTATION_PATTERN.search(query):

            return "documentation"

        if self.IMPLEMENTATION_PATTERN.search(query):

            return "implementation"

        return "general"

    def analyze_query(
        self,
        query: str
    ) -> dict:

        if not query or not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        query = query.strip()

        tokens = {
            token
            for token in self.tokenizer.tokenize(query)
            if token not in self.STOP_WORDS
        }

        return {
            "query": query,
            "normalized_query": query.lower(),
            "tokens": tokens,
            "filenames": self._extract_filenames(query),
            "identifiers": self._extract_identifiers(query),
            "intent": self._detect_intent(query)
        }

    # --------------------------------------------------
    # Matching helpers
    # --------------------------------------------------

    @staticmethod
    def _contains_exact_term(
        text: str,
        term: str
    ) -> bool:

        if not term:

            return False

        pattern = (
            r"(?<![A-Za-z0-9_])"
            + re.escape(term)
            + r"(?![A-Za-z0-9_])"
        )

        return bool(
            re.search(
                pattern,
                text,
                re.IGNORECASE
            )
        )

    def _symbol_match(
        self,
        chunk: dict,
        query_info: dict
    ) -> float:

        symbol = (
            chunk.get("symbol") or ""
        ).lower()

        if not symbol:

            return 0.0

        simple_symbol = symbol.split(".")[-1]

        query = query_info["normalized_query"]

        if (
            self._contains_exact_term(query, symbol)
            or self._contains_exact_term(
                query,
                simple_symbol
            )
        ):

            return 1.0

        return 0.0

    def _filename_match(
        self,
        chunk: dict,
        query_info: dict
    ) -> float:

        path = (
            chunk.get("path") or ""
        ).replace("\\", "/").lower()

        filename = PurePosixPath(path).name

        if not filename:

            return 0.0

        for requested_file in query_info["filenames"]:

            if requested_file == path:

                return 1.0

            if (
                "/" in requested_file
                and path.endswith(
                    "/" + requested_file
                )
            ):

                return 1.0

            if (
                "/" not in requested_file
                and requested_file == filename
            ):

                return 1.0

        return 0.0

    def _identifier_match(
        self,
        chunk: dict,
        query_info: dict
    ) -> float:

        identifiers = query_info["identifiers"]

        if not identifiers:

            return 0.0

        content = chunk.get("content") or ""

        matched = sum(
            1
            for identifier in identifiers
            if self._contains_exact_term(
                content,
                identifier
            )
        )

        return matched / len(identifiers)

    # --------------------------------------------------
    # Source preference
    # --------------------------------------------------

    def _is_documentation(
        self,
        chunk: dict
    ) -> bool:

        path = (
            chunk.get("path") or ""
        ).lower()

        filename = PurePosixPath(path).name

        extension = PurePosixPath(path).suffix

        return (
            extension in self.DOCUMENTATION_EXTENSIONS
            or filename.startswith("readme")
        )

    def _is_source_code(
        self,
        chunk: dict
    ) -> bool:

        language = (
            chunk.get("language") or ""
        ).lower()

        return language in self.SOURCE_LANGUAGES

    def _intent_match(
        self,
        chunk: dict,
        query_info: dict
    ) -> float:

        intent = query_info["intent"]

        filename = PurePosixPath(
            chunk.get("path") or ""
        ).name.lower()

        if intent == "dependency":

            if filename in self.DEPENDENCY_FILES:

                return 1.0

            if self._is_documentation(chunk):

                return 0.3

        elif intent == "documentation":

            if self._is_documentation(chunk):

                return 1.0

        elif intent == "implementation":

            if self._is_source_code(chunk):

                return 1.0

        return 0.0

    # --------------------------------------------------
    # Query token coverage
    # --------------------------------------------------

    def _token_coverage(
        self,
        chunk: dict,
        query_info: dict
    ) -> float:

        query_tokens = query_info["tokens"]

        if not query_tokens:

            return 0.0

        chunk_tokens = set(
            self.tokenizer.tokenize_chunk(chunk)
        )

        matched_tokens = (
            query_tokens & chunk_tokens
        )

        return (
            len(matched_tokens)
            / len(query_tokens)
        )

    # --------------------------------------------------
    # Individual chunk scoring
    # --------------------------------------------------

    def score_chunk(
        self,
        chunk: dict,
        query_info: dict
    ) -> dict:

        if "rrf_score" not in chunk:

            raise ValueError(
                "Chunk is missing its RRF score."
            )

        base_score = float(chunk["rrf_score"])

        if (
            not math.isfinite(base_score)
            or base_score < 0
        ):

            raise ValueError(
                "Invalid RRF score."
            )

        signals = {
            "symbol": self._symbol_match(
                chunk,
                query_info
            ),
            "filename": self._filename_match(
                chunk,
                query_info
            ),
            "identifier": self._identifier_match(
                chunk,
                query_info
            ),
            "intent": self._intent_match(
                chunk,
                query_info
            ),
            "coverage": self._token_coverage(
                chunk,
                query_info
            )
        }

        bonuses = {
            name: value * self.weights[name]
            for name, value in signals.items()
        }

        total_bonus = sum(bonuses.values())

        rerank_score = base_score + total_bonus

        return {
            **chunk,
            "rerank_score": rerank_score,
            "rerank_bonus": total_bonus,
            "rerank_signals": signals,
            "rerank_bonuses": bonuses,
            "query_intent": query_info["intent"]
        }

    # --------------------------------------------------
    # Candidate reranking
    # --------------------------------------------------

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = DEFAULT_TOP_K
    ) -> list[dict]:

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):

            raise ValueError(
                "top_k must be a positive integer."
            )

        query_info = self.analyze_query(query)

        if not results:

            return []

        reranked_results = []

        seen_chunk_ids = set()

        for original_rank, chunk in enumerate(
            results,
            start=1
        ):

            chunk_id = chunk.get("chunk_id")

            if not chunk_id:

                raise ValueError(
                    "Chunk is missing its chunk ID."
                )

            if chunk_id in seen_chunk_ids:

                continue

            seen_chunk_ids.add(chunk_id)

            scored_chunk = self.score_chunk(
                chunk,
                query_info
            )

            scored_chunk["original_rank"] = (
                original_rank
            )

            reranked_results.append(scored_chunk)

        reranked_results.sort(
            key=lambda chunk: (
                -chunk["rerank_score"],
                -chunk["rrf_score"],
                chunk["original_rank"]
            )
        )

        final_results = reranked_results[:top_k]

        for rank, chunk in enumerate(
            final_results,
            start=1
        ):

            chunk["rerank_rank"] = rank

        return final_results


# ======================================================
# CODE-AWARE RERANKER SMOKE TEST
# ======================================================

if __name__ == "__main__":

    from copy import deepcopy

    reranker = CodeAwareReranker()

    sample_results = [
        {
            "chunk_id": "chunk-1",
            "path": "README.md",
            "symbol": "",
            "language": "markdown",
            "chunk_type": "text",
            "start_line": 120,
            "end_line": 130,
            "content": (
                "The application generates movie "
                "recommendations using cosine similarity. "
                "Install dependencies using "
                "pip install -r requirements.txt."
            ),
            "rrf_score": 0.032787
        },
        {
            "chunk_id": "chunk-2",
            "path": "app.py",
            "symbol": "get_recommendations",
            "language": "python",
            "chunk_type": "function",
            "start_line": 33,
            "end_line": 45,
            "content": (
                "def get_recommendations(title, n=10):\n"
                "    scores = cosine_similarity(matrix)\n"
                "    return scores"
            ),
            "rrf_score": 0.032002
        },
        {
            "chunk_id": "chunk-3",
            "path": "app.py",
            "symbol": "",
            "language": "python",
            "chunk_type": "module",
            "start_line": 114,
            "end_line": 141,
            "content": (
                "recs = get_recommendations("
                "user_input, n=10)"
            ),
            "rrf_score": 0.031746
        },
        {
            "chunk_id": "chunk-4",
            "path": "requirements.txt",
            "symbol": "",
            "language": "text",
            "chunk_type": "text",
            "start_line": 1,
            "end_line": 6,
            "content": (
                "streamlit\n"
                "pandas\n"
                "numpy\n"
                "scikit-learn\n"
                "matplotlib\n"
                "boto3"
            ),
            "rrf_score": 0.030769
        },
        {
            "chunk_id": "chunk-5",
            "path": "app.py",
            "symbol": "load_data",
            "language": "python",
            "chunk_type": "function",
            "start_line": 11,
            "end_line": 15,
            "content": (
                "def load_data():\n"
                "    df = pd.read_csv("
                "'data/netflix_titles.csv')\n"
                "    return df"
            ),
            "rrf_score": 0.030118
        }
    ]

    original_results = deepcopy(sample_results)

    test_queries = [
        "get_recommendations",
        "requirements.txt",
        "pd.read_csv",
        "How do I install this project?",
        "What libraries are required?",
        "How does get_recommendations work?"
    ]

    print("\nCODE-AWARE RERANKING TEST")
    print("=" * 60)

    for query in test_queries:

        print("\nQuery:", query)

        query_info = reranker.analyze_query(query)

        print("Intent:", query_info["intent"])

        print(
            "Identifiers:",
            sorted(query_info["identifiers"])
        )

        print(
            "Filenames:",
            sorted(query_info["filenames"])
        )

        results = reranker.rerank(
            query=query,
            results=sample_results,
            top_k=3
        )

        for result in results:

            print("\n" + "-" * 60)

            print("Rank:", result["rerank_rank"])

            print(
                "Original rank:",
                result["original_rank"]
            )

            print("File:", result["path"])

            print(
                "Symbol:",
                result["symbol"] or "N/A"
            )

            print(
                f"RRF score: "
                f"{result['rrf_score']:.6f}"
            )

            print(
                f"Rerank bonus: "
                f"{result['rerank_bonus']:.6f}"
            )

            print(
                f"Final score: "
                f"{result['rerank_score']:.6f}"
            )

            print(
                "Signals:",
                result["rerank_signals"]
            )

    print("\nVALIDATION TESTS")
    print("=" * 60)

    symbol_results = reranker.rerank(
        "get_recommendations",
        sample_results
    )

    filename_results = reranker.rerank(
        "requirements.txt",
        sample_results
    )

    api_results = reranker.rerank(
        "pd.read_csv",
        sample_results
    )

    documentation_results = reranker.rerank(
        "How do I install this project?",
        sample_results
    )

    dependency_results = reranker.rerank(
        "What libraries are required?",
        sample_results
    )

    zero_weight_reranker = CodeAwareReranker(
        weights={
            name: 0.0
            for name in DEFAULT_WEIGHTS
        }
    )

    zero_weight_results = (
        zero_weight_reranker.rerank(
            "get_recommendations",
            sample_results
        )
    )

    duplicate_results = reranker.rerank(
        "get_recommendations",
        sample_results + [sample_results[0]],
        top_k=10
    )

    tests = {
        "Exact symbol prioritization": (
            symbol_results[0]["symbol"]
            == "get_recommendations"
        ),
        "Exact filename prioritization": (
            filename_results[0]["path"]
            == "requirements.txt"
        ),
        "API identifier prioritization": (
            api_results[0]["symbol"]
            == "load_data"
        ),
        "Documentation intent": (
            documentation_results[0]["path"]
            == "README.md"
        ),
        "Dependency intent": (
            dependency_results[0]["path"]
            == "requirements.txt"
        ),
        "Original inputs unchanged": (
            sample_results == original_results
        ),
        "Empty result handling": (
            reranker.rerank("test", []) == []
        ),
        "Top-K limit": (
            len(
                reranker.rerank(
                    "test",
                    sample_results,
                    top_k=2
                )
            ) == 2
        ),
        "Zero-weight RRF preservation": (
            [
                chunk["chunk_id"]
                for chunk in zero_weight_results
            ]
            ==
            [
                chunk["chunk_id"]
                for chunk in sample_results
            ]
        ),
        "Duplicate prevention": (
            len(duplicate_results)
            == len(sample_results)
        ),
        "Descending score order": all(
            symbol_results[i]["rerank_score"]
            >= symbol_results[i + 1]["rerank_score"]
            for i in range(len(symbol_results) - 1)
        ),
        "Exact identifier boundary": (
            not reranker._contains_exact_term(
                "get_recommendations_old",
                "get_recommendations"
            )
        )
    }

    for name, passed in tests.items():

        print(f"{name}: {passed}")

    print(
        f"\nTests passed: "
        f"{sum(tests.values())}/{len(tests)}"
    )

    assert all(tests.values()), (
        "One or more reranking tests failed."
    )
