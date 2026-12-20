
import math
import re

from pathlib import PurePosixPath

from app.rag.tokenizer import CodeTokenizer
from app.rag.query_analyzer import QueryAnalyzer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEFAULT_TOP_K = 5

DEFAULT_WEIGHTS = {
    "fusion": 1.00,
    "symbol": 0.30,
    "filename": 0.30,
    "identifier": 0.15,
    "morphological_symbol": 0.20,
    "documentation": 0.25,
    "dependency": 0.15,
    "semantic": 0.10,
    "coverage": 0.10,
}


class EnhancedCodeAwareReranker:

    DOCUMENTATION_EXTENSIONS = {
        ".md",
        ".rst",
        ".adoc",
    }

    DEPENDENCY_FILES = {
        "requirements.txt",
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "package.json",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "cargo.toml",
        "go.mod",
        "pipfile",
        "gemfile",
        "composer.json",
        "environment.yml",
        "environment.yaml",
    }

    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was",
        "were", "be", "been", "being",
        "how", "what", "which", "where",
        "when", "why", "who",
        "do", "does", "did", "can", "could",
        "should", "would", "will",
        "i", "we", "you", "it", "they",
        "this", "that", "these", "those",
        "of", "to", "for", "from", "in",
        "on", "at", "by", "with", "as",
        "and", "or", "but", "about",
        "into", "through", "using", "used",
        "use", "explain", "describe", "tell",
        "show", "please", "me", "my",
        "project", "application", "repository",
        "codebase", "work", "works",
    }

    # General programming-related word families.
    # These are not tied to a specific repository.

    WORD_FAMILIES = {
        "install": {
            "install", "installs", "installed",
            "installing", "installation",
            "installations",
        },
        "recommend": {
            "recommend", "recommends",
            "recommended", "recommending",
            "recommendation", "recommendations",
            "recommender", "recommenders",
        },
        "preprocess": {
            "preprocess", "preprocesses",
            "preprocessed", "preprocessing",
        },
        "visualize": {
            "visualize", "visualizes",
            "visualized", "visualizing",
            "visualization", "visualizations",
            "visualise", "visualises",
            "visualised", "visualising",
            "visualisation", "visualisations",
        },
        "scale": {
            "scale", "scales", "scaled",
            "scaling", "scaler", "scalers",
        },
        "encode": {
            "encode", "encodes", "encoded",
            "encoding", "encoder", "encoders",
        },
        "decode": {
            "decode", "decodes", "decoded",
            "decoding", "decoder", "decoders",
        },
        "reduce": {
            "reduce", "reduces", "reduced",
            "reducing", "reduction", "reductions",
        },
        "generate": {
            "generate", "generates", "generated",
            "generating", "generation", "generator",
        },
        "calculate": {
            "calculate", "calculates", "calculated",
            "calculating", "calculation",
            "calculations",
        },
        "validate": {
            "validate", "validates", "validated",
            "validating", "validation", "validator",
        },
        "authenticate": {
            "authenticate", "authenticates",
            "authenticated", "authenticating",
            "authentication", "authenticator",
        },
        "authorize": {
            "authorize", "authorizes", "authorized",
            "authorizing", "authorization",
            "authorise", "authorisation",
        },
        "configure": {
            "configure", "configures", "configured",
            "configuring", "configuration",
            "configurations",
        },
        "deploy": {
            "deploy", "deploys", "deployed",
            "deploying", "deployment", "deployments",
        },
        "load": {
            "load", "loads", "loaded",
            "loading", "loader", "loaders",
        },
        "cluster": {
            "cluster", "clusters", "clustered",
            "clustering",
        },
        "depend": {
            "dependency", "dependencies",
            "dependent", "depend",
        },
        "library": {
            "library", "libraries",
        },
        "require": {
            "require", "requires", "required",
            "requiring", "requirement", "requirements",
        },
        "test": {
            "test", "tests", "tested", "testing",
        },
        "train": {
            "train", "trains", "trained", "training",
        },
        "predict": {
            "predict", "predicts", "predicted",
            "predicting", "prediction", "predictions",
            "predictor",
        },
        "optimize": {
            "optimize", "optimizes", "optimized",
            "optimizing", "optimization",
            "optimise", "optimisation",
        },
    }

    HEADING_PATTERN = re.compile(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*$",
        re.MULTILINE,
    )

    INSTRUCTION_PATTERN = re.compile(
        r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?"
        r"(?:[$>]\s*)?"
        r"(?:"
        r"git\s+clone|"
        r"pip3?\s+install|"
        r"python(?:3)?\s+-m\s+(?:pip|venv)|"
        r"uv\s+(?:sync|pip\s+install)|"
        r"poetry\s+install|"
        r"npm\s+(?:install|ci|run|start)|"
        r"yarn\s+(?:install|start)|"
        r"pnpm\s+(?:install|run)|"
        r"docker\s+(?:run|build|compose)|"
        r"docker-compose\s+up|"
        r"streamlit\s+run|"
        r"uvicorn\s+|"
        r"mvn\s+(?:install|package)|"
        r"gradle\s+build|"
        r"cargo\s+(?:build|run)|"
        r"go\s+(?:build|run)|"
        r"make(?:\s|$)"
        r")",
        re.IGNORECASE | re.MULTILINE,
    )

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    def __init__(self, weights=None):

        self.weights = dict(DEFAULT_WEIGHTS)

        if weights is not None:

            unknown = set(weights) - set(DEFAULT_WEIGHTS)

            if unknown:
                raise ValueError(
                    f"Unknown reranker weights: {unknown}"
                )

            self.weights.update(weights)

        for name, weight in self.weights.items():

            if (
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    f"Invalid weight for {name}: {weight}"
                )

        if not any(self.weights.values()):
            raise ValueError(
                "At least one weight must be positive."
            )

        self.tokenizer = CodeTokenizer()
        self.query_analyzer = QueryAnalyzer()

        self.normalization_map = {}

        for canonical, variants in self.WORD_FAMILIES.items():

            self.normalization_map[canonical] = canonical

            for variant in variants:
                self.normalization_map[variant] = canonical

    # --------------------------------------------------
    # Normalize individual tokens
    # --------------------------------------------------

    def normalize_token(self, token):

        token = token.casefold()

        if token in self.normalization_map:
            return self.normalization_map[token]

        # Conservative plural normalization.

        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"

        if (
            len(token) > 4
            and token.endswith("s")
            and not token.endswith(
                ("ss", "us", "is")
            )
        ):
            return token[:-1]

        return token

    # --------------------------------------------------
    # Extract normalized meaningful tokens
    # --------------------------------------------------

    def normalized_tokens(self, text):

        tokens = self.tokenizer.tokenize(text)

        normalized = set()

        for token in tokens:

            token = token.casefold()

            if token in self.STOP_WORDS:
                continue

            token = self.normalize_token(token)

            if (
                len(token) >= 2
                and token not in self.STOP_WORDS
            ):
                normalized.add(token)

        return normalized

    # --------------------------------------------------
    # Analyze user query
    # --------------------------------------------------

    def analyze_query(self, query):

        analysis = self.query_analyzer.analyze(query)

        analysis["normalized_tokens"] = (
            self.normalized_tokens(
                analysis["normalized_query"]
            )
        )

        return analysis

    # --------------------------------------------------
    # Exact term matching
    # --------------------------------------------------

    @staticmethod
    def contains_exact_term(text, term):

        if not term:
            return False

        pattern = (
            r"(?<![A-Za-z0-9_])"
            + re.escape(term)
            + r"(?![A-Za-z0-9_])"
        )

        return bool(
            re.search(pattern, text)
        )

    # --------------------------------------------------
    # Normalize RRF score
    # --------------------------------------------------

    @staticmethod
    def normalize_rrf_score(
        score,
        rrf_k,
        semantic_weight,
        keyword_weight,
    ):

        if (
            not isinstance(rrf_k, int)
            or isinstance(rrf_k, bool)
            or rrf_k <= 0
        ):
            raise ValueError(
                "rrf_k must be a positive integer."
            )

        for weight in (
            semantic_weight,
            keyword_weight,
        ):

            if (
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "Invalid retrieval weight."
                )

        total_weight = (
            semantic_weight + keyword_weight
        )

        if total_weight <= 0:
            raise ValueError(
                "Retrieval weights must have a positive sum."
            )

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or score < 0
        ):
            raise ValueError(
                "Invalid RRF score."
            )

        maximum_score = (
            total_weight / (rrf_k + 1)
        )

        normalized = score / maximum_score

        if normalized > 1.0 + 1e-9:
            raise ValueError(
                "RRF score exceeds its theoretical maximum. "
                "Check the supplied fusion configuration."
            )

        return min(1.0, normalized)

    # --------------------------------------------------
    # Exact symbol relevance
    # --------------------------------------------------

    def symbol_match(self, chunk, query_info):

        symbol = chunk.get("symbol")

        if not symbol:
            return 0.0

        short_symbol = symbol.split(".")[-1]

        query = query_info["normalized_query"]

        if (
            self.contains_exact_term(query, symbol)
            or self.contains_exact_term(
                query, short_symbol
            )
        ):
            return 1.0

        return 0.0

    # --------------------------------------------------
    # Filename relevance
    # --------------------------------------------------

    @staticmethod
    def filename_match(chunk, query_info):

        path = chunk["path"].replace("\\", "/")

        basename = PurePosixPath(path).name

        for filename in query_info["filenames"]:

            filename = filename.replace("\\", "/")

            if (
                path == filename
                or path.endswith("/" + filename)
                or (
                    "/" not in filename
                    and basename == filename
                )
            ):
                return 1.0

        return 0.0

    # --------------------------------------------------
    # Explicit identifier relevance
    # --------------------------------------------------

    def identifier_match(self, chunk, query_info):

        identifiers = query_info["identifiers"]

        if not identifiers:
            return 0.0

        content = chunk.get("content", "")

        symbol = chunk.get("symbol") or ""

        searchable_text = symbol + "\n" + content

        matched = sum(
            self.contains_exact_term(
                searchable_text,
                identifier,
            )
            for identifier in identifiers
        )

        return matched / len(identifiers)

    # --------------------------------------------------
    # Morphological symbol relevance
    # --------------------------------------------------

    def morphological_symbol_match(
        self,
        chunk,
        query_info,
    ):

        symbol = chunk.get("symbol")

        if not symbol:
            return 0.0

        if query_info["intent"] in {
            "documentation",
            "dependency",
            "exact_filename",
        }:
            return 0.0

        # Avoid rewarding the same exact symbol twice.

        if self.symbol_match(chunk, query_info):
            return 0.0

        query_tokens = query_info[
            "normalized_tokens"
        ]

        symbol_tokens = self.normalized_tokens(
            symbol
        )

        if not query_tokens or not symbol_tokens:
            return 0.0

        matched = query_tokens & symbol_tokens

        if not matched:
            return 0.0

        precision = len(matched) / len(symbol_tokens)

        recall = len(matched) / len(query_tokens)

        return (
            2 * precision * recall
            / (precision + recall)
        )

    # --------------------------------------------------
    # Detect documentation files
    # --------------------------------------------------

    def is_documentation(self, chunk):

        path = PurePosixPath(chunk["path"])

        return (
            path.suffix.casefold()
            in self.DOCUMENTATION_EXTENSIONS
            or path.name.casefold().startswith(
                "readme"
            )
        )

    # --------------------------------------------------
    # Documentation relevance
    # --------------------------------------------------

    def documentation_match(
        self,
        chunk,
        query_info,
    ):

        if query_info["intent"] != "documentation":
            return 0.0

        if not self.is_documentation(chunk):
            return 0.0

        content = chunk.get("content", "")

        query_tokens = query_info[
            "normalized_tokens"
        ]

        headings = self.HEADING_PATTERN.findall(
            content
        )

        heading_score = 0.0

        if query_tokens:

            for heading in headings:

                heading_tokens = (
                    self.normalized_tokens(heading)
                )

                overlap = (
                    query_tokens & heading_tokens
                )

                score = (
                    len(overlap) / len(query_tokens)
                )

                heading_score = max(
                    heading_score,
                    score,
                )

        content_tokens = self.normalized_tokens(
            content
        )

        content_score = (
            len(query_tokens & content_tokens)
            / len(query_tokens)
            if query_tokens
            else 0.0
        )

        instruction_matches = (
            self.INSTRUCTION_PATTERN.findall(
                content
            )
        )

        instruction_score = min(
            len(instruction_matches) / 3,
            1.0,
        )

        # Commands are supporting evidence only.
        # Require some query-related textual evidence.

        if content_score == 0 and heading_score == 0:
            instruction_score = 0.0

        return (
            0.50 * heading_score
            + 0.30 * content_score
            + 0.20 * instruction_score
        )

    # --------------------------------------------------
    # Dependency relevance
    # --------------------------------------------------

    def dependency_match(
        self,
        chunk,
        query_info,
    ):

        if query_info["intent"] != "dependency":
            return 0.0

        filename = PurePosixPath(
            chunk["path"]
        ).name.casefold()

        if filename in self.DEPENDENCY_FILES:
            return 1.0

        return 0.0

    # --------------------------------------------------
    # Preserve semantic retrieval evidence
    # --------------------------------------------------

    @staticmethod
    def semantic_evidence(chunk):

        rank = chunk.get("semantic_rank")

        if rank is None:
            return 0.0

        if (
            not isinstance(rank, int)
            or isinstance(rank, bool)
            or rank <= 0
        ):
            raise ValueError(
                "Invalid semantic rank."
            )

        return 1.0 / rank

    # --------------------------------------------------
    # Normalized token coverage
    # --------------------------------------------------

    def token_coverage(
        self,
        chunk,
        query_info,
    ):

        query_tokens = query_info[
            "normalized_tokens"
        ]

        if not query_tokens:
            return 0.0

        searchable_text = "\n".join([
            chunk.get("path", ""),
            chunk.get("symbol") or "",
            chunk.get("content", ""),
        ])

        chunk_tokens = self.normalized_tokens(
            searchable_text
        )

        return (
            len(query_tokens & chunk_tokens)
            / len(query_tokens)
        )

    # --------------------------------------------------
    # Calculate all relevance signals
    # --------------------------------------------------

    def calculate_signals(
        self,
        chunk,
        query_info,
        rrf_k,
        semantic_weight,
        keyword_weight,
    ):

        if "rrf_score" not in chunk:
            raise ValueError(
                "Candidate is missing rrf_score."
            )

        return {
            "fusion": self.normalize_rrf_score(
                score=chunk["rrf_score"],
                rrf_k=rrf_k,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
            ),
            "symbol": self.symbol_match(
                chunk, query_info
            ),
            "filename": self.filename_match(
                chunk, query_info
            ),
            "identifier": self.identifier_match(
                chunk, query_info
            ),
            "morphological_symbol": (
                self.morphological_symbol_match(
                    chunk, query_info
                )
            ),
            "documentation": (
                self.documentation_match(
                    chunk, query_info
                )
            ),
            "dependency": self.dependency_match(
                chunk, query_info
            ),
            "semantic": self.semantic_evidence(
                chunk
            ),
            "coverage": self.token_coverage(
                chunk, query_info
            ),
        }

    # --------------------------------------------------
    # Score a candidate
    # --------------------------------------------------

    def score_chunk(
        self,
        chunk,
        query_info,
        rrf_k=1,
        semantic_weight=0.6,
        keyword_weight=0.4,
    ):

        signals = self.calculate_signals(
            chunk=chunk,
            query_info=query_info,
            rrf_k=rrf_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        contributions = {
            name: value * self.weights[name]
            for name, value in signals.items()
        }

        rerank_score = sum(
            contributions.values()
        )

        rerank_bonus = sum(
            value
            for name, value in contributions.items()
            if name != "fusion"
        )

        return {
            **chunk,
            "normalized_rrf_score": signals["fusion"],
            "rerank_score": rerank_score,
            "rerank_bonus": rerank_bonus,
            "rerank_signals": signals,
            "rerank_bonuses": {
                name: value
                for name, value in contributions.items()
                if name != "fusion"
            },
            "rerank_contributions": contributions,
            "query_intent": query_info["intent"],
        }

    # --------------------------------------------------
    # Rerank the complete candidate pool
    # --------------------------------------------------

    def rerank(
        self,
        query,
        results,
        top_k=DEFAULT_TOP_K,
        rrf_k=1,
        semantic_weight=0.6,
        keyword_weight=0.4,
    ):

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

        scored_results = []

        seen_ids = set()

        for rank, chunk in enumerate(
            results,
            start=1,
        ):

            chunk_id = chunk["chunk_id"]

            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            scored_chunk = self.score_chunk(
                chunk=chunk,
                query_info=query_info,
                rrf_k=rrf_k,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
            )

            scored_chunk["original_rank"] = rank

            scored_results.append(scored_chunk)

        scored_results.sort(
            key=lambda chunk: (
                -chunk["rerank_score"],
                -chunk["normalized_rrf_score"],
                chunk["original_rank"],
            )
        )

        final_results = scored_results[:top_k]

        for rank, chunk in enumerate(
            final_results,
            start=1,
        ):
            chunk["rerank_rank"] = rank

        return final_results

    # --------------------------------------------------
    # Retrieve configuration
    # --------------------------------------------------

    def get_configuration(self):

        return {
            "weights": dict(self.weights),
            "normalization": "theoretical_rrf_maximum",
            "word_family_count": len(
                self.WORD_FAMILIES
            ),
            "normalized_variant_count": len(
                self.normalization_map
            ),
        }


# --------------------------------------------------
# Synthetic candidate helper
# --------------------------------------------------

def make_candidate(
    chunk_id,
    path,
    content,
    symbol=None,
    semantic_rank=None,
    keyword_rank=None,
    rrf_k=1,
    semantic_weight=0.6,
    keyword_weight=0.4,
):

    score = 0.0

    if semantic_rank is not None:
        score += (
            semantic_weight
            / (rrf_k + semantic_rank)
        )

    if keyword_rank is not None:
        score += (
            keyword_weight
            / (rrf_k + keyword_rank)
        )

    return {
        "chunk_id": chunk_id,
        "repository": "example/demo",
        "branch": "main",
        "path": path,
        "symbol": symbol,
        "content": content,
        "language": (
            "python"
            if path.endswith(".py")
            else "text"
        ),
        "chunk_type": (
            "function" if symbol else "text"
        ),
        "start_line": 1,
        "end_line": len(content.splitlines()),
        "semantic_rank": semantic_rank,
        "keyword_rank": keyword_rank,
        "rrf_score": score,
        "score": score,
    }


# --------------------------------------------------
# Validation tests
# --------------------------------------------------

def run_validation_tests():

    import copy

    reranker = EnhancedCodeAwareReranker()

    checks = {}

    # 1. Maximum RRF score normalization.

    checks["Maximum RRF normalizes to one"] = (
        math.isclose(
            reranker.normalize_rrf_score(
                score=0.5,
                rrf_k=1,
                semantic_weight=0.6,
                keyword_weight=0.4,
            ),
            1.0,
        )
    )

    # 2. Original RRF configuration normalization.

    checks["Original RRF configuration supported"] = (
        math.isclose(
            reranker.normalize_rrf_score(
                score=2 / 61,
                rrf_k=60,
                semantic_weight=1.0,
                keyword_weight=1.0,
            ),
            1.0,
        )
    )

    # 3. Normalization preserves ordering.

    low = reranker.normalize_rrf_score(
        0.1, 1, 0.6, 0.4
    )

    high = reranker.normalize_rrf_score(
        0.3, 1, 0.6, 0.4
    )

    checks["Normalization preserves ordering"] = (
        high > low
    )

    # 4. Word-family normalization.

    checks["Installation word family"] = (
        reranker.normalize_token("installation")
        == reranker.normalize_token("install")
    )

    checks["Recommendation word family"] = (
        reranker.normalize_token("recommendations")
        == reranker.normalize_token("recommend")
    )

    checks["Preprocessing word family"] = (
        reranker.normalize_token("preprocessed")
        == reranker.normalize_token("preprocess")
    )

    checks["Visualization word family"] = (
        reranker.normalize_token("visualized")
        == reranker.normalize_token("visualization")
    )

    # 5. Exact symbol and identifier matching.

    symbol_candidate = make_candidate(
        chunk_id="symbol-1",
        path="app/auth.py",
        symbol="validate_token",
        content=(
            "def validate_token(token):\n"
            "    return bool(token)"
        ),
        semantic_rank=2,
        keyword_rank=1,
    )

    symbol_query = reranker.analyze_query(
        "Explain validate_token()"
    )

    checks["Exact symbol detected"] = (
        reranker.symbol_match(
            symbol_candidate,
            symbol_query,
        ) == 1.0
    )

    checks["Exact identifier detected"] = (
        reranker.identifier_match(
            symbol_candidate,
            symbol_query,
        ) == 1.0
    )

    checks["Exact symbol not morphologically double counted"] = (
        reranker.morphological_symbol_match(
            symbol_candidate,
            symbol_query,
        ) == 0.0
    )

    # 6. Exact matching respects boundaries.

    checks["Identifier boundaries respected"] = (
        not reranker.contains_exact_term(
            "validate_token_extra",
            "validate_token",
        )
    )

    # 7. Filename relevance.

    filename_query = reranker.analyze_query(
        "Explain app/auth.py"
    )

    checks["Filename match detected"] = (
        reranker.filename_match(
            symbol_candidate,
            filename_query,
        ) == 1.0
    )

    # 8. Morphological symbol relevance.

    morphology_candidate = make_candidate(
        chunk_id="morph-1",
        path="engine.py",
        symbol="generate_recommendations",
        content=(
            "def generate_recommendations(items):\n"
            "    return items"
        ),
        semantic_rank=3,
        keyword_rank=4,
    )

    morphology_query = reranker.analyze_query(
        "How does the system recommend items?"
    )

    checks["Morphological symbol match detected"] = (
        reranker.morphological_symbol_match(
            morphology_candidate,
            morphology_query,
        ) > 0
    )

    # 9. Documentation relevance.

    install_candidate = make_candidate(
        chunk_id="docs-1",
        path="README.md",
        content=(
            "## Installation\n"
            "Follow these steps:\n"
            "git clone https://github.com/example/demo\n"
            "python -m venv venv\n"
            "pip install -r requirements.txt\n"
        ),
        semantic_rank=4,
        keyword_rank=3,
    )

    unrelated_document = make_candidate(
        chunk_id="docs-2",
        path="README.md",
        content=(
            "## Contributors\n"
            "Thanks to everyone who contributed."
        ),
        semantic_rank=3,
        keyword_rank=4,
    )

    documentation_query = reranker.analyze_query(
        "How do I install this project?"
    )

    checks["Installation section preferred"] = (
        reranker.documentation_match(
            install_candidate,
            documentation_query,
        )
        >
        reranker.documentation_match(
            unrelated_document,
            documentation_query,
        )
    )

    checks["Unrelated documentation gets no bonus"] = (
        reranker.documentation_match(
            unrelated_document,
            documentation_query,
        ) == 0.0
    )

    # 10. Dependency relevance.

    dependency_candidate = make_candidate(
        chunk_id="deps-1",
        path="requirements.txt",
        content="requests\nnumpy\npytest",
        semantic_rank=1,
    )

    dependency_query = reranker.analyze_query(
        "Which libraries are required?"
    )

    checks["Dependency manifest detected"] = (
        reranker.dependency_match(
            dependency_candidate,
            dependency_query,
        ) == 1.0
    )

    # 11. Semantic evidence.

    checks["Semantic rank evidence valid"] = (
        reranker.semantic_evidence(
            {"semantic_rank": 1}
        ) == 1.0
        and reranker.semantic_evidence(
            {"semantic_rank": 4}
        ) == 0.25
        and reranker.semantic_evidence(
            {"semantic_rank": None}
        ) == 0.0
    )

    # 12. Complete reranking.

    candidates = [
        unrelated_document,
        install_candidate,
        symbol_candidate,
    ]

    original_candidates = copy.deepcopy(
        candidates
    )

    ranked = reranker.rerank(
        query="How do I install this project?",
        results=candidates,
        top_k=3,
    )

    checks["Input candidates unchanged"] = (
        candidates == original_candidates
    )

    checks["Valid descending rerank scores"] = all(
        ranked[index]["rerank_score"]
        >= ranked[index + 1]["rerank_score"]
        for index in range(len(ranked) - 1)
    )

    checks["All signals bounded"] = all(
        0.0 <= signal <= 1.0
        for chunk in ranked
        for signal in chunk[
            "rerank_signals"
        ].values()
    )

    checks["RRF scores preserved"] = all(
        chunk["rrf_score"]
        == next(
            original["rrf_score"]
            for original in candidates
            if original["chunk_id"]
            == chunk["chunk_id"]
        )
        for chunk in ranked
    )

    checks["Top-k respected"] = (
        len(
            reranker.rerank(
                query="Installation",
                results=candidates,
                top_k=2,
            )
        ) == 2
    )

    checks["Duplicate candidates removed"] = (
        len(
            reranker.rerank(
                query="Installation",
                results=[
                    install_candidate,
                    install_candidate,
                ],
            )
        ) == 1
    )

    checks["Empty candidate pool supported"] = (
        reranker.rerank(
            query="Installation",
            results=[],
        ) == []
    )

    # 13. Fusion-only ablation.

    fusion_only_weights = {
        name: 0.0
        for name in DEFAULT_WEIGHTS
    }

    fusion_only_weights["fusion"] = 1.0

    fusion_only = EnhancedCodeAwareReranker(
        weights=fusion_only_weights
    )

    fusion_ranked = fusion_only.rerank(
        query="Installation",
        results=candidates,
        top_k=3,
    )

    expected_order = sorted(
        candidates,
        key=lambda chunk: -chunk["rrf_score"],
    )

    checks["Fusion-only preserves RRF ordering"] = (
        [
            chunk["chunk_id"]
            for chunk in fusion_ranked
        ]
        ==
        [
            chunk["chunk_id"]
            for chunk in expected_order
        ]
    )

    # 14. Invalid input handling.

    def raises_value_error(function):

        try:
            function()
        except ValueError:
            return True

        return False

    checks["Invalid RRF score rejected"] = (
        raises_value_error(
            lambda: reranker.normalize_rrf_score(
                0.8, 1, 0.6, 0.4
            )
        )
    )

    checks["Negative weight rejected"] = (
        raises_value_error(
            lambda: EnhancedCodeAwareReranker(
                weights={"symbol": -0.1}
            )
        )
    )

    checks["Unknown weight rejected"] = (
        raises_value_error(
            lambda: EnhancedCodeAwareReranker(
                weights={"unknown": 0.5}
            )
        )
    )

    checks["Invalid top-k rejected"] = (
        raises_value_error(
            lambda: reranker.rerank(
                query="Installation",
                results=candidates,
                top_k=0,
            )
        )
    )

    checks["Empty query rejected"] = (
        raises_value_error(
            lambda: reranker.rerank(
                query="",
                results=candidates,
            )
        )
    )

    print("\n" + "=" * 80)
    print("ENHANCED RERANKER VALIDATION")
    print("=" * 80)

    for name, passed in checks.items():
        print(f"{name}: {passed}")

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(
        f"Tests passed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Enhanced reranker validation failed."
        )

    print("\nAll enhanced reranker tests passed.")


# --------------------------------------------------
# Synthetic demonstration
# --------------------------------------------------

def run_demo():

    reranker = EnhancedCodeAwareReranker()

    candidates = [
        make_candidate(
            chunk_id="general-docs",
            path="README.md",
            content=(
                "## Project Overview\n"
                "This project provides a modular "
                "application for processing data."
            ),
            semantic_rank=1,
            keyword_rank=2,
        ),
        make_candidate(
            chunk_id="installation",
            path="README.md",
            content=(
                "## Installation (Run Locally)\n"
                "git clone https://github.com/example/demo\n"
                "python -m venv venv\n"
                "pip install -r requirements.txt\n"
                "streamlit run app.py\n"
            ),
            semantic_rank=3,
            keyword_rank=1,
        ),
        make_candidate(
            chunk_id="contributors",
            path="README.md",
            content=(
                "## Contributors\n"
                "Thank you to all contributors."
            ),
            semantic_rank=2,
            keyword_rank=3,
        ),
    ]

    candidates.sort(
        key=lambda chunk: -chunk["rrf_score"]
    )

    query = "How do I install this project?"

    print("\n" + "=" * 80)
    print("SYNTHETIC RERANKING DEMONSTRATION")
    print("=" * 80)

    print(f"\nQuery: {query}")

    print("\nCONFIGURATION")

    for name, value in (
        reranker.get_configuration().items()
    ):
        print(f"{name}: {value}")

    print("\nBEFORE RERANKING")
    print("-" * 60)

    for rank, chunk in enumerate(
        candidates,
        start=1,
    ):

        print(
            f"{rank}. {chunk['chunk_id']}"
            f" | RRF: {chunk['rrf_score']:.6f}"
        )

    results = reranker.rerank(
        query=query,
        results=candidates,
        top_k=3,
        rrf_k=1,
        semantic_weight=0.6,
        keyword_weight=0.4,
    )

    print("\nAFTER RERANKING")
    print("-" * 60)

    for chunk in results:

        print(
            f"\nRank {chunk['rerank_rank']}: "
            f"{chunk['chunk_id']}"
        )

        print(
            f"  Original rank: "
            f"{chunk['original_rank']}"
        )

        print(
            f"  Raw RRF: "
            f"{chunk['rrf_score']:.6f}"
        )

        print(
            f"  Normalized RRF: "
            f"{chunk['normalized_rrf_score']:.6f}"
        )

        print(
            f"  Rerank bonus: "
            f"{chunk['rerank_bonus']:.6f}"
        )

        print(
            f"  Final score: "
            f"{chunk['rerank_score']:.6f}"
        )

        print("  Relevance signals:")

        for name, value in (
            chunk["rerank_signals"].items()
        ):

            contribution = chunk[
                "rerank_contributions"
            ][name]

            print(
                f"    {name:<24}"
                f" signal={value:.4f}"
                f" contribution={contribution:.4f}"
            )

    print("\nDemonstration completed.")


if __name__ == "__main__":

    run_validation_tests()

    run_demo()
