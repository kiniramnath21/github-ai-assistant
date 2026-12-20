
import math
import re


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEFAULT_RRF_K = 1

DEFAULT_WEIGHT_PROFILES = {
    "exact_filename": (0.2, 0.8),
    "exact_identifier": (0.3, 0.7),
    "documentation": (0.4, 0.6),
    "dependency": (0.6, 0.4),
    "implementation": (0.7, 0.3),
    "architecture": (0.8, 0.2),
    "natural_language": (0.8, 0.2),
    "general": (0.6, 0.4),
}


class QueryAnalyzer:

    # --------------------------------------------------
    # Filename detection
    # --------------------------------------------------

    FILE_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(?:[\w.-]+/)*"
        r"[\w.-]+\."
        r"(?:py|java|js|ts|jsx|tsx|"
        r"c|cpp|h|hpp|cs|go|rs|rb|php|"
        r"kt|swift|sql|sh|md|rst|txt|"
        r"json|yaml|yml|toml|xml|ini|"
        r"html|css|scss|csv|gradle|"
        r"ipynb|lock|properties)"
        r"(?![\w.])",
        re.IGNORECASE,
    )

    SPECIAL_FILE_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(?:[\w.-]+/)*"
        r"(?:Dockerfile|Makefile|Jenkinsfile|Gemfile|Pipfile)"
        r"(?![\w.])",
        re.IGNORECASE,
    )

    # --------------------------------------------------
    # Programming identifier detection
    # --------------------------------------------------

    IDENTIFIER_PATTERN = re.compile(
        r"\b[A-Za-z_][A-Za-z0-9_]*"
        r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b"
    )

    FUNCTION_CALL_PATTERN = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*"
        r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
        r"\s*\("
    )

    CAMEL_CASE_PATTERN = re.compile(
        r"[a-z0-9][A-Z]"
    )

    PASCAL_CASE_PATTERN = re.compile(
        r"^[A-Z][a-zA-Z0-9]*[a-z][A-Z]"
    )

    BACKTICK_PATTERN = re.compile(
        r"`([^`\n]+)`"
    )

    # --------------------------------------------------
    # Intent detection patterns
    # --------------------------------------------------

    DOCUMENTATION_PATTERN = re.compile(
        r"\b(?:"
        r"install(?:ation|ing)?|"
        r"set\s*up|setup|"
        r"getting started|"
        r"readme|documentation|"
        r"deploy(?:ment|ing)?|"
        r"prerequisites?|"
        r"usage instructions?|"
        r"run locally|"
        r"how (?:do|can|should) i run|"
        r"how to run|"
        r"build instructions?"
        r")\b",
        re.IGNORECASE,
    )

    DEPENDENCY_PATTERN = re.compile(
        r"\b(?:"
        r"dependenc(?:y|ies)|"
        r"librar(?:y|ies)|"
        r"packages?|"
        r"requirements|"
        r"third.party|"
        r"external modules?|"
        r"frameworks?"
        r")\b",
        re.IGNORECASE,
    )

    ARCHITECTURE_PATTERN = re.compile(
        r"\b(?:"
        r"architecture|"
        r"project structure|"
        r"repository structure|"
        r"folder structure|"
        r"directory structure|"
        r"codebase structure|"
        r"system design|"
        r"data flow|"
        r"control flow|"
        r"entry point|"
        r"components?|"
        r"modules interact"
        r")\b",
        re.IGNORECASE,
    )

    IMPLEMENTATION_PATTERN = re.compile(
        r"\b(?:"
        r"implement(?:ation|ed|s|ing)?|"
        r"functions?|methods?|classes|class|"
        r"algorithms?|logic|"
        r"source code|"
        r"bugs?|errors?|"
        r"preprocess(?:ed|ing|es)?|"
        r"scal(?:e|ed|ing|es)|"
        r"encod(?:e|ed|ing|es)|"
        r"visualiz(?:e|ed|ation|ing|es)|"
        r"visualis(?:e|ed|ation|ing|es)|"
        r"calculat(?:e|ed|ion|ing|es)|"
        r"comput(?:e|ed|ation|ing|es)|"
        r"determin(?:e|ed|ation|ing|es)|"
        r"load(?:ed|ing|s)?|"
        r"process(?:ed|ing|es)?|"
        r"validat(?:e|ed|ion|ing|es)|"
        r"train(?:ed|ing|s)?"
        r")\b",
        re.IGNORECASE,
    )

    NATURAL_LANGUAGE_PATTERN = re.compile(
        r"^\s*(?:"
        r"how|what|why|where|when|which|who|"
        r"explain|describe|tell|show|summarize|"
        r"can|could|does|do|is|are"
        r")\b",
        re.IGNORECASE,
    )

    # Avoid interpreting ordinary acronyms as
    # explicit programming identifiers.

    COMMON_ACRONYMS = {
        "API",
        "REST",
        "HTTP",
        "HTTPS",
        "JSON",
        "XML",
        "SQL",
        "HTML",
        "CSS",
        "PCA",
        "ML",
        "AI",
        "LLM",
        "RAG",
        "CPU",
        "GPU",
        "RAM",
        "AWS",
        "GCP",
        "UI",
        "CLI",
        "SDK",
        "URL",
        "CSV",
        "PDF",
        "TF",
        "IDF",
        "BM25",
        "RRF",
        "SVD",
    }

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    def __init__(
        self,
        weight_profiles=None,
        rrf_k=DEFAULT_RRF_K,
    ):

        if (
            not isinstance(rrf_k, int)
            or isinstance(rrf_k, bool)
            or rrf_k <= 0
        ):
            raise ValueError(
                "rrf_k must be a positive integer."
            )

        self.rrf_k = rrf_k

        self.weight_profiles = dict(
            DEFAULT_WEIGHT_PROFILES
        )

        if weight_profiles is not None:

            unknown_intents = (
                set(weight_profiles)
                - set(DEFAULT_WEIGHT_PROFILES)
            )

            if unknown_intents:
                raise ValueError(
                    f"Unknown intents: {unknown_intents}"
                )

            self.weight_profiles.update(
                weight_profiles
            )

        self._validate_weight_profiles()

    # --------------------------------------------------
    # Validate retrieval weight profiles
    # --------------------------------------------------

    def _validate_weight_profiles(self):

        for intent, weights in self.weight_profiles.items():

            if (
                not isinstance(weights, (tuple, list))
                or len(weights) != 2
            ):
                raise ValueError(
                    f"Invalid weight profile for {intent}."
                )

            semantic_weight, keyword_weight = weights

            if any(
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or weight < 0
                or weight > 1
                for weight in weights
            ):
                raise ValueError(
                    f"Invalid retrieval weights for {intent}."
                )

            if not math.isclose(
                semantic_weight + keyword_weight,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Weights for {intent} must sum to 1."
                )

            self.weight_profiles[intent] = (
                float(semantic_weight),
                float(keyword_weight),
            )

    # --------------------------------------------------
    # Normalize query
    # --------------------------------------------------

    @staticmethod
    def normalize_query(query):

        if not isinstance(query, str):
            raise ValueError(
                "Query must be a string."
            )

        normalized = " ".join(query.split())

        if not normalized:
            raise ValueError(
                "Query cannot be empty."
            )

        return normalized

    # --------------------------------------------------
    # Extract filenames
    # --------------------------------------------------

    def extract_filenames(self, query):

        normalized = query.replace("\\", "/")

        matches = (
            self.FILE_PATTERN.findall(normalized)
            + self.SPECIAL_FILE_PATTERN.findall(normalized)
        )

        return list(dict.fromkeys(matches))

    # --------------------------------------------------
    # Remove filenames before identifier detection
    # --------------------------------------------------

    def _remove_filenames(self, query):

        normalized = query.replace("\\", "/")

        normalized = self.FILE_PATTERN.sub(
            " ",
            normalized,
        )

        normalized = self.SPECIAL_FILE_PATTERN.sub(
            " ",
            normalized,
        )

        return normalized

    # --------------------------------------------------
    # Extract explicit programming identifiers
    # --------------------------------------------------

    def extract_identifiers(self, query):

        cleaned_query = self._remove_filenames(query)

        identifiers = []

        # Explicitly quoted code identifiers.

        for value in self.BACKTICK_PATTERN.findall(
            cleaned_query
        ):

            value = value.strip()

            if self.IDENTIFIER_PATTERN.fullmatch(value):
                identifiers.append(value)

        # Function and method calls.

        for value in self.FUNCTION_CALL_PATTERN.findall(
            cleaned_query
        ):

            identifiers.append(value)

        # Snake case, camel case, Pascal case,
        # dotted identifiers and constants.

        for token in self.IDENTIFIER_PATTERN.findall(
            cleaned_query
        ):

            if token.upper() in self.COMMON_ACRONYMS:
                continue

            is_snake_case = (
                "_" in token
                and any(
                    character.isalpha()
                    for character in token
                )
            )

            is_dotted = "." in token

            is_camel_case = bool(
                self.CAMEL_CASE_PATTERN.search(token)
            )

            is_pascal_case = bool(
                self.PASCAL_CASE_PATTERN.search(token)
            )

            is_constant = (
                token.isupper()
                and len(token) >= 3
                and "_" in token
            )

            if any([
                is_snake_case,
                is_dotted,
                is_camel_case,
                is_pascal_case,
                is_constant,
            ]):

                identifiers.append(token)

        return list(dict.fromkeys(identifiers))

    # --------------------------------------------------
    # Detect query intent
    # --------------------------------------------------

    def detect_intent(
        self,
        query,
        filenames,
        identifiers,
    ):

        # Explicit filenames receive highest priority.

        if filenames:
            return (
                "exact_filename",
                "Explicit filename or file path detected.",
            )

        # Explicit code symbols receive next priority.

        if identifiers:
            return (
                "exact_identifier",
                "Explicit programming identifier detected.",
            )

        if self.DOCUMENTATION_PATTERN.search(query):
            return (
                "documentation",
                "Installation, usage or deployment intent detected.",
            )

        if self.DEPENDENCY_PATTERN.search(query):
            return (
                "dependency",
                "Library or dependency intent detected.",
            )

        if self.ARCHITECTURE_PATTERN.search(query):
            return (
                "architecture",
                "Repository architecture intent detected.",
            )

        if self.IMPLEMENTATION_PATTERN.search(query):
            return (
                "implementation",
                "Code implementation intent detected.",
            )

        if (
            self.NATURAL_LANGUAGE_PATTERN.search(query)
            or query.endswith("?")
            or len(query.split()) >= 5
        ):
            return (
                "natural_language",
                "Natural-language question detected.",
            )

        return (
            "general",
            "No specialized query intent detected.",
        )

    # --------------------------------------------------
    # Main query analysis method
    # --------------------------------------------------

    def analyze(self, query):

        normalized_query = self.normalize_query(query)

        filenames = self.extract_filenames(
            normalized_query
        )

        identifiers = self.extract_identifiers(
            normalized_query
        )

        intent, reason = self.detect_intent(
            query=normalized_query,
            filenames=filenames,
            identifiers=identifiers,
        )

        semantic_weight, keyword_weight = (
            self.weight_profiles[intent]
        )

        return {
            "query": query,
            "normalized_query": normalized_query,
            "intent": intent,
            "reason": reason,
            "filenames": filenames,
            "identifiers": identifiers,
            "semantic_weight": semantic_weight,
            "keyword_weight": keyword_weight,
            "rrf_k": self.rrf_k,
        }

    # --------------------------------------------------
    # Retrieve analyzer configuration
    # --------------------------------------------------

    def get_configuration(self):

        return {
            "rrf_k": self.rrf_k,
            "supported_intents": list(
                self.weight_profiles
            ),
            "weight_profiles": {
                intent: {
                    "semantic_weight": weights[0],
                    "keyword_weight": weights[1],
                }
                for intent, weights
                in self.weight_profiles.items()
            },
        }


# --------------------------------------------------
# Validation tests
# --------------------------------------------------

def run_validation_tests():

    analyzer = QueryAnalyzer()

    test_cases = [
        (
            "How does the application generate movie recommendations?",
            "natural_language",
        ),
        (
            "How is the optimal number of clusters determined?",
            "implementation",
        ),
        (
            "How is PCA used for dimensionality reduction?",
            "natural_language",
        ),
        (
            "What libraries are required for this project?",
            "dependency",
        ),
        (
            "How is the Netflix dataset loaded?",
            "implementation",
        ),
        (
            "get_recommendations",
            "exact_identifier",
        ),
        (
            "apply_pca",
            "exact_identifier",
        ),
        (
            "CountVectorizer",
            "exact_identifier",
        ),
        (
            "pd.read_csv",
            "exact_identifier",
        ),
        (
            "requirements.txt",
            "exact_filename",
        ),
        (
            "How do I install this project?",
            "documentation",
        ),
        (
            "How does get_recommendations work?",
            "exact_identifier",
        ),
        (
            "How is the duration feature preprocessed?",
            "implementation",
        ),
        (
            "How are numerical features scaled?",
            "implementation",
        ),
        (
            "How are categorical features encoded?",
            "implementation",
        ),
        (
            "How are clusters visualized?",
            "implementation",
        ),
        (
            "Explain the project architecture",
            "architecture",
        ),
        (
            "How do the modules interact?",
            "architecture",
        ),
        (
            "Where is src/auth.py?",
            "exact_filename",
        ),
        (
            "Explain validateToken",
            "exact_identifier",
        ),
        (
            "What does UserService do?",
            "exact_identifier",
        ),
        (
            "Explain validate_token()",
            "exact_identifier",
        ),
        (
            "What does `main` do?",
            "exact_identifier",
        ),
        (
            "Dockerfile",
            "exact_filename",
        ),
        (
            r"Explain app\rag\chunker.py",
            "exact_filename",
        ),
        (
            "How do I deploy this application?",
            "documentation",
        ),
        (
            "Which external packages are required?",
            "dependency",
        ),
        (
            "Explain the REST API",
            "natural_language",
        ),
        (
            "clustering",
            "general",
        ),
        (
            "  How   does   authentication work?  ",
            "natural_language",
        ),
    ]

    print("\n" + "=" * 80)
    print("QUERY INTENT CLASSIFICATION TESTS")
    print("=" * 80)

    passed = 0

    for index, (query, expected_intent) in enumerate(
        test_cases,
        start=1,
    ):

        result = analyzer.analyze(query)

        actual_intent = result["intent"]

        weights_valid = math.isclose(
            result["semantic_weight"]
            + result["keyword_weight"],
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        )

        test_passed = (
            actual_intent == expected_intent
            and weights_valid
        )

        passed += int(test_passed)

        print(f"\n[{index:02d}/{len(test_cases)}] {query}")
        print(f"  Expected: {expected_intent}")
        print(f"  Actual:   {actual_intent}")
        print(f"  Filenames: {result['filenames']}")
        print(f"  Identifiers: {result['identifiers']}")

        print(
            "  Weights: "
            f"{result['semantic_weight']:.1f} / "
            f"{result['keyword_weight']:.1f}"
        )

        print(f"  Passed: {test_passed}")

    # Additional validation tests.

    def raises_value_error(function):

        try:
            function()
        except ValueError:
            return True

        return False

    filename_result = analyzer.analyze(
        r"Explain app\rag\chunker.py"
    )

    identifier_result = analyzer.analyze(
        "Compare load_data() and preprocess_duration()"
    )

    custom_analyzer = QueryAnalyzer(
        weight_profiles={
            "general": (0.9, 0.1),
        },
        rrf_k=5,
    )

    custom_result = custom_analyzer.analyze(
        "clustering"
    )

    checks = {
        "Empty query rejected": raises_value_error(
            lambda: analyzer.analyze("")
        ),

        "Whitespace query rejected": raises_value_error(
            lambda: analyzer.analyze("   ")
        ),

        "Non-string query rejected": raises_value_error(
            lambda: analyzer.analyze(None)
        ),

        "Invalid RRF constant rejected": raises_value_error(
            lambda: QueryAnalyzer(rrf_k=0)
        ),

        "Boolean RRF constant rejected": raises_value_error(
            lambda: QueryAnalyzer(rrf_k=True)
        ),

        "Invalid weight sum rejected": raises_value_error(
            lambda: QueryAnalyzer(
                weight_profiles={
                    "general": (0.8, 0.8)
                }
            )
        ),

        "Negative weight rejected": raises_value_error(
            lambda: QueryAnalyzer(
                weight_profiles={
                    "general": (-0.2, 1.2)
                }
            )
        ),

        "Non-finite weight rejected": raises_value_error(
            lambda: QueryAnalyzer(
                weight_profiles={
                    "general": (float("nan"), 0.5)
                }
            )
        ),

        "Unknown intent rejected": raises_value_error(
            lambda: QueryAnalyzer(
                weight_profiles={
                    "unknown": (0.5, 0.5)
                }
            )
        ),

        "Windows path normalized": (
            filename_result["filenames"]
            == ["app/rag/chunker.py"]
        ),

        "Filename not treated as identifier": (
            filename_result["identifiers"] == []
        ),

        "Multiple identifiers extracted": (
            set(identifier_result["identifiers"])
            == {
                "load_data",
                "preprocess_duration",
            }
        ),

        "Custom weights supported": (
            custom_result["semantic_weight"] == 0.9
            and custom_result["keyword_weight"] == 0.1
        ),

        "Custom RRF constant supported": (
            custom_result["rrf_k"] == 5
        ),

        "Default configuration unchanged": (
            analyzer.analyze("clustering")[
                "semantic_weight"
            ] == 0.6
        ),
    }

    print("\n" + "=" * 80)
    print("ADDITIONAL VALIDATION TESTS")
    print("=" * 80)

    for name, result in checks.items():
        print(f"{name}: {result}")

    additional_passed = sum(checks.values())

    total_tests = len(test_cases) + len(checks)

    total_passed = passed + additional_passed

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(
        f"Classification tests: "
        f"{passed}/{len(test_cases)}"
    )

    print(
        f"Additional tests: "
        f"{additional_passed}/{len(checks)}"
    )

    print(
        f"Total tests passed: "
        f"{total_passed}/{total_tests}"
    )

    if total_passed != total_tests:
        raise RuntimeError(
            "Query analyzer validation failed."
        )

    print("\nAll query analyzer tests passed.")


# --------------------------------------------------
# Interactive testing
# --------------------------------------------------

def interactive_demo():

    analyzer = QueryAnalyzer()

    print("\n" + "=" * 80)
    print("INTERACTIVE QUERY ANALYZER")
    print("=" * 80)

    print("Enter a repository-related question.")
    print("Type 'exit' to quit.")

    while True:

        try:
            query = input("\nQuery: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting query analyzer.")
            break

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = analyzer.analyze(query)

        print("\nQUERY ANALYSIS")
        print("-" * 50)

        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":

    run_validation_tests()

    interactive_demo()
