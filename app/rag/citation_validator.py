
import re


class CitationValidator:

    CITATION_PATTERN = re.compile(
        r"\[([Ss]\d+)\]"
    )

    SOURCE_GROUP = (
        r"[Ss]\d+"
        r"(?:\s*[,;]\s*[Ss]\d+)*"
    )

    BRACKET_GROUP_PATTERN = re.compile(
        r"\[\s*("
        + SOURCE_GROUP
        + r")\s*\]"
    )

    PARENTHESIS_GROUP_PATTERN = re.compile(
        r"\(\s*("
        + SOURCE_GROUP
        + r")\s*\)"
    )

    SOURCE_LABEL_PATTERN = re.compile(
        r"\(\s*source\s*:\s*([Ss]\d+)\s*\)",
        flags=re.IGNORECASE,
    )

    @classmethod
    def normalize_citations(cls, answer):

        if not isinstance(answer, str):
            raise ValueError(
                "Answer must be a string."
            )

        def replace_group(match):

            identifiers = re.findall(
                r"[Ss]\d+",
                match.group(1),
            )

            return " ".join(
                f"[{identifier.upper()}]"
                for identifier in identifiers
            )

        answer = cls.SOURCE_LABEL_PATTERN.sub(
            replace_group,
            answer,
        )

        answer = cls.PARENTHESIS_GROUP_PATTERN.sub(
            replace_group,
            answer,
        )

        answer = cls.BRACKET_GROUP_PATTERN.sub(
            replace_group,
            answer,
        )

        return answer

    @classmethod
    def extract_citations(cls, answer):

        normalized = cls.normalize_citations(
            answer
        )

        citations = cls.CITATION_PATTERN.findall(
            normalized
        )

        return list(
            dict.fromkeys(citations)
        )

    @staticmethod
    def is_insufficient_evidence(answer):

        return (
            answer.strip().upper()
            == "INSUFFICIENT_EVIDENCE"
        )

    @classmethod
    def validate(
        cls,
        answer,
        sources,
        require_citations=True,
    ):

        if not isinstance(answer, str):
            raise ValueError(
                "Answer must be a string."
            )

        normalized_answer = (
            cls.normalize_citations(answer)
        )

        source_map = {
            source["source_id"]: source
            for source in sources
        }

        if len(source_map) != len(sources):

            raise ValueError(
                "Duplicate source identifiers."
            )

        available_ids = list(source_map)

        cited_ids = cls.extract_citations(
            normalized_answer
        )

        valid_ids = [
            source_id
            for source_id in cited_ids
            if source_id in source_map
        ]

        invalid_ids = [
            source_id
            for source_id in cited_ids
            if source_id not in source_map
        ]

        unused_ids = [
            source_id
            for source_id in available_ids
            if source_id not in valid_ids
        ]

        insufficient_evidence = (
            cls.is_insufficient_evidence(
                normalized_answer
            )
        )

        missing_citations = (
            require_citations
            and not insufficient_evidence
            and not valid_ids
        )

        valid = (
            bool(normalized_answer.strip())
            and not invalid_ids
            and not missing_citations
        )

        cited_sources = [
            dict(source_map[source_id])
            for source_id in valid_ids
        ]

        return {
            "valid": valid,
            "normalized_answer": normalized_answer,
            "insufficient_evidence": (
                insufficient_evidence
            ),
            "available_source_ids": available_ids,
            "cited_source_ids": cited_ids,
            "valid_citation_ids": valid_ids,
            "invalid_citation_ids": invalid_ids,
            "unused_source_ids": unused_ids,
            "missing_citations": missing_citations,
            "citation_count": len(cited_ids),
            "cited_sources": cited_sources,
        }

    @staticmethod
    def build_feedback(validation):

        messages = []

        if validation["invalid_citation_ids"]:

            invalid = ", ".join(
                validation["invalid_citation_ids"]
            )

            messages.append(
                f"Invalid source identifiers: {invalid}."
            )

        if validation["missing_citations"]:

            messages.append(
                "Your answer has no valid citations."
            )

        available = ", ".join(
            validation["available_source_ids"]
        )

        messages.append(
            f"Available sources: {available or 'None'}."
        )

        messages.append(
            "Cite supporting claims using [S1] format."
        )

        messages.append(
            "If evidence is insufficient, output "
            "exactly INSUFFICIENT_EVIDENCE."
        )

        return "\n".join(messages)


def run_validation_tests():

    validator = CitationValidator()

    sources = [
        {"source_id": "S1"},
        {"source_id": "S2"},
        {"source_id": "S3"},
    ]

    checks = {
        "Standard citation": (
            validator.extract_citations(
                "Uses pandas. [S1]"
            ) == ["S1"]
        ),

        "Parenthesized citation": (
            validator.extract_citations(
                "Uses pandas. (S1)"
            ) == ["S1"]
        ),

        "Grouped bracket citations": (
            validator.extract_citations(
                "Uses pandas. [S1, S2]"
            ) == ["S1", "S2"]
        ),

        "Grouped parenthesized citations": (
            validator.extract_citations(
                "Uses pandas. (S1, S2)"
            ) == ["S1", "S2"]
        ),

        "Lowercase citation": (
            validator.extract_citations(
                "Uses pandas. [s1]"
            ) == ["S1"]
        ),

        "Source label citation": (
            validator.extract_citations(
                "Uses pandas. (Source: S1)"
            ) == ["S1"]
        ),

        "Duplicate citations removed": (
            validator.extract_citations(
                "[S1] [S1] (S1)"
            ) == ["S1"]
        ),

        "Valid citation accepted": (
            validator.validate(
                "Uses pandas. [S1]",
                sources,
            )["valid"]
        ),

        "Invalid citation rejected": (
            not validator.validate(
                "Uses pandas. [S9]",
                sources,
            )["valid"]
        ),

        "Missing citations rejected": (
            not validator.validate(
                "Uses pandas.",
                sources,
            )["valid"]
        ),

        "Insufficient evidence accepted": (
            validator.validate(
                "INSUFFICIENT_EVIDENCE",
                sources,
            )["valid"]
        ),

        "Insufficient evidence detected": (
            validator.validate(
                "INSUFFICIENT_EVIDENCE",
                sources,
            )["insufficient_evidence"]
        ),

        "Empty answer rejected": (
            not validator.validate(
                "",
                sources,
            )["valid"]
        ),

        "Unrelated parentheses preserved": (
            validator.normalize_citations(
                "Call load_data() with (x, y)."
            ) == "Call load_data() with (x, y)."
        ),

        "Unsupported answer without sources rejected": (
            not validator.validate(
                "JWT authentication is implemented.",
                [],
            )["valid"]
        ),
    }

    print("=" * 70)
    print("CITATION VALIDATOR TESTS")
    print("=" * 70)

    for name, passed in checks.items():

        print(f"{name}: {passed}")

    print(
        f"\nTests passed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Citation validation tests failed."
        )


if __name__ == "__main__":

    run_validation_tests()
