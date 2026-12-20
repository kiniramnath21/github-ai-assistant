
import json

from urllib.parse import quote


DEFAULT_MAX_CONTEXT_CHARS = 8000
DEFAULT_MAX_SOURCES = 5


class ContextBuilder:

    def __init__(
        self,
        max_context_chars=DEFAULT_MAX_CONTEXT_CHARS,
        max_sources=DEFAULT_MAX_SOURCES,
    ):

        if (
            type(max_context_chars) is not int
            or max_context_chars <= 0
        ):
            raise ValueError(
                "max_context_chars must be a positive integer."
            )

        if (
            type(max_sources) is not int
            or max_sources <= 0
        ):
            raise ValueError(
                "max_sources must be a positive integer."
            )

        self.max_context_chars = max_context_chars
        self.max_sources = max_sources

    @staticmethod
    def build_source_url(chunk):

        repository = chunk["repository"]
        branch = quote(chunk["branch"], safe="")
        path = quote(chunk["path"], safe="/")

        start_line = chunk["start_line"]
        end_line = chunk["end_line"]

        return (
            f"https://github.com/{repository}"
            f"/blob/{branch}/{path}"
            f"#L{start_line}-L{end_line}"
        )

    @staticmethod
    def validate_chunk(chunk):

        required_fields = (
            "chunk_id",
            "repository",
            "branch",
            "path",
            "start_line",
            "end_line",
            "content",
        )

        missing = [
            field
            for field in required_fields
            if field not in chunk
        ]

        if missing:
            raise ValueError(
                f"Chunk missing fields: {missing}"
            )

        if not isinstance(chunk["content"], str):
            raise ValueError(
                "Chunk content must be a string."
            )

        start = chunk["start_line"]
        end = chunk["end_line"]

        if (
            type(start) is not int
            or type(end) is not int
            or start < 1
            or end < start
        ):
            raise ValueError(
                "Invalid source line range."
            )

    def create_source(self, chunk, source_id):

        return {
            "source_id": source_id,
            "chunk_id": chunk["chunk_id"],
            "repository": chunk["repository"],
            "branch": chunk["branch"],
            "path": chunk["path"],
            "language": chunk.get("language"),
            "chunk_type": chunk.get("chunk_type"),
            "symbol": chunk.get("symbol"),
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
            "score": chunk.get(
                "rerank_score",
                chunk.get("score"),
            ),
            "url": self.build_source_url(chunk),
        }

    @staticmethod
    def format_source(source, content):

        evidence = {
            "source_id": source["source_id"],
            "file": source["path"],
            "language": source["language"],
            "type": source["chunk_type"],
            "symbol": source["symbol"],
            "start_line": source["start_line"],
            "end_line": source["end_line"],
            "content": content,
        }

        return json.dumps(
            evidence,
            ensure_ascii=False,
            indent=2,
        )

    def build_context(
        self,
        chunks,
        repository,
        branch,
    ):

        sources = []
        context_blocks = []

        seen_ids = set()
        seen_content = set()

        used_chars = 0

        skipped_duplicates = 0
        skipped_budget = 0
        skipped_empty = 0
        skipped_source_limit = 0

        for chunk in chunks:

            self.validate_chunk(chunk)

            if (
                chunk["repository"] != repository
                or chunk["branch"] != branch
            ):
                raise ValueError(
                    "Chunk belongs to a different "
                    "repository or branch."
                )

            content = chunk["content"].strip()

            if not content:
                skipped_empty += 1
                continue

            content_key = (
                chunk["path"],
                content,
            )

            if (
                chunk["chunk_id"] in seen_ids
                or content_key in seen_content
            ):
                skipped_duplicates += 1
                continue

            if len(sources) >= self.max_sources:
                skipped_source_limit += 1
                continue

            source_id = f"S{len(sources) + 1}"

            source = self.create_source(
                chunk,
                source_id,
            )

            block = self.format_source(
                source,
                content,
            )

            separator_size = (
                2 if context_blocks else 0
            )

            required_chars = (
                len(block) + separator_size
            )

            if (
                used_chars + required_chars
                > self.max_context_chars
            ):
                skipped_budget += 1
                continue

            sources.append(source)
            context_blocks.append(block)

            seen_ids.add(chunk["chunk_id"])
            seen_content.add(content_key)

            used_chars += required_chars

        context = "\n\n".join(context_blocks)

        return {
            "repository": repository,
            "branch": branch,
            "context": context,
            "sources": sources,
            "statistics": {
                "input_chunks": len(chunks),
                "included_sources": len(sources),
                "context_chars": len(context),
                "max_context_chars": (
                    self.max_context_chars
                ),
                "skipped_duplicates": (
                    skipped_duplicates
                ),
                "skipped_budget": skipped_budget,
                "skipped_empty": skipped_empty,
                "skipped_source_limit": (
                    skipped_source_limit
                ),
            },
        }
