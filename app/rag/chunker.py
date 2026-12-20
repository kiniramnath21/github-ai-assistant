
import hashlib
import json


MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP_LINES = 3


class CodeChunker:

    def __init__(
        self,
        max_chunk_chars: int = MAX_CHUNK_CHARS,
        overlap_lines: int = CHUNK_OVERLAP_LINES
    ):

        if max_chunk_chars <= 0:
            raise ValueError(
                "Chunk size must be positive."
            )

        if overlap_lines < 0:
            raise ValueError(
                "Overlap cannot be negative."
            )

        self.max_chunk_chars = max_chunk_chars
        self.overlap_lines = overlap_lines

    def _create_chunk(
        self,
        file: dict,
        content: str,
        chunk_type: str,
        symbol: str,
        start_line: int,
        end_line: int,
        part: int = 1
    ) -> dict:

        identity = [
            file["repository"],
            file["branch"],
            file["path"],
            file["sha"],
            chunk_type,
            symbol,
            start_line,
            end_line,
            part
        ]

        chunk_id = hashlib.sha256(
            json.dumps(identity).encode("utf-8")
        ).hexdigest()

        return {
            "chunk_id": chunk_id,
            "repository": file["repository"],
            "branch": file["branch"],
            "path": file["path"],
            "sha": file["sha"],
            "language": file["language"],
            "chunk_type": chunk_type,
            "symbol": symbol,
            "start_line": start_line,
            "end_line": end_line,
            "part": part,
            "content": content
        }

    def _split_region(
        self,
        file: dict,
        lines: list[str],
        start_line: int,
        end_line: int,
        chunk_type: str,
        symbol: str = ""
    ) -> list[dict]:

        if start_line > end_line:
            return []

        region = lines[start_line - 1:end_line]

        chunks = []
        start = 0
        part = 1

        while start < len(region):

            end = start
            current_size = 0

            # Add complete lines until the size limit
            while end < len(region):

                line_size = len(region[end])

                separator_size = 1 if end > start else 0

                new_size = (
                    current_size
                    + line_size
                    + separator_size
                )

                if new_size > self.max_chunk_chars:
                    break

                current_size = new_size
                end += 1

            # Handle a single unusually long line
            if end == start:

                long_line = region[start]

                for offset in range(
                    0,
                    len(long_line),
                    self.max_chunk_chars
                ):

                    content = long_line[
                        offset:offset + self.max_chunk_chars
                    ]

                    if content.strip():

                        chunks.append(
                            self._create_chunk(
                                file=file,
                                content=content,
                                chunk_type=chunk_type,
                                symbol=symbol,
                                start_line=start_line + start,
                                end_line=start_line + start,
                                part=part
                            )
                        )

                        part += 1

                start += 1
                continue

            content = "\n".join(region[start:end])

            if content.strip():

                chunks.append(
                    self._create_chunk(
                        file=file,
                        content=content,
                        chunk_type=chunk_type,
                        symbol=symbol,
                        start_line=start_line + start,
                        end_line=start_line + end - 1,
                        part=part
                    )
                )

                part += 1

            if end >= len(region):
                break

            # Apply overlap while ensuring progress
            start = max(
                start + 1,
                end - self.overlap_lines
            )

        return chunks

    def _chunk_python_file(
        self,
        file: dict,
        lines: list[str]
    ) -> list[dict]:

        chunks = []
        covered_lines = set()

        # Extract standalone functions
        for function in file["functions"]:

            start = function["start_line"]
            end = function["end_line"]

            chunks.extend(
                self._split_region(
                    file=file,
                    lines=lines,
                    start_line=start,
                    end_line=end,
                    chunk_type="function",
                    symbol=function["qualified_name"]
                )
            )

            covered_lines.update(
                range(start, end + 1)
            )

        # Extract classes and their methods
        for class_data in file["classes"]:

            class_start = class_data["start_line"]
            class_end = class_data["end_line"]

            method_lines = set()

            for method in class_data["methods"]:

                method_start = method["start_line"]
                method_end = method["end_line"]

                chunks.extend(
                    self._split_region(
                        file=file,
                        lines=lines,
                        start_line=method_start,
                        end_line=method_end,
                        chunk_type="method",
                        symbol=method["qualified_name"]
                    )
                )

                method_lines.update(
                    range(method_start, method_end + 1)
                )

            # Preserve class headers, attributes,
            # docstrings and other class-level code
            chunks.extend(
                self._chunk_uncovered_lines(
                    file=file,
                    lines=lines,
                    covered_lines=method_lines,
                    start_line=class_start,
                    end_line=class_end,
                    chunk_type="class",
                    symbol=class_data["qualified_name"]
                )
            )

            covered_lines.update(
                range(class_start, class_end + 1)
            )

        # Preserve imports and all module-level code
        chunks.extend(
            self._chunk_uncovered_lines(
                file=file,
                lines=lines,
                covered_lines=covered_lines,
                start_line=1,
                end_line=len(lines),
                chunk_type="module"
            )
        )

        return chunks

    def _chunk_uncovered_lines(
        self,
        file: dict,
        lines: list[str],
        covered_lines: set,
        start_line: int,
        end_line: int,
        chunk_type: str,
        symbol: str = ""
    ) -> list[dict]:

        chunks = []
        current_start = None

        for line_number in range(
            start_line,
            end_line + 1
        ):

            if line_number not in covered_lines:

                if current_start is None:
                    current_start = line_number

            elif current_start is not None:

                chunks.extend(
                    self._split_region(
                        file=file,
                        lines=lines,
                        start_line=current_start,
                        end_line=line_number - 1,
                        chunk_type=chunk_type,
                        symbol=symbol
                    )
                )

                current_start = None

        if current_start is not None:

            chunks.extend(
                self._split_region(
                    file=file,
                    lines=lines,
                    start_line=current_start,
                    end_line=end_line,
                    chunk_type=chunk_type,
                    symbol=symbol
                )
            )

        return chunks

    def chunk_file(self, file: dict) -> list[dict]:

        lines = file["content"].splitlines()

        if not lines:
            return []

        if file["parser"] == "python_ast":

            chunks = self._chunk_python_file(
                file,
                lines
            )

        else:

            chunks = self._split_region(
                file=file,
                lines=lines,
                start_line=1,
                end_line=len(lines),
                chunk_type="text"
            )

        chunks.sort(
            key=lambda chunk: (
                chunk["start_line"],
                chunk["end_line"],
                chunk["part"]
            )
        )

        return chunks

    def chunk_repository(
        self,
        repository: dict
    ) -> list[dict]:

        chunks = []

        for file in repository["files"]:

            file_chunks = self.chunk_file(file)

            chunks.extend(file_chunks)

        return chunks


if __name__ == "__main__":

    from collections import Counter

    from app.ingestion.repository_loader import (
        RepositoryLoader
    )

    from app.parsers.code_parser import CodeParser

    loader = RepositoryLoader()
    parser = CodeParser()
    chunker = CodeChunker()

    repo_url = input("Enter GitHub repository URL: ")

    repository = loader.load_repository(repo_url)

    parsed_repository = parser.parse_repository(
        repository
    )

    chunks = chunker.chunk_repository(
        parsed_repository
    )

    print("\n" + "=" * 50)
    print("REPOSITORY CHUNKING SUMMARY")
    print("=" * 50)

    print("Repository:", repository["repository"])
    print("Total Files:", len(repository["files"]))
    print("Total Chunks:", len(chunks))

    if chunks:

        sizes = [
            len(chunk["content"])
            for chunk in chunks
        ]

        print("Smallest Chunk:", min(sizes), "characters")
        print("Largest Chunk:", max(sizes), "characters")
        print(
            "Average Chunk Size:",
            round(sum(sizes) / len(sizes), 2),
            "characters"
        )

    print("\nChunks by Type:")

    type_counts = Counter(
        chunk["chunk_type"]
        for chunk in chunks
    )

    for chunk_type, count in type_counts.items():

        print(f"{chunk_type}: {count}")

    print("\nChunks by File:")

    file_counts = Counter(
        chunk["path"]
        for chunk in chunks
    )

    for path, count in file_counts.items():

        print(f"{path}: {count}")

    print("\n" + "=" * 50)
    print("SAMPLE CHUNKS")
    print("=" * 50)

    for chunk in chunks[:5]:

        print("\nFile:", chunk["path"])
        print("Type:", chunk["chunk_type"])
        print("Symbol:", chunk["symbol"] or "N/A")

        print(
            f"Lines: {chunk['start_line']}-"
            f"{chunk['end_line']}"
        )

        print("Part:", chunk["part"])

        print(
            "Characters:",
            len(chunk["content"])
        )

        print("Chunk ID:", chunk["chunk_id"])

        print("\nContent Preview:")
        print(chunk["content"][:400])

        print("-" * 50)

    print("\n" + "=" * 50)
    print("CHUNK VALIDATION")
    print("=" * 50)

    unique_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    print(
        "Unique Chunk IDs:",
        len(unique_ids) == len(chunks)
    )

    print(
        "All Chunks Within Size Limit:",
        all(
            len(chunk["content"]) <= MAX_CHUNK_CHARS
            for chunk in chunks
        )
    )

    print(
        "All Chunks Non-Empty:",
        all(
            chunk["content"].strip()
            for chunk in chunks
        )
    )

    coverage_valid = True

    for file in parsed_repository["files"]:

        covered = set()

        for chunk in chunks:

            if chunk["path"] == file["path"]:

                covered.update(
                    range(
                        chunk["start_line"],
                        chunk["end_line"] + 1
                    )
                )

        required = {
            number
            for number, line in enumerate(
                file["content"].splitlines(),
                start=1
            )
            if line.strip()
        }

        missing = required - covered

        if missing:

            coverage_valid = False

            print(
                "Missing lines:",
                file["path"],
                sorted(missing)
            )

    print(
        "All Non-Empty Source Lines Covered:",
        coverage_valid
    )
