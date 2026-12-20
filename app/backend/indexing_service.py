
import hashlib
import json
import time

from pathlib import Path
from threading import RLock

from app.backend.config import (
    INDEX_MANIFEST_DIRECTORY,
    INDEX_VERSION,
)

from app.ingestion.url_parser import (
    parse_github_url,
)

from app.ingestion.repository_loader import (
    RepositoryLoader,
)

from app.parsers.code_parser import CodeParser

from app.rag.chunker import CodeChunker

from app.rag.embeddings import EmbeddingService

from app.rag.vector_store import VectorStore

from app.tools.github_tools import GitHubTools

from app.backend.config import (
    MAX_CHUNKS_PER_REPOSITORY,
    MAX_TOTAL_VECTOR_POINTS,
)

class IndexingService:

    def __init__(self):

        self.lock = RLock()

        self.manifest_directory = Path(
            INDEX_MANIFEST_DIRECTORY
        )

        self.manifest_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------
    # Validate and resolve repository
    # --------------------------------------------------

    def resolve_repository(self, repository_url):

        owner, repo = parse_github_url(
            repository_url
        )

        github = GitHubTools(
            repository=f"{owner}/{repo}"
        )

        try:

            metadata = (
                github.get_repository_metadata()
            )

        finally:

            github.close()

        repository = metadata["repository"]

        branch = metadata["default_branch"]

        if not branch:

            raise ValueError(
                "Repository has no default branch."
            )

        return {
            "repository": repository,
            "branch": branch,
            "repository_url": (
                f"https://github.com/{repository}"
            ),
            "pushed_at": metadata.get("pushed_at"),
            "metadata": metadata,
        }

    # --------------------------------------------------
    # Index manifest management
    # --------------------------------------------------

    def _manifest_path(
        self,
        repository,
        branch,
    ):

        identifier = (
            f"{repository}:{branch}"
        )

        key = hashlib.sha256(
            identifier.encode("utf-8")
        ).hexdigest()

        return (
            self.manifest_directory
            / f"{key}.json"
        )

    def _read_manifest(
        self,
        repository,
        branch,
    ):

        path = self._manifest_path(
            repository,
            branch,
        )

        if not path.exists():

            return None

        try:

            return json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

        except (
            OSError,
            ValueError,
        ):

            return None

    def _write_manifest(
        self,
        repository,
        branch,
        manifest,
    ):

        path = self._manifest_path(
            repository,
            branch,
        )

        temporary_path = path.with_suffix(
            ".tmp"
        )

        temporary_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(path)

    def _remove_manifest(
        self,
        repository,
        branch,
    ):

        path = self._manifest_path(
            repository,
            branch,
        )

        path.unlink(missing_ok=True)

    # --------------------------------------------------
    # Check existing repository index
    # --------------------------------------------------

    def _inspect_index(
        self,
        resolved,
        vector_store,
    ):

        repository = resolved["repository"]

        branch = resolved["branch"]

        count = 0

        if vector_store.collection_exists():

            count = vector_store.count_points(
                repository=repository,
                branch=branch,
            )

        manifest = self._read_manifest(
            repository,
            branch,
        )

        valid = (
            count > 0
            and isinstance(manifest, dict)
            and manifest.get("complete") is True
            and manifest.get("repository")
            == repository
            and manifest.get("branch") == branch
            and manifest.get("indexed_chunks")
            == count
            and manifest.get("index_version")
            == INDEX_VERSION
            and manifest.get("embedding_model")
            == vector_store.embedding_model
            and manifest.get("embedding_dimension")
            == vector_store.dimension
            and manifest.get("pushed_at")
            == resolved["pushed_at"]
        )

        return {
            "indexed": bool(valid),
            "indexed_chunks": count,
            "manifest": manifest,
            "refresh_required": (
                count > 0 and not valid
            ),
        }

    # --------------------------------------------------
    # Public index status
    # --------------------------------------------------

    def get_status(self, repository_url):

        with self.lock:

            resolved = self.resolve_repository(
                repository_url
            )

            vector_store = VectorStore()

            try:

                status = self._inspect_index(
                    resolved,
                    vector_store,
                )

                return {
                    "repository": (
                        resolved["repository"]
                    ),
                    "branch": resolved["branch"],
                    "indexed": status["indexed"],
                    "indexed_chunks": (
                        status["indexed_chunks"]
                    ),
                    "refresh_required": (
                        status["refresh_required"]
                    ),
                }

            finally:

                vector_store.close()

    # --------------------------------------------------
    # Automated repository indexing
    # --------------------------------------------------

    def index_repository(
        self,
        repository_url,
        force_reindex=False,
    ):

        with self.lock:

            total_start = time.perf_counter()

            resolved = self.resolve_repository(
                repository_url
            )

            repository = resolved["repository"]

            branch = resolved["branch"]

            vector_store = VectorStore()

            timings = {}

            try:

                # Step 1: Prepare Qdrant collection.

                vector_store.create_collection()

                vector_store.create_payload_indexes()

                existing = self._inspect_index(
                    resolved,
                    vector_store,
                )

                # Step 2: Reuse a valid index.

                if (
                    existing["indexed"]
                    and not force_reindex
                ):

                    manifest = existing["manifest"]

                    return {
                        "status": "success",
                        "repository": repository,
                        "branch": branch,
                        "indexed_chunks": (
                            existing["indexed_chunks"]
                        ),
                        "cache_hit": True,
                        "statistics": (
                            manifest.get(
                                "statistics", {}
                            )
                        ),
                        "timings": {
                            "total_seconds": (
                                time.perf_counter()
                                - total_start
                            ),
                        },
                    }

                # Step 3: Ingest repository files.

                start = time.perf_counter()

                loader = RepositoryLoader()

                loaded_repository = (
                    loader.load_repository(
                        resolved["repository_url"]
                    )
                )

                timings["ingestion_seconds"] = (
                    time.perf_counter() - start
                )

                if (
                    loaded_repository["repository"]
                    != repository
                    or loaded_repository["branch"]
                    != branch
                ):

                    raise RuntimeError(
                        "Repository or branch changed "
                        "during ingestion. Retry indexing."
                    )

                if not loaded_repository["files"]:

                    raise ValueError(
                        "No supported source files "
                        "were found in the repository."
                    )

                # Step 4: Parse source files.

                start = time.perf_counter()

                parser = CodeParser()

                parsed_repository = (
                    parser.parse_repository(
                        loaded_repository
                    )
                )

                timings["parsing_seconds"] = (
                    time.perf_counter() - start
                )

                # Step 5: Generate code chunks.

                start = time.perf_counter()

                chunker = CodeChunker()

                chunks = chunker.chunk_repository(
                    parsed_repository
                )

                timings["chunking_seconds"] = (
                    time.perf_counter() - start
                )

                if not chunks:

                    raise ValueError(
                        "No usable code chunks "
                        "could be generated."
                    )
                # Enforce per-repository indexing limits.

                if len(chunks) > MAX_CHUNKS_PER_REPOSITORY:

                    raise ValueError(
                        "Repository exceeds the maximum "
                        "allowed number of code chunks."
                    )


                # Enforce total vector storage limits.

                total_points = vector_store.count_points()

                projected_points = (
                    total_points
                    - existing["indexed_chunks"]
                    + len(chunks)
                )

                if projected_points > MAX_TOTAL_VECTOR_POINTS:

                    raise ValueError(
                        "Vector storage capacity has been reached."
                    )

                # Step 6: Generate embeddings.

                start = time.perf_counter()

                embedding_service = (
                    EmbeddingService()
                )

                embedded_chunks = (
                    embedding_service.embed_chunks(
                        chunks
                    )
                )

                timings["embedding_seconds"] = (
                    time.perf_counter() - start
                )

                if len(embedded_chunks) != len(chunks):

                    raise RuntimeError(
                        "Embedding count mismatch."
                    )

                # Check whether GitHub metadata changed
                # while the repository was processed.

                latest = self.resolve_repository(
                    resolved["repository_url"]
                )

                if (
                    latest["repository"] != repository
                    or latest["branch"] != branch
                    or latest["pushed_at"]
                    != resolved["pushed_at"]
                ):

                    raise RuntimeError(
                        "Repository changed during "
                        "indexing. Please retry."
                    )

                # Step 7: Replace the old index.
                #
                # Keep the previous index until all
                # new embeddings have been generated.

                start = time.perf_counter()

                self._remove_manifest(
                    repository,
                    branch,
                )

                try:

                    if existing["indexed_chunks"] > 0:

                        vector_store.delete_repository(
                            repository=repository,
                            branch=branch,
                        )

                    vector_store.upsert_chunks(
                        embedded_chunks
                    )

                    indexed_count = (
                        vector_store.count_points(
                            repository=repository,
                            branch=branch,
                        )
                    )

                    if indexed_count != len(chunks):

                        raise RuntimeError(
                            "Indexed chunk count does "
                            "not match expected count."
                        )

                    statistics = {
                        "total_files": (
                            loaded_repository.get(
                                "total_files", 0
                            )
                        ),
                        "relevant_files": (
                            loaded_repository.get(
                                "relevant_files", 0
                            )
                        ),
                        "loaded_files": len(
                            loaded_repository["files"]
                        ),
                        "excluded_files": (
                            loaded_repository.get(
                                "excluded_files", 0
                            )
                        ),
                        "skipped_files": (
                            loaded_repository.get(
                                "skipped_files", 0
                            )
                        ),
                        "total_size": (
                            loaded_repository.get(
                                "total_size", 0
                            )
                        ),
                        "generated_chunks": len(
                            chunks
                        ),
                        "indexed_chunks": indexed_count,
                    }

                    # Mark index as complete only after
                    # successful storage and verification.

                    manifest = {
                        "complete": True,
                        "repository": repository,
                        "branch": branch,
                        "pushed_at": (
                            resolved["pushed_at"]
                        ),
                        "index_version": INDEX_VERSION,
                        "embedding_model": (
                            vector_store.embedding_model
                        ),
                        "embedding_dimension": (
                            vector_store.dimension
                        ),
                        "indexed_chunks": indexed_count,
                        "indexed_at": time.time(),
                        "statistics": statistics,
                    }

                    self._write_manifest(
                        repository,
                        branch,
                        manifest,
                    )

                except Exception:

                    # Remove incomplete indexing data.

                    self._remove_manifest(
                        repository,
                        branch,
                    )

                    try:

                        vector_store.delete_repository(
                            repository=repository,
                            branch=branch,
                        )

                    except Exception:

                        pass

                    raise

                timings["storage_seconds"] = (
                    time.perf_counter() - start
                )

                timings["total_seconds"] = (
                    time.perf_counter()
                    - total_start
                )

                return {
                    "status": "success",
                    "repository": repository,
                    "branch": branch,
                    "indexed_chunks": indexed_count,
                    "cache_hit": False,
                    "statistics": statistics,
                    "timings": timings,
                }

            finally:

                vector_store.close()
