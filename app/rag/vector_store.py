
import os
import math
import uuid
import requests

from dotenv import load_dotenv

from app.rag.embeddings import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION
)


UPSERT_BATCH_SIZE = 64
DEFAULT_TOP_K = 5
REQUEST_TIMEOUT = 30


class VectorStore:

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        dimension: int = EMBEDDING_DIMENSION,
        embedding_model: str = EMBEDDING_MODEL
    ):

        load_dotenv()

        self.url = (
            url
            or os.getenv("QDRANT_URL")
            or "http://127.0.0.1:6333"
        ).rstrip("/")

        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv("QDRANT_API_KEY")
        )

        self.collection_name = (
            collection_name
            or os.getenv("QDRANT_COLLECTION")
            or "github_code_chunks"
        )

        if dimension <= 0:
            raise ValueError(
                "Embedding dimension must be positive."
            )

        self.dimension = dimension
        self.embedding_model = embedding_model

        self.session = requests.Session()

        self.session.headers.update({
            "Content-Type": "application/json"
        })

        if self.api_key:

            self.session.headers.update({
                "api-key": self.api_key
            })

    @property
    def collection_endpoint(self) -> str:

        return f"/collections/{self.collection_name}"

    # --------------------------------------------------
    # HTTP communication
    # --------------------------------------------------

    def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs
    ) -> dict:

        response = self.session.request(
            method=method,
            url=f"{self.url}{endpoint}",
            timeout=REQUEST_TIMEOUT,
            **kwargs
        )

        response.raise_for_status()

        return response.json()

    def health_check(self) -> dict:

        return self._request("GET", "/")

    # --------------------------------------------------
    # Collection management
    # --------------------------------------------------

    def collection_exists(self) -> bool:

        response = self._request(
            "GET",
            f"{self.collection_endpoint}/exists"
        )

        return response["result"]["exists"]

    def create_collection(self) -> bool:

        if self.collection_exists():

            info = self.get_collection_info()

            vectors = info["config"]["params"]["vectors"]

            existing_dimension = vectors["size"]
            existing_distance = vectors["distance"]

            if existing_dimension != self.dimension:

                raise ValueError(
                    "Collection dimension mismatch. "
                    f"Expected {self.dimension}, "
                    f"found {existing_dimension}."
                )

            if existing_distance.lower() != "cosine":

                raise ValueError(
                    "Collection must use cosine distance."
                )

            return False

        self._request(
            "PUT",
            self.collection_endpoint,
            json={
                "vectors": {
                    "size": self.dimension,
                    "distance": "Cosine"
                }
            }
        )

        return True

    def get_collection_info(self) -> dict:

        response = self._request(
            "GET",
            self.collection_endpoint
        )

        return response["result"]

    def create_payload_indexes(self) -> None:

        fields = {
            "repository": "keyword",
            "branch": "keyword",
            "embedding_model": "keyword",
            "language": "keyword",
            "path": "keyword"
        }

        info = self.get_collection_info()

        existing_indexes = info.get(
            "payload_schema",
            {}
        )

        for field_name, field_schema in fields.items():

            if field_name in existing_indexes:
                continue

            self._request(
                "PUT",
                f"{self.collection_endpoint}/index",
                params={
                    "wait": "true"
                },
                json={
                    "field_name": field_name,
                    "field_schema": field_schema
                }
            )

    # --------------------------------------------------
    # Vector validation and point preparation
    # --------------------------------------------------

    def _validate_vector(
        self,
        vector: list[float]
    ) -> None:

        if len(vector) != self.dimension:

            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {len(vector)}."
            )

        if not all(
            math.isfinite(value)
            for value in vector
        ):

            raise ValueError(
                "Vector contains invalid numerical values."
            )

        if not any(vector):

            raise ValueError(
                "Vector cannot be a zero vector."
            )

    def _generate_point_id(
        self,
        chunk_id: str
    ) -> str:

        identifier = (
            f"github-ai-assistant:"
            f"{self.embedding_model}:"
            f"{chunk_id}"
        )

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                identifier
            )
        )

    def _prepare_point(
        self,
        chunk: dict
    ) -> dict:

        required_fields = (
            "chunk_id",
            "repository",
            "branch",
            "path",
            "sha",
            "language",
            "chunk_type",
            "symbol",
            "start_line",
            "end_line",
            "content",
            "embedding",
            "embedding_model",
            "embedding_dimension"
        )

        for field in required_fields:

            if field not in chunk:

                raise ValueError(
                    f"Missing required chunk field: {field}"
                )

        if chunk["embedding_model"] != self.embedding_model:

            raise ValueError(
                "Chunk embedding model does not match "
                "the vector store embedding model."
            )

        if chunk["embedding_dimension"] != self.dimension:

            raise ValueError(
                "Chunk embedding dimension mismatch."
            )

        vector = chunk["embedding"]

        self._validate_vector(vector)

        payload = {
            key: value
            for key, value in chunk.items()
            if key != "embedding"
        }

        return {
            "id": self._generate_point_id(
                chunk["chunk_id"]
            ),
            "vector": vector,
            "payload": payload
        }

    # --------------------------------------------------
    # Vector insertion
    # --------------------------------------------------

    def upsert_chunks(
        self,
        chunks: list[dict],
        batch_size: int = UPSERT_BATCH_SIZE
    ) -> int:

        if batch_size <= 0:

            raise ValueError(
                "Batch size must be positive."
            )

        if not chunks:
            return 0

        points = [
            self._prepare_point(chunk)
            for chunk in chunks
        ]

        total_upserted = 0

        for start in range(
            0,
            len(points),
            batch_size
        ):

            batch = points[
                start:start + batch_size
            ]

            self._request(
                "PUT",
                f"{self.collection_endpoint}/points",
                params={
                    "wait": "true"
                },
                json={
                    "points": batch
                }
            )

            total_upserted += len(batch)

        return total_upserted

    # --------------------------------------------------
    # Metadata filtering
    # --------------------------------------------------

    def _build_filter(
        self,
        repository: str,
        branch: str,
        language: str | None = None,
        path: str | None = None
    ) -> dict:

        if not repository.strip():

            raise ValueError(
                "Repository cannot be empty."
            )

        if not branch.strip():

            raise ValueError(
                "Branch cannot be empty."
            )

        conditions = [
            {
                "key": "repository",
                "match": {
                    "value": repository
                }
            },
            {
                "key": "branch",
                "match": {
                    "value": branch
                }
            },
            {
                "key": "embedding_model",
                "match": {
                    "value": self.embedding_model
                }
            }
        ]

        if language:

            conditions.append({
                "key": "language",
                "match": {
                    "value": language
                }
            })

        if path:

            conditions.append({
                "key": "path",
                "match": {
                    "value": path
                }
            })

        return {
            "must": conditions
        }

    # --------------------------------------------------
    # Semantic vector search
    # --------------------------------------------------

    def search(
        self,
        query_vector: list[float],
        repository: str,
        branch: str,
        top_k: int = DEFAULT_TOP_K,
        language: str | None = None,
        path: str | None = None,
        score_threshold: float | None = None
    ) -> list[dict]:

        self._validate_vector(query_vector)

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        request_body = {
            "query": query_vector,
            "filter": self._build_filter(
                repository=repository,
                branch=branch,
                language=language,
                path=path
            ),
            "limit": top_k,
            "with_payload": True,
            "with_vector": False
        }

        if score_threshold is not None:

            request_body["score_threshold"] = (
                score_threshold
            )

        response = self._request(
            "POST",
            f"{self.collection_endpoint}/points/query",
            json=request_body
        )

        results = []

        for point in response["result"]["points"]:

            results.append({
                **point["payload"],
                "point_id": point["id"],
                "score": point["score"]
            })

        return results

    # --------------------------------------------------
    # Point counting
    # --------------------------------------------------

    def count_points(
        self,
        repository: str | None = None,
        branch: str | None = None
    ) -> int:

        request_body = {
            "exact": True
        }

        if repository is not None or branch is not None:

            if not repository or not branch:

                raise ValueError(
                    "Provide both repository and branch."
                )

            request_body["filter"] = self._build_filter(
                repository=repository,
                branch=branch
            )

        response = self._request(
            "POST",
            f"{self.collection_endpoint}/points/count",
            json=request_body
        )

        return response["result"]["count"]

    # --------------------------------------------------
    # Repository deletion
    # --------------------------------------------------

    def delete_repository(
        self,
        repository: str,
        branch: str
    ) -> int:

        count_before = self.count_points(
            repository=repository,
            branch=branch
        )

        if count_before == 0:
            return 0

        self._request(
            "POST",
            f"{self.collection_endpoint}/points/delete",
            params={
                "wait": "true"
            },
            json={
                "filter": self._build_filter(
                    repository=repository,
                    branch=branch
                )
            }
        )

        count_after = self.count_points(
            repository=repository,
            branch=branch
        )

        return count_before - count_after

    # --------------------------------------------------
    # NEW: Repository payload retrieval
    # Phase 3.7.4.1 - Qdrant Scroll API
    # --------------------------------------------------

    def get_repository_chunks(
        self,
        repository: str,
        branch: str,
        batch_size: int = 100,
        language: str | None = None,
        path: str | None = None
    ) -> list[dict]:

        if (
            not isinstance(batch_size, int)
            or batch_size <= 0
        ):

            raise ValueError(
                "Batch size must be a positive integer."
            )

        repository_filter = self._build_filter(
            repository=repository,
            branch=branch,
            language=language,
            path=path
        )

        chunks = []

        offset = None

        seen_offsets = set()
        seen_chunk_ids = set()

        while True:

            request_body = {
                "filter": repository_filter,
                "limit": batch_size,
                "with_payload": True,
                "with_vector": False
            }

            if offset is not None:

                request_body["offset"] = offset

            response = self._request(
                "POST",
                f"{self.collection_endpoint}/points/scroll",
                json=request_body
            )

            result = response["result"]

            points = result["points"]

            for point in points:

                payload = point.get("payload")

                if not payload:

                    raise ValueError(
                        "Stored point is missing its payload."
                    )

                chunk_id = payload.get("chunk_id")

                if not chunk_id:

                    raise ValueError(
                        "Stored chunk is missing its chunk ID."
                    )

                if (
                    payload.get("repository") != repository
                    or payload.get("branch") != branch
                    or payload.get("embedding_model")
                    != self.embedding_model
                ):

                    raise ValueError(
                        "Unexpected repository scope "
                        "or embedding model."
                    )

                if chunk_id in seen_chunk_ids:

                    raise ValueError(
                        "Duplicate chunk ID encountered "
                        "during payload retrieval."
                    )

                seen_chunk_ids.add(chunk_id)

                chunks.append(dict(payload))

            offset = result.get("next_page_offset")

            if offset is None:
                break

            if offset in seen_offsets:

                raise RuntimeError(
                    "Repeated pagination offset detected."
                )

            seen_offsets.add(offset)

        chunks.sort(
            key=lambda chunk: (
                chunk["path"],
                chunk["start_line"],
                chunk["end_line"],
                chunk["chunk_id"]
            )
        )

        return chunks

    # --------------------------------------------------
    # Connection cleanup
    # --------------------------------------------------

    def close(self) -> None:

        self.session.close()


# ======================================================
# VECTOR STORE SMOKE TEST
# ======================================================

if __name__ == "__main__":

    import time

    from app.ingestion.repository_loader import (
        RepositoryLoader
    )

    from app.parsers.code_parser import CodeParser
    from app.rag.chunker import CodeChunker
    from app.rag.embeddings import EmbeddingService

    REPO_URL = (
        "https://github.com/"
        "kiniramnath21/Netflix_Show_Clustering"
    )

    store = VectorStore()

    try:

        print("\nQDRANT CONNECTION")
        print("-" * 60)

        health = store.health_check()

        print("Title:", health.get("title"))
        print("Version:", health.get("version"))

        print("\nCOLLECTION INITIALIZATION")
        print("-" * 60)

        created = store.create_collection()

        if created:

            print("Collection created successfully.")

        else:

            print("Collection already exists.")

        store.create_payload_indexes()

        print("Payload indexes configured.")

        # ----------------------------------------------
        # Repository ingestion
        # ----------------------------------------------

        print("\nREPOSITORY INGESTION")
        print("-" * 60)

        loader = RepositoryLoader()

        repository = loader.load_repository(
            REPO_URL
        )

        repo_name = repository["repository"]
        branch = repository["branch"]

        print("Repository:", repo_name)
        print("Branch:", branch)
        print("Loaded files:", repository["loaded_files"])

        # ----------------------------------------------
        # Source code parsing
        # ----------------------------------------------

        print("\nSOURCE CODE PARSING")
        print("-" * 60)

        parser = CodeParser()

        parsed_repository = parser.parse_repository(
            repository
        )

        print("Parsing completed.")

        # ----------------------------------------------
        # Code chunking
        # ----------------------------------------------

        print("\nCODE CHUNKING")
        print("-" * 60)

        chunker = CodeChunker()

        chunks = chunker.chunk_repository(
            parsed_repository
        )

        print("Total chunks:", len(chunks))

        # ----------------------------------------------
        # Embedding generation
        # ----------------------------------------------

        print("\nEMBEDDING GENERATION")
        print("-" * 60)

        embedding_service = EmbeddingService()

        start_time = time.perf_counter()

        embedded_chunks = (
            embedding_service.embed_chunks(chunks)
        )

        embedding_time = (
            time.perf_counter() - start_time
        )

        print(
            "Embedded chunks:",
            len(embedded_chunks)
        )

        print(
            f"Embedding time: "
            f"{embedding_time:.2f} seconds"
        )

        # ----------------------------------------------
        # Vector insertion
        # ----------------------------------------------

        print("\nVECTOR INSERTION")
        print("-" * 60)

        count_before = store.count_points(
            repository=repo_name,
            branch=branch
        )

        start_time = time.perf_counter()

        inserted_count = store.upsert_chunks(
            embedded_chunks
        )

        insertion_time = (
            time.perf_counter() - start_time
        )

        count_after = store.count_points(
            repository=repo_name,
            branch=branch
        )

        print("Upserted chunks:", inserted_count)
        print("Points before insertion:", count_before)
        print("Points after insertion:", count_after)

        print(
            f"Insertion time: "
            f"{insertion_time:.2f} seconds"
        )

        # ----------------------------------------------
        # Duplicate prevention
        # ----------------------------------------------

        print("\nDUPLICATE PREVENTION TEST")
        print("-" * 60)

        store.upsert_chunks(embedded_chunks)

        repeated_count = store.count_points(
            repository=repo_name,
            branch=branch
        )

        print(
            "Points after repeated insertion:",
            repeated_count
        )

        print(
            "Duplicate prevention:",
            repeated_count == count_after
        )

        # ----------------------------------------------
        # Collection summary
        # ----------------------------------------------

        print("\nCOLLECTION SUMMARY")
        print("-" * 60)

        info = store.get_collection_info()

        vectors = info["config"]["params"]["vectors"]

        print("Collection:", store.collection_name)
        print("Status:", info["status"])
        print("Total stored points:", store.count_points())
        print("Vector dimension:", vectors["size"])
        print("Distance metric:", vectors["distance"])

        # ----------------------------------------------
        # Repository filtering
        # ----------------------------------------------

        print("\nREPOSITORY FILTER TEST")
        print("-" * 60)

        test_query = (
            embedding_service.embed_query(
                "How does clustering work?"
            )
        )

        unrelated_results = store.search(
            query_vector=test_query,
            repository="test-owner/nonexistent-repository",
            branch="main",
            top_k=3
        )

        print(
            "Unrelated repository results:",
            len(unrelated_results)
        )

        print(
            "Repository filtering:",
            len(unrelated_results) == 0
        )

        # ----------------------------------------------
        # Interactive semantic search
        # ----------------------------------------------

        print("\nSEMANTIC SEARCH")
        print("-" * 60)

        print("Enter a query to search the repository.")
        print("Type 'exit' to stop.")

        while True:

            query = input("\nQuery: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            start_time = time.perf_counter()

            query_vector = (
                embedding_service.embed_query(query)
            )

            results = store.search(
                query_vector=query_vector,
                repository=repo_name,
                branch=branch,
                top_k=3
            )

            search_time = (
                time.perf_counter() - start_time
            )

            print(
                f"\nRetrieved {len(results)} results "
                f"in {search_time:.3f} seconds."
            )

            for rank, result in enumerate(
                results,
                start=1
            ):

                print("\n" + "=" * 60)

                print("Rank:", rank)

                print(
                    f"Similarity score: "
                    f"{result['score']:.4f}"
                )

                print("File:", result["path"])
                print("Type:", result["chunk_type"])

                print(
                    "Symbol:",
                    result["symbol"] or "N/A"
                )

                print(
                    f"Lines: {result['start_line']}"
                    f"-{result['end_line']}"
                )

                print("\nContent:")
                print(result["content"])

    except requests.RequestException as error:

        print(f"\nQdrant or network error: {error}")

    except ValueError as error:

        print(f"\nValidation error: {error}")

    finally:

        store.close()
