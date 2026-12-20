
import math
import time

import numpy as np

from langchain_ollama import OllamaEmbeddings


EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIMENSION = 768
EMBEDDING_BATCH_SIZE = 16

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbeddingService:

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        dimension: int = EMBEDDING_DIMENSION,
        batch_size: int = EMBEDDING_BATCH_SIZE
    ):

        if dimension <= 0:
            raise ValueError(
                "Embedding dimension must be positive."
            )

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size

        self.model = OllamaEmbeddings(
            model=self.model_name
        )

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
                "Embedding contains invalid numerical values."
            )

        if not any(vector):

            raise ValueError(
                "Embedding is a zero vector."
            )

    def prepare_chunk_text(
        self,
        chunk: dict
    ) -> str:

        return (
            f"File: {chunk['path']}\n"
            f"Language: {chunk['language']}\n"
            f"Type: {chunk['chunk_type']}\n"
            f"Symbol: {chunk['symbol'] or 'N/A'}\n\n"
            f"{chunk['content']}"
        )

    def embed_query(
        self,
        query: str
    ) -> list[float]:

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty."
            )

        vector = self.model.embed_query(
            QUERY_PREFIX + query
        )

        self._validate_vector(vector)

        return vector

    def embed_documents(
        self,
        documents: list[str]
    ) -> list[list[float]]:

        if not documents:
            return []

        if any(
            not document.strip()
            for document in documents
        ):

            raise ValueError(
                "Documents cannot be empty."
            )

        embeddings = []

        for start in range(
            0,
            len(documents),
            self.batch_size
        ):

            batch = documents[
                start:start + self.batch_size
            ]

            prepared_batch = [
                DOCUMENT_PREFIX + document
                for document in batch
            ]

            batch_embeddings = (
                self.model.embed_documents(
                    prepared_batch
                )
            )

            if len(batch_embeddings) != len(batch):

                raise ValueError(
                    "Embedding count does not match "
                    "document count."
                )

            for vector in batch_embeddings:

                self._validate_vector(vector)

            embeddings.extend(batch_embeddings)

        return embeddings

    def embed_chunks(
        self,
        chunks: list[dict]
    ) -> list[dict]:

        if not chunks:
            return []

        documents = [
            self.prepare_chunk_text(chunk)
            for chunk in chunks
        ]

        vectors = self.embed_documents(
            documents
        )

        embedded_chunks = []

        for chunk, vector in zip(
            chunks,
            vectors,
            strict=True
        ):

            embedded_chunks.append({
                **chunk,
                "embedding": vector,
                "embedding_model": self.model_name,
                "embedding_dimension": self.dimension
            })

        return embedded_chunks

    @staticmethod
    def cosine_similarity(
        vector_a: list[float],
        vector_b: list[float]
    ) -> float:

        a = np.asarray(
            vector_a,
            dtype=np.float64
        )

        b = np.asarray(
            vector_b,
            dtype=np.float64
        )

        if a.ndim != 1 or b.ndim != 1:

            raise ValueError(
                "Inputs must be one-dimensional vectors."
            )

        if a.shape != b.shape:

            raise ValueError(
                "Vectors must have the same dimensions."
            )

        if not (
            np.isfinite(a).all()
            and np.isfinite(b).all()
        ):

            raise ValueError(
                "Vectors contain invalid numerical values."
            )

        denominator = (
            np.linalg.norm(a)
            * np.linalg.norm(b)
        )

        if denominator == 0:

            raise ValueError(
                "Cosine similarity is undefined "
                "for zero vectors."
            )

        score = np.dot(a, b) / denominator

        return float(
            np.clip(score, -1.0, 1.0)
        )


if __name__ == "__main__":

    from app.ingestion.repository_loader import (
        RepositoryLoader
    )

    from app.parsers.code_parser import CodeParser

    from app.rag.chunker import CodeChunker

    loader = RepositoryLoader()
    parser = CodeParser()
    chunker = CodeChunker()
    embedding_service = EmbeddingService()

    repo_url = input(
        "Enter GitHub repository URL: "
    )

    repository = loader.load_repository(
        repo_url
    )

    parsed_repository = parser.parse_repository(
        repository
    )

    chunks = chunker.chunk_repository(
        parsed_repository
    )

    if not chunks:

        print("No chunks available for embedding.")

        raise SystemExit(0)

    print("\nGenerating repository embeddings...")
    print("Model:", embedding_service.model_name)
    print("Chunks:", len(chunks))

    start_time = time.perf_counter()

    embedded_chunks = (
        embedding_service.embed_chunks(chunks)
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 50)
    print("REPOSITORY EMBEDDING SUMMARY")
    print("=" * 50)

    print("Repository:", repository["repository"])

    print("Embedding Model:", EMBEDDING_MODEL)

    print("Total Chunks:", len(chunks))

    print(
        "Embedded Chunks:",
        len(embedded_chunks)
    )

    print(
        "Embedding Dimensions:",
        len(embedded_chunks[0]["embedding"])
    )

    print(
        "Embedding Matrix Shape:",
        np.asarray([
            chunk["embedding"]
            for chunk in embedded_chunks
        ]).shape
    )

    print(
        "Embedding Time:",
        round(elapsed_time, 2),
        "seconds"
    )

    print(
        "Average Time Per Chunk:",
        round(
            elapsed_time / len(embedded_chunks),
            3
        ),
        "seconds"
    )

    sample = embedded_chunks[0]

    print("\n" + "=" * 50)
    print("SAMPLE EMBEDDED CHUNK")
    print("=" * 50)

    print("File:", sample["path"])

    print("Type:", sample["chunk_type"])

    print("Chunk ID:", sample["chunk_id"])

    print(
        "Lines:",
        f"{sample['start_line']}-"
        f"{sample['end_line']}"
    )

    print(
        "First 10 Embedding Values:",
        sample["embedding"][:10]
    )

    print(
        "Vector Norm:",
        round(
            float(
                np.linalg.norm(
                    sample["embedding"]
                )
            ),
            6
        )
    )

    print("\n" + "=" * 50)
    print("EMBEDDING VALIDATION")
    print("=" * 50)

    print(
        "All Chunks Embedded:",
        len(embedded_chunks) == len(chunks)
    )

    print(
        "All Dimensions Valid:",
        all(
            len(chunk["embedding"])
            == EMBEDDING_DIMENSION
            for chunk in embedded_chunks
        )
    )

    print(
        "All Values Finite:",
        all(
            math.isfinite(value)
            for chunk in embedded_chunks
            for value in chunk["embedding"]
        )
    )

    print("\n" + "=" * 50)
    print("SEMANTIC SEARCH EXPERIMENT")
    print("=" * 50)

    print("Enter 'exit' to stop.\n")

    while True:

        query = input("Query: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        query_vector = (
            embedding_service.embed_query(query)
        )

        results = []

        for chunk in embedded_chunks:

            similarity = (
                embedding_service.cosine_similarity(
                    query_vector,
                    chunk["embedding"]
                )
            )

            results.append({
                "chunk": chunk,
                "similarity": similarity
            })

        results.sort(
            key=lambda result: result["similarity"],
            reverse=True
        )

        print("\nTop 3 Relevant Chunks:")

        for rank, result in enumerate(
            results[:3],
            start=1
        ):

            chunk = result["chunk"]

            print("\n" + "-" * 50)

            print("Rank:", rank)

            print("File:", chunk["path"])

            print("Type:", chunk["chunk_type"])

            print(
                "Symbol:",
                chunk["symbol"] or "N/A"
            )

            print(
                "Lines:",
                f"{chunk['start_line']}-"
                f"{chunk['end_line']}"
            )

            print(
                "Similarity:",
                round(result["similarity"], 4)
            )

            print("\nContent Preview:")

            print(chunk["content"][:400])

        print()
