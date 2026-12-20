
import time
import unittest

from app.rag.vector_store import VectorStore
from app.rag.keyword_search import BM25KeywordSearch


REPOSITORY = "kiniramnath21/Netflix_Show_Clustering"
BRANCH = "main"


class TestVectorStoreIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.store = VectorStore()

        cls.expected_count = cls.store.count_points(
            repository=REPOSITORY,
            branch=BRANCH
        )

        if cls.expected_count == 0:

            cls.store.close()

            raise RuntimeError(
                "The test repository has not been indexed."
            )

        start_time = time.perf_counter()

        cls.chunks = cls.store.get_repository_chunks(
            repository=REPOSITORY,
            branch=BRANCH,
            batch_size=10
        )

        retrieval_time = (
            time.perf_counter() - start_time
        )

        print("\nQDRANT PAYLOAD RETRIEVAL")
        print("-" * 60)

        print("Repository:", REPOSITORY)
        print("Branch:", BRANCH)
        print("Expected chunks:", cls.expected_count)
        print("Retrieved chunks:", len(cls.chunks))

        print(
            f"Retrieval time: "
            f"{retrieval_time:.4f} seconds"
        )

        print("Pagination batch size: 10")

    @classmethod
    def tearDownClass(cls):

        cls.store.close()

    def test_chunk_count(self):

        self.assertEqual(
            len(self.chunks),
            self.expected_count
        )

    def test_unique_chunk_ids(self):

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids))
        )

    def test_repository_isolation(self):

        for chunk in self.chunks:

            self.assertEqual(
                chunk["repository"],
                REPOSITORY
            )

            self.assertEqual(
                chunk["branch"],
                BRANCH
            )

    def test_required_metadata(self):

        required_fields = {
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
            "embedding_model",
            "embedding_dimension"
        }

        for chunk in self.chunks:

            self.assertTrue(
                required_fields.issubset(
                    chunk.keys()
                )
            )

    def test_nonempty_content(self):

        for chunk in self.chunks:

            self.assertTrue(
                chunk["content"].strip()
            )

    def test_payload_only(self):

        for chunk in self.chunks:

            self.assertNotIn(
                "embedding",
                chunk
            )

            self.assertNotIn(
                "vector",
                chunk
            )

    def test_file_filter(self):

        chunks = self.store.get_repository_chunks(
            repository=REPOSITORY,
            branch=BRANCH,
            path="clustering.py",
            batch_size=3
        )

        expected_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
            if chunk["path"] == "clustering.py"
        }

        actual_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        self.assertTrue(expected_ids)

        self.assertEqual(
            actual_ids,
            expected_ids
        )

    def test_language_filter(self):

        chunks = self.store.get_repository_chunks(
            repository=REPOSITORY,
            branch=BRANCH,
            language="python",
            batch_size=5
        )

        expected_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
            if chunk["language"] == "python"
        }

        actual_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        self.assertTrue(expected_ids)

        self.assertEqual(
            actual_ids,
            expected_ids
        )

    def test_unknown_repository(self):

        chunks = self.store.get_repository_chunks(
            repository="test-owner/nonexistent-repository",
            branch="main"
        )

        self.assertEqual(chunks, [])

    def test_bm25_from_qdrant(self):

        keyword_search = BM25KeywordSearch()

        keyword_search.build_index(
            self.chunks
        )

        stats = keyword_search.get_index_stats()

        self.assertEqual(
            stats["total_documents"],
            self.expected_count
        )

        results = keyword_search.search(
            query="get_recommendations",
            top_k=3
        )

        self.assertTrue(results)

        self.assertEqual(
            results[0]["symbol"],
            "get_recommendations"
        )

        self.assertEqual(
            results[0]["path"],
            "app.py"
        )

        print("\nBM25 FROM QDRANT PAYLOADS")
        print("-" * 60)

        print(
            "Indexed documents:",
            stats["total_documents"]
        )

        print(
            "Vocabulary size:",
            stats["vocabulary_size"]
        )

        print(
            "Total tokens:",
            stats["total_tokens"]
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(
                f"{rank}. "
                f"{result['path']} | "
                f"{result['symbol'] or 'N/A'} | "
                f"BM25: {result['bm25_score']:.4f}"
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
