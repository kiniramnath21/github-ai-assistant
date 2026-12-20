import math
import time

import requests

from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import VectorStore
from app.rag.keyword_search import BM25KeywordSearch
from app.rag.rank_fusion import ReciprocalRankFusion
from app.rag.reranker import CodeAwareReranker
from app.rag.enhanced_reranker import EnhancedCodeAwareReranker
from app.rag.query_analyzer import QueryAnalyzer


DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 10
DEFAULT_SEMANTIC_WEIGHT = 0.6
DEFAULT_KEYWORD_WEIGHT = 0.4
DEFAULT_RRF_K = 1


class HybridRetriever:

    def __init__(
        self,
        repository: str,
        branch: str,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
        rrf_k: int = DEFAULT_RRF_K,
        enable_reranking: bool = True,
        reranker_weights: dict | None = None,
        enable_adaptive_weighting: bool = False,
        reranker_type: str = "auto"
    ):

        if not repository.strip():
            raise ValueError(
                "Repository cannot be empty."
            )

        if not branch.strip():
            raise ValueError(
                "Branch cannot be empty."
            )

        if (
            not isinstance(candidate_k, int)
            or isinstance(candidate_k, bool)
            or candidate_k <= 0
        ):
            raise ValueError(
                "candidate_k must be a positive integer."
            )

        weights = [
            semantic_weight,
            keyword_weight
        ]

        if any(
            not math.isfinite(weight)
            or weight < 0
            for weight in weights
        ):
            raise ValueError(
                "Retrieval weights must be finite "
                "and nonnegative."
            )

        if sum(weights) == 0:
            raise ValueError(
                "At least one retrieval weight "
                "must be positive."
            )

        if not isinstance(enable_reranking, bool):
            raise ValueError(
                "enable_reranking must be a boolean."
            )

        if not isinstance(enable_adaptive_weighting, bool):
            raise ValueError("enable_adaptive_weighting must be a boolean.")
        if reranker_type not in ("auto", "original", "enhanced"):
            raise ValueError("Invalid reranker_type.")
        if reranker_type == "auto":
            # Preserve the historical evaluation configuration.
            reranker_type = (
                "original" if rrf_k == 60 and not enable_adaptive_weighting
                else "enhanced"
            )
        if enable_adaptive_weighting and reranker_type == "original":
            raise ValueError("Adaptive weighting requires the enhanced reranker.")
        self.enable_adaptive_weighting = enable_adaptive_weighting
        self.reranker_type = reranker_type
        self.query_analyzer = QueryAnalyzer()

        self.repository = repository.strip()
        self.branch = branch.strip()

        self.candidate_k = candidate_k

        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

        self.enable_reranking = enable_reranking

        self.embedding_service = EmbeddingService()

        self.keyword_search = BM25KeywordSearch()

        self.rank_fusion = ReciprocalRankFusion(
            k=rrf_k
        )

        self.reranker = (
            CodeAwareReranker(weights=reranker_weights)
            if self.reranker_type == "original"
            else EnhancedCodeAwareReranker(weights=reranker_weights)
        )

        self.vector_store = VectorStore(
            dimension=self.embedding_service.dimension,
            embedding_model=(
                self.embedding_service.model_name
            )
        )

        self.initialized = False
        self.initialization_time = 0.0
        self.indexed_chunk_ids = set()

    # --------------------------------------------------
    # Repository initialization
    # --------------------------------------------------

    def initialize(self) -> dict:

        self.initialized = False

        start_time = time.perf_counter()

        if not self.vector_store.collection_exists():

            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Index a repository before searching."
            )

        chunks = (
            self.vector_store.get_repository_chunks(
                repository=self.repository,
                branch=self.branch
            )
        )

        if not chunks:

            raise ValueError(
                f"No indexed chunks found for "
                f"{self.repository} "
                f"on branch {self.branch}."
            )

        expected_count = (
            self.vector_store.count_points(
                repository=self.repository,
                branch=self.branch
            )
        )

        if len(chunks) != expected_count:

            raise RuntimeError(
                "Retrieved chunk count does not "
                "match the stored point count."
            )

        self.keyword_search.build_index(chunks)

        self.indexed_chunk_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        self.initialized = True

        self.initialization_time = (
            time.perf_counter() - start_time
        )

        return self.get_retriever_stats()

    def _ensure_initialized(self) -> None:

        if not self.initialized:

            raise RuntimeError(
                "Initialize the hybrid retriever "
                "before searching."
            )

    # --------------------------------------------------
    # Query validation
    # --------------------------------------------------

    def _validate_search(
        self,
        query: str,
        top_k: int
    ) -> str:

        self._ensure_initialized()

        if not isinstance(query, str) or not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):

            raise ValueError(
                "top_k must be a positive integer."
            )

        return query.strip()

    # --------------------------------------------------
    # Semantic retrieval
    # --------------------------------------------------

    def semantic_search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        language: str | None = None,
        path: str | None = None
    ) -> list[dict]:

        query = self._validate_search(
            query,
            top_k
        )

        query_vector = (
            self.embedding_service.embed_query(query)
        )

        results = self.vector_store.search(
            query_vector=query_vector,
            repository=self.repository,
            branch=self.branch,
            top_k=top_k,
            language=language,
            path=path
        )

        for result in results:

            if (
                result["chunk_id"]
                not in self.indexed_chunk_ids
            ):

                raise RuntimeError(
                    "Repository index has changed. "
                    "Reinitialize the hybrid retriever."
                )

        return results

    # --------------------------------------------------
    # Keyword retrieval
    # --------------------------------------------------

    def lexical_search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        language: str | None = None,
        path: str | None = None
    ) -> list[dict]:

        query = self._validate_search(
            query,
            top_k
        )

        return self.keyword_search.search(
            query=query,
            top_k=top_k,
            language=language,
            path=path
        )

    # --------------------------------------------------
    # Hybrid retrieval with optional reranking
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        language: str | None = None,
        path: str | None = None,
        include_diagnostics: bool = False,
        enable_reranking: bool | None = None
    ) -> dict:

        query = self._validate_search(
            query,
            top_k
        )

        if (
            enable_reranking is not None
            and not isinstance(enable_reranking, bool)
        ):
            raise ValueError(
                "enable_reranking must be a boolean "
                "or None."
            )

        use_reranking = (
            self.enable_reranking
            if enable_reranking is None
            else enable_reranking
        )

        total_start = time.perf_counter()
        analysis_start = time.perf_counter()
        query_analysis = self.query_analyzer.analyze(query)
        semantic_weight = self.semantic_weight
        keyword_weight = self.keyword_weight
        rrf_k = self.rank_fusion.k
        if self.enable_adaptive_weighting:
            semantic_weight = query_analysis["semantic_weight"]
            keyword_weight = query_analysis["keyword_weight"]
            rrf_k = query_analysis["rrf_k"]
        fusion = ReciprocalRankFusion(k=rrf_k)
        analysis_time = time.perf_counter() - analysis_start

        candidate_k = max(
            self.candidate_k,
            top_k
        )

        semantic_results = []
        keyword_results = []

        semantic_time = 0.0
        keyword_time = 0.0
        reranking_time = 0.0

        # ----------------------------------------------
        # Stage 1: Semantic retrieval
        # ----------------------------------------------

        if semantic_weight > 0:

            start_time = time.perf_counter()

            semantic_results = self.semantic_search(
                query=query,
                top_k=candidate_k,
                language=language,
                path=path
            )

            semantic_time = (
                time.perf_counter() - start_time
            )

        # ----------------------------------------------
        # Stage 2: Keyword retrieval
        # ----------------------------------------------

        if keyword_weight > 0:

            start_time = time.perf_counter()

            keyword_results = self.lexical_search(
                query=query,
                top_k=candidate_k,
                language=language,
                path=path
            )

            keyword_time = (
                time.perf_counter() - start_time
            )

        # ----------------------------------------------
        # Stage 3: Candidate statistics
        # ----------------------------------------------

        semantic_ids = {
            result["chunk_id"]
            for result in semantic_results
        }

        keyword_ids = {
            result["chunk_id"]
            for result in keyword_results
        }

        shared_ids = semantic_ids & keyword_ids

        unique_candidate_ids = (
            semantic_ids | keyword_ids
        )

        # ----------------------------------------------
        # Stage 4: Reciprocal Rank Fusion
        #
        # Retain the entire unique candidate pool.
        # ----------------------------------------------

        start_time = time.perf_counter()

        fused_results = fusion.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            top_k=max(
                1,
                len(unique_candidate_ids)
            ),
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight
        )

        fusion_time = (
            time.perf_counter() - start_time
        )

        # ----------------------------------------------
        # Stage 5: Optional code-aware reranking
        # ----------------------------------------------

        if use_reranking:

            start_time = time.perf_counter()

            reranker_options = {}
            if self.reranker_type == "enhanced":
                reranker_options = {
                    "rrf_k": rrf_k,
                    "semantic_weight": semantic_weight,
                    "keyword_weight": keyword_weight,
                }
            reranked_results = self.reranker.rerank(
                query=query,
                results=fused_results,
                top_k=top_k,
                **reranker_options,
            )

            final_results = [
                {
                    **result,
                    "score": result["rerank_score"],
                    "retrieval_method": (
                        "hybrid_reranked"
                    )
                }
                for result in reranked_results
            ]

            reranking_time = (
                time.perf_counter() - start_time
            )

        else:

            final_results = [
                {
                    **result,
                    "original_rank": rank,
                    "retrieval_method": "hybrid_rrf"
                }
                for rank, result in enumerate(
                    fused_results[:top_k],
                    start=1
                )
            ]

        # ----------------------------------------------
        # Stage 6: Final response
        # ----------------------------------------------

        total_time = (
            time.perf_counter() - total_start
        )

        response = {
            "query": query,
            "repository": self.repository,
            "branch": self.branch,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "reranking_enabled": use_reranking,
            "reranker_type": self.reranker_type,
            "adaptive_weighting_enabled": self.enable_adaptive_weighting,
            "query_analysis": query_analysis,
            "effective_configuration": {
                "semantic_weight": semantic_weight,
                "keyword_weight": keyword_weight,
                "rrf_k": rrf_k,
            },
            "results": final_results,
            "statistics": {
                "semantic_candidates": len(
                    semantic_results
                ),
                "keyword_candidates": len(
                    keyword_results
                ),
                "shared_candidates": len(
                    shared_ids
                ),
                "unique_candidates": len(
                    unique_candidate_ids
                ),
                "fused_candidates": len(
                    fused_results
                ),
                "returned_results": len(
                    final_results
                )
            },
            "timings": {
                "query_analysis_seconds": analysis_time,
                "semantic_seconds": semantic_time,
                "keyword_seconds": keyword_time,
                "fusion_seconds": fusion_time,
                "reranking_seconds": reranking_time,
                "total_seconds": total_time
            }
        }

        if include_diagnostics:

            response["semantic_results"] = (
                semantic_results
            )

            response["keyword_results"] = (
                keyword_results
            )

            response["fused_results"] = (
                fused_results
            )

        return response

    # --------------------------------------------------
    # Retriever statistics
    # --------------------------------------------------

    def get_retriever_stats(self) -> dict:

        keyword_stats = (
            self.keyword_search.get_index_stats()
        )

        return {
            "repository": self.repository,
            "branch": self.branch,
            "initialized": self.initialized,
            "indexed_chunks": (
                keyword_stats["total_documents"]
            ),
            "vocabulary_size": (
                keyword_stats["vocabulary_size"]
            ),
            "total_tokens": (
                keyword_stats["total_tokens"]
            ),
            "embedding_model": (
                self.embedding_service.model_name
            ),
            "embedding_dimension": (
                self.embedding_service.dimension
            ),
            "candidate_k": self.candidate_k,
            "semantic_weight": self.semantic_weight,
            "keyword_weight": self.keyword_weight,
            "rrf_k": self.rank_fusion.k,
            "reranking_enabled": (
                self.enable_reranking
            ),
            "reranker_type": self.reranker_type,
            "adaptive_weighting_enabled": self.enable_adaptive_weighting,
            "reranker_weights": dict(
                self.reranker.weights
            ),
            "initialization_seconds": (
                self.initialization_time
            )
        }

    # --------------------------------------------------
    # Connection cleanup
    # --------------------------------------------------

    def close(self) -> None:

        self.vector_store.close()

        self.initialized = False


# ======================================================
# HYBRID RETRIEVER SMOKE TEST
# ======================================================

if __name__ == "__main__":

    REPOSITORY = (
        "kiniramnath21/Netflix_Show_Clustering"
    )

    BRANCH = "main"

    retriever = HybridRetriever(
        repository=REPOSITORY,
        branch=BRANCH,
        candidate_k=10,
        enable_reranking=True,
        reranker_type="enhanced"
    )

    try:

        print("\nHYBRID RETRIEVER INITIALIZATION")
        print("-" * 60)

        stats = retriever.initialize()

        print("Reranker:", stats["reranker_type"])
        print("Repository:", stats["repository"])
        print("Branch:", stats["branch"])
        print("Initialized:", stats["initialized"])
        print("Indexed chunks:", stats["indexed_chunks"])
        print("Vocabulary size:", stats["vocabulary_size"])
        print("Total tokens:", stats["total_tokens"])
        print("Embedding model:", stats["embedding_model"])
        print(
            "Embedding dimension:",
            stats["embedding_dimension"]
        )
        print("Candidate K:", stats["candidate_k"])
        print("Semantic weight:", stats["semantic_weight"])
        print("Keyword weight:", stats["keyword_weight"])
        print("RRF constant:", stats["rrf_k"])
        print(
            "Reranking enabled:",
            stats["reranking_enabled"]
        )
        print(
            "Reranker weights:",
            stats["reranker_weights"]
        )

        print(
            f"Initialization time: "
            f"{stats['initialization_seconds']:.4f}s"
        )

        print("\nHYBRID RETRIEVAL WITH RERANKING")
        print("-" * 60)

        print("Enter a query to search the repository.")
        print("Type 'exit' to stop.")

        while True:

            query = input("\nQuery: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            response = retriever.search(
                query=query,
                top_k=5,
                include_diagnostics=True
            )

            print("Query intent:", response["query_analysis"]["intent"])
            print("Effective configuration:", response["effective_configuration"])
            print("Reranker:", response["reranker_type"])
            statistics = response["statistics"]
            timings = response["timings"]

            print("\nRETRIEVAL STATISTICS")
            print("-" * 60)

            print(
                "Semantic candidates:",
                statistics["semantic_candidates"]
            )

            print(
                "Keyword candidates:",
                statistics["keyword_candidates"]
            )

            print(
                "Shared candidates:",
                statistics["shared_candidates"]
            )

            print(
                "Unique candidates:",
                statistics["unique_candidates"]
            )

            print(
                "Fused candidates:",
                statistics["fused_candidates"]
            )

            print(
                "Returned results:",
                statistics["returned_results"]
            )

            print("\nRETRIEVAL TIMINGS")
            print("-" * 60)

            print(
                f"Semantic retrieval: "
                f"{timings['semantic_seconds']:.6f}s"
            )

            print(
                f"Keyword retrieval: "
                f"{timings['keyword_seconds']:.6f}s"
            )

            print(
                f"Rank fusion: "
                f"{timings['fusion_seconds']:.6f}s"
            )

            print(
                f"Reranking: "
                f"{timings['reranking_seconds']:.6f}s"
            )

            print(
                f"Total retrieval: "
                f"{timings['total_seconds']:.6f}s"
            )

            # ------------------------------------------
            # Compare all four retrieval strategies
            # ------------------------------------------

            print("\nSEMANTIC TOP 5")
            print("-" * 60)

            for rank, result in enumerate(
                response["semantic_results"][:5],
                start=1
            ):

                print(
                    f"{rank}. "
                    f"{result['path']} | "
                    f"{result['symbol'] or 'N/A'} | "
                    f"Lines {result['start_line']}"
                    f"-{result['end_line']} | "
                    f"Score: {result['score']:.4f}"
                )

            print("\nKEYWORD TOP 5")
            print("-" * 60)

            for rank, result in enumerate(
                response["keyword_results"][:5],
                start=1
            ):

                print(
                    f"{rank}. "
                    f"{result['path']} | "
                    f"{result['symbol'] or 'N/A'} | "
                    f"Lines {result['start_line']}"
                    f"-{result['end_line']} | "
                    f"BM25: {result['bm25_score']:.4f}"
                )

            print("\nHYBRID TOP 5 BEFORE RERANKING")
            print("-" * 60)

            for rank, result in enumerate(
                response["fused_results"][:5],
                start=1
            ):

                print(
                    f"{rank}. "
                    f"{result['path']} | "
                    f"{result['symbol'] or 'N/A'} | "
                    f"Lines {result['start_line']}"
                    f"-{result['end_line']} | "
                    f"RRF: {result['rrf_score']:.6f}"
                )

            print("\nHYBRID TOP 5 AFTER RERANKING")
            print("-" * 60)

            for rank, result in enumerate(
                response["results"],
                start=1
            ):

                original_rank = result["original_rank"]

                rank_change = original_rank - rank

                print(
                    f"{rank}. "
                    f"{result['path']} | "
                    f"{result['symbol'] or 'N/A'} | "
                    f"Lines {result['start_line']}"
                    f"-{result['end_line']} | "
                    f"Score: {result['score']:.6f} | "
                    f"Previous rank: {original_rank} | "
                    f"Change: {rank_change:+d}"
                )

            # ------------------------------------------
            # Detailed final results
            # ------------------------------------------

            print("\nDETAILED RERANKED RESULTS")
            print("-" * 60)

            for rank, result in enumerate(
                response["results"],
                start=1
            ):

                print("\n" + "=" * 60)

                print("Rank:", rank)
                print(
                    "Original rank:",
                    result["original_rank"]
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

                print(
                    "Semantic rank:",
                    result["semantic_rank"]
                )

                print(
                    "Keyword rank:",
                    result["keyword_rank"]
                )

                print(
                    "Semantic score:",
                    result["semantic_score"]
                )

                print(
                    "BM25 score:",
                    result["bm25_score"]
                )

                print(
                    f"RRF score: "
                    f"{result['rrf_score']:.6f}"
                )

                print(
                    f"Reranking bonus: "
                    f"{result.get('rerank_bonus', 0):.6f}"
                )

                print(
                    f"Final score: "
                    f"{result['score']:.6f}"
                )

                print(
                    "Query intent:",
                    result.get("query_intent", "N/A")
                )

                print(
                    "Reranking signals:",
                    result.get("rerank_signals", {})
                )

                print(
                    "Matched methods:",
                    result["matched_methods"]
                )

                print("\nContent:")
                print(result["content"])

            # ------------------------------------------
            # Per-query validation
            # ------------------------------------------

            print("\nRETRIEVAL VALIDATION")
            print("-" * 60)

            final_results = response["results"]

            final_ids = {
                result["chunk_id"]
                for result in final_results
            }

            fused_ids = {
                result["chunk_id"]
                for result in response["fused_results"]
            }

            validations = {
                "Unique final chunks": (
                    len(final_ids) == len(final_results)
                ),
                "Top-K respected": (
                    len(final_results) <= 5
                ),
                "Full candidate pool retained": (
                    len(fused_ids)
                    == statistics["unique_candidates"]
                ),
                "Final results from candidate pool": (
                    final_ids.issubset(fused_ids)
                ),
                "Repository scope preserved": all(
                    result["repository"] == REPOSITORY
                    and result["branch"] == BRANCH
                    for result in final_results
                ),
                "Descending final scores": all(
                    final_results[i]["score"]
                    >= final_results[i + 1]["score"]
                    for i in range(
                        len(final_results) - 1
                    )
                ),
                "RRF scores preserved": all(
                    result["rrf_score"]
                    == original["rrf_score"]
                    for result in final_results
                    for original in response["fused_results"]
                    if result["chunk_id"]
                    == original["chunk_id"]
                )
            }

            for name, passed in validations.items():

                print(f"{name}: {passed}")

            print(
                f"\nValidations passed: "
                f"{sum(validations.values())}"
                f"/{len(validations)}"
            )

            assert all(validations.values()), (
                "Retrieval validation failed."
            )

    except requests.RequestException as error:

        print(f"\nNetwork error: {error}")

    except (ValueError, RuntimeError) as error:

        print(f"\nRetriever error: {error}")

    finally:

        retriever.close()
