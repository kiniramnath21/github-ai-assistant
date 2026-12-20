
import math


DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 5


class ReciprocalRankFusion:

    def __init__(
        self,
        k: int = DEFAULT_RRF_K
    ):

        if not isinstance(k, int) or k <= 0:
            raise ValueError(
                "RRF constant k must be a positive integer."
            )

        self.k = k

    def fuse(
        self,
        semantic_results: list[dict],
        keyword_results: list[dict],
        top_k: int = DEFAULT_TOP_K,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        weights = [
            semantic_weight,
            keyword_weight
        ]

        if any(
            not math.isfinite(weight) or weight < 0
            for weight in weights
        ):
            raise ValueError(
                "Weights must be finite and nonnegative."
            )

        if sum(weights) == 0:
            raise ValueError(
                "At least one weight must be positive."
            )

        # Ensure that results belong to one
        # repository and branch.
        scopes = {
            (result["repository"], result["branch"])
            for result in (
                semantic_results + keyword_results
            )
        }

        if len(scopes) > 1:
            raise ValueError(
                "Cannot fuse results from different "
                "repositories or branches."
            )

        fused_results = {}

        ranked_lists = [
            (
                "semantic",
                semantic_results,
                semantic_weight
            ),
            (
                "keyword",
                keyword_results,
                keyword_weight
            )
        ]

        for method, results, weight in ranked_lists:

            if weight == 0:
                continue

            seen_chunk_ids = set()

            for rank, result in enumerate(
                results,
                start=1
            ):

                chunk_id = result["chunk_id"]

                # Prevent duplicate contributions
                # within the same retrieval list.
                if chunk_id in seen_chunk_ids:
                    continue

                seen_chunk_ids.add(chunk_id)

                if chunk_id not in fused_results:

                    fused_results[chunk_id] = {
                        **result,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "semantic_score": None,
                        "bm25_score": None,
                        "rrf_score": 0.0,
                        "matched_methods": []
                    }

                fused = fused_results[chunk_id]

                contribution = (
                    weight / (self.k + rank)
                )

                fused["rrf_score"] += contribution

                fused["matched_methods"].append(
                    method
                )

                if method == "semantic":

                    fused["semantic_rank"] = rank

                    fused["semantic_score"] = (
                        result.get("score")
                    )

                else:

                    fused["keyword_rank"] = rank

                    fused["bm25_score"] = (
                        result.get(
                            "bm25_score",
                            result.get("score")
                        )
                    )

        ranked_results = sorted(
            fused_results.values(),
            key=lambda result: (
                -result["rrf_score"],
                -len(result["matched_methods"]),
                result["chunk_id"]
            )
        )

        final_results = []

        for result in ranked_results[:top_k]:

            final_results.append({
                **result,
                "score": result["rrf_score"],
                "retrieval_method": "rrf"
            })

        return final_results


if __name__ == "__main__":

    def make_result(
        chunk_id,
        path,
        symbol,
        score
    ):

        return {
            "chunk_id": chunk_id,
            "repository": (
                "kiniramnath21/Netflix_Show_Clustering"
            ),
            "branch": "main",
            "path": path,
            "symbol": symbol,
            "score": score
        }

    semantic_results = [
        make_result(
            "chunk_a",
            "clustering.py",
            "apply_pca",
            0.7636
        ),
        make_result(
            "chunk_b",
            "README.md",
            "Lines 81-122",
            0.6924
        ),
        make_result(
            "chunk_c",
            "clustering.py",
            "prepare_clustering_data",
            0.6275
        )
    ]

    keyword_results = [
        make_result(
            "chunk_d",
            "README.md",
            "Lines 21-52",
            10.0317
        ),
        make_result(
            "chunk_a",
            "clustering.py",
            "apply_pca",
            9.8789
        ),
        make_result(
            "chunk_b",
            "README.md",
            "Lines 81-122",
            8.5127
        )
    ]

    fusion = ReciprocalRankFusion(k=60)

    print("\nSEMANTIC SEARCH RESULTS")
    print("-" * 60)

    for rank, result in enumerate(
        semantic_results,
        start=1
    ):

        print(
            f"{rank}. "
            f"{result['path']} | "
            f"{result['symbol']} | "
            f"Score: {result['score']:.4f}"
        )

    print("\nKEYWORD SEARCH RESULTS")
    print("-" * 60)

    for rank, result in enumerate(
        keyword_results,
        start=1
    ):

        print(
            f"{rank}. "
            f"{result['path']} | "
            f"{result['symbol']} | "
            f"Score: {result['score']:.4f}"
        )

    print("\nRECIPROCAL RANK FUSION")
    print("-" * 60)

    results = fusion.fuse(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        top_k=5
    )

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\nRank: {rank}")
        print("File:", result["path"])
        print("Symbol:", result["symbol"])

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
            "Matched methods:",
            result["matched_methods"]
        )

    print("\nVALIDATION TESTS")
    print("-" * 60)

    print(
        "Correct top result:",
        results[0]["chunk_id"] == "chunk_a"
    )

    print(
        "Unique fused chunks:",
        len(results) == len({
            result["chunk_id"]
            for result in results
        })
    )

    print(
        "Expected result count:",
        len(results) == 4
    )

    print(
        "Correct RRF calculation:",
        math.isclose(
            results[0]["rrf_score"],
            1 / 61 + 1 / 62
        )
    )

    print(
        "Original inputs unchanged:",
        semantic_results[0]["score"] == 0.7636
        and keyword_results[0]["score"] == 10.0317
    )

    empty_results = fusion.fuse(
        semantic_results=[],
        keyword_results=[]
    )

    print(
        "Empty result handling:",
        empty_results == []
    )

    semantic_only = fusion.fuse(
        semantic_results=semantic_results,
        keyword_results=[]
    )

    print(
        "Semantic-only fallback:",
        [r["chunk_id"] for r in semantic_only]
        == ["chunk_a", "chunk_b", "chunk_c"]
    )

    keyword_only = fusion.fuse(
        semantic_results=[],
        keyword_results=keyword_results
    )

    print(
        "Keyword-only fallback:",
        [r["chunk_id"] for r in keyword_only]
        == ["chunk_d", "chunk_a", "chunk_b"]
    )

    duplicate_results = fusion.fuse(
        semantic_results=[
            semantic_results[0],
            semantic_results[0]
        ],
        keyword_results=[]
    )

    print(
        "Duplicate contribution prevention:",
        len(duplicate_results) == 1
        and math.isclose(
            duplicate_results[0]["rrf_score"],
            1 / 61
        )
    )

    print("\nWEIGHTED RRF TEST")
    print("-" * 60)

    weighted_results = fusion.fuse(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        semantic_weight=0.7,
        keyword_weight=0.3,
        top_k=5
    )

    for rank, result in enumerate(
        weighted_results,
        start=1
    ):

        print(
            f"{rank}. "
            f"{result['path']} | "
            f"{result['symbol']} | "
            f"RRF: {result['rrf_score']:.6f}"
        )
