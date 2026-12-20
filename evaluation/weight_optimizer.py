
import csv
import json
import statistics
import time
from pathlib import Path

from app.rag.hybrid_retriever import HybridRetriever
from app.rag.rank_fusion import ReciprocalRankFusion


# --------------------------------------------------
# Configuration
# --------------------------------------------------

REPOSITORY = "kiniramnath21/Netflix_Show_Clustering"
BRANCH = "main"

TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60

INPUT_REPORT = Path("data/evaluation/retrieval_results.json")

OUTPUT_DIRECTORY = Path("data/evaluation")

JSON_OUTPUT = OUTPUT_DIRECTORY / "weight_optimization.json"
CSV_OUTPUT = OUTPUT_DIRECTORY / "weight_optimization.csv"


WEIGHT_CONFIGURATIONS = [
    (1.0, 0.0),
    (0.9, 0.1),
    (0.8, 0.2),
    (0.7, 0.3),
    (0.6, 0.4),
    (0.5, 0.5),
    (0.3, 0.7),
    (0.1, 0.9),
    (0.0, 1.0),
]


class WeightOptimizer:

    def __init__(self):

        self.retriever = HybridRetriever(
            repository=REPOSITORY,
            branch=BRANCH,
            candidate_k=CANDIDATE_K,
            semantic_weight=1.0,
            keyword_weight=1.0,
            rrf_k=RRF_K,
        )

        self.rank_fusion = ReciprocalRankFusion(k=RRF_K)

        self.queries = []
        self.ground_truth = {}
        self.candidate_cache = {}
        self.results = []

    # --------------------------------------------------
    # Load existing evaluation dataset
    # --------------------------------------------------

    def load_evaluation_data(self):

        if not INPUT_REPORT.exists():
            raise FileNotFoundError(
                f"Evaluation report not found: {INPUT_REPORT}"
            )

        with INPUT_REPORT.open("r", encoding="utf-8") as file:
            report = json.load(file)

        self.queries = report.get("dataset", [])

        # Fallback: recover unique queries from result records.
        if not self.queries:

            unique_queries = {}

            for result in report.get("results", []):

                query_id = result["query_id"]

                unique_queries[query_id] = {
                    "id": query_id,
                    "query": result["query"],
                    "category": result.get("category", "unknown"),
                }

            self.queries = list(unique_queries.values())

        raw_ground_truth = report.get("ground_truth", {})

        if not self.queries:
            raise ValueError("No evaluation queries found.")

        if not isinstance(raw_ground_truth, dict):
            raise ValueError("Invalid ground-truth format.")

        for query in self.queries:

            query_id = query["id"]

            relevant_ids = raw_ground_truth.get(query_id)

            if not isinstance(relevant_ids, list):
                raise ValueError(
                    f"Missing or invalid ground truth for {query_id}."
                )

            if not relevant_ids:
                raise ValueError(
                    f"No relevant chunks defined for {query_id}."
                )

            if not all(
                isinstance(chunk_id, str)
                for chunk_id in relevant_ids
            ):
                raise ValueError(
                    f"Invalid chunk IDs for {query_id}."
                )

            self.ground_truth[query_id] = set(relevant_ids)

        print("\nEvaluation dataset loaded successfully.")
        print(f"Total queries: {len(self.queries)}")
        print(f"Ground-truth entries: {len(self.ground_truth)}")

    # --------------------------------------------------
    # Initialize retriever
    # --------------------------------------------------

    def initialize(self):

        stats = self.retriever.initialize()

        indexed_ids = self.retriever.indexed_chunk_ids

        # Ensure the existing benchmark still matches
        # the currently indexed repository.

        for query_id, relevant_ids in self.ground_truth.items():

            missing_ids = relevant_ids - indexed_ids

            if missing_ids:
                raise RuntimeError(
                    f"Ground truth for {query_id} contains "
                    f"{len(missing_ids)} missing indexed chunks. "
                    "The repository index may have changed."
                )

        print("\nRetriever initialized successfully.")

        for key, value in stats.items():
            print(f"{key}: {value}")

    # --------------------------------------------------
    # Cache retrieval candidates
    # --------------------------------------------------

    def cache_candidates(self):

        print("\n" + "=" * 80)
        print("RETRIEVING AND CACHING CANDIDATES")
        print("=" * 80)

        start_time = time.perf_counter()

        for index, query_data in enumerate(self.queries, start=1):

            query_id = query_data["id"]
            query = query_data["query"]

            semantic_start = time.perf_counter()

            semantic_results = self.retriever.semantic_search(
                query=query,
                top_k=CANDIDATE_K,
            )

            semantic_ms = (
                time.perf_counter() - semantic_start
            ) * 1000

            keyword_start = time.perf_counter()

            keyword_results = self.retriever.lexical_search(
                query=query,
                top_k=CANDIDATE_K,
            )

            keyword_ms = (
                time.perf_counter() - keyword_start
            ) * 1000

            semantic_ids = {
                result["chunk_id"]
                for result in semantic_results
            }

            keyword_ids = {
                result["chunk_id"]
                for result in keyword_results
            }

            candidate_ids = semantic_ids | keyword_ids

            relevant_ids = self.ground_truth[query_id]

            self.candidate_cache[query_id] = {
                "semantic_results": semantic_results,
                "keyword_results": keyword_results,
                "semantic_ms": semantic_ms,
                "keyword_ms": keyword_ms,
                "candidate_recall": (
                    len(candidate_ids & relevant_ids)
                    / len(relevant_ids)
                ),
            }

            print(
                f"\n[{index}/{len(self.queries)}] "
                f"{query_id}: {query}"
            )

            print(f"  Semantic candidates: {len(semantic_results)}")
            print(f"  BM25 candidates: {len(keyword_results)}")
            print(f"  Unique candidates: {len(candidate_ids)}")
            print(f"  Shared candidates: {len(semantic_ids & keyword_ids)}")

            print(
                "  Candidate recall: "
                f"{self.candidate_cache[query_id]['candidate_recall']:.4f}"
            )

            print(f"  Semantic latency: {semantic_ms:.3f} ms")
            print(f"  BM25 latency: {keyword_ms:.3f} ms")

        elapsed = time.perf_counter() - start_time

        print(f"\nCandidate caching completed in {elapsed:.4f} seconds.")

    # --------------------------------------------------
    # Calculate retrieval metrics
    # --------------------------------------------------

    @staticmethod
    def calculate_metrics(results, relevant_ids):

        retrieved_ids = [
            result["chunk_id"]
            for result in results[:TOP_K]
        ]

        relevant_ranks = [
            rank
            for rank, chunk_id in enumerate(retrieved_ids, start=1)
            if chunk_id in relevant_ids
        ]

        first_relevant_rank = (
            relevant_ranks[0]
            if relevant_ranks
            else None
        )

        reciprocal_rank = (
            1.0 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )

        relevant_retrieved = len(
            set(retrieved_ids) & relevant_ids
        )

        return {
            "hit_at_1": int(
                first_relevant_rank is not None
                and first_relevant_rank <= 1
            ),
            "hit_at_3": int(
                first_relevant_rank is not None
                and first_relevant_rank <= 3
            ),
            "hit_at_5": int(
                first_relevant_rank is not None
                and first_relevant_rank <= 5
            ),
            "first_relevant_rank": first_relevant_rank,
            "reciprocal_rank_at_5": reciprocal_rank,
            "precision_at_5": relevant_retrieved / TOP_K,
            "recall_at_5": relevant_retrieved / len(relevant_ids),
            "relevant_retrieved": relevant_retrieved,
        }

    # --------------------------------------------------
    # Evaluate one weight configuration
    # --------------------------------------------------

    def evaluate_configuration(
        self,
        semantic_weight,
        keyword_weight,
    ):

        query_results = []

        for query_data in self.queries:

            query_id = query_data["id"]
            cached = self.candidate_cache[query_id]

            semantic_results = cached["semantic_results"]
            keyword_results = cached["keyword_results"]

            ranking_start = time.perf_counter()

            # Preserve the original ranking for pure baselines.

            if keyword_weight == 0.0:

                ranked_results = semantic_results[:TOP_K]

            elif semantic_weight == 0.0:

                ranked_results = keyword_results[:TOP_K]

            else:

                ranked_results = self.rank_fusion.fuse(
                    semantic_results=semantic_results,
                    keyword_results=keyword_results,
                    top_k=TOP_K,
                    semantic_weight=semantic_weight,
                    keyword_weight=keyword_weight,
                )

            ranking_ms = (
                time.perf_counter() - ranking_start
            ) * 1000

            relevant_ids = self.ground_truth[query_id]

            metrics = self.calculate_metrics(
                ranked_results,
                relevant_ids,
            )

            estimated_latency = ranking_ms

            if semantic_weight > 0:
                estimated_latency += cached["semantic_ms"]

            if keyword_weight > 0:
                estimated_latency += cached["keyword_ms"]

            query_results.append({
                "query_id": query_id,
                "query": query_data["query"],
                "category": query_data.get("category", "unknown"),
                **metrics,
                "ranking_latency_ms": ranking_ms,
                "estimated_retrieval_latency_ms": estimated_latency,
                "retrieved_chunks": [
                    {
                        "rank": rank,
                        "chunk_id": result["chunk_id"],
                        "path": result["path"],
                        "symbol": result.get("symbol"),
                        "start_line": result["start_line"],
                        "end_line": result["end_line"],
                        "score": result.get("score"),
                        "relevant": result["chunk_id"] in relevant_ids,
                    }
                    for rank, result in enumerate(
                        ranked_results,
                        start=1,
                    )
                ],
            })

        summary = {
            "semantic_weight": semantic_weight,
            "keyword_weight": keyword_weight,
            "query_count": len(query_results),
            "hit_at_1": statistics.mean(
                result["hit_at_1"] for result in query_results
            ),
            "hit_at_3": statistics.mean(
                result["hit_at_3"] for result in query_results
            ),
            "hit_at_5": statistics.mean(
                result["hit_at_5"] for result in query_results
            ),
            "mrr_at_5": statistics.mean(
                result["reciprocal_rank_at_5"]
                for result in query_results
            ),
            "precision_at_5": statistics.mean(
                result["precision_at_5"]
                for result in query_results
            ),
            "recall_at_5": statistics.mean(
                result["recall_at_5"]
                for result in query_results
            ),
            "average_ranking_latency_ms": statistics.mean(
                result["ranking_latency_ms"]
                for result in query_results
            ),
            "estimated_average_retrieval_latency_ms": statistics.mean(
                result["estimated_retrieval_latency_ms"]
                for result in query_results
            ),
            "missed_queries_at_5": [
                result["query_id"]
                for result in query_results
                if result["hit_at_5"] == 0
            ],
        }

        return {
            "summary": summary,
            "query_results": query_results,
        }

    # --------------------------------------------------
    # Run weight-grid experimentation
    # --------------------------------------------------

    def run_experiments(self):

        print("\n" + "=" * 80)
        print("WEIGHT GRID EXPERIMENTATION")
        print("=" * 80)

        self.results = []

        for semantic_weight, keyword_weight in WEIGHT_CONFIGURATIONS:

            result = self.evaluate_configuration(
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
            )

            self.results.append(result)

            summary = result["summary"]

            print(
                f"\nSemantic={semantic_weight:.1f} | "
                f"BM25={keyword_weight:.1f}"
            )

            print(f"  Hit@1: {summary['hit_at_1']:.4f}")
            print(f"  Hit@3: {summary['hit_at_3']:.4f}")
            print(f"  Hit@5: {summary['hit_at_5']:.4f}")
            print(f"  MRR@5: {summary['mrr_at_5']:.4f}")
            print(f"  Precision@5: {summary['precision_at_5']:.4f}")
            print(f"  Recall@5: {summary['recall_at_5']:.4f}")

            print(
                "  Missed queries: "
                f"{summary['missed_queries_at_5']}"
            )

        # Primary ranking criterion: MRR@5.
        # Secondary criteria: Hit@5, Hit@1, Recall@5.

        self.results.sort(
            key=lambda result: (
                -result["summary"]["mrr_at_5"],
                -result["summary"]["hit_at_5"],
                -result["summary"]["hit_at_1"],
                -result["summary"]["recall_at_5"],
            )
        )

    # --------------------------------------------------
    # Display comparative results
    # --------------------------------------------------

    def display_results(self):

        print("\n" + "=" * 105)
        print("WEIGHT OPTIMIZATION LEADERBOARD")
        print("=" * 105)

        print(
            f"{'Rank':<6}"
            f"{'Semantic':<11}"
            f"{'BM25':<9}"
            f"{'Hit@1':<10}"
            f"{'Hit@3':<10}"
            f"{'Hit@5':<10}"
            f"{'MRR@5':<10}"
            f"{'Recall@5':<12}"
            f"{'Est. ms':<12}"
        )

        print("-" * 105)

        for rank, result in enumerate(self.results, start=1):

            summary = result["summary"]

            print(
                f"{rank:<6}"
                f"{summary['semantic_weight']:<11.1f}"
                f"{summary['keyword_weight']:<9.1f}"
                f"{summary['hit_at_1']:<10.4f}"
                f"{summary['hit_at_3']:<10.4f}"
                f"{summary['hit_at_5']:<10.4f}"
                f"{summary['mrr_at_5']:<10.4f}"
                f"{summary['recall_at_5']:<12.4f}"
                f"{summary['estimated_average_retrieval_latency_ms']:<12.3f}"
            )

        best = self.results[0]["summary"]

        print("\nBEST CONFIGURATION")
        print("-" * 50)

        for key, value in best.items():
            print(f"{key}: {value}")

        # Compare the highest-ranked configuration
        # against pure semantic and balanced RRF.

        semantic_baseline = next(
            result["summary"]
            for result in self.results
            if result["summary"]["semantic_weight"] == 1.0
        )

        balanced_baseline = next(
            result["summary"]
            for result in self.results
            if result["summary"]["semantic_weight"] == 0.5
        )

        print("\nMRR@5 COMPARISON")

        print(
            "Semantic baseline: "
            f"{semantic_baseline['mrr_at_5']:.4f}"
        )

        print(
            "Balanced RRF: "
            f"{balanced_baseline['mrr_at_5']:.4f}"
        )

        print(f"Best configuration: {best['mrr_at_5']:.4f}")

        print(
            "Absolute MRR improvement over semantic: "
            f"{best['mrr_at_5'] - semantic_baseline['mrr_at_5']:+.4f}"
        )

        print(
            "Absolute MRR improvement over balanced RRF: "
            f"{best['mrr_at_5'] - balanced_baseline['mrr_at_5']:+.4f}"
        )

        print("\nCANDIDATE POOL ANALYSIS")

        candidate_recalls = [
            cached["candidate_recall"]
            for cached in self.candidate_cache.values()
        ]

        print(
            "Average candidate recall: "
            f"{statistics.mean(candidate_recalls):.4f}"
        )

        incomplete_queries = [
            query_id
            for query_id, cached in self.candidate_cache.items()
            if cached["candidate_recall"] < 1.0
        ]

        print(
            "Queries with missing relevant candidates: "
            f"{incomplete_queries}"
        )

    # --------------------------------------------------
    # Save experiment reports
    # --------------------------------------------------

    def save_results(self):

        OUTPUT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "repository": REPOSITORY,
            "branch": BRANCH,
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "rrf_k": RRF_K,
            "query_count": len(self.queries),
            "configuration_count": len(WEIGHT_CONFIGURATIONS),
            "reranking_enabled": False,
            "primary_metric": "mrr_at_5",
            "best_configuration": self.results[0]["summary"],
            "candidate_analysis": {
                query_id: {
                    "semantic_candidates": len(
                        cached["semantic_results"]
                    ),
                    "keyword_candidates": len(
                        cached["keyword_results"]
                    ),
                    "candidate_recall": cached["candidate_recall"],
                    "semantic_ms": cached["semantic_ms"],
                    "keyword_ms": cached["keyword_ms"],
                }
                for query_id, cached in self.candidate_cache.items()
            },
            "results": self.results,
        }

        with JSON_OUTPUT.open("w", encoding="utf-8") as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        summaries = [
            result["summary"]
            for result in self.results
        ]

        fieldnames = [
            "rank",
            *summaries[0].keys(),
        ]

        with CSV_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for rank, summary in enumerate(summaries, start=1):

                row = {
                    "rank": rank,
                    **summary,
                }

                row["missed_queries_at_5"] = ", ".join(
                    summary["missed_queries_at_5"]
                )

                writer.writerow(row)

        print("\nReports saved successfully.")
        print(f"JSON: {JSON_OUTPUT}")
        print(f"CSV: {CSV_OUTPUT}")

    def close(self):

        self.retriever.close()


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    optimizer = WeightOptimizer()

    start_time = time.perf_counter()

    try:

        optimizer.load_evaluation_data()
        optimizer.initialize()
        optimizer.cache_candidates()
        optimizer.run_experiments()
        optimizer.display_results()
        optimizer.save_results()

        elapsed = time.perf_counter() - start_time

        print(
            f"\nTotal optimization time: "
            f"{elapsed:.4f} seconds"
        )

    finally:

        optimizer.close()


if __name__ == "__main__":

    main()
