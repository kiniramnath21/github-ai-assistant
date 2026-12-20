
import csv
import json
import time
from pathlib import Path

from app.rag.rank_fusion import ReciprocalRankFusion

from evaluation.weight_optimizer import (
    WeightOptimizer,
    REPOSITORY,
    BRANCH,
    TOP_K,
    CANDIDATE_K,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RRF_CONSTANTS = [1, 5, 10, 20, 40, 60, 100]

SEMANTIC_WEIGHTS = [
    0.1,
    0.3,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
]

BASELINE_RRF_K = 60

OUTPUT_DIRECTORY = Path("data/evaluation")

JSON_OUTPUT = OUTPUT_DIRECTORY / "rrf_optimization.json"
CSV_OUTPUT = OUTPUT_DIRECTORY / "rrf_optimization.csv"


class RRFOptimizer(WeightOptimizer):

    def __init__(self):

        super().__init__()

        self.results = []
        self.experiment_seconds = 0.0

    # --------------------------------------------------
    # Generate experimental configurations
    # --------------------------------------------------

    @staticmethod
    def generate_configurations():

        configurations = [
            {
                "strategy": "semantic_only",
                "rrf_k": None,
                "semantic_weight": 1.0,
                "keyword_weight": 0.0,
            },
            {
                "strategy": "bm25_only",
                "rrf_k": None,
                "semantic_weight": 0.0,
                "keyword_weight": 1.0,
            },
        ]

        for rrf_k in RRF_CONSTANTS:

            for semantic_weight in SEMANTIC_WEIGHTS:

                keyword_weight = round(
                    1.0 - semantic_weight,
                    10,
                )

                configurations.append({
                    "strategy": "weighted_rrf",
                    "rrf_k": rrf_k,
                    "semantic_weight": semantic_weight,
                    "keyword_weight": keyword_weight,
                })

        return configurations

    # --------------------------------------------------
    # Validate experiment configurations
    # --------------------------------------------------

    @staticmethod
    def validate_configurations(configurations):

        expected_count = (
            len(RRF_CONSTANTS)
            * len(SEMANTIC_WEIGHTS)
            + 2
        )

        configuration_keys = {
            (
                config["strategy"],
                config["rrf_k"],
                config["semantic_weight"],
                config["keyword_weight"],
            )
            for config in configurations
        }

        checks = {
            "Expected configuration count": (
                len(configurations) == expected_count
            ),
            "Unique configurations": (
                len(configuration_keys)
                == len(configurations)
            ),
            "Valid retrieval weights": all(
                0.0 <= config["semantic_weight"] <= 1.0
                and 0.0 <= config["keyword_weight"] <= 1.0
                and abs(
                    config["semantic_weight"]
                    + config["keyword_weight"]
                    - 1.0
                ) < 1e-9
                for config in configurations
            ),
            "Valid RRF constants": all(
                config["rrf_k"] is None
                or (
                    isinstance(config["rrf_k"], int)
                    and config["rrf_k"] > 0
                )
                for config in configurations
            ),
            "Semantic baseline present": any(
                config["strategy"] == "semantic_only"
                for config in configurations
            ),
            "BM25 baseline present": any(
                config["strategy"] == "bm25_only"
                for config in configurations
            ),
            "Balanced RRF baseline present": any(
                config["rrf_k"] == BASELINE_RRF_K
                and config["semantic_weight"] == 0.5
                and config["keyword_weight"] == 0.5
                for config in configurations
            ),
        }

        print("\nCONFIGURATION VALIDATION")
        print("=" * 70)

        for name, passed in checks.items():
            print(f"{name}: {passed}")

        passed_count = sum(checks.values())

        print(
            f"\nTests passed: "
            f"{passed_count}/{len(checks)}"
        )

        if not all(checks.values()):
            raise RuntimeError(
                "Experiment configuration validation failed."
            )

    # --------------------------------------------------
    # Warm up semantic and lexical retrieval
    # --------------------------------------------------

    def warm_up(self):

        print("\nWarming up retrieval pipeline...")

        query = self.queries[0]["query"]

        self.retriever.semantic_search(
            query=query,
            top_k=CANDIDATE_K,
        )

        self.retriever.lexical_search(
            query=query,
            top_k=CANDIDATE_K,
        )

        print("Warm-up completed.")

    # --------------------------------------------------
    # Run joint grid search
    # --------------------------------------------------

    def run_experiments(self):

        configurations = self.generate_configurations()

        self.validate_configurations(configurations)

        print("\n" + "=" * 100)
        print("JOINT RRF CONSTANT AND WEIGHT OPTIMIZATION")
        print("=" * 100)

        print(f"RRF constants: {RRF_CONSTANTS}")
        print(f"Semantic weights: {SEMANTIC_WEIGHTS}")
        print(f"Total configurations: {len(configurations)}")
        print(f"Queries: {len(self.queries)}")

        print(
            "Total query evaluations: "
            f"{len(configurations) * len(self.queries)}"
        )

        start_time = time.perf_counter()

        self.results = []

        for index, config in enumerate(
            configurations,
            start=1,
        ):

            rrf_k = config["rrf_k"]

            # Pure baselines bypass RRF inside the
            # inherited evaluate_configuration method.

            self.rank_fusion = ReciprocalRankFusion(
                k=(
                    rrf_k
                    if rrf_k is not None
                    else BASELINE_RRF_K
                )
            )

            result = self.evaluate_configuration(
                semantic_weight=config["semantic_weight"],
                keyword_weight=config["keyword_weight"],
            )

            result["summary"]["strategy"] = config["strategy"]
            result["summary"]["rrf_k"] = rrf_k

            self.results.append(result)

            summary = result["summary"]

            k_label = (
                str(rrf_k)
                if rrf_k is not None
                else "N/A"
            )

            print(
                f"[{index:02d}/{len(configurations)}] "
                f"k={k_label:<3} | "
                f"Semantic={config['semantic_weight']:.1f} | "
                f"BM25={config['keyword_weight']:.1f} | "
                f"Hit@1={summary['hit_at_1']:.4f} | "
                f"Hit@5={summary['hit_at_5']:.4f} | "
                f"MRR@5={summary['mrr_at_5']:.4f}"
            )

        # Same ranking criteria as the weight optimizer.

        self.results.sort(
            key=lambda result: (
                -result["summary"]["mrr_at_5"],
                -result["summary"]["hit_at_5"],
                -result["summary"]["hit_at_1"],
                -result["summary"]["recall_at_5"],
            )
        )

        self.experiment_seconds = (
            time.perf_counter() - start_time
        )

        print(
            "\nGrid search completed in "
            f"{self.experiment_seconds:.4f} seconds."
        )

    # --------------------------------------------------
    # Retrieve baseline configurations
    # --------------------------------------------------

    def get_baselines(self):

        semantic_baseline = next(
            result
            for result in self.results
            if result["summary"]["strategy"]
            == "semantic_only"
        )

        bm25_baseline = next(
            result
            for result in self.results
            if result["summary"]["strategy"]
            == "bm25_only"
        )

        balanced_baseline = next(
            result
            for result in self.results
            if result["summary"]["rrf_k"]
            == BASELINE_RRF_K
            and result["summary"]["semantic_weight"] == 0.5
            and result["summary"]["keyword_weight"] == 0.5
        )

        return {
            "semantic": semantic_baseline,
            "bm25": bm25_baseline,
            "balanced_rrf": balanced_baseline,
        }

    # --------------------------------------------------
    # Best hybrid configuration
    # --------------------------------------------------

    def get_best_hybrid(self):

        return next(
            result
            for result in self.results
            if result["summary"]["strategy"]
            == "weighted_rrf"
        )

    # --------------------------------------------------
    # Best configuration for each RRF constant
    # --------------------------------------------------

    def get_best_per_constant(self):

        best_per_constant = []

        for rrf_k in RRF_CONSTANTS:

            best = next(
                result
                for result in self.results
                if result["summary"]["rrf_k"] == rrf_k
            )

            best_per_constant.append(
                dict(best["summary"])
            )

        return best_per_constant

    # --------------------------------------------------
    # Compare individual query rankings
    # --------------------------------------------------

    @staticmethod
    def compare_query_rankings(
        baseline,
        experimental,
    ):

        baseline_queries = {
            result["query_id"]: result
            for result in baseline["query_results"]
        }

        experimental_queries = {
            result["query_id"]: result
            for result in experimental["query_results"]
        }

        if baseline_queries.keys() != experimental_queries.keys():
            raise ValueError(
                "Cannot compare different query datasets."
            )

        comparison = {
            "improved": [],
            "unchanged": [],
            "degraded": [],
        }

        for query_id, baseline_result in baseline_queries.items():

            experimental_result = experimental_queries[query_id]

            old_rank = baseline_result["first_relevant_rank"]

            new_rank = experimental_result["first_relevant_rank"]

            # Missing results are worse than every
            # valid rank within the evaluation cutoff.

            old_value = (
                old_rank
                if old_rank is not None
                else TOP_K + 1
            )

            new_value = (
                new_rank
                if new_rank is not None
                else TOP_K + 1
            )

            record = {
                "query_id": query_id,
                "query": baseline_result["query"],
                "baseline_rank": old_rank,
                "experimental_rank": new_rank,
                "rank_change": old_value - new_value,
            }

            if new_value < old_value:
                comparison["improved"].append(record)

            elif new_value > old_value:
                comparison["degraded"].append(record)

            else:
                comparison["unchanged"].append(record)

        return comparison

    # --------------------------------------------------
    # Print leaderboard rows
    # --------------------------------------------------

    @staticmethod
    def print_leaderboard_header():

        print(
            f"{'Rank':<6}"
            f"{'RRF k':<9}"
            f"{'Semantic':<11}"
            f"{'BM25':<9}"
            f"{'Hit@1':<10}"
            f"{'Hit@3':<10}"
            f"{'Hit@5':<10}"
            f"{'MRR@5':<10}"
            f"{'Recall@5':<12}"
            f"{'Est. ms':<12}"
        )

        print("-" * 110)

    @staticmethod
    def print_leaderboard_row(rank, summary):

        k_label = (
            str(summary["rrf_k"])
            if summary["rrf_k"] is not None
            else "N/A"
        )

        print(
            f"{rank:<6}"
            f"{k_label:<9}"
            f"{summary['semantic_weight']:<11.1f}"
            f"{summary['keyword_weight']:<9.1f}"
            f"{summary['hit_at_1']:<10.4f}"
            f"{summary['hit_at_3']:<10.4f}"
            f"{summary['hit_at_5']:<10.4f}"
            f"{summary['mrr_at_5']:<10.4f}"
            f"{summary['recall_at_5']:<12.4f}"
            f"{summary['estimated_average_retrieval_latency_ms']:<12.3f}"
        )

    # --------------------------------------------------
    # Display comparison details
    # --------------------------------------------------

    @staticmethod
    def print_query_comparison(title, comparison):

        print("\n" + title)
        print("-" * 70)

        print(
            f"Improved queries: "
            f"{len(comparison['improved'])}"
        )

        print(
            f"Unchanged queries: "
            f"{len(comparison['unchanged'])}"
        )

        print(
            f"Degraded queries: "
            f"{len(comparison['degraded'])}"
        )

        for category in ["improved", "degraded"]:

            print(f"\n{category.upper()} QUERIES")

            if not comparison[category]:

                print("  None")
                continue

            for record in comparison[category]:

                old_rank = record["baseline_rank"]

                new_rank = record["experimental_rank"]

                old_label = (
                    str(old_rank)
                    if old_rank is not None
                    else "MISS"
                )

                new_label = (
                    str(new_rank)
                    if new_rank is not None
                    else "MISS"
                )

                print(
                    f"  {record['query_id']}: "
                    f"{record['query']}"
                )

                print(
                    f"    Rank: "
                    f"{old_label} -> {new_label}"
                )

    # --------------------------------------------------
    # Display experiment results
    # --------------------------------------------------

    def display_results(self):

        print("\n" + "=" * 110)
        print("RRF OPTIMIZATION LEADERBOARD - TOP 15")
        print("=" * 110)

        self.print_leaderboard_header()

        for rank, result in enumerate(
            self.results[:15],
            start=1,
        ):

            self.print_leaderboard_row(
                rank,
                result["summary"],
            )

        print("\n" + "=" * 110)
        print("BEST HYBRID CONFIGURATION PER RRF CONSTANT")
        print("=" * 110)

        self.print_leaderboard_header()

        for rank, summary in enumerate(
            self.get_best_per_constant(),
            start=1,
        ):

            self.print_leaderboard_row(rank, summary)

        best_overall = self.results[0]["summary"]

        best_hybrid_result = self.get_best_hybrid()

        best_hybrid = best_hybrid_result["summary"]

        print("\nBEST OVERALL CONFIGURATION")
        print("-" * 70)

        for key, value in best_overall.items():
            print(f"{key}: {value}")

        print("\nBEST HYBRID CONFIGURATION")
        print("-" * 70)

        for key, value in best_hybrid.items():
            print(f"{key}: {value}")

        baselines = self.get_baselines()

        semantic_mrr = (
            baselines["semantic"]["summary"]["mrr_at_5"]
        )

        bm25_mrr = (
            baselines["bm25"]["summary"]["mrr_at_5"]
        )

        balanced_mrr = (
            baselines["balanced_rrf"]["summary"]["mrr_at_5"]
        )

        hybrid_mrr = best_hybrid["mrr_at_5"]

        print("\nMRR@5 COMPARISON")
        print("-" * 70)

        print(f"Semantic baseline: {semantic_mrr:.4f}")
        print(f"BM25 baseline: {bm25_mrr:.4f}")
        print(f"Balanced RRF baseline: {balanced_mrr:.4f}")
        print(f"Optimized hybrid RRF: {hybrid_mrr:.4f}")

        print(
            "Optimized hybrid vs semantic: "
            f"{hybrid_mrr - semantic_mrr:+.4f}"
        )

        print(
            "Optimized hybrid vs balanced RRF: "
            f"{hybrid_mrr - balanced_mrr:+.4f}"
        )

        semantic_comparison = self.compare_query_rankings(
            baseline=baselines["semantic"],
            experimental=best_hybrid_result,
        )

        balanced_comparison = self.compare_query_rankings(
            baseline=baselines["balanced_rrf"],
            experimental=best_hybrid_result,
        )

        self.print_query_comparison(
            "OPTIMIZED HYBRID VS SEMANTIC",
            semantic_comparison,
        )

        self.print_query_comparison(
            "OPTIMIZED HYBRID VS BALANCED RRF",
            balanced_comparison,
        )

    # --------------------------------------------------
    # Validate experiment results
    # --------------------------------------------------

    def validate_results(self):

        expected_configurations = (
            len(RRF_CONSTANTS)
            * len(SEMANTIC_WEIGHTS)
            + 2
        )

        expected_query_ids = {
            query["id"]
            for query in self.queries
        }

        actual_evaluations = sum(
            len(result["query_results"])
            for result in self.results
        )

        checks = {
            "All configurations evaluated": (
                len(self.results)
                == expected_configurations
            ),
            "All query evaluations completed": (
                actual_evaluations
                == expected_configurations
                * len(self.queries)
            ),
            "Identical evaluation query sets": all(
                {
                    query["query_id"]
                    for query in result["query_results"]
                } == expected_query_ids
                for result in self.results
            ),
            "Valid MRR values": all(
                0.0 <= result["summary"]["mrr_at_5"] <= 1.0
                for result in self.results
            ),
            "Valid hit metric ordering": all(
                0.0
                <= result["summary"]["hit_at_1"]
                <= result["summary"]["hit_at_3"]
                <= result["summary"]["hit_at_5"]
                <= 1.0
                for result in self.results
            ),
            "Descending leaderboard MRR": all(
                self.results[index]["summary"]["mrr_at_5"]
                >= self.results[index + 1]["summary"]["mrr_at_5"]
                for index in range(len(self.results) - 1)
            ),
            "Valid result cutoff": all(
                len(query["retrieved_chunks"]) <= TOP_K
                for result in self.results
                for query in result["query_results"]
            ),
            "Unique retrieved chunks": all(
                len({
                    chunk["chunk_id"]
                    for chunk in query["retrieved_chunks"]
                }) == len(query["retrieved_chunks"])
                for result in self.results
                for query in result["query_results"]
            ),
        }

        print("\nEXPERIMENT RESULT VALIDATION")
        print("=" * 70)

        for name, passed in checks.items():
            print(f"{name}: {passed}")

        print(
            f"\nTests passed: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        if not all(checks.values()):
            raise RuntimeError(
                "Experiment result validation failed."
            )

    # --------------------------------------------------
    # Save JSON and CSV reports
    # --------------------------------------------------

    def save_results(self):

        OUTPUT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )

        baselines = self.get_baselines()

        best_hybrid = self.get_best_hybrid()

        report = {
            "repository": REPOSITORY,
            "branch": BRANCH,
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "rrf_constants": RRF_CONSTANTS,
            "semantic_weights": SEMANTIC_WEIGHTS,
            "query_count": len(self.queries),
            "configuration_count": len(self.results),
            "total_query_evaluations": sum(
                len(result["query_results"])
                for result in self.results
            ),
            "reranking_enabled": False,
            "primary_metric": "mrr_at_5",
            "experiment_seconds": self.experiment_seconds,
            "best_overall_configuration": (
                self.results[0]["summary"]
            ),
            "best_hybrid_configuration": (
                best_hybrid["summary"]
            ),
            "best_per_constant": (
                self.get_best_per_constant()
            ),
            "baselines": {
                name: result["summary"]
                for name, result in baselines.items()
            },
            "query_comparisons": {
                "hybrid_vs_semantic": (
                    self.compare_query_rankings(
                        baselines["semantic"],
                        best_hybrid,
                    )
                ),
                "hybrid_vs_balanced_rrf": (
                    self.compare_query_rankings(
                        baselines["balanced_rrf"],
                        best_hybrid,
                    )
                ),
            },
            "candidate_analysis": {
                query_id: {
                    "semantic_candidates": len(
                        cached["semantic_results"]
                    ),
                    "keyword_candidates": len(
                        cached["keyword_results"]
                    ),
                    "candidate_recall": (
                        cached["candidate_recall"]
                    ),
                    "semantic_ms": cached["semantic_ms"],
                    "keyword_ms": cached["keyword_ms"],
                }
                for query_id, cached
                in self.candidate_cache.items()
            },
            "results": self.results,
        }

        with JSON_OUTPUT.open(
            "w",
            encoding="utf-8",
        ) as file:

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
            "strategy",
            "rrf_k",
            "semantic_weight",
            "keyword_weight",
            "query_count",
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
            "mrr_at_5",
            "precision_at_5",
            "recall_at_5",
            "average_ranking_latency_ms",
            "estimated_average_retrieval_latency_ms",
            "missed_queries_at_5",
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

            for rank, summary in enumerate(
                summaries,
                start=1,
            ):

                row = {
                    "rank": rank,
                    **summary,
                }

                row["missed_queries_at_5"] = ", ".join(
                    summary["missed_queries_at_5"]
                )

                writer.writerow(row)

        print("\nREPORTS SAVED SUCCESSFULLY")
        print("-" * 70)

        print(f"JSON: {JSON_OUTPUT}")
        print(f"CSV: {CSV_OUTPUT}")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    optimizer = RRFOptimizer()

    start_time = time.perf_counter()

    try:

        optimizer.load_evaluation_data()

        optimizer.initialize()

        optimizer.warm_up()

        optimizer.cache_candidates()

        optimizer.run_experiments()

        optimizer.validate_results()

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
