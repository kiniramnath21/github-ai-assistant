
import csv
import json
import math
import time

from pathlib import Path
from collections import defaultdict
from statistics import mean

from app.rag.query_analyzer import QueryAnalyzer
from app.rag.rank_fusion import ReciprocalRankFusion

from evaluation.rrf_optimizer import RRFOptimizer

from evaluation.weight_optimizer import (
    REPOSITORY,
    BRANCH,
    TOP_K,
    CANDIDATE_K,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OUTPUT_DIRECTORY = Path("data/evaluation")

JSON_OUTPUT = (
    OUTPUT_DIRECTORY / "adaptive_evaluation.json"
)

CSV_OUTPUT = (
    OUTPUT_DIRECTORY / "adaptive_evaluation.csv"
)

QUERY_CSV_OUTPUT = (
    OUTPUT_DIRECTORY / "adaptive_query_results.csv"
)

STRATEGIES = [
    {
        "name": "semantic_only",
        "semantic_weight": 1.0,
        "keyword_weight": 0.0,
        "rrf_k": None,
    },
    {
        "name": "bm25_only",
        "semantic_weight": 0.0,
        "keyword_weight": 1.0,
        "rrf_k": None,
    },
    {
        "name": "balanced_rrf",
        "semantic_weight": 0.5,
        "keyword_weight": 0.5,
        "rrf_k": 60,
    },
    {
        "name": "optimized_static_rrf",
        "semantic_weight": 0.6,
        "keyword_weight": 0.4,
        "rrf_k": 1,
    },
    {
        "name": "adaptive_rrf",
        "semantic_weight": None,
        "keyword_weight": None,
        "rrf_k": 1,
    },
]

METRIC_NAMES = [
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "reciprocal_rank_at_5",
    "precision_at_5",
    "recall_at_5",
]


class AdaptiveEvaluator(RRFOptimizer):

    def __init__(self):

        super().__init__()

        self.query_analyzer = QueryAnalyzer()

        self.query_analysis = {}

        self.results = []

        self.experiment_seconds = 0.0

    # --------------------------------------------------
    # Analyze evaluation queries
    # --------------------------------------------------

    def analyze_queries(self):

        print("\n" + "=" * 90)
        print("QUERY INTENT ANALYSIS")
        print("=" * 90)

        self.query_analysis = {}

        intent_distribution = defaultdict(int)

        for index, item in enumerate(
            self.queries,
            start=1,
        ):

            query_id = item["id"]

            query = item["query"]

            start_time = time.perf_counter()

            analysis = self.query_analyzer.analyze(
                query
            )

            analysis_ms = (
                time.perf_counter() - start_time
            ) * 1000

            analysis["analysis_latency_ms"] = (
                analysis_ms
            )

            self.query_analysis[query_id] = analysis

            intent_distribution[
                analysis["intent"]
            ] += 1

            print(
                f"\n[{index}/{len(self.queries)}] "
                f"{query_id}: {query}"
            )

            print(
                f"  Detected intent: "
                f"{analysis['intent']}"
            )

            print(
                f"  Identifiers: "
                f"{analysis['identifiers']}"
            )

            print(
                f"  Filenames: "
                f"{analysis['filenames']}"
            )

            print(
                f"  Semantic weight: "
                f"{analysis['semantic_weight']}"
            )

            print(
                f"  BM25 weight: "
                f"{analysis['keyword_weight']}"
            )

            print(
                f"  RRF constant: "
                f"{analysis['rrf_k']}"
            )

            print(
                f"  Analysis latency: "
                f"{analysis_ms:.4f} ms"
            )

        print("\nINTENT DISTRIBUTION")
        print("-" * 60)

        for intent, count in sorted(
            intent_distribution.items(),
            key=lambda item: (-item[1], item[0]),
        ):

            percentage = (
                count / len(self.queries)
            ) * 100

            print(
                f"{intent:<25}"
                f"{count:>3} queries "
                f"({percentage:.2f}%)"
            )

        average_analysis_ms = mean(
            analysis["analysis_latency_ms"]
            for analysis in self.query_analysis.values()
        )

        print(
            "\nAverage query analysis latency: "
            f"{average_analysis_ms:.4f} ms"
        )

    # --------------------------------------------------
    # Resolve retrieval parameters
    # --------------------------------------------------

    def resolve_configuration(
        self,
        strategy,
        query_id,
    ):

        if strategy["name"] == "adaptive_rrf":

            analysis = self.query_analysis[
                query_id
            ]

            return {
                "semantic_weight": (
                    analysis["semantic_weight"]
                ),
                "keyword_weight": (
                    analysis["keyword_weight"]
                ),
                "rrf_k": analysis["rrf_k"],
            }

        return {
            "semantic_weight": (
                strategy["semantic_weight"]
            ),
            "keyword_weight": (
                strategy["keyword_weight"]
            ),
            "rrf_k": strategy["rrf_k"],
        }

    # --------------------------------------------------
    # Rank cached candidates
    # --------------------------------------------------

    @staticmethod
    def rank_candidates(
        cached,
        configuration,
    ):

        semantic_weight = configuration[
            "semantic_weight"
        ]

        keyword_weight = configuration[
            "keyword_weight"
        ]

        rrf_k = configuration["rrf_k"]

        if semantic_weight == 1.0:

            return cached["semantic_results"][
                :TOP_K
            ]

        if keyword_weight == 1.0:

            return cached["keyword_results"][
                :TOP_K
            ]

        rank_fusion = ReciprocalRankFusion(
            k=rrf_k
        )

        return rank_fusion.fuse(
            semantic_results=(
                cached["semantic_results"]
            ),
            keyword_results=(
                cached["keyword_results"]
            ),
            top_k=TOP_K,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    # --------------------------------------------------
    # Serialize retrieved chunks
    # --------------------------------------------------

    @staticmethod
    def serialize_chunks(
        results,
        relevant_ids,
    ):

        return [
            {
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "path": chunk["path"],
                "symbol": chunk.get("symbol"),
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "score": chunk.get("score"),
                "semantic_rank": chunk.get(
                    "semantic_rank"
                ),
                "keyword_rank": chunk.get(
                    "keyword_rank"
                ),
                "rrf_score": chunk.get(
                    "rrf_score"
                ),
                "relevant": (
                    chunk["chunk_id"]
                    in relevant_ids
                ),
            }
            for rank, chunk in enumerate(
                results,
                start=1,
            )
        ]

    # --------------------------------------------------
    # Evaluate a single query
    # --------------------------------------------------

    def evaluate_query(
        self,
        item,
        strategy,
    ):

        query_id = item["id"]

        query = item["query"]

        cached = self.candidate_cache[
            query_id
        ]

        analysis = self.query_analysis[
            query_id
        ]

        configuration = (
            self.resolve_configuration(
                strategy,
                query_id,
            )
        )

        start_time = time.perf_counter()

        ranked_results = self.rank_candidates(
            cached,
            configuration,
        )

        ranking_latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        relevant_ids = self.ground_truth[
            query_id
        ]

        metrics = self.calculate_metrics(
            ranked_results,
            relevant_ids,
        )

        semantic_latency_ms = (
            cached["semantic_ms"]
            if configuration["semantic_weight"] > 0
            else 0.0
        )

        keyword_latency_ms = (
            cached["keyword_ms"]
            if configuration["keyword_weight"] > 0
            else 0.0
        )

        analysis_latency_ms = (
            analysis["analysis_latency_ms"]
            if strategy["name"] == "adaptive_rrf"
            else 0.0
        )

        estimated_latency_ms = (
            semantic_latency_ms
            + keyword_latency_ms
            + analysis_latency_ms
            + ranking_latency_ms
        )

        return {
            "query_id": query_id,
            "query": query,
            "category": item.get(
                "category",
                "unknown",
            ),
            "strategy": strategy["name"],
            "detected_intent": analysis["intent"],
            "semantic_weight": (
                configuration["semantic_weight"]
            ),
            "keyword_weight": (
                configuration["keyword_weight"]
            ),
            "rrf_k": configuration["rrf_k"],
            **metrics,
            "candidate_recall": (
                cached["candidate_recall"]
            ),
            "analysis_latency_ms": (
                analysis_latency_ms
            ),
            "ranking_latency_ms": (
                ranking_latency_ms
            ),
            "estimated_retrieval_latency_ms": (
                estimated_latency_ms
            ),
            "retrieved_chunks": (
                self.serialize_chunks(
                    ranked_results,
                    relevant_ids,
                )
            ),
        }

    # --------------------------------------------------
    # Aggregate evaluation metrics
    # --------------------------------------------------

    @staticmethod
    def summarize_queries(query_results):

        if not query_results:

            raise ValueError(
                "Cannot summarize empty query results."
            )

        summary = {
            "query_count": len(query_results),
        }

        for metric in METRIC_NAMES:

            output_name = (
                "mrr_at_5"
                if metric == "reciprocal_rank_at_5"
                else metric
            )

            summary[output_name] = mean(
                result[metric]
                for result in query_results
            )

        summary[
            "average_ranking_latency_ms"
        ] = mean(
            result["ranking_latency_ms"]
            for result in query_results
        )

        summary[
            "average_analysis_latency_ms"
        ] = mean(
            result["analysis_latency_ms"]
            for result in query_results
        )

        summary[
            "estimated_average_retrieval_latency_ms"
        ] = mean(
            result[
                "estimated_retrieval_latency_ms"
            ]
            for result in query_results
        )

        summary["missed_queries_at_5"] = [
            result["query_id"]
            for result in query_results
            if not result["hit_at_5"]
        ]

        return summary

    # --------------------------------------------------
    # Intent-wise performance
    # --------------------------------------------------

    def summarize_by_intent(
        self,
        query_results,
    ):

        grouped_results = defaultdict(list)

        for result in query_results:

            grouped_results[
                result["detected_intent"]
            ].append(result)

        return {
            intent: self.summarize_queries(
                results
            )
            for intent, results
            in sorted(grouped_results.items())
        }

    # --------------------------------------------------
    # Evaluate one strategy
    # --------------------------------------------------

    def evaluate_strategy(self, strategy):

        query_results = [
            self.evaluate_query(
                item,
                strategy,
            )
            for item in self.queries
        ]

        summary = self.summarize_queries(
            query_results
        )

        summary["strategy"] = strategy["name"]

        summary["semantic_weight"] = (
            strategy["semantic_weight"]
        )

        summary["keyword_weight"] = (
            strategy["keyword_weight"]
        )

        summary["rrf_k"] = strategy["rrf_k"]

        return {
            "summary": summary,
            "intent_summary": (
                self.summarize_by_intent(
                    query_results
                )
            ),
            "query_results": query_results,
        }

    # --------------------------------------------------
    # Run all retrieval strategies
    # --------------------------------------------------

    def run_experiments(self):

        print("\n" + "=" * 90)
        print("ADAPTIVE RETRIEVAL EVALUATION")
        print("=" * 90)

        print(f"Strategies: {len(STRATEGIES)}")
        print(f"Queries: {len(self.queries)}")

        print(
            "Total query evaluations: "
            f"{len(STRATEGIES) * len(self.queries)}"
        )

        start_time = time.perf_counter()

        self.results = []

        for strategy in STRATEGIES:

            result = self.evaluate_strategy(
                strategy
            )

            self.results.append(result)

            summary = result["summary"]

            print(
                f"\nStrategy: {strategy['name']}"
            )

            for metric in [
                "hit_at_1",
                "hit_at_3",
                "hit_at_5",
                "mrr_at_5",
                "precision_at_5",
                "recall_at_5",
            ]:

                print(
                    f"  {metric}: "
                    f"{summary[metric]:.4f}"
                )

            print(
                "  Missed queries: "
                f"{summary['missed_queries_at_5']}"
            )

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
            "\nEvaluation completed in "
            f"{self.experiment_seconds:.4f} seconds."
        )

    # --------------------------------------------------
    # Find strategy results
    # --------------------------------------------------

    def get_strategy(self, strategy_name):

        for result in self.results:

            if (
                result["summary"]["strategy"]
                == strategy_name
            ):

                return result

        raise ValueError(
            f"Strategy not found: {strategy_name}"
        )

    # --------------------------------------------------
    # Compare adaptive retrieval against baselines
    # --------------------------------------------------

    def get_comparisons(self):

        adaptive = self.get_strategy(
            "adaptive_rrf"
        )

        baseline_names = [
            "semantic_only",
            "bm25_only",
            "balanced_rrf",
            "optimized_static_rrf",
        ]

        return {
            baseline_name: (
                self.compare_query_rankings(
                    baseline=self.get_strategy(
                        baseline_name
                    ),
                    experimental=adaptive,
                )
            )
            for baseline_name in baseline_names
        }

    # --------------------------------------------------
    # Validate results
    # --------------------------------------------------

    def validate_results(self):

        expected_query_ids = {
            item["id"]
            for item in self.queries
        }

        expected_strategy_names = {
            strategy["name"]
            for strategy in STRATEGIES
        }

        actual_strategy_names = {
            result["summary"]["strategy"]
            for result in self.results
        }

        all_records = [
            query
            for result in self.results
            for query in result["query_results"]
        ]

        adaptive_records = self.get_strategy(
            "adaptive_rrf"
        )["query_results"]

        checks = {
            "All queries analyzed": (
                set(self.query_analysis)
                == expected_query_ids
            ),

            "All strategies evaluated": (
                actual_strategy_names
                == expected_strategy_names
                and len(self.results)
                == len(STRATEGIES)
            ),

            "Expected evaluation count": (
                len(all_records)
                == len(STRATEGIES)
                * len(self.queries)
            ),

            "Identical evaluation query sets": all(
                {
                    query["query_id"]
                    for query
                    in result["query_results"]
                } == expected_query_ids
                for result in self.results
            ),

            "Valid retrieval weights": all(
                math.isclose(
                    query["semantic_weight"]
                    + query["keyword_weight"],
                    1.0,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                and query["semantic_weight"] >= 0
                and query["keyword_weight"] >= 0
                for query in all_records
            ),

            "Adaptive profiles applied correctly": all(
                query["semantic_weight"]
                == self.query_analysis[
                    query["query_id"]
                ]["semantic_weight"]
                and query["keyword_weight"]
                == self.query_analysis[
                    query["query_id"]
                ]["keyword_weight"]
                and query["rrf_k"]
                == self.query_analysis[
                    query["query_id"]
                ]["rrf_k"]
                for query in adaptive_records
            ),

            "Multiple adaptive weight pairs used": (
                len({
                    (
                        query["semantic_weight"],
                        query["keyword_weight"],
                    )
                    for query in adaptive_records
                }) > 1
            ),

            "Valid metric ranges": all(
                0.0 <= query[metric] <= 1.0
                for query in all_records
                for metric in METRIC_NAMES
            ),

            "Valid hit metric ordering": all(
                query["hit_at_1"]
                <= query["hit_at_3"]
                <= query["hit_at_5"]
                for query in all_records
            ),

            "Valid retrieval cutoff": all(
                len(query["retrieved_chunks"])
                <= TOP_K
                for query in all_records
            ),

            "Unique retrieved chunks": all(
                len({
                    chunk["chunk_id"]
                    for chunk
                    in query["retrieved_chunks"]
                })
                == len(query["retrieved_chunks"])
                for query in all_records
            ),

            "Intent summaries cover all queries": all(
                sum(
                    summary["query_count"]
                    for summary
                    in result[
                        "intent_summary"
                    ].values()
                ) == len(self.queries)
                for result in self.results
            ),

            "Descending leaderboard MRR": all(
                self.results[index][
                    "summary"
                ]["mrr_at_5"]
                >= self.results[index + 1][
                    "summary"
                ]["mrr_at_5"]
                for index
                in range(len(self.results) - 1)
            ),
        }

        print("\n" + "=" * 90)
        print("ADAPTIVE EVALUATION VALIDATION")
        print("=" * 90)

        for name, passed in checks.items():

            print(f"{name}: {passed}")

        print(
            f"\nTests passed: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        if not all(checks.values()):

            raise RuntimeError(
                "Adaptive evaluation validation failed."
            )

    # --------------------------------------------------
    # Display overall leaderboard
    # --------------------------------------------------

    def display_leaderboard(self):

        print("\n" + "=" * 120)
        print("RETRIEVAL STRATEGY LEADERBOARD")
        print("=" * 120)

        print(
            f"{'Rank':<6}"
            f"{'Strategy':<25}"
            f"{'Hit@1':<10}"
            f"{'Hit@3':<10}"
            f"{'Hit@5':<10}"
            f"{'MRR@5':<10}"
            f"{'P@5':<10}"
            f"{'R@5':<10}"
            f"{'Est. ms':<12}"
        )

        print("-" * 120)

        for rank, result in enumerate(
            self.results,
            start=1,
        ):

            summary = result["summary"]

            print(
                f"{rank:<6}"
                f"{summary['strategy']:<25}"
                f"{summary['hit_at_1']:<10.4f}"
                f"{summary['hit_at_3']:<10.4f}"
                f"{summary['hit_at_5']:<10.4f}"
                f"{summary['mrr_at_5']:<10.4f}"
                f"{summary['precision_at_5']:<10.4f}"
                f"{summary['recall_at_5']:<10.4f}"
                f"{summary['estimated_average_retrieval_latency_ms']:<12.3f}"
            )

    # --------------------------------------------------
    # Display intent-wise comparison
    # --------------------------------------------------

    def display_intent_comparison(self):

        static_result = self.get_strategy(
            "optimized_static_rrf"
        )

        adaptive_result = self.get_strategy(
            "adaptive_rrf"
        )

        print("\n" + "=" * 100)
        print("INTENT-WISE MRR@5 COMPARISON")
        print("=" * 100)

        print(
            f"{'Intent':<25}"
            f"{'Queries':<10}"
            f"{'Static RRF':<15}"
            f"{'Adaptive RRF':<15}"
            f"{'Difference':<15}"
        )

        print("-" * 100)

        for intent, static_summary in (
            static_result[
                "intent_summary"
            ].items()
        ):

            adaptive_summary = (
                adaptive_result[
                    "intent_summary"
                ][intent]
            )

            static_mrr = static_summary[
                "mrr_at_5"
            ]

            adaptive_mrr = adaptive_summary[
                "mrr_at_5"
            ]

            difference = (
                adaptive_mrr - static_mrr
            )

            print(
                f"{intent:<25}"
                f"{static_summary['query_count']:<10}"
                f"{static_mrr:<15.4f}"
                f"{adaptive_mrr:<15.4f}"
                f"{difference:<+15.4f}"
            )

    # --------------------------------------------------
    # Display individual query comparison
    # --------------------------------------------------

    def display_query_details(self):

        static_result = self.get_strategy(
            "optimized_static_rrf"
        )

        adaptive_result = self.get_strategy(
            "adaptive_rrf"
        )

        static_queries = {
            query["query_id"]: query
            for query
            in static_result["query_results"]
        }

        print("\n" + "=" * 110)
        print("INDIVIDUAL QUERY COMPARISON")
        print("=" * 110)

        print(
            f"{'Query':<8}"
            f"{'Intent':<25}"
            f"{'Semantic':<11}"
            f"{'BM25':<9}"
            f"{'Static rank':<15}"
            f"{'Adaptive rank':<15}"
            f"{'Outcome':<12}"
        )

        print("-" * 110)

        for query in adaptive_result[
            "query_results"
        ]:

            query_id = query["query_id"]

            static_query = static_queries[
                query_id
            ]

            old_rank = static_query[
                "first_relevant_rank"
            ]

            new_rank = query[
                "first_relevant_rank"
            ]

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

            if new_value < old_value:

                outcome = "Improved"

            elif new_value > old_value:

                outcome = "Degraded"

            else:

                outcome = "Unchanged"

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
                f"{query_id:<8}"
                f"{query['detected_intent']:<25}"
                f"{query['semantic_weight']:<11.1f}"
                f"{query['keyword_weight']:<9.1f}"
                f"{old_label:<15}"
                f"{new_label:<15}"
                f"{outcome:<12}"
            )

    # --------------------------------------------------
    # Generate experimental recommendation
    # --------------------------------------------------

    def get_recommendation(self):

        static_summary = self.get_strategy(
            "optimized_static_rrf"
        )["summary"]

        adaptive_summary = self.get_strategy(
            "adaptive_rrf"
        )["summary"]

        static_mrr = static_summary[
            "mrr_at_5"
        ]

        adaptive_mrr = adaptive_summary[
            "mrr_at_5"
        ]

        difference = adaptive_mrr - static_mrr

        if math.isclose(
            adaptive_mrr,
            static_mrr,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):

            preferred = "optimized_static_rrf"

            reason = (
                "Adaptive and static RRF have equal "
                "MRR@5. Prefer the simpler static "
                "strategy unless secondary metrics "
                "justify adaptive retrieval."
            )

        elif adaptive_mrr > static_mrr:

            preferred = "adaptive_rrf"

            reason = (
                "Adaptive RRF achieves higher MRR@5 "
                "than optimized static RRF on the "
                "development benchmark."
            )

        else:

            preferred = "optimized_static_rrf"

            reason = (
                "Adaptive RRF underperforms optimized "
                "static RRF on the development benchmark."
            )

        return {
            "preferred_between_static_and_adaptive": (
                preferred
            ),
            "best_overall_strategy": (
                self.results[0]["summary"]["strategy"]
            ),
            "static_mrr_at_5": static_mrr,
            "adaptive_mrr_at_5": adaptive_mrr,
            "absolute_mrr_difference": difference,
            "relative_mrr_difference_percent": (
                difference / static_mrr * 100
                if static_mrr > 0
                else None
            ),
            "reason": reason,
            "requires_held_out_validation": True,
        }

    # --------------------------------------------------
    # Display complete evaluation results
    # --------------------------------------------------

    def display_results(self):

        self.display_leaderboard()

        self.display_intent_comparison()

        self.display_query_details()

        comparisons = self.get_comparisons()

        self.print_query_comparison(
            "ADAPTIVE RRF VS OPTIMIZED STATIC RRF",
            comparisons["optimized_static_rrf"],
        )

        self.print_query_comparison(
            "ADAPTIVE RRF VS SEMANTIC RETRIEVAL",
            comparisons["semantic_only"],
        )

        self.print_query_comparison(
            "ADAPTIVE RRF VS BALANCED RRF",
            comparisons["balanced_rrf"],
        )

        print("\n" + "=" * 90)
        print("EXPERIMENTAL RECOMMENDATION")
        print("=" * 90)

        recommendation = (
            self.get_recommendation()
        )

        for key, value in recommendation.items():

            print(f"{key}: {value}")

        print(
            "\nThis recommendation is provisional "
            "until held-out validation is completed."
        )

    # --------------------------------------------------
    # Save JSON report
    # --------------------------------------------------

    def save_json_report(self):

        report = {
            "repository": REPOSITORY,
            "branch": BRANCH,
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "query_count": len(self.queries),
            "strategy_count": len(STRATEGIES),
            "total_query_evaluations": (
                len(self.queries) * len(STRATEGIES)
            ),
            "reranking_enabled": False,
            "primary_metric": "mrr_at_5",
            "experiment_seconds": (
                self.experiment_seconds
            ),
            "query_analyzer_configuration": (
                self.query_analyzer.get_configuration()
            ),
            "query_analysis": self.query_analysis,
            "strategies": STRATEGIES,
            "ground_truth": {
                query_id: sorted(relevant_ids)
                for query_id, relevant_ids
                in self.ground_truth.items()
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
                }
                for query_id, cached
                in self.candidate_cache.items()
            },
            "comparisons": self.get_comparisons(),
            "recommendation": (
                self.get_recommendation()
            ),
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

    # --------------------------------------------------
    # Save aggregate CSV report
    # --------------------------------------------------

    def save_summary_csv(self):

        rows = []

        for rank, result in enumerate(
            self.results,
            start=1,
        ):

            row = {
                "rank": rank,
                **result["summary"],
            }

            row["missed_queries_at_5"] = (
                ", ".join(
                    row["missed_queries_at_5"]
                )
            )

            rows.append(row)

        with CSV_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0]),
            )

            writer.writeheader()

            writer.writerows(rows)

    # --------------------------------------------------
    # Save query-level CSV report
    # --------------------------------------------------

    def save_query_csv(self):

        rows = []

        for result in self.results:

            for query in result[
                "query_results"
            ]:

                row = {
                    key: value
                    for key, value in query.items()
                    if key != "retrieved_chunks"
                }

                rows.append(row)

        with QUERY_CSV_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0]),
            )

            writer.writeheader()

            writer.writerows(rows)

    # --------------------------------------------------
    # Save all reports
    # --------------------------------------------------

    def save_results(self):

        OUTPUT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.save_json_report()

        self.save_summary_csv()

        self.save_query_csv()

        print("\n" + "=" * 90)
        print("REPORTS SAVED SUCCESSFULLY")
        print("=" * 90)

        print(f"JSON: {JSON_OUTPUT}")

        print(f"Summary CSV: {CSV_OUTPUT}")

        print(f"Query CSV: {QUERY_CSV_OUTPUT}")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    evaluator = AdaptiveEvaluator()

    start_time = time.perf_counter()

    try:

        evaluator.load_evaluation_data()

        evaluator.initialize()

        evaluator.warm_up()

        evaluator.cache_candidates()

        evaluator.analyze_queries()

        evaluator.run_experiments()

        evaluator.validate_results()

        evaluator.display_results()

        evaluator.save_results()

        elapsed = time.perf_counter() - start_time

        print(
            f"\nTotal evaluation time: "
            f"{elapsed:.4f} seconds"
        )

    finally:

        evaluator.close()


if __name__ == "__main__":

    main()
