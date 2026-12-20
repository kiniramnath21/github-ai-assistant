
import csv
import json
import time

from pathlib import Path
from statistics import mean

from app.rag.rank_fusion import ReciprocalRankFusion
from app.rag.reranker import CodeAwareReranker

from app.rag.enhanced_reranker import (
    EnhancedCodeAwareReranker,
)

from evaluation.adaptive_evaluator import (
    AdaptiveEvaluator,
)

from evaluation.weight_optimizer import (
    REPOSITORY,
    BRANCH,
    TOP_K,
    CANDIDATE_K,
)


OUTPUT_DIR = Path("data/evaluation")

JSON_OUTPUT = OUTPUT_DIR / "reranker_evaluation.json"
CSV_OUTPUT = OUTPUT_DIR / "reranker_evaluation.csv"
QUERY_OUTPUT = OUTPUT_DIR / "reranker_query_results.csv"


# --------------------------------------------------
# Experimental configurations
# --------------------------------------------------

STRATEGIES = [
    {
        "name": "semantic_only",
        "semantic_weight": 1.0,
        "keyword_weight": 0.0,
        "rrf_k": None,
        "reranker": None,
    },
    {
        "name": "balanced_rrf",
        "semantic_weight": 0.5,
        "keyword_weight": 0.5,
        "rrf_k": 60,
        "reranker": None,
    },
    {
        "name": "original_reranked_rrf",
        "semantic_weight": 1.0,
        "keyword_weight": 1.0,
        "rrf_k": 60,
        "reranker": "original",
    },
    {
        "name": "optimized_static_rrf",
        "semantic_weight": 0.6,
        "keyword_weight": 0.4,
        "rrf_k": 1,
        "reranker": None,
    },
    {
        "name": "adaptive_rrf",
        "semantic_weight": None,
        "keyword_weight": None,
        "rrf_k": 1,
        "reranker": None,
    },
    {
        "name": "enhanced_reranked_rrf",
        "semantic_weight": 0.6,
        "keyword_weight": 0.4,
        "rrf_k": 1,
        "reranker": "enhanced",
    },
    {
        "name": "enhanced_adaptive_rrf",
        "semantic_weight": None,
        "keyword_weight": None,
        "rrf_k": 1,
        "reranker": "enhanced",
    },
]


ABLATIONS = {
    "without_morphology": {
        "morphological_symbol": 0.0,
    },
    "without_documentation": {
        "documentation": 0.0,
    },
    "without_semantic_bonus": {
        "semantic": 0.0,
    },
    "without_token_coverage": {
        "coverage": 0.0,
    },
}


for name, weights in ABLATIONS.items():

    STRATEGIES.append({
        "name": name,
        "semantic_weight": 0.6,
        "keyword_weight": 0.4,
        "rrf_k": 1,
        "reranker": "enhanced",
        "weights": weights,
        "ablation": True,
    })


class RerankerEvaluator(AdaptiveEvaluator):

    def __init__(self):

        super().__init__()

        self.original_reranker = CodeAwareReranker()

        self.enhanced_reranker = (
            EnhancedCodeAwareReranker()
        )

        self.ablation_rerankers = {
            name: EnhancedCodeAwareReranker(
                weights=weights
            )
            for name, weights in ABLATIONS.items()
        }

        self.results = []
        self.experiment_seconds = 0.0

    # --------------------------------------------------
    # Resolve static or adaptive retrieval settings
    # --------------------------------------------------

    def resolve_configuration(
        self,
        strategy,
        query_id,
    ):

        if strategy["semantic_weight"] is None:

            analysis = self.query_analysis[query_id]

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
    # Fuse the complete candidate pool
    # --------------------------------------------------

    def fuse_candidates(
        self,
        cached,
        configuration,
    ):

        semantic_results = cached["semantic_results"]
        keyword_results = cached["keyword_results"]

        semantic_weight = configuration[
            "semantic_weight"
        ]

        keyword_weight = configuration[
            "keyword_weight"
        ]

        if keyword_weight == 0:

            return semantic_results[:TOP_K]

        if semantic_weight == 0:

            return keyword_results[:TOP_K]

        unique_ids = {
            chunk["chunk_id"]
            for chunk in (
                semantic_results + keyword_results
            )
        }

        fusion = ReciprocalRankFusion(
            k=configuration["rrf_k"]
        )

        return fusion.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            top_k=max(1, len(unique_ids)),
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    # --------------------------------------------------
    # Apply the selected reranker
    # --------------------------------------------------

    def apply_reranker(
        self,
        query,
        candidates,
        strategy,
        configuration,
    ):

        reranker_type = strategy["reranker"]

        if reranker_type is None:

            return candidates[:TOP_K]

        if reranker_type == "original":

            return self.original_reranker.rerank(
                query=query,
                results=candidates,
                top_k=TOP_K,
            )

        if reranker_type == "enhanced":

            reranker = self.ablation_rerankers.get(
                strategy["name"],
                self.enhanced_reranker,
            )

            return reranker.rerank(
                query=query,
                results=candidates,
                top_k=TOP_K,
                rrf_k=configuration["rrf_k"],
                semantic_weight=configuration[
                    "semantic_weight"
                ],
                keyword_weight=configuration[
                    "keyword_weight"
                ],
            )

        raise ValueError(
            f"Unknown reranker: {reranker_type}"
        )

    # --------------------------------------------------
    # Preserve ranking diagnostics
    # --------------------------------------------------

    @staticmethod
    def serialize_results(
        results,
        relevant_ids,
    ):

        serialized = []

        for rank, chunk in enumerate(
            results,
            start=1,
        ):

            serialized.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "path": chunk["path"],
                "symbol": chunk.get("symbol"),
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "score": chunk.get(
                    "rerank_score",
                    chunk.get("score"),
                ),
                "semantic_rank": chunk.get(
                    "semantic_rank"
                ),
                "keyword_rank": chunk.get(
                    "keyword_rank"
                ),
                "rrf_score": chunk.get(
                    "rrf_score"
                ),
                "normalized_rrf_score": chunk.get(
                    "normalized_rrf_score"
                ),
                "original_rank": chunk.get(
                    "original_rank"
                ),
                "rerank_score": chunk.get(
                    "rerank_score"
                ),
                "rerank_signals": chunk.get(
                    "rerank_signals"
                ),
                "rerank_contributions": chunk.get(
                    "rerank_contributions"
                ),
                "relevant": (
                    chunk["chunk_id"] in relevant_ids
                ),
            })

        return serialized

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

        cached = self.candidate_cache[query_id]

        configuration = self.resolve_configuration(
            strategy,
            query_id,
        )

        start = time.perf_counter()

        candidates = self.fuse_candidates(
            cached,
            configuration,
        )

        fusion_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        results = self.apply_reranker(
            query=query,
            candidates=candidates,
            strategy=strategy,
            configuration=configuration,
        )

        reranking_ms = (
            time.perf_counter() - start
        ) * 1000

        relevant_ids = self.ground_truth[query_id]

        metrics = self.calculate_metrics(
            results,
            relevant_ids,
        )

        semantic_ms = (
            cached["semantic_ms"]
            if configuration["semantic_weight"] > 0
            else 0.0
        )

        keyword_ms = (
            cached["keyword_ms"]
            if configuration["keyword_weight"] > 0
            else 0.0
        )

        analysis_ms = (
            self.query_analysis[query_id][
                "analysis_latency_ms"
            ]
            if strategy["semantic_weight"] is None
            else 0.0
        )

        estimated_latency = (
            semantic_ms
            + keyword_ms
            + fusion_ms
            + reranking_ms
            + analysis_ms
        )

        return {
            "query_id": query_id,
            "query": query,
            "category": item.get(
                "category",
                "unknown",
            ),
            "strategy": strategy["name"],
            "detected_intent": (
                self.query_analysis[query_id]["intent"]
            ),
            **configuration,
            **metrics,
            "candidate_count": len(candidates),
            "candidate_recall": (
                cached["candidate_recall"]
            ),
            "fusion_latency_ms": fusion_ms,
            "reranking_latency_ms": reranking_ms,
            "estimated_retrieval_latency_ms": (
                estimated_latency
            ),
            "retrieved_chunks": self.serialize_results(
                results,
                relevant_ids,
            ),
        }

    # --------------------------------------------------
    # Evaluate an entire strategy
    # --------------------------------------------------

    def evaluate_strategy(self, strategy):

        records = [
            self.evaluate_query(item, strategy)
            for item in self.queries
        ]

        summary = {
            "strategy": strategy["name"],
            "ablation": strategy.get(
                "ablation", False
            ),
            "query_count": len(records),
            "hit_at_1": mean(
                r["hit_at_1"] for r in records
            ),
            "hit_at_3": mean(
                r["hit_at_3"] for r in records
            ),
            "hit_at_5": mean(
                r["hit_at_5"] for r in records
            ),
            "mrr_at_5": mean(
                r["reciprocal_rank_at_5"]
                for r in records
            ),
            "precision_at_5": mean(
                r["precision_at_5"]
                for r in records
            ),
            "recall_at_5": mean(
                r["recall_at_5"]
                for r in records
            ),
            "average_reranking_latency_ms": mean(
                r["reranking_latency_ms"]
                for r in records
            ),
            "estimated_average_retrieval_latency_ms": mean(
                r["estimated_retrieval_latency_ms"]
                for r in records
            ),
            "missed_queries_at_5": [
                r["query_id"]
                for r in records
                if not r["hit_at_5"]
            ],
        }

        return {
            "configuration": strategy,
            "summary": summary,
            "query_results": records,
        }

    # --------------------------------------------------
    # Run all experiments
    # --------------------------------------------------

    def run_experiments(self):

        print("\n" + "=" * 90)
        print("FINAL RERANKER EVALUATION")
        print("=" * 90)

        print(f"Strategies: {len(STRATEGIES)}")
        print(f"Queries: {len(self.queries)}")

        print(
            "Total evaluations: "
            f"{len(STRATEGIES) * len(self.queries)}"
        )

        start = time.perf_counter()

        self.results = []

        for index, strategy in enumerate(
            STRATEGIES,
            start=1,
        ):

            result = self.evaluate_strategy(
                strategy
            )

            self.results.append(result)

            summary = result["summary"]

            print(
                f"[{index:02}/{len(STRATEGIES)}] "
                f"{strategy['name']:<30} "
                f"MRR@5={summary['mrr_at_5']:.5f} "
                f"Hit@5={summary['hit_at_5']:.4f} "
                f"Recall@5={summary['recall_at_5']:.4f}"
            )

        self.results.sort(
            key=lambda result: (
                -result["summary"]["mrr_at_5"],
                -result["summary"]["hit_at_5"],
                -result["summary"]["recall_at_5"],
                -result["summary"]["hit_at_1"],
            )
        )

        self.experiment_seconds = (
            time.perf_counter() - start
        )

        print(
            "\nExperiment duration: "
            f"{self.experiment_seconds:.4f} seconds"
        )

    # --------------------------------------------------
    # Validate experimental results
    # --------------------------------------------------

    def validate_results(self):

        records = [
            record
            for result in self.results
            for record in result["query_results"]
        ]

        expected_ids = {
            item["id"]
            for item in self.queries
        }

        checks = {
            "All strategies evaluated": (
                len(self.results) == len(STRATEGIES)
                and {
                    r["summary"]["strategy"]
                    for r in self.results
                } == {
                    s["name"]
                    for s in STRATEGIES
                }
            ),

            "Expected evaluation count": (
                len(records)
                == len(STRATEGIES) * len(self.queries)
            ),

            "Identical query sets": all(
                {
                    r["query_id"]
                    for r in result["query_results"]
                } == expected_ids
                for result in self.results
            ),

            "Valid hit metric ordering": all(
                r["hit_at_1"]
                <= r["hit_at_3"]
                <= r["hit_at_5"]
                for r in records
            ),

            "Valid metric ranges": all(
                0 <= r[metric] <= 1
                for r in records
                for metric in (
                    "hit_at_1",
                    "hit_at_3",
                    "hit_at_5",
                    "reciprocal_rank_at_5",
                    "precision_at_5",
                    "recall_at_5",
                )
            ),

            "Top-k respected": all(
                len(r["retrieved_chunks"]) <= TOP_K
                for r in records
            ),

            "Unique retrieved chunks": all(
                len({
                    c["chunk_id"]
                    for c in r["retrieved_chunks"]
                }) == len(r["retrieved_chunks"])
                for r in records
            ),

            "Results belong to candidate pool": all(
                {
                    c["chunk_id"]
                    for c in r["retrieved_chunks"]
                }.issubset({
                    c["chunk_id"]
                    for c in (
                        self.candidate_cache[
                            r["query_id"]
                        ]["semantic_results"]
                        +
                        self.candidate_cache[
                            r["query_id"]
                        ]["keyword_results"]
                    )
                })
                for r in records
            ),

            "Leaderboard sorted by MRR": all(
                self.results[i]["summary"]["mrr_at_5"]
                >=
                self.results[i + 1]["summary"]["mrr_at_5"]
                for i in range(len(self.results) - 1)
            ),

            "All ablation configurations evaluated": (
                sum(
                    r["summary"]["ablation"]
                    for r in self.results
                ) == len(ABLATIONS)
            ),
        }

        print("\n" + "=" * 90)
        print("EVALUATION VALIDATION")
        print("=" * 90)

        for name, passed in checks.items():
            print(f"{name}: {passed}")

        print(
            f"\nTests passed: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        if not all(checks.values()):
            raise RuntimeError(
                "Reranker evaluation validation failed."
            )

    # --------------------------------------------------
    # Main strategy leaderboard
    # --------------------------------------------------

    def display_leaderboard(self):

        print("\n" + "=" * 125)
        print("MAIN RETRIEVAL STRATEGY LEADERBOARD")
        print("=" * 125)

        print(
            f"{'Rank':<6}"
            f"{'Strategy':<30}"
            f"{'Hit@1':<10}"
            f"{'Hit@3':<10}"
            f"{'Hit@5':<10}"
            f"{'MRR@5':<10}"
            f"{'P@5':<10}"
            f"{'R@5':<10}"
            f"{'Est. ms':<12}"
        )

        print("-" * 125)

        main_results = [
            result
            for result in self.results
            if not result["summary"]["ablation"]
        ]

        for rank, result in enumerate(
            main_results,
            start=1,
        ):

            s = result["summary"]

            print(
                f"{rank:<6}"
                f"{s['strategy']:<30}"
                f"{s['hit_at_1']:<10.4f}"
                f"{s['hit_at_3']:<10.4f}"
                f"{s['hit_at_5']:<10.4f}"
                f"{s['mrr_at_5']:<10.5f}"
                f"{s['precision_at_5']:<10.4f}"
                f"{s['recall_at_5']:<10.4f}"
                f"{s['estimated_average_retrieval_latency_ms']:<12.3f}"
            )

    # --------------------------------------------------
    # Ablation study
    # --------------------------------------------------

    def display_ablation_results(self):

        full = self.get_strategy(
            "enhanced_reranked_rrf"
        )["summary"]

        print("\n" + "=" * 100)
        print("ABLATION STUDY")
        print("=" * 100)

        print(
            f"{'Configuration':<30}"
            f"{'MRR@5':<12}"
            f"{'Hit@5':<12}"
            f"{'Recall@5':<12}"
            f"{'MRR difference':<18}"
        )

        print("-" * 100)

        print(
            f"{'Full enhanced reranker':<30}"
            f"{full['mrr_at_5']:<12.5f}"
            f"{full['hit_at_5']:<12.4f}"
            f"{full['recall_at_5']:<12.4f}"
            f"{0.0:<+18.5f}"
        )

        for name in ABLATIONS:

            s = self.get_strategy(name)["summary"]

            difference = (
                s["mrr_at_5"] - full["mrr_at_5"]
            )

            print(
                f"{name:<30}"
                f"{s['mrr_at_5']:<12.5f}"
                f"{s['hit_at_5']:<12.4f}"
                f"{s['recall_at_5']:<12.4f}"
                f"{difference:<+18.5f}"
            )

    # --------------------------------------------------
    # Compare query-level ranking changes
    # --------------------------------------------------

    def display_query_comparison(self):

        baseline = self.get_strategy(
            "optimized_static_rrf"
        )

        enhanced = self.get_strategy(
            "enhanced_reranked_rrf"
        )

        adaptive = self.get_strategy(
            "enhanced_adaptive_rrf"
        )

        baseline_records = {
            r["query_id"]: r
            for r in baseline["query_results"]
        }

        enhanced_records = {
            r["query_id"]: r
            for r in enhanced["query_results"]
        }

        adaptive_records = {
            r["query_id"]: r
            for r in adaptive["query_results"]
        }

        print("\n" + "=" * 110)
        print("QUERY-LEVEL RANK COMPARISON")
        print("=" * 110)

        print(
            f"{'Query':<8}"
            f"{'Intent':<25}"
            f"{'Static RRF':<15}"
            f"{'Enhanced':<15}"
            f"{'Enhanced adaptive':<20}"
        )

        print("-" * 110)

        for item in self.queries:

            query_id = item["id"]

            old = baseline_records[query_id]
            new = enhanced_records[query_id]
            dynamic = adaptive_records[query_id]

            old_rank = (
                old["first_relevant_rank"] or "MISS"
            )

            new_rank = (
                new["first_relevant_rank"] or "MISS"
            )

            dynamic_rank = (
                dynamic["first_relevant_rank"] or "MISS"
            )

            print(
                f"{query_id:<8}"
                f"{new['detected_intent']:<25}"
                f"{str(old_rank):<15}"
                f"{str(new_rank):<15}"
                f"{str(dynamic_rank):<20}"
            )

    # --------------------------------------------------
    # Inspect previously failed queries
    # --------------------------------------------------

    def display_failure_analysis(self):

        baseline = self.get_strategy(
            "optimized_static_rrf"
        )

        missed_ids = baseline["summary"][
            "missed_queries_at_5"
        ]

        print("\n" + "=" * 90)
        print("PREVIOUS RETRIEVAL FAILURES")
        print("=" * 90)

        for query_id in missed_ids:

            for strategy_name in (
                "optimized_static_rrf",
                "enhanced_reranked_rrf",
                "enhanced_adaptive_rrf",
            ):

                result = self.get_strategy(
                    strategy_name
                )

                record = next(
                    r for r in result["query_results"]
                    if r["query_id"] == query_id
                )

                print(
                    f"\n{query_id}: {record['query']}"
                )

                print(f"Strategy: {strategy_name}")

                print(
                    "First relevant rank: "
                    f"{record['first_relevant_rank']}"
                )

                for chunk in record[
                    "retrieved_chunks"
                ]:

                    marker = (
                        "RELEVANT"
                        if chunk["relevant"]
                        else "-"
                    )

                    print(
                        f"  {chunk['rank']}. "
                        f"{chunk['path']} "
                        f"[{chunk['start_line']}-"
                        f"{chunk['end_line']}] "
                        f"{chunk['symbol'] or ''} "
                        f"| {marker}"
                    )

    # --------------------------------------------------
    # Experimental recommendation
    # --------------------------------------------------

    def get_recommendation(self):

        best_main = next(
            result
            for result in self.results
            if not result["summary"]["ablation"]
        )

        best_overall = self.results[0]

        baseline = self.get_strategy(
            "optimized_static_rrf"
        )["summary"]

        return {
            "best_main_strategy": (
                best_main["summary"]["strategy"]
            ),
            "best_main_mrr_at_5": (
                best_main["summary"]["mrr_at_5"]
            ),
            "best_overall_configuration": (
                best_overall["summary"]["strategy"]
            ),
            "best_overall_mrr_at_5": (
                best_overall["summary"]["mrr_at_5"]
            ),
            "static_baseline_mrr_at_5": (
                baseline["mrr_at_5"]
            ),
            "mrr_improvement_over_static": (
                best_main["summary"]["mrr_at_5"]
                - baseline["mrr_at_5"]
            ),
            "requires_held_out_validation": True,
        }

    # --------------------------------------------------
    # Display final results
    # --------------------------------------------------

    def display_results(self):

        self.display_leaderboard()

        self.display_ablation_results()

        self.display_query_comparison()

        self.display_failure_analysis()

        print("\n" + "=" * 90)
        print("EXPERIMENTAL RECOMMENDATION")
        print("=" * 90)

        for key, value in (
            self.get_recommendation().items()
        ):

            print(f"{key}: {value}")

    # --------------------------------------------------
    # Save reports
    # --------------------------------------------------

    def save_results(self):

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "repository": REPOSITORY,
            "branch": BRANCH,
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "query_count": len(self.queries),
            "strategy_count": len(STRATEGIES),
            "total_evaluations": (
                len(STRATEGIES) * len(self.queries)
            ),
            "primary_metric": "mrr_at_5",
            "experiment_seconds": (
                self.experiment_seconds
            ),
            "enhanced_reranker_configuration": (
                self.enhanced_reranker.get_configuration()
            ),
            "query_analysis": self.query_analysis,
            "ground_truth": {
                query_id: sorted(ids)
                for query_id, ids
                in self.ground_truth.items()
            },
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

        summary_rows = []

        for rank, result in enumerate(
            self.results,
            start=1,
        ):

            row = {
                "rank": rank,
                **result["summary"],
            }

            row["missed_queries_at_5"] = ", ".join(
                row["missed_queries_at_5"]
            )

            summary_rows.append(row)

        with CSV_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summary_rows[0]),
            )

            writer.writeheader()
            writer.writerows(summary_rows)

        query_rows = [
            {
                key: value
                for key, value in record.items()
                if key != "retrieved_chunks"
            }
            for result in self.results
            for record in result["query_results"]
        ]

        with QUERY_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(query_rows[0]),
            )

            writer.writeheader()
            writer.writerows(query_rows)

        print("\n" + "=" * 90)
        print("REPORTS SAVED SUCCESSFULLY")
        print("=" * 90)

        print(f"JSON: {JSON_OUTPUT}")
        print(f"Summary CSV: {CSV_OUTPUT}")
        print(f"Query CSV: {QUERY_OUTPUT}")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    evaluator = RerankerEvaluator()

    start = time.perf_counter()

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

        print(
            "\nTotal execution time: "
            f"{time.perf_counter() - start:.4f} seconds"
        )

    finally:

        evaluator.close()


if __name__ == "__main__":

    main()
