
import csv
import json
import math
import statistics
import time

from pathlib import Path

from app.rag.hybrid_retriever import HybridRetriever


# ======================================================
# EVALUATION CONFIGURATION
# ======================================================

REPOSITORY = "kiniramnath21/Netflix_Show_Clustering"
BRANCH = "main"

TOP_K = 5
CANDIDATE_K = 10

K_VALUES = (1, 3, 5)

OUTPUT_DIR = Path("data/evaluation")

STRATEGIES = (
    "semantic",
    "bm25",
    "hybrid_rrf",
    "hybrid_reranked"
)


# ======================================================
# GROUND TRUTH DATASET
# ======================================================

EVALUATION_DATASET = [
    {
        "id": "Q01",
        "category": "natural_language",
        "query": (
            "How does the application generate "
            "movie recommendations?"
        ),
        "relevant": [
            {
                "path": "app.py",
                "symbol": "get_recommendations"
            }
        ]
    },
    {
        "id": "Q02",
        "category": "natural_language",
        "query": (
            "How is the optimal number "
            "of clusters determined?"
        ),
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "kmeans_clustering"
            }
        ]
    },
    {
        "id": "Q03",
        "category": "natural_language",
        "query": (
            "How is PCA used for "
            "dimensionality reduction?"
        ),
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "apply_pca"
            }
        ]
    },
    {
        "id": "Q04",
        "category": "dependency",
        "query": (
            "What libraries are required "
            "for this project?"
        ),
        "relevant": [
            {
                "path": "requirements.txt"
            }
        ]
    },
    {
        "id": "Q05",
        "category": "natural_language",
        "query": (
            "How is the Netflix dataset loaded?"
        ),
        "relevant": [
            {
                "path": "app.py",
                "symbol": "load_data"
            },
            {
                "path": "clustering.py",
                "symbol": "load_data"
            },
            {
                "path": "pages/1_📊_Cluster_Analysis.py",
                "contains": ["pd.read_csv"]
            },
            {
                "path": "explore_data.py",
                "contains": ["pd.read_csv"]
            }
        ]
    },
    {
        "id": "Q06",
        "category": "exact_symbol",
        "query": "get_recommendations",
        "relevant": [
            {
                "path": "app.py",
                "symbol": "get_recommendations"
            }
        ]
    },
    {
        "id": "Q07",
        "category": "exact_symbol",
        "query": "apply_pca",
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "apply_pca"
            }
        ]
    },
    {
        "id": "Q08",
        "category": "api_identifier",
        "query": "CountVectorizer",
        "relevant": [
            {
                "path": "app.py",
                "symbol": "get_vectorizer"
            },
            {
                "path": "app.py",
                "contains": [
                    "import CountVectorizer"
                ]
            }
        ]
    },
    {
        "id": "Q09",
        "category": "api_identifier",
        "query": "pd.read_csv",
        "relevant": [
            {
                "language": "python",
                "contains": ["pd.read_csv"]
            }
        ]
    },
    {
        "id": "Q10",
        "category": "exact_filename",
        "query": "requirements.txt",
        "relevant": [
            {
                "path": "requirements.txt"
            }
        ]
    },
    {
        "id": "Q11",
        "category": "documentation",
        "query": "How do I install this project?",
        "relevant": [
            {
                "path": "README.md",
                "contains": [
                    "Installation (Run Locally)",
                    "pip install -r requirements.txt"
                ]
            }
        ]
    },
    {
        "id": "Q12",
        "category": "implementation",
        "query": (
            "How does get_recommendations work?"
        ),
        "relevant": [
            {
                "path": "app.py",
                "symbol": "get_recommendations"
            }
        ]
    },
    {
        "id": "Q13",
        "category": "implementation",
        "query": (
            "How is the duration feature "
            "preprocessed?"
        ),
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "preprocess_duration"
            }
        ]
    },
    {
        "id": "Q14",
        "category": "implementation",
        "query": (
            "How are numerical features scaled?"
        ),
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "scale_features"
            }
        ]
    },
    {
        "id": "Q15",
        "category": "implementation",
        "query": (
            "How are categorical features encoded?"
        ),
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "encode_features"
            }
        ]
    },
    {
        "id": "Q16",
        "category": "implementation",
        "query": "How are clusters visualized?",
        "relevant": [
            {
                "path": "clustering.py",
                "symbol": "plot_clusters"
            }
        ]
    }
]


# ======================================================
# RETRIEVAL EVALUATOR
# ======================================================

class RetrievalEvaluator:

    def __init__(
        self,
        retriever: HybridRetriever,
        dataset: list[dict],
        top_k: int = TOP_K
    ):

        if not dataset:
            raise ValueError(
                "Evaluation dataset cannot be empty."
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < max(K_VALUES)
        ):
            raise ValueError(
                f"top_k must be at least {max(K_VALUES)}."
            )

        query_ids = [
            item["id"]
            for item in dataset
        ]

        if len(query_ids) != len(set(query_ids)):
            raise ValueError(
                "Duplicate evaluation query IDs."
            )

        self.retriever = retriever
        self.dataset = dataset
        self.top_k = top_k

        self.ground_truth = {}
        self.records = []

    # --------------------------------------------------
    # Ground truth matching
    # --------------------------------------------------

    @staticmethod
    def matches_rule(
        chunk: dict,
        rule: dict
    ) -> bool:

        supported_fields = {
            "path",
            "symbol",
            "language",
            "chunk_type",
            "start_line",
            "end_line",
            "contains"
        }

        if not rule:
            raise ValueError(
                "Relevance rule cannot be empty."
            )

        unknown_fields = (
            set(rule) - supported_fields
        )

        if unknown_fields:
            raise ValueError(
                f"Unsupported relevance fields: "
                f"{unknown_fields}"
            )

        for field, expected in rule.items():

            if field == "contains":

                if (
                    not isinstance(expected, list)
                    or not expected
                    or not all(
                        isinstance(term, str)
                        and term.strip()
                        for term in expected
                    )
                ):
                    raise ValueError(
                        "contains must be a nonempty "
                        "list of strings."
                    )

                content = (
                    chunk.get("content") or ""
                ).casefold()

                if not all(
                    term.casefold() in content
                    for term in expected
                ):
                    return False

            else:

                if chunk.get(field) != expected:
                    return False

        return True

    @classmethod
    def is_relevant(
        cls,
        chunk: dict,
        rules: list[dict]
    ) -> bool:

        return any(
            cls.matches_rule(chunk, rule)
            for rule in rules
        )

    # --------------------------------------------------
    # Validate evaluation dataset against Qdrant
    # --------------------------------------------------

    def validate_ground_truth(self) -> dict:

        chunks = (
            self.retriever.vector_store
            .get_repository_chunks(
                repository=self.retriever.repository,
                branch=self.retriever.branch
            )
        )

        if not chunks:
            raise RuntimeError(
                "No indexed repository chunks found."
            )

        current_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        if (
            current_ids
            != self.retriever.indexed_chunk_ids
        ):
            raise RuntimeError(
                "Repository changed after retriever "
                "initialization. Reinitialize it."
            )

        ground_truth = {}
        invalid_queries = []

        for item in self.dataset:

            query_id = item["id"]
            query = item["query"]
            rules = item["relevant"]

            if not query.strip():
                raise ValueError(
                    f"Empty query: {query_id}"
                )

            if not rules:
                raise ValueError(
                    f"No relevance rules: {query_id}"
                )

            relevant_ids = {
                chunk["chunk_id"]
                for chunk in chunks
                if self.is_relevant(chunk, rules)
            }

            if not relevant_ids:

                invalid_queries.append(query_id)

            ground_truth[query_id] = relevant_ids

        if invalid_queries:

            raise ValueError(
                "No matching ground truth chunks for: "
                + ", ".join(invalid_queries)
                + ". Check the relevance rules."
            )

        self.ground_truth = ground_truth

        return ground_truth

    # --------------------------------------------------
    # Evaluation metrics
    # --------------------------------------------------

    @staticmethod
    def calculate_metrics(
        results: list[dict],
        relevant_ids: set[str],
        top_k: int = TOP_K
    ) -> dict:

        if top_k < max(K_VALUES):
            raise ValueError(
                "Insufficient evaluation depth."
            )

        if not relevant_ids:
            raise ValueError(
                "Ground truth cannot be empty."
            )

        result_ids = [
            result["chunk_id"]
            for result in results[:top_k]
        ]

        if len(result_ids) != len(set(result_ids)):
            raise ValueError(
                "Duplicate retrieval results detected."
            )

        relevance = [
            chunk_id in relevant_ids
            for chunk_id in result_ids
        ]

        metrics = {}

        # Hit@1, Hit@3, Hit@5

        for k in K_VALUES:

            metrics[f"hit_at_{k}"] = int(
                any(relevance[:k])
            )

        # First relevant result rank

        first_relevant_rank = next(
            (
                rank
                for rank, relevant in enumerate(
                    relevance[:5],
                    start=1
                )
                if relevant
            ),
            None
        )

        # Reciprocal Rank @5

        reciprocal_rank = (
            1.0 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )

        # Precision@5 and Recall@5

        relevant_count = sum(relevance[:5])

        precision_at_5 = relevant_count / 5

        recall_at_5 = (
            relevant_count / len(relevant_ids)
        )

        metrics.update({
            "first_relevant_rank": first_relevant_rank,
            "reciprocal_rank_at_5": reciprocal_rank,
            "precision_at_5": precision_at_5,
            "recall_at_5": recall_at_5,
            "relevant_retrieved_at_5": relevant_count,
            "total_relevant_chunks": len(relevant_ids),
            "returned_results": len(result_ids)
        })

        return metrics

    # --------------------------------------------------
    # Latency calculation
    # --------------------------------------------------

    @staticmethod
    def percentile(
        values: list[float],
        percentile_value: float
    ) -> float:

        if not values:
            return 0.0

        if not 0 <= percentile_value <= 100:
            raise ValueError(
                "Percentile must be between 0 and 100."
            )

        sorted_values = sorted(values)

        position = (
            (len(sorted_values) - 1)
            * percentile_value / 100
        )

        lower = math.floor(position)
        upper = math.ceil(position)

        if lower == upper:
            return sorted_values[lower]

        fraction = position - lower

        return (
            sorted_values[lower]
            + fraction * (
                sorted_values[upper]
                - sorted_values[lower]
            )
        )

    # --------------------------------------------------
    # Evaluate a single query
    # --------------------------------------------------

    def evaluate_query(
        self,
        item: dict
    ) -> list[dict]:

        query_id = item["id"]
        query = item["query"]

        relevant_ids = self.ground_truth[query_id]

        response = self.retriever.search(
            query=query,
            top_k=self.top_k,
            include_diagnostics=True,
            enable_reranking=True
        )

        timings = response["timings"]

        # Reuse the same candidate retrieval operation
        # for all four strategies.

        strategy_results = {
            "semantic": (
                response["semantic_results"]
                [:self.top_k]
            ),
            "bm25": (
                response["keyword_results"]
                [:self.top_k]
            ),
            "hybrid_rrf": (
                response["fused_results"]
                [:self.top_k]
            ),
            "hybrid_reranked": (
                response["results"]
                [:self.top_k]
            )
        }

        # Semantic and BM25 are measured stage times.
        # Hybrid RRF latency is reconstructed from
        # its constituent stages.
        # Reranked hybrid uses measured total latency.

        strategy_latencies = {
            "semantic": (
                timings["semantic_seconds"]
            ),
            "bm25": (
                timings["keyword_seconds"]
            ),
            "hybrid_rrf": (
                timings["semantic_seconds"]
                + timings["keyword_seconds"]
                + timings["fusion_seconds"]
            ),
            "hybrid_reranked": (
                timings["total_seconds"]
            )
        }

        records = []

        for strategy in STRATEGIES:

            results = strategy_results[strategy]

            metrics = self.calculate_metrics(
                results=results,
                relevant_ids=relevant_ids,
                top_k=self.top_k
            )

            retrieved_chunks = []

            for rank, chunk in enumerate(
                results,
                start=1
            ):

                retrieved_chunks.append({
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "path": chunk["path"],
                    "symbol": chunk.get("symbol"),
                    "start_line": chunk["start_line"],
                    "end_line": chunk["end_line"],
                    "score": chunk.get("score"),
                    "relevant": (
                        chunk["chunk_id"]
                        in relevant_ids
                    )
                })

            record = {
                "query_id": query_id,
                "category": item["category"],
                "query": query,
                "strategy": strategy,
                **metrics,
                "latency_ms": (
                    strategy_latencies[strategy]
                    * 1000
                ),
                "retrieved_chunks": retrieved_chunks
            }

            records.append(record)

        return records

    # --------------------------------------------------
    # Run complete evaluation
    # --------------------------------------------------

    def evaluate(
        self,
        warmup: bool = True
    ) -> list[dict]:

        self.records = []

        self.validate_ground_truth()

        print("\nGROUND TRUTH VALIDATION")
        print("=" * 70)

        for item in self.dataset:

            query_id = item["id"]

            print(
                f"{query_id}: "
                f"{len(self.ground_truth[query_id])} "
                f"relevant chunk(s)"
            )

        print(
            f"\nValid evaluation queries: "
            f"{len(self.ground_truth)}"
            f"/{len(self.dataset)}"
        )

        if warmup:

            print("\nWarming up retrieval pipeline...")

            self.retriever.search(
                query="repository source code",
                top_k=self.top_k,
                enable_reranking=True
            )

            print("Warm-up completed.")

        print("\nRUNNING RETRIEVAL EVALUATION")
        print("=" * 70)

        start_time = time.perf_counter()

        for index, item in enumerate(
            self.dataset,
            start=1
        ):

            print(
                f"\n[{index}/{len(self.dataset)}] "
                f"{item['id']}: {item['query']}"
            )

            records = self.evaluate_query(item)

            self.records.extend(records)

            for record in records:

                rank = record["first_relevant_rank"]

                rank_text = (
                    str(rank)
                    if rank is not None
                    else "MISS"
                )

                print(
                    f"  {record['strategy']:<18} "
                    f"First relevant: {rank_text:<5} "
                    f"RR@5: "
                    f"{record['reciprocal_rank_at_5']:.3f} "
                    f"Latency: "
                    f"{record['latency_ms']:.3f} ms"
                )

        elapsed = time.perf_counter() - start_time

        print("\nEvaluation completed.")

        print(
            f"Queries evaluated: {len(self.dataset)}"
        )

        print(
            f"Evaluation records: {len(self.records)}"
        )

        print(
            f"Evaluation loop time: {elapsed:.3f}s"
        )

        return self.records

    # --------------------------------------------------
    # Aggregate evaluation metrics
    # --------------------------------------------------

    def summarize(self) -> dict:

        if not self.records:
            raise RuntimeError(
                "Run evaluation before summarizing."
            )

        summary = {}

        for strategy in STRATEGIES:

            records = [
                record
                for record in self.records
                if record["strategy"] == strategy
            ]

            if len(records) != len(self.dataset):
                raise RuntimeError(
                    f"Incomplete results for {strategy}."
                )

            latencies = [
                record["latency_ms"]
                for record in records
            ]

            summary[strategy] = {
                "queries": len(records),

                "hit_at_1": statistics.mean(
                    r["hit_at_1"]
                    for r in records
                ),

                "hit_at_3": statistics.mean(
                    r["hit_at_3"]
                    for r in records
                ),

                "hit_at_5": statistics.mean(
                    r["hit_at_5"]
                    for r in records
                ),

                "mrr_at_5": statistics.mean(
                    r["reciprocal_rank_at_5"]
                    for r in records
                ),

                "precision_at_5": statistics.mean(
                    r["precision_at_5"]
                    for r in records
                ),

                "recall_at_5": statistics.mean(
                    r["recall_at_5"]
                    for r in records
                ),

                "average_latency_ms": (
                    statistics.mean(latencies)
                ),

                "median_latency_ms": (
                    statistics.median(latencies)
                ),

                "p95_latency_ms": self.percentile(
                    latencies,
                    95
                ),

                "missed_queries_at_5": sum(
                    1 - r["hit_at_5"]
                    for r in records
                )
            }

        return summary

    # --------------------------------------------------
    # Compare reranking against hybrid RRF
    # --------------------------------------------------

    def compare_reranking(self) -> dict:

        if not self.records:
            raise RuntimeError(
                "Run evaluation before comparison."
            )

        lookup = {
            (
                record["query_id"],
                record["strategy"]
            ): record
            for record in self.records
        }

        improved = []
        unchanged = []
        degraded = []

        for item in self.dataset:

            query_id = item["id"]

            before = lookup[
                (query_id, "hybrid_rrf")
            ]

            after = lookup[
                (query_id, "hybrid_reranked")
            ]

            difference = (
                after["reciprocal_rank_at_5"]
                - before["reciprocal_rank_at_5"]
            )

            comparison = {
                "query_id": query_id,
                "query": item["query"],
                "before_rank": (
                    before["first_relevant_rank"]
                ),
                "after_rank": (
                    after["first_relevant_rank"]
                ),
                "reciprocal_rank_change": difference
            }

            if difference > 1e-12:

                improved.append(comparison)

            elif difference < -1e-12:

                degraded.append(comparison)

            else:

                unchanged.append(comparison)

        return {
            "improved": improved,
            "unchanged": unchanged,
            "degraded": degraded
        }

    # --------------------------------------------------
    # Print evaluation summary
    # --------------------------------------------------

    def print_summary(self) -> None:

        summary = self.summarize()

        print("\n" + "=" * 100)
        print("RETRIEVAL EVALUATION SUMMARY")
        print("=" * 100)

        print(
            f"{'Strategy':<20}"
            f"{'Hit@1':>10}"
            f"{'Hit@3':>10}"
            f"{'Hit@5':>10}"
            f"{'MRR@5':>10}"
            f"{'P@5':>10}"
            f"{'R@5':>10}"
        )

        print("-" * 80)

        for strategy, metrics in summary.items():

            print(
                f"{strategy:<20}"
                f"{metrics['hit_at_1']:>10.2%}"
                f"{metrics['hit_at_3']:>10.2%}"
                f"{metrics['hit_at_5']:>10.2%}"
                f"{metrics['mrr_at_5']:>10.4f}"
                f"{metrics['precision_at_5']:>10.2%}"
                f"{metrics['recall_at_5']:>10.2%}"
            )

        print("\nLATENCY COMPARISON (milliseconds)")
        print("-" * 70)

        print(
            f"{'Strategy':<20}"
            f"{'Average':>15}"
            f"{'Median':>15}"
            f"{'P95':>15}"
        )

        for strategy, metrics in summary.items():

            print(
                f"{strategy:<20}"
                f"{metrics['average_latency_ms']:>15.3f}"
                f"{metrics['median_latency_ms']:>15.3f}"
                f"{metrics['p95_latency_ms']:>15.3f}"
            )

        comparison = self.compare_reranking()

        print("\nRERANKING IMPACT ON FIRST RELEVANT RANK")
        print("-" * 70)

        print(
            "Improved queries:",
            len(comparison["improved"])
        )

        print(
            "Unchanged queries:",
            len(comparison["unchanged"])
        )

        print(
            "Degraded queries:",
            len(comparison["degraded"])
        )

        for category in ("improved", "degraded"):

            print(f"\n{category.upper()} QUERIES")

            if not comparison[category]:

                print("None")

            for item in comparison[category]:

                print(
                    f"{item['query_id']}: "
                    f"{item['query']}"
                )

                print(
                    f"  Rank: {item['before_rank']}"
                    f" -> {item['after_rank']}"
                )

        print("\nMISSED QUERIES BY STRATEGY")
        print("-" * 70)

        for strategy in STRATEGIES:

            misses = [
                record
                for record in self.records
                if record["strategy"] == strategy
                and record["hit_at_5"] == 0
            ]

            print(
                f"\n{strategy}: {len(misses)} miss(es)"
            )

            for record in misses:

                print(
                    f"  {record['query_id']}: "
                    f"{record['query']}"
                )

    # --------------------------------------------------
    # Export evaluation results
    # --------------------------------------------------

    def save_results(
        self,
        output_dir: Path = OUTPUT_DIR
    ) -> dict:

        if not self.records:
            raise RuntimeError(
                "No evaluation results to save."
            )

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        json_path = (
            output_dir / "retrieval_results.json"
        )

        csv_path = (
            output_dir / "retrieval_results.csv"
        )

        summary = self.summarize()

        report = {
            "repository": self.retriever.repository,
            "branch": self.retriever.branch,
            "top_k": self.top_k,
            "query_count": len(self.dataset),
            "retriever_configuration": (
                self.retriever.get_retriever_stats()
            ),
            "latency_method": {
                "semantic": "Measured stage latency",
                "bm25": "Measured stage latency",
                "hybrid_rrf": "Sum of stage latencies",
                "hybrid_reranked": "Measured total latency"
            },
            "dataset": self.dataset,
            "ground_truth": {
                query_id: sorted(chunk_ids)
                for query_id, chunk_ids
                in self.ground_truth.items()
            },
            "summary": summary,
            "reranking_comparison": (
                self.compare_reranking()
            ),
            "results": self.records
        }

        with json_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False
            )

        fieldnames = [
            "query_id",
            "category",
            "query",
            "strategy",
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
            "first_relevant_rank",
            "reciprocal_rank_at_5",
            "precision_at_5",
            "recall_at_5",
            "relevant_retrieved_at_5",
            "total_relevant_chunks",
            "returned_results",
            "latency_ms"
        ]

        with csv_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )

            writer.writeheader()
            writer.writerows(self.records)

        print("\nEVALUATION REPORTS SAVED")
        print("-" * 70)

        print("JSON:", json_path.resolve())
        print("CSV:", csv_path.resolve())

        return {
            "json": str(json_path),
            "csv": str(csv_path)
        }


# ======================================================
# METRIC VALIDATION
# ======================================================

def validate_metric_calculations() -> None:

    sample_results = [
        {"chunk_id": "a"},
        {"chunk_id": "b"},
        {"chunk_id": "c"},
        {"chunk_id": "d"},
        {"chunk_id": "e"}
    ]

    relevant_ids = {"b", "d", "f"}

    metrics = RetrievalEvaluator.calculate_metrics(
        results=sample_results,
        relevant_ids=relevant_ids
    )

    missed = RetrievalEvaluator.calculate_metrics(
        results=sample_results,
        relevant_ids={"unknown"}
    )

    empty = RetrievalEvaluator.calculate_metrics(
        results=[],
        relevant_ids={"b"}
    )

    tests = {
        "Hit@1 calculation": (
            metrics["hit_at_1"] == 0
        ),
        "Hit@3 calculation": (
            metrics["hit_at_3"] == 1
        ),
        "Hit@5 calculation": (
            metrics["hit_at_5"] == 1
        ),
        "First relevant rank": (
            metrics["first_relevant_rank"] == 2
        ),
        "Reciprocal rank calculation": (
            math.isclose(
                metrics["reciprocal_rank_at_5"],
                0.5
            )
        ),
        "Precision calculation": (
            math.isclose(
                metrics["precision_at_5"],
                0.4
            )
        ),
        "Recall calculation": (
            math.isclose(
                metrics["recall_at_5"],
                2 / 3
            )
        ),
        "Missing relevant result": (
            missed["reciprocal_rank_at_5"] == 0
            and missed["hit_at_5"] == 0
        ),
        "Empty retrieval results": (
            empty["hit_at_5"] == 0
            and empty["precision_at_5"] == 0
            and empty["recall_at_5"] == 0
        ),
        "Percentile calculation": (
            math.isclose(
                RetrievalEvaluator.percentile(
                    [10, 20, 30, 40, 50],
                    95
                ),
                48.0
            )
        ),
        "Ground truth rule matching": (
            RetrievalEvaluator.matches_rule(
                {
                    "path": "app.py",
                    "symbol": "load_data",
                    "content": "df = pd.read_csv(path)"
                },
                {
                    "path": "app.py",
                    "symbol": "load_data",
                    "contains": ["pd.read_csv"]
                }
            )
        )
    }

    print("\nMETRIC VALIDATION TESTS")
    print("=" * 70)

    for name, passed in tests.items():

        print(f"{name}: {passed}")

    print(
        f"\nTests passed: "
        f"{sum(tests.values())}/{len(tests)}"
    )

    if not all(tests.values()):

        raise AssertionError(
            "Metric validation failed."
        )


# ======================================================
# MAIN EVALUATION ENTRY POINT
# ======================================================

if __name__ == "__main__":

    validate_metric_calculations()

    retriever = HybridRetriever(
        repository=REPOSITORY,
        branch=BRANCH,
        candidate_k=CANDIDATE_K,
        semantic_weight=1.0,
        keyword_weight=1.0,
        rrf_k=60,
        enable_reranking=True
    )

    try:

        print("\nRETRIEVER INITIALIZATION")
        print("=" * 70)

        stats = retriever.initialize()

        print("Repository:", stats["repository"])
        print("Branch:", stats["branch"])
        print("Indexed chunks:", stats["indexed_chunks"])
        print("Vocabulary size:", stats["vocabulary_size"])
        print("Embedding model:", stats["embedding_model"])
        print("Candidate K:", CANDIDATE_K)
        print("Evaluation Top K:", TOP_K)
        print("Evaluation queries:", len(EVALUATION_DATASET))

        print(
            f"Initialization time: "
            f"{stats['initialization_seconds']:.4f}s"
        )

        evaluator = RetrievalEvaluator(
            retriever=retriever,
            dataset=EVALUATION_DATASET,
            top_k=TOP_K
        )

        evaluator.evaluate(warmup=True)

        evaluator.print_summary()

        evaluator.save_results()

    finally:

        retriever.close()
