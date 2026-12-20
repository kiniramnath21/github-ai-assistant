
import math

from collections import Counter, defaultdict

from app.rag.tokenizer import CodeTokenizer


DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 5


class BM25KeywordSearch:

    def __init__(
        self,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B
    ):

        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError(
                "k1 must be a positive finite number."
            )

        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError(
                "b must be between 0 and 1."
            )

        self.k1 = k1
        self.b = b

        self.tokenizer = CodeTokenizer()

        self.chunks = []
        self.document_lengths = []

        self.document_frequencies = Counter()
        self.inverted_index = defaultdict(dict)

        self.idf = {}

        self.total_documents = 0
        self.average_document_length = 0.0

        self.repository = None
        self.branch = None

    def build_index(
        self,
        chunks: list[dict]
    ) -> None:

        if not chunks:
            raise ValueError(
                "Cannot build an index from empty chunks."
            )

        # Keep each lexical index scoped to one
        # repository and branch.
        repository_scopes = {
            (chunk["repository"], chunk["branch"])
            for chunk in chunks
        }

        if len(repository_scopes) != 1:
            raise ValueError(
                "All chunks must belong to the same "
                "repository and branch."
            )

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        # Build new index structures before replacing
        # any previously built index.
        document_lengths = []
        document_frequencies = Counter()
        inverted_index = defaultdict(dict)

        for document_id, chunk in enumerate(chunks):

            tokens = self.tokenizer.tokenize_chunk(
                chunk
            )

            document_lengths.append(
                len(tokens)
            )

            term_frequencies = Counter(tokens)

            # Each unique term contributes once
            # to document frequency.
            document_frequencies.update(
                term_frequencies.keys()
            )

            # Store document IDs and term frequencies
            # for each indexed term.
            for term, frequency in term_frequencies.items():

                inverted_index[term][document_id] = (
                    frequency
                )

        total_documents = len(chunks)

        average_document_length = (
            sum(document_lengths)
            / total_documents
        )

        if average_document_length == 0:
            raise ValueError(
                "The indexed chunks contain no tokens."
            )

        idf = {}

        for term, frequency in document_frequencies.items():

            idf[term] = math.log1p(
                (
                    total_documents
                    - frequency
                    + 0.5
                )
                / (frequency + 0.5)
            )

        # Replace the existing index only after
        # successful construction.
        self.chunks = [
            dict(chunk)
            for chunk in chunks
        ]

        self.document_lengths = document_lengths

        self.document_frequencies = (
            document_frequencies
        )

        self.inverted_index = inverted_index

        self.total_documents = total_documents

        self.average_document_length = (
            average_document_length
        )

        self.idf = idf

        self.repository, self.branch = next(
            iter(repository_scopes)
        )

    def _calculate_term_score(
        self,
        term: str,
        document_id: int,
        term_frequency: int
    ) -> float:

        document_length = (
            self.document_lengths[document_id]
        )

        idf = self.idf[term]

        numerator = (
            term_frequency
            * (self.k1 + 1)
        )

        denominator = (
            term_frequency
            + self.k1
            * (
                1 - self.b
                + self.b
                * (
                    document_length
                    / self.average_document_length
                )
            )
        )

        return idf * (
            numerator / denominator
        )

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        language: str | None = None,
        path: str | None = None
    ) -> list[dict]:

        if self.total_documents == 0:
            raise RuntimeError(
                "Build the keyword index before searching."
            )

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        # Deduplicate query terms so that repeating
        # a word does not artificially increase its weight.
        query_tokens = list(
            dict.fromkeys(
                self.tokenizer.tokenize(query)
            )
        )

        if not query_tokens:
            return []

        scores = defaultdict(float)

        for term in query_tokens:

            if term not in self.inverted_index:
                continue

            matching_documents = (
                self.inverted_index[term]
            )

            for document_id, frequency in matching_documents.items():

                chunk = self.chunks[document_id]

                if (
                    language is not None
                    and chunk["language"] != language
                ):
                    continue

                if (
                    path is not None
                    and chunk["path"] != path
                ):
                    continue

                scores[document_id] += (
                    self._calculate_term_score(
                        term=term,
                        document_id=document_id,
                        term_frequency=frequency
                    )
                )

        ranked_documents = sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                self.chunks[item[0]]["chunk_id"]
            )
        )

        results = []

        for document_id, score in ranked_documents[:top_k]:

            if score <= 0:
                continue

            chunk = self.chunks[document_id]

            results.append({
                **chunk,
                "score": score,
                "bm25_score": score,
                "retrieval_method": "bm25"
            })

        return results

    def get_index_stats(self) -> dict:

        return {
            "repository": self.repository,
            "branch": self.branch,
            "total_documents": self.total_documents,
            "vocabulary_size": len(self.idf),
            "total_tokens": sum(
                self.document_lengths
            ),
            "average_document_length": (
                self.average_document_length
            ),
            "k1": self.k1,
            "b": self.b
        }


if __name__ == "__main__":

    import time

    from app.ingestion.repository_loader import (
        RepositoryLoader
    )

    from app.parsers.code_parser import CodeParser
    from app.rag.chunker import CodeChunker

    REPO_URL = (
        "https://github.com/"
        "kiniramnath21/Netflix_Show_Clustering"
    )

    print("\nREPOSITORY INGESTION")
    print("-" * 60)

    loader = RepositoryLoader()

    repository = loader.load_repository(
        REPO_URL
    )

    print("\nSOURCE CODE PARSING")
    print("-" * 60)

    parser = CodeParser()

    parsed_repository = parser.parse_repository(
        repository
    )

    print("Parsing completed.")

    print("\nCODE CHUNKING")
    print("-" * 60)

    chunker = CodeChunker()

    chunks = chunker.chunk_repository(
        parsed_repository
    )

    print("Total chunks:", len(chunks))

    print("\nBM25 INDEX CONSTRUCTION")
    print("-" * 60)

    keyword_search = BM25KeywordSearch()

    start_time = time.perf_counter()

    keyword_search.build_index(chunks)

    index_time = (
        time.perf_counter() - start_time
    )

    stats = keyword_search.get_index_stats()

    print("Repository:", stats["repository"])
    print("Branch:", stats["branch"])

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

    print(
        "Average document length:",
        round(
            stats["average_document_length"],
            2
        )
    )

    print("k1:", stats["k1"])
    print("b:", stats["b"])

    print(
        f"Index construction time: "
        f"{index_time:.4f} seconds"
    )

    print("\nTERM FREQUENCY ANALYSIS")
    print("-" * 60)

    sample_terms = [
        "get_recommendations",
        "apply_pca",
        "kmeans",
        "python",
        "data",
        "the"
    ]

    for term in sample_terms:

        frequency = (
            keyword_search.document_frequencies.get(
                term, 0
            )
        )

        idf = keyword_search.idf.get(
            term, 0.0
        )

        print(
            f"{term:<25} "
            f"DF: {frequency:<5} "
            f"IDF: {idf:.4f}"
        )

    print("\nUNKNOWN TERM TEST")
    print("-" * 60)

    unknown_results = keyword_search.search(
        "xyznonexistentidentifier987654"
    )

    print(
        "Results:",
        len(unknown_results)
    )

    print(
        "Unknown term test:",
        len(unknown_results) == 0
    )

    print("\nFILE FILTER TEST")
    print("-" * 60)

    filtered_results = keyword_search.search(
        query="PCA dimensionality reduction",
        path="clustering.py",
        top_k=3
    )

    print(
        "Results:",
        len(filtered_results)
    )

    print(
        "File filtering:",
        bool(filtered_results)
        and all(
            result["path"] == "clustering.py"
            for result in filtered_results
        )
    )

    print("\nBM25 KEYWORD SEARCH")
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

        results = keyword_search.search(
            query=query,
            top_k=3
        )

        search_time = (
            time.perf_counter() - start_time
        )

        print(
            f"\nRetrieved {len(results)} results "
            f"in {search_time:.6f} seconds."
        )

        print(
            "Query tokens:",
            keyword_search.tokenizer.tokenize(query)
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("\n" + "=" * 60)

            print("Rank:", rank)

            print(
                f"BM25 Score: "
                f"{result['bm25_score']:.4f}"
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
