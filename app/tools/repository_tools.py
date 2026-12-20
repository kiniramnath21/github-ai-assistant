
from app.rag.rag_pipeline import RAGPipeline

from app.rag.context_builder import ContextBuilder


class RepositoryTools:

    def __init__(self, pipeline):

        if not isinstance(pipeline, RAGPipeline):

            raise TypeError(
                "Expected a RAGPipeline instance."
            )

        self.pipeline = pipeline

    # --------------------------------------------------
    # Repository question answering
    # --------------------------------------------------

    def answer_question(self, question):

        return self.pipeline.ask(
            question=question,
            include_diagnostics=False,
        )

    # --------------------------------------------------
    # Repository architecture
    # --------------------------------------------------

    def explain_repository(self, question):

        enhanced_question = (
            f"{question}\n\n"
            "Explain the architecture using the "
            "available repository evidence. "
            "Identify relevant modules, components, "
            "responsibilities and data flow. "
            "Clearly distinguish confirmed details "
            "from missing information."
        )

        return self.pipeline.ask(
            question=enhanced_question,
            include_diagnostics=False,
        )

    # --------------------------------------------------
    # Semantic and hybrid code search
    # --------------------------------------------------

    def search_code(
        self,
        query,
        top_k=5,
        language=None,
        path=None,
    ):

        if not self.pipeline.initialized:

            raise RuntimeError(
                "Repository pipeline is not initialized."
            )

        if type(top_k) is not int:

            raise ValueError(
                "top_k must be an integer."
            )

        top_k = max(1, min(top_k, 20))

        retrieval = self.pipeline.retriever.search(
            query=query,
            top_k=top_k,
            language=language,
            path=path,
            include_diagnostics=False,
        )

        chunks = retrieval["results"]

        if not chunks:

            return {
                "status": "insufficient_evidence",
                "answer": (
                    "No matching source code "
                    "was retrieved."
                ),
                "sources": [],
                "matches": [],
                "statistics": retrieval.get(
                    "statistics", {}
                ),
                "timings": retrieval.get(
                    "timings", {}
                ),
            }

        sources = []
        matches = []

        answer_lines = [
            f"Found {len(chunks)} matching "
            "repository chunks.",
            "",
        ]

        for index, chunk in enumerate(
            chunks,
            start=1,
        ):

            source_id = f"S{index}"

            source = (
                self.pipeline.context_builder
                .create_source(
                    chunk,
                    source_id,
                )
            )

            sources.append(source)

            match = {
                **source,
                "rank": index,
                "content": chunk["content"],
                "semantic_score": chunk.get(
                    "semantic_score"
                ),
                "bm25_score": chunk.get(
                    "bm25_score"
                ),
                "rrf_score": chunk.get(
                    "rrf_score"
                ),
                "rerank_score": chunk.get(
                    "rerank_score"
                ),
            }

            matches.append(match)

            symbol = (
                chunk.get("symbol")
                or "Module/documentation"
            )

            answer_lines.append(
                f"{index}. `{chunk['path']}` — "
                f"{symbol}, "
                f"lines {chunk['start_line']}-"
                f"{chunk['end_line']} "
                f"[{source_id}]"
            )

        return {
            "status": "success",
            "answer": "\n".join(answer_lines),
            "sources": sources,
            "matches": matches,
            "statistics": retrieval.get(
                "statistics", {}
            ),
            "timings": retrieval.get(
                "timings", {}
            ),
        }
