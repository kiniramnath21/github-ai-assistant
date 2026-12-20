
import json
import time

import requests

from langchain_ollama import ChatOllama

from app.rag.hybrid_retriever import (
    HybridRetriever,
)

from app.rag.context_builder import (
    ContextBuilder,
)

from app.rag.prompts import (
    RAGPromptBuilder,
)

from app.rag.citation_validator import (
    CitationValidator,
)



DEFAULT_LLM_MODEL = "qwen2.5-coder:3b"
DEFAULT_TOP_K = 5
DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_MAX_OUTPUT_TOKENS = 768
DEFAULT_MAX_QUESTION_CHARS = 2000

DEFAULT_REPEAT_PENALTY = 1.15
DEFAULT_REPEAT_LAST_N = 128


class RAGPipeline:

    def __init__(
        self,
        repository,
        branch="main",
        model_name=DEFAULT_LLM_MODEL,
        top_k=DEFAULT_TOP_K,
        max_context_chars=8000,
        enable_adaptive_weighting=False,
        enable_citation_retry=True,
    ):

        if (
            not isinstance(repository, str)
            or not repository.strip()
        ):
            raise ValueError(
                "Repository must not be empty."
            )

        if (
            not isinstance(branch, str)
            or not branch.strip()
        ):
            raise ValueError(
                "Branch must not be empty."
            )

        if type(top_k) is not int or top_k <= 0:
            raise ValueError(
                "top_k must be a positive integer."
            )

        self.repository = repository.strip()
        self.branch = branch.strip()
        self.model_name = model_name
        self.top_k = top_k

        self.enable_citation_retry = (
            enable_citation_retry
        )

        self.retriever = HybridRetriever(
            repository=self.repository,
            branch=self.branch,
            enable_adaptive_weighting=(
                enable_adaptive_weighting
            ),
        )

        self.context_builder = ContextBuilder(
            max_context_chars=max_context_chars,
            max_sources=top_k,
        )

        self.prompt_builder = RAGPromptBuilder()

        self.citation_validator = (
            CitationValidator()
        )


        self.llm = ChatOllama(
            model=self.model_name,
            temperature=0,
            num_ctx=DEFAULT_CONTEXT_WINDOW,
            num_predict=DEFAULT_MAX_OUTPUT_TOKENS,
            repeat_penalty=DEFAULT_REPEAT_PENALTY,
            repeat_last_n=DEFAULT_REPEAT_LAST_N,
        )

        self.initialized = False

    # --------------------------------------------------
    # Initialize repository retrieval
    # --------------------------------------------------

    def initialize(self):

        self.initialized = False

        start = time.perf_counter()

        retriever_stats = (
            self.retriever.initialize()
        )

        self.initialized = True

        return {
            "repository": self.repository,
            "branch": self.branch,
            "model": self.model_name,
            "initialized": True,
            "retriever": retriever_stats,
            "initialization_seconds": (
                time.perf_counter() - start
            ),
        }

    # --------------------------------------------------
    # Validate user question
    # --------------------------------------------------

    @staticmethod
    def validate_question(question):

        if (
            not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError(
                "Question must not be empty."
            )

        question = question.strip()

        if len(question) > DEFAULT_MAX_QUESTION_CHARS:

            raise ValueError(
                "Question exceeds the maximum "
                f"length of "
                f"{DEFAULT_MAX_QUESTION_CHARS} "
                "characters."
            )

        return question

    # --------------------------------------------------
    # Invoke the local LLM
    # --------------------------------------------------

    def generate_answer(
        self,
        question,
        context,
        citation_feedback=None,
    ):

        messages = self.prompt_builder.build_messages(
            question=question,
            repository=self.repository,
            branch=self.branch,
            context=context,
            citation_feedback=citation_feedback,
        )

        start = time.perf_counter()

        response = self.llm.invoke(messages)

        generation_seconds = (
            time.perf_counter() - start
        )

        answer = response.content

        if not isinstance(answer, str):

            raise RuntimeError(
                "LLM returned unsupported "
                "response content."
            )

        answer = answer.strip()

        if not answer:

            raise RuntimeError(
                "LLM returned an empty answer."
            )

        return {
            "answer": answer,
            "generation_seconds": generation_seconds,
            "usage_metadata": (
                response.usage_metadata or {}
            ),
            "response_metadata": (
                response.response_metadata or {}
            ),
        }

    # --------------------------------------------------
    # Handle missing repository evidence
    # --------------------------------------------------

    def build_insufficient_response(
        self,
        question,
        retrieval,
        context_result,
        total_start,
        context_seconds=0.0,
    ):

        return {
            "question": question,
            "repository": self.repository,
            "branch": self.branch,
            "model": self.model_name,
            "status": "insufficient_evidence",
            "answer": (
                "I could not find sufficient "
                "repository evidence to answer "
                "this question. Try mentioning "
                "a specific file, function, "
                "class, or implementation detail."
            ),
            "sources": [],
            "retrieved_sources": (
                context_result["sources"]
            ),
            "citation_validation": None,
            "citation_retry_used": False,
            "retrieval_statistics": (
                retrieval.get("statistics", {})
            ),
            "context_statistics": (
                context_result["statistics"]
            ),
            "timings": {
                "retrieval_seconds": (
                    retrieval.get(
                        "timings", {}
                    ).get("total_seconds", 0.0)
                ),
                "context_building_seconds": (
                    context_seconds
                ),
                "generation_seconds": 0.0,
                "citation_validation_seconds": 0.0,
                "retry_generation_seconds": 0.0,
                "total_seconds": (
                    time.perf_counter()
                    - total_start
                ),
            },
            "usage_metadata": {
                "initial": {},
                "retry": {},
            },
        }

    # --------------------------------------------------
    # Complete RAG workflow
    # --------------------------------------------------

    def ask(
        self,
        question,
        language=None,
        path=None,
        include_diagnostics=False,
    ):

        if not self.initialized:

            raise RuntimeError(
                "RAG pipeline is not initialized. "
                "Call initialize() first."
            )

        question = self.validate_question(
            question
        )

        total_start = time.perf_counter()

        # --------------------------------------------------
        # Step 1: Retrieve relevant repository chunks
        # --------------------------------------------------

        retrieval = self.retriever.search(
            query=question,
            top_k=self.top_k,
            language=language,
            path=path,
            include_diagnostics=include_diagnostics,
        )

        # --------------------------------------------------
        # Step 2: Construct grounded LLM context
        # --------------------------------------------------

        context_start = time.perf_counter()

        context_result = (
            self.context_builder.build_context(
                chunks=retrieval["results"],
                repository=self.repository,
                branch=self.branch,
            )
        )

        context_seconds = (
            time.perf_counter() - context_start
        )

        sources = context_result["sources"]
        context = context_result["context"]

        # No usable repository evidence

        if not sources:

            result = self.build_insufficient_response(
                question=question,
                retrieval=retrieval,
                context_result=context_result,
                total_start=total_start,
                context_seconds=context_seconds,
            )

            if include_diagnostics:

                result["diagnostics"] = {
                    "context": context,
                    "retrieval": retrieval,
                    "initial_model_answer": None,
                    "final_model_answer": None,
                }

            return result

        # --------------------------------------------------
        # Step 3: Generate an answer
        # --------------------------------------------------

        generation = self.generate_answer(
            question=question,
            context=context,
        )

        initial_generation_seconds = (
            generation["generation_seconds"]
        )

        initial_usage_metadata = (
            generation["usage_metadata"]
        )

        initial_model_answer = generation["answer"]

        answer = initial_model_answer

        # --------------------------------------------------
        # Step 4: Validate and normalize citations
        # --------------------------------------------------

        validation_start = time.perf_counter()

        validation = (
            self.citation_validator.validate(
                answer=answer,
                sources=sources,
                require_citations=True,
            )
        )

        citation_validation_seconds = (
            time.perf_counter()
            - validation_start
        )

        # --------------------------------------------------
        # Step 5: Retry once if citations are invalid
        # --------------------------------------------------

        retry_used = False
        retry_generation_seconds = 0.0
        retry_usage_metadata = {}

        if (
            not validation["valid"]
            and self.enable_citation_retry
        ):

            retry_used = True

            feedback = (
                self.citation_validator.build_feedback(
                    validation
                )
            )

            retry_generation = (
                self.generate_answer(
                    question=question,
                    context=context,
                    citation_feedback=feedback,
                )
            )

            retry_generation_seconds = (
                retry_generation[
                    "generation_seconds"
                ]
            )

            retry_usage_metadata = (
                retry_generation["usage_metadata"]
            )

            answer = retry_generation["answer"]

            validation_start = (
                time.perf_counter()
            )

            validation = (
                self.citation_validator.validate(
                    answer=answer,
                    sources=sources,
                    require_citations=True,
                )
            )

            citation_validation_seconds += (
                time.perf_counter()
                - validation_start
            )

        # Preserve raw output for local diagnostics

        final_model_answer = answer

        # --------------------------------------------------
        # Step 6: Determine final response status
        # --------------------------------------------------

        answer = validation["normalized_answer"]

        if validation["insufficient_evidence"]:

            status = "insufficient_evidence"

            answer = (
                "The retrieved repository evidence "
                "is insufficient to answer this "
                "question reliably. The requested "
                "functionality may not be present "
                "in the indexed files, or additional "
                "repository context may be required."
            )

        elif validation["valid"]:

            status = "success"

        else:

            status = "citation_validation_failed"

            answer = (
                "The model could not produce an "
                "answer with valid source references. "
                "Please rephrase the question or "
                "inspect the retrieved source files."
            )

        # --------------------------------------------------
        # Step 7: Prepare structured response
        # --------------------------------------------------

        result = {
            "question": question,
            "repository": self.repository,
            "branch": self.branch,
            "model": self.model_name,
            "status": status,
            "answer": answer,
            "sources": (
                validation["cited_sources"]
                if status == "success"
                else []
            ),
            "retrieved_sources": sources,
            "citation_validation": {
                "valid": validation["valid"],
                "insufficient_evidence": (
                    validation["insufficient_evidence"]
                ),
                "citation_count": (
                    validation["citation_count"]
                ),
                "valid_citation_ids": (
                    validation["valid_citation_ids"]
                ),
                "invalid_citation_ids": (
                    validation["invalid_citation_ids"]
                ),
                "unused_source_ids": (
                    validation["unused_source_ids"]
                ),
                "missing_citations": (
                    validation["missing_citations"]
                ),
            },
            "citation_retry_used": retry_used,
            "retrieval_statistics": (
                retrieval.get("statistics", {})
            ),
            "context_statistics": (
                context_result["statistics"]
            ),
            "timings": {
                "retrieval_seconds": (
                    retrieval.get(
                        "timings", {}
                    ).get("total_seconds", 0.0)
                ),
                "context_building_seconds": (
                    context_seconds
                ),
                "generation_seconds": (
                    initial_generation_seconds
                ),
                "citation_validation_seconds": (
                    citation_validation_seconds
                ),
                "retry_generation_seconds": (
                    retry_generation_seconds
                ),
                "total_seconds": (
                    time.perf_counter()
                    - total_start
                ),
            },
            "usage_metadata": {
                "initial": initial_usage_metadata,
                "retry": retry_usage_metadata,
            },
        }

        # --------------------------------------------------
        # Step 8: Optional development diagnostics
        # --------------------------------------------------

        if include_diagnostics:

            result["diagnostics"] = {
                "context": context,
                "retrieval": retrieval,
                "initial_model_answer": (
                    initial_model_answer
                ),
                "final_model_answer": (
                    final_model_answer
                ),
                "normalized_model_answer": (
                    validation["normalized_answer"]
                ),
            }

        return result

    # --------------------------------------------------
    # Release resources
    # --------------------------------------------------

    def close(self):

        self.retriever.close()
        self.initialized = False


# ------------------------------------------------------
# Display structured RAG response
# ------------------------------------------------------

def print_response(response):

    print("\n" + "=" * 80)
    print("GITHUB AI ASSISTANT")
    print("=" * 80)

    print(f"\nStatus: {response['status']}")

    print("\nANSWER")
    print("-" * 80)

    print(response["answer"])

    # Display cited repository sources

    print("\nCITED SOURCES")
    print("-" * 80)

    if not response["sources"]:

        print("No verified citations.")

    for source in response["sources"]:

        print(
            f"[{source['source_id']}] "
            f"{source['path']} "
            f"(Lines {source['start_line']}-"
            f"{source['end_line']})"
        )

        if source.get("symbol"):

            print(
                f"    Symbol: {source['symbol']}"
            )

        print(f"    URL: {source['url']}")

    # Display citation validation results

    print("\nCITATION VALIDATION")
    print("-" * 80)

    validation = response[
        "citation_validation"
    ]

    if validation is None:

        print("Not applicable.")

    else:

        for key, value in validation.items():

            print(f"{key}: {value}")

    print(
        "\nCitation retry used: "
        f"{response['citation_retry_used']}"
    )

    # Display context statistics

    print("\nCONTEXT STATISTICS")
    print("-" * 80)

    for key, value in response[
        "context_statistics"
    ].items():

        print(f"{key}: {value}")

    # Display performance metrics

    print("\nPERFORMANCE")
    print("-" * 80)

    for key, value in response[
        "timings"
    ].items():

        print(f"{key}: {value:.4f}s")

    # Display LLM token usage

    print("\nTOKEN USAGE")
    print("-" * 80)

    print(
        json.dumps(
            response["usage_metadata"],
            indent=2,
            ensure_ascii=False,
        )
    )


# ------------------------------------------------------
# Local development diagnostics
# ------------------------------------------------------

def print_debug_response(response):

    diagnostics = response.get(
        "diagnostics", {}
    )

    print("\nRAW MODEL OUTPUT (LOCAL DEBUG)")
    print("-" * 80)

    print(
        diagnostics.get(
            "initial_model_answer",
            "Unavailable",
        )
    )

    print("\nFINAL MODEL OUTPUT")
    print("-" * 80)

    print(
        diagnostics.get(
            "final_model_answer",
            "Unavailable",
        )
    )

    print("\nNORMALIZED MODEL OUTPUT")
    print("-" * 80)

    print(
        diagnostics.get(
            "normalized_model_answer",
            "Unavailable",
        )
    )

    print("\nRETRIEVED SOURCE REFERENCES")
    print("-" * 80)

    for source in response.get(
        "retrieved_sources", []
    ):

        print(
            f"[{source['source_id']}] "
            f"{source['path']} "
            f"(Lines {source['start_line']}-"
            f"{source['end_line']})"
        )

        if source.get("symbol"):

            print(
                f"    Symbol: {source['symbol']}"
            )


# ------------------------------------------------------
# Interactive RAG demonstration
# ------------------------------------------------------

def main():

    repository = (
        "kiniramnath21/Netflix_Show_Clustering"
    )

    branch = "main"

    pipeline = None

    print("=" * 80)
    print("GITHUB AI ASSISTANT - RAG PIPELINE")
    print("=" * 80)

    try:

        pipeline = RAGPipeline(
            repository=repository,
            branch=branch,
        )

        initialization = pipeline.initialize()

        print("\nINITIALIZATION")
        print("-" * 80)

        print(
            json.dumps(
                initialization,
                indent=2,
                ensure_ascii=False,
            )
        )

        print(
            "\nAsk questions about the repository."
        )

        print("Type 'exit' to quit.")

        while True:

            try:

                question = input(
                    "\nQuestion: "
                ).strip()

            except (EOFError, KeyboardInterrupt):

                print("\nExiting.")
                break

            if question.lower() in {
                "exit",
                "quit",
            }:

                break

            if not question:

                continue

            try:

                response = pipeline.ask(
                    question=question,
                    include_diagnostics=True,
                )

                print_response(response)

                if response["status"] == (
                    "citation_validation_failed"
                ):

                    print_debug_response(response)

            except Exception as error:

                print(
                    f"\nQuery failed: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )

    except (
        requests.RequestException,
        ValueError,
        RuntimeError,
    ) as error:

        print(
            f"\nInitialization failed: "
            f"{type(error).__name__}: {error}"
        )

    finally:

        if pipeline is not None:

            pipeline.close()


if __name__ == "__main__":

    main()
