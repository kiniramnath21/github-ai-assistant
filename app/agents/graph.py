
import json
import time

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from app.agents.state import AgentState
from app.agents.nodes import AgentNodes

from app.rag.rag_pipeline import RAGPipeline

from app.tools.repository_tools import (
    RepositoryTools,
)

from app.tools.github_tools import (
    GitHubTools,
)

from app.tools.code_tools import (
    CodeTools,
)


class GitHubAgent:

    def __init__(
        self,
        repository,
        branch="main",
        model_name="qwen2.5-coder:3b",
    ):

        self.repository = repository
        self.branch = branch
        self.model_name = model_name

        self.pipeline = RAGPipeline(
            repository=repository,
            branch=branch,
            model_name=model_name,
        )

        self.repository_tools = RepositoryTools(
            self.pipeline
        )

        self.github_tools = GitHubTools(
            repository=repository,
            branch=branch,
        )

        self.code_tools = CodeTools(
            self.pipeline
        )

        self.nodes = AgentNodes(
            repository_tools=self.repository_tools,
            github_tools=self.github_tools,
            code_tools=self.code_tools,
        )

        self.graph = self.build_graph()

        self.initialized = False

    # --------------------------------------------------
    # Build LangGraph workflow
    # --------------------------------------------------

    def build_graph(self):

        workflow = StateGraph(AgentState)

        # Register nodes.

        workflow.add_node(
            "route_intent",
            self.nodes.route_intent,
        )

        workflow.add_node(
            "rag",
            self.nodes.rag_node,
        )

        workflow.add_node(
            "search",
            self.nodes.search_node,
        )

        workflow.add_node(
            "github",
            self.nodes.github_node,
        )

        workflow.add_node(
            "code",
            self.nodes.code_node,
        )

        workflow.add_node(
            "finalize",
            self.nodes.finalize_node,
        )

        # Entry point.

        workflow.add_edge(
            START,
            "route_intent",
        )

        # Conditional routing.

        workflow.add_conditional_edges(
            "route_intent",
            self.nodes.select_node,
            {
                "rag": "rag",
                "search": "search",
                "github": "github",
                "code": "code",
            },
        )

        # Connect tool nodes to final response.

        workflow.add_edge(
            "rag",
            "finalize",
        )

        workflow.add_edge(
            "search",
            "finalize",
        )

        workflow.add_edge(
            "github",
            "finalize",
        )

        workflow.add_edge(
            "code",
            "finalize",
        )

        # Exit point.

        workflow.add_edge(
            "finalize",
            END,
        )

        return workflow.compile()

    # --------------------------------------------------
    # Initialize agent resources
    # --------------------------------------------------

    def initialize(self):

        self.initialized = False

        start = time.perf_counter()

        repository_metadata = (
            self.github_tools
            .get_repository_metadata()
        )

        pipeline_stats = (
            self.pipeline.initialize()
        )

        self.initialized = True

        return {
            "repository": self.repository,
            "branch": self.branch,
            "model": self.model_name,
            "initialized": True,
            "repository_metadata": (
                repository_metadata
            ),
            "rag_pipeline": pipeline_stats,
            "graph_nodes": [
                "route_intent",
                "rag",
                "search",
                "github",
                "code",
                "finalize",
            ],
            "initialization_seconds": (
                time.perf_counter() - start
            ),
        }

    # --------------------------------------------------
    # Execute agent
    # --------------------------------------------------

    def ask(self, question):

        if not self.initialized:

            raise RuntimeError(
                "Agent is not initialized. "
                "Call initialize() first."
            )

        question = self.pipeline.validate_question(
            question
        )

        initial_state: AgentState = {
            "question": question,
            "repository": self.repository,
            "branch": self.branch,
            "intent": "",
            "tool_name": "",
            "tool_arguments": {},
            "tool_result": {},
            "answer": "",
            "sources": [],
            "status": "processing",
            "error": None,
            "execution_trace": [],
            "started_at": time.perf_counter(),
            "timings": {},
        }

        final_state = self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": 10
            },
        )

        return final_state["response"]

    # --------------------------------------------------
    # Export graph structure as Mermaid
    # --------------------------------------------------

    def get_graph_diagram(self):

        return (
            self.graph.get_graph()
            .draw_mermaid()
        )

    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    def close(self):

        try:

            self.pipeline.close()

        finally:

            self.github_tools.close()
            self.initialized = False


# ------------------------------------------------------
# Display agent response
# ------------------------------------------------------

def print_response(response):

    print("\n" + "=" * 80)
    print("GITHUB AI AGENT")
    print("=" * 80)

    print(
        f"\nStatus: {response['status']}"
    )

    print(
        f"Intent: {response['intent']}"
    )

    print(
        f"Tool used: {response['tool_used']}"
    )

    print(
        f"Routing reason: "
        f"{response['routing_reason']}"
    )

    print("\nTOOL ARGUMENTS")
    print("-" * 80)

    print(
        json.dumps(
            response["tool_arguments"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nANSWER")
    print("-" * 80)

    print(response["answer"])

    if response.get("error"):

        print("\nERROR")
        print("-" * 80)

        print(response["error"])

    print("\nSOURCES")
    print("-" * 80)

    if not response["sources"]:

        print("No source references.")

    for source in response["sources"]:

        source_id = source["source_id"]

        title = (
            source.get("path")
            or source.get("title")
            or "Source"
        )

        print(
            f"[{source_id}] {title}"
        )

        if source.get("start_line"):

            print(
                f"    Lines: "
                f"{source['start_line']}-"
                f"{source['end_line']}"
            )

        if source.get("symbol"):

            print(
                f"    Symbol: {source['symbol']}"
            )

        if source.get("url"):

            print(
                f"    URL: {source['url']}"
            )

    print("\nEXECUTION TRACE")
    print("-" * 80)

    print(
        " -> ".join(
            response["execution_trace"]
        )
    )

    print("\nPERFORMANCE")
    print("-" * 80)

    for key, value in response[
        "timings"
    ].items():

        print(
            f"{key}: {value:.4f}s"
        )

    tool_result = response.get(
        "tool_result", {}
    )

    if "citation_retry_used" in tool_result:

        print(
            "\nCitation retry used: "
            f"{tool_result['citation_retry_used']}"
        )

    if "analysis_status" in tool_result:

        print(
            "\nAnalysis status: "
            f"{tool_result['analysis_status']}"
        )

    if "code_executed" in tool_result:

        print(
            "\nCode executed: "
            f"{tool_result['code_executed']}"
        )


# ------------------------------------------------------
# Interactive agent CLI
# ------------------------------------------------------

def main():

    repository = (
        "kiniramnath21/Netflix_Show_Clustering"
    )

    branch = "main"

    agent = None

    print("=" * 80)
    print("GITHUB AI ASSISTANT - LANGGRAPH AGENT")
    print("=" * 80)

    try:

        agent = GitHubAgent(
            repository=repository,
            branch=branch,
        )

        initialization = agent.initialize()

        print("\nINITIALIZATION")
        print("-" * 80)

        print(
            json.dumps(
                initialization,
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nLANGGRAPH WORKFLOW")
        print("-" * 80)

        print(
            agent.get_graph_diagram()
        )

        print("\nAgent ready.")

        print(
            "Ask about source code, architecture, "
            "commits, issues, pull requests, "
            "potential bugs or unit tests."
        )

        print("Type 'exit' to quit.")

        while True:

            try:

                question = input(
                    "\nQuestion: "
                ).strip()

            except (
                EOFError,
                KeyboardInterrupt,
            ):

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

                response = agent.ask(question)

                print_response(response)

            except Exception as error:

                print(
                    f"\nAgent execution failed: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )

    except Exception as error:

        print(
            f"\nAgent initialization failed: "
            f"{type(error).__name__}: "
            f"{error}"
        )

    finally:

        if agent is not None:

            agent.close()


if __name__ == "__main__":

    main()
