
from typing import TypedDict, Any


class AgentState(TypedDict, total=False):

    # User input
    question: str
    repository: str
    branch: str

    # Routing information
    intent: str
    routing_reason: str
    tool_name: str
    tool_arguments: dict[str, Any]

    # Execution results
    tool_result: dict[str, Any]
    answer: str
    sources: list[dict[str, Any]]

    # Execution status
    status: str
    error: str | None

    # Execution metadata
    execution_trace: list[str]
    started_at: float
    timings: dict[str, float]

    # Final structured response
    response: dict[str, Any]
