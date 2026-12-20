
from typing import Any

from pydantic import BaseModel, Field, ConfigDict

from app.backend.config import (
    MAX_QUESTION_LENGTH,
    MAX_REPOSITORY_URL_LENGTH,
    MAX_SEARCH_RESULTS,
    DEFAULT_SEARCH_RESULTS,
)


class RepositoryRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    repository_url: str = Field(
        min_length=1,
        max_length=MAX_REPOSITORY_URL_LENGTH,
        description="Public GitHub repository URL",
        examples=[
            "https://github.com/kiniramnath21/"
            "Netflix_Show_Clustering"
        ],
    )


class IndexRepositoryRequest(RepositoryRequest):

    force_reindex: bool = Field(
        default=False,
        description="Rebuild the repository index",
    )


class ChatRequest(RepositoryRequest):

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        examples=[
            "How does get_recommendations work?"
        ],
    )


class SearchRequest(RepositoryRequest):

    query: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        examples=["apply_pca"],
    )

    top_k: int = Field(
        default=DEFAULT_SEARCH_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS,
    )

    language: str | None = Field(
        default=None,
        max_length=50,
    )

    path: str | None = Field(
        default=None,
        max_length=500,
    )


class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    model: str

    services: dict[str, Any]


class IndexResponse(BaseModel):

    status: str

    repository: str

    branch: str

    indexed_chunks: int

    cache_hit: bool

    statistics: dict[str, Any]

    timings: dict[str, float]


class RepositoryStatusResponse(BaseModel):

    repository: str

    branch: str

    indexed: bool

    indexed_chunks: int

    agent_cached: bool

    refresh_required: bool


class ChatResponse(BaseModel):

    question: str

    repository: str

    branch: str

    intent: str

    routing_reason: str

    tool_used: str

    tool_arguments: dict[str, Any]

    status: str

    answer: str

    sources: list[dict[str, Any]]

    error: str | None = None

    execution_trace: list[str]

    timings: dict[str, float]

    tool_result: dict[str, Any]


class SearchResponse(BaseModel):

    status: str

    repository: str

    branch: str

    answer: str

    sources: list[dict[str, Any]]

    matches: list[dict[str, Any]]

    statistics: dict[str, Any]

    timings: dict[str, Any]
