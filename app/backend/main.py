
import os
import logging

from contextlib import asynccontextmanager

import requests

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
)

from app.backend.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    MODEL_NAME,
    API_HOST,
    API_PORT,
    MAX_REPOSITORY_URL_LENGTH,
    PUBLIC_DEPLOYMENT,
    ALLOW_FORCE_REINDEX,
)

from app.backend.schemas import (
    IndexRepositoryRequest,
    ChatRequest,
    SearchRequest,
    HealthResponse,
    IndexResponse,
    RepositoryStatusResponse,
    ChatResponse,
    SearchResponse,
)

from app.backend.agent_manager import AgentManager

from app.backend.security import SecurityMiddleware

from app.rag.vector_store import VectorStore


# ------------------------------------------------------
# Logging configuration
# ------------------------------------------------------

logging.basicConfig(
    level=logging.INFO
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Application lifecycle
# ------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting GitHub AI Assistant backend."
    )

    logger.info(
        "Public deployment mode: %s",
        PUBLIC_DEPLOYMENT,
    )

    app.state.agent_manager = AgentManager()

    try:

        yield

    finally:

        app.state.agent_manager.close()

        logger.info(
            "GitHub AI Assistant backend stopped."
        )


# ------------------------------------------------------
# FastAPI application
# ------------------------------------------------------

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,

    docs_url=(
        None
        if PUBLIC_DEPLOYMENT
        else "/docs"
    ),

    redoc_url=(
        None
        if PUBLIC_DEPLOYMENT
        else "/redoc"
    ),

    openapi_url=(
        None
        if PUBLIC_DEPLOYMENT
        else "/openapi.json"
    ),
)


# ------------------------------------------------------
# Security middleware
# ------------------------------------------------------

app.add_middleware(SecurityMiddleware)


# ------------------------------------------------------
# Shared helpers
# ------------------------------------------------------

def get_manager(request: Request):

    return request.app.state.agent_manager


# ------------------------------------------------------
# Centralized error handling
# ------------------------------------------------------

def handle_error(error):

    if isinstance(error, HTTPException):

        raise error

    # Reject private or unauthorized repositories.

    if isinstance(error, PermissionError):

        raise HTTPException(
            status_code=403,
            detail=(
                "Access denied. Only supported "
                "public repositories are allowed."
            ),
        ) from error

    # Invalid request or unsupported repository.

    if isinstance(error, ValueError):

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid repository URL, request, "
                "unsupported repository content, "
                "or indexing resource limit exceeded."
            ),
        ) from error

    # External service timeout.

    if isinstance(
        error,
        requests.exceptions.Timeout,
    ):

        raise HTTPException(
            status_code=504,
            detail=(
                "An external service timed out."
            ),
        ) from error

    # External service connection failure.

    if isinstance(
        error,
        requests.exceptions.ConnectionError,
    ):

        raise HTTPException(
            status_code=503,
            detail=(
                "An external service is unavailable."
            ),
        ) from error

    # External HTTP errors.

    if isinstance(
        error,
        requests.exceptions.HTTPError,
    ):

        response = error.response

        status = (
            response.status_code
            if response is not None
            else None
        )

        if status == 404:

            raise HTTPException(
                status_code=404,
                detail=(
                    "Requested resource not found."
                ),
            ) from error

        if status == 401:

            raise HTTPException(
                status_code=502,
                detail=(
                    "External service authentication "
                    "failed."
                ),
            ) from error

        if status == 403:

            raise HTTPException(
                status_code=403,
                detail=(
                    "External service denied "
                    "the request."
                ),
            ) from error

        if status == 429:

            raise HTTPException(
                status_code=429,
                detail=(
                    "External service rate limit "
                    "was reached."
                ),
            ) from error

        raise HTTPException(
            status_code=502,
            detail=(
                "An external service returned "
                "an unsuccessful response."
            ),
        ) from error

    # Log only the exception type to avoid
    # exposing credentials or sensitive details.

    logger.error(
        "Backend operation failed: %s",
        type(error).__name__,
    )

    raise HTTPException(
        status_code=500,
        detail=(
            "The operation could not be completed. "
            "Check the backend services and logs."
        ),
    ) from error


# ------------------------------------------------------
# Root endpoint
# ------------------------------------------------------

@app.get("/")
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "documentation": (
            None
            if PUBLIC_DEPLOYMENT
            else "/docs"
        ),
        "health": "/health",
    }


# ------------------------------------------------------
# Health check
# ------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
)
def health(request: Request):

    services = {}

    # --------------------------------------------------
    # Check Qdrant vector database
    # --------------------------------------------------

    vector_store = None

    try:

        vector_store = VectorStore()

        health_result = vector_store.health_check()

        if health_result is False:

            raise RuntimeError(
                "Qdrant health check failed."
            )

        services["qdrant"] = {
            "status": "available",
        }

    except Exception:

        services["qdrant"] = {
            "status": "unavailable",
        }

    finally:

        if vector_store is not None:

            try:

                vector_store.close()

            except Exception:

                logger.warning(
                    "Vector store cleanup failed."
                )

    # --------------------------------------------------
    # Check Ollama and installed models
    # --------------------------------------------------

    try:

        ollama_url = os.getenv(
            "OLLAMA_HOST",
            "http://127.0.0.1:11434",
        ).rstrip("/")

        if not ollama_url.startswith(
            ("http://", "https://")
        ):

            ollama_url = (
                f"http://{ollama_url}"
            )

        response = requests.get(
            f"{ollama_url}/api/tags",
            timeout=5,
            allow_redirects=False,
        )

        if response.status_code != 200:

            raise RuntimeError(
                "Ollama health check failed."
            )

        installed_models = [
            model.get("name", "")
            for model in response.json().get(
                "models", []
            )
        ]

        generation_available = (
            MODEL_NAME in installed_models
            or f"{MODEL_NAME}:latest"
            in installed_models
        )

        embedding_available = any(
            name.split(":")[0]
            == "nomic-embed-text"
            for name in installed_models
        )

        services["ollama"] = {
            "status": "available",
            "generation_model_available": (
                generation_available
            ),
            "embedding_model_available": (
                embedding_available
            ),
        }

    except Exception:

        services["ollama"] = {
            "status": "unavailable",
            "generation_model_available": False,
            "embedding_model_available": False,
        }

    # --------------------------------------------------
    # Agent cache statistics
    # --------------------------------------------------

    cache_stats = (
        get_manager(request).get_cache_stats()
    )

    # Do not expose repository names accessed
    # by other users.

    services["agent_cache"] = {
        "cached_agents": (
            cache_stats["cached_agents"]
        ),
        "maximum_cached_agents": (
            cache_stats["maximum_cached_agents"]
        ),
    }

    # --------------------------------------------------
    # Determine overall service health
    # --------------------------------------------------

    healthy = (
        services["qdrant"]["status"]
        == "available"

        and services["ollama"]["status"]
        == "available"

        and services["ollama"][
            "generation_model_available"
        ]

        and services["ollama"][
            "embedding_model_available"
        ]
    )

    return {
        "status": (
            "healthy"
            if healthy
            else "degraded"
        ),
        "application": APP_NAME,
        "version": APP_VERSION,
        "model": MODEL_NAME,
        "services": services,
    }


# ------------------------------------------------------
# Repository indexing endpoint
# ------------------------------------------------------

@app.post(
    "/repositories/index",
    response_model=IndexResponse,
)
def index_repository(
    payload: IndexRepositoryRequest,
    request: Request,
):

    # Prevent expensive forced reindexing
    # when disabled by server configuration.

    if (
        payload.force_reindex
        and not ALLOW_FORCE_REINDEX
    ):

        raise HTTPException(
            status_code=403,
            detail=(
                "Force reindexing is disabled "
                "on this server."
            ),
        )

    try:

        return (
            get_manager(request).index_repository(
                repository_url=payload.repository_url,
                force_reindex=payload.force_reindex,
            )
        )

    except Exception as error:

        handle_error(error)


# ------------------------------------------------------
# Repository status endpoint
# ------------------------------------------------------

@app.get(
    "/repositories/status",
    response_model=RepositoryStatusResponse,
)
def repository_status(
    request: Request,
    repository_url: str = Query(
        ...,
        min_length=1,
        max_length=MAX_REPOSITORY_URL_LENGTH,
    ),
):

    try:

        return (
            get_manager(request).get_repository_status(
                repository_url
            )
        )

    except Exception as error:

        handle_error(error)


# ------------------------------------------------------
# Chat endpoint
# ------------------------------------------------------

@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(
    payload: ChatRequest,
    request: Request,
):

    try:

        result = get_manager(request).ask(
            repository_url=payload.repository_url,
            question=payload.question,
        )

        # Do not expose internal exception details
        # in API responses.

        if result.get("error"):

            result["error"] = (
                "Agent execution failed."
            )

        # Sanitize nested tool errors when present.

        tool_result = result.get("tool_result")

        if isinstance(tool_result, dict):

            if tool_result.get("error"):

                tool_result["error"] = (
                    "Tool execution failed."
                )

        return result

    except Exception as error:

        handle_error(error)


# ------------------------------------------------------
# Direct code search endpoint
# ------------------------------------------------------

@app.post(
    "/search",
    response_model=SearchResponse,
)
def search(
    payload: SearchRequest,
    request: Request,
):

    try:

        return get_manager(request).search(
            repository_url=payload.repository_url,
            query=payload.query,
            top_k=payload.top_k,
            language=payload.language,
            path=payload.path,
        )

    except Exception as error:

        handle_error(error)


# ------------------------------------------------------
# Run backend directly
# ------------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        workers=1,
        proxy_headers=False,
        timeout_keep_alive=5,
    )
