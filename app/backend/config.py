import os

from dotenv import load_dotenv


load_dotenv()


def positive_int(name, default):

    value = int(os.getenv(name, str(default)))

    if value <= 0:
        raise ValueError(f"{name} must be positive.")

    return value


def env_bool(name, default=False):

    value = os.getenv(
        name,
        str(default),
    ).strip().lower()

    if value in {"true", "1", "yes"}:
        return True

    if value in {"false", "0", "no"}:
        return False

    raise ValueError(f"Invalid boolean value for {name}.")


# Application configuration

APP_NAME = "GitHub AI Assistant"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = (
    "An agentic AI assistant for understanding "
    "public GitHub repositories using hybrid RAG, "
    "LangGraph and source-grounded responses."
)


# Model configuration

MODEL_NAME = os.getenv(
    "LLM_MODEL",
    "qwen2.5-coder:3b",
)


# Server configuration

API_HOST = os.getenv(
    "API_HOST",
    "127.0.0.1",
)

API_PORT = positive_int("API_PORT", 8000)


# Application limits

MAX_QUESTION_LENGTH = 2000

MAX_REPOSITORY_URL_LENGTH = 300

MAX_SEARCH_RESULTS = 20

DEFAULT_SEARCH_RESULTS = 5

MAX_CACHED_AGENTS = positive_int(
    "MAX_CACHED_AGENTS",
    2,
)


# Security configuration

PUBLIC_DEPLOYMENT = env_bool(
    "PUBLIC_DEPLOYMENT",
    False,
)

BACKEND_API_KEY = os.getenv(
    "BACKEND_API_KEY",
    "",
).strip()

RATE_LIMIT_PER_MINUTE = positive_int(
    "RATE_LIMIT_PER_MINUTE",
    15,
)

GLOBAL_RATE_LIMIT_PER_MINUTE = positive_int(
    "GLOBAL_RATE_LIMIT_PER_MINUTE",
    60,
)

MAX_CONCURRENT_OPERATIONS = positive_int(
    "MAX_CONCURRENT_OPERATIONS",
    1,
)

MAX_REQUEST_BODY_BYTES = positive_int(
    "MAX_REQUEST_BODY_BYTES",
    16384,
)

MAX_RATE_LIMIT_CLIENTS = positive_int(
    "MAX_RATE_LIMIT_CLIENTS",
    1000,
)

ALLOW_FORCE_REINDEX = env_bool(
    "ALLOW_FORCE_REINDEX",
    not PUBLIC_DEPLOYMENT,
)


# Index resource limits

MAX_CHUNKS_PER_REPOSITORY = positive_int(
    "MAX_CHUNKS_PER_REPOSITORY",
    1000,
)

MAX_TOTAL_VECTOR_POINTS = positive_int(
    "MAX_TOTAL_VECTOR_POINTS",
    10000,
)


# Index metadata storage

INDEX_MANIFEST_DIRECTORY = os.getenv(
    "INDEX_MANIFEST_DIRECTORY",
    "data/index_manifests",
)

INDEX_VERSION = "1"


# Validate public deployment configuration

if PUBLIC_DEPLOYMENT:

    if len(BACKEND_API_KEY) < 32:

        raise RuntimeError(
            "Public deployment requires a backend "
            "API key of at least 32 characters."
        )

    if ALLOW_FORCE_REINDEX:

        raise RuntimeError(
            "Force reindex must be disabled "
            "in public deployment."
        )