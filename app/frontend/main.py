
import streamlit as st

from urllib.parse import urlparse

from app.frontend.api_client import (
    APIClient,
    APIError,
)


# ------------------------------------------------------
# Page configuration
# ------------------------------------------------------

st.set_page_config(
    page_title="GitHub AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------
# Application styling
# ------------------------------------------------------

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 12px;
        padding: 12px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid
            rgba(128,128,128,0.15);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------
# API client
# ------------------------------------------------------

api = APIClient()


# ------------------------------------------------------
# Session state
# ------------------------------------------------------

DEFAULT_REPOSITORY = (
    "https://github.com/kiniramnath21/"
    "Netflix_Show_Clustering"
)


def initialize_session_state():

    defaults = {
        "repository_input": DEFAULT_REPOSITORY,
        "active_repository": None,
        "repository_info": None,
        "messages": [],
        "search_result": None,
        "pending_question": None,
        "backend_health": None,
        "health_error": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


initialize_session_state()


# ------------------------------------------------------
# Backend health
# ------------------------------------------------------

def refresh_health():

    try:

        st.session_state.backend_health = (
            api.health()
        )

        st.session_state.health_error = None

    except APIError as error:

        st.session_state.backend_health = None

        st.session_state.health_error = str(error)


if (
    st.session_state.backend_health is None
    and st.session_state.health_error is None
):

    refresh_health()


# ------------------------------------------------------
# Safe source URL validation
# ------------------------------------------------------

def is_valid_github_url(url):

    if not isinstance(url, str):

        return False

    try:

        parsed = urlparse(url)

        return (
            parsed.scheme == "https"
            and parsed.netloc == "github.com"
            and bool(parsed.path.strip("/"))
        )

    except ValueError:

        return False


# ------------------------------------------------------
# Source rendering
# ------------------------------------------------------

def render_sources(sources):

    if not sources:

        return

    with st.expander(
        f"Sources and references ({len(sources)})"
    ):

        for source in sources:

            source_id = source.get(
                "source_id",
                "Source",
            )

            title = (
                source.get("path")
                or source.get("title")
                or "GitHub resource"
            )

            st.text(
                f"[{source_id}] {title}"
            )

            start_line = source.get(
                "start_line"
            )

            end_line = source.get(
                "end_line"
            )

            if (
                start_line is not None
                and end_line is not None
            ):

                st.caption(
                    f"Lines {start_line}–{end_line}"
                )

            symbol = source.get("symbol")

            if symbol:

                st.caption(
                    f"Symbol: {symbol}"
                )

            url = source.get("url")

            if is_valid_github_url(url):

                st.markdown(
                    f"[View source on GitHub]({url})"
                )

            st.divider()


# ------------------------------------------------------
# Performance and execution details
# ------------------------------------------------------

def render_execution_details(response):

    timings = response.get(
        "timings", {}
    )

    total_seconds = timings.get(
        "request_total_seconds",
        timings.get("total_seconds"),
    )

    tool = response.get(
        "tool_used",
        "Unknown",
    )

    intent = response.get(
        "intent",
        "Unknown",
    )

    if total_seconds is not None:

        st.caption(
            f"Tool: {tool} | "
            f"Response time: {total_seconds:.2f}s"
        )

    else:

        st.caption(
            f"Tool: {tool}"
        )

    with st.expander(
        "Agent execution details"
    ):

        st.write(
            "Intent:", intent
        )

        st.write(
            "Status:",
            response.get("status"),
        )

        st.write(
            "Routing reason:",
            response.get("routing_reason"),
        )

        trace = response.get(
            "execution_trace", []
        )

        if trace:

            st.code(
                " → ".join(trace),
                language=None,
            )

        tool_result = (
            response.get("tool_result")
            or {}
        )

        backend = tool_result.get(
            "backend", {}
        )

        if backend:

            st.write(
                "Index cache hit:",
                backend.get("index_cache_hit"),
            )

            st.write(
                "Agent cache hit:",
                backend.get("agent_cache_hit"),
            )

        if "citation_retry_used" in tool_result:

            st.write(
                "Citation retry used:",
                tool_result["citation_retry_used"],
            )

        if "code_executed" in tool_result:

            st.write(
                "Code executed:",
                tool_result["code_executed"],
            )

        if timings:

            st.write("Performance breakdown")

            st.json(
                {
                    key: round(value, 4)
                    if isinstance(value, (int, float))
                    else value
                    for key, value in timings.items()
                }
            )


# ------------------------------------------------------
# Render assistant response
# ------------------------------------------------------

def render_assistant_response(response):

    status = response.get(
        "status",
        "unknown",
    )

    if status == "insufficient_evidence":

        st.warning(
            "The available repository evidence "
            "may be insufficient."
        )

    elif status == "citation_validation_failed":

        st.warning(
            "The generated response did not pass "
            "citation validation."
        )

    elif status == "error":

        st.error(
            "The agent could not complete this request."
        )

    answer = response.get(
        "answer",
        "No answer was returned.",
    )

    st.markdown(
        answer,
        unsafe_allow_html=False,
    )

    intent = response.get("intent")

    if intent == "bug_analysis":

        st.caption(
            "AI-generated static review. "
            "Potential findings may be incorrect "
            "and require manual verification."
        )

    elif intent == "test_generation":

        st.caption(
            "Generated tests have not been executed. "
            "Review and validate them before use."
        )

    render_sources(
        response.get("sources", [])
    )

    render_execution_details(
        response
    )


# ------------------------------------------------------
# Repository management
# ------------------------------------------------------

def load_repository(
    repository_url,
    force_reindex=False,
):

    repository_url = repository_url.strip()

    if not repository_url:

        st.error(
            "Please enter a GitHub repository URL."
        )

        return

    if not is_valid_github_url(repository_url):

        st.error(
            "Please enter a valid HTTPS GitHub URL."
        )

        return

    try:

        with st.spinner(
            "Preparing repository. Initial indexing "
            "may take several minutes..."
        ):

            result = api.index_repository(
                repository_url=repository_url,
                force_reindex=force_reindex,
            )

        if result.get("status") != "success":

            st.error(
                "Repository indexing was unsuccessful."
            )

            return

        canonical_url = (
            "https://github.com/"
            + result["repository"]
        )

        repository_changed = (
            st.session_state.active_repository
            != canonical_url
        )

        if repository_changed or force_reindex:

            st.session_state.messages = []

            st.session_state.search_result = None

            st.session_state.pending_question = None

        st.session_state.active_repository = (
            canonical_url
        )

        st.session_state.repository_info = result

        refresh_health()

        if result.get("cache_hit"):

            st.success(
                "Repository ready. Existing index reused."
            )

        else:

            st.success(
                "Repository indexed successfully."
            )

    except APIError as error:

        st.error(str(error))


# ------------------------------------------------------
# Sidebar
# ------------------------------------------------------

with st.sidebar:

    st.title("Repository")

    health = st.session_state.backend_health

    if health:

        if health.get("status") == "healthy":

            st.success("Backend connected")

        else:

            st.warning("Backend services degraded")

    else:

        st.error("Backend unavailable")

    if st.button(
        "Refresh backend status",
        use_container_width=True,
    ):

        refresh_health()

        st.rerun()

    st.divider()

    repository_url = st.text_input(
        "Public GitHub repository URL",
        key="repository_input",
        placeholder=(
            "https://github.com/owner/repository"
        ),
        max_chars=300,
    )

    if st.button(
        "Index repository",
        type="primary",
        use_container_width=True,
    ):

        load_repository(
            repository_url
        )

    force_reindex = st.button(
        "Force reindex",
        use_container_width=True,
        help=(
            "Rebuild the index and clear the "
            "current conversation on success."
        ),
    )

    if force_reindex:

        load_repository(
            repository_url,
            force_reindex=True,
        )

    info = st.session_state.repository_info

    if info:

        st.divider()

        st.subheader("Active repository")

        st.text(
            info["repository"]
        )

        st.caption(
            f"Branch: {info['branch']}"
        )

        st.metric(
            "Indexed chunks",
            info.get("indexed_chunks", 0),
        )

        statistics = info.get(
            "statistics", {}
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Loaded files",
            statistics.get("loaded_files", 0),
        )

        col2.metric(
            "Excluded files",
            statistics.get("excluded_files", 0),
        )

        total_size = statistics.get(
            "total_size", 0
        )

        st.caption(
            f"Indexed source size: "
            f"{total_size / 1024:.2f} KB"
        )

        if info.get("cache_hit"):

            st.caption(
                "Index loaded from persistent cache"
            )

        if st.button(
            "Check repository status",
            use_container_width=True,
        ):

            try:

                result = api.repository_status(
                    st.session_state.active_repository
                )

                if result.get("indexed"):

                    st.success(
                        "Repository index is current."
                    )

                else:

                    st.warning(
                        "Repository index requires "
                        "refreshing."
                    )

            except APIError as error:

                st.error(str(error))

        if st.button(
            "Clear conversation",
            use_container_width=True,
        ):

            st.session_state.messages = []

            st.session_state.pending_question = None

            st.rerun()

    st.divider()

    st.subheader("Technology stack")

    current_health = (
        st.session_state.backend_health
        or {}
    )

    st.caption(
        "Model: "
        + current_health.get(
            "model",
            "qwen2.5-coder:3b",
        )
    )

    st.caption(
        "LangGraph · FastAPI · Ollama"
    )

    st.caption(
        "Qdrant · BM25 · Hybrid RAG"
    )

    with st.expander("System information"):

        if current_health:

            st.json(
                current_health.get(
                    "services", {}
                )
            )

        elif st.session_state.health_error:

            st.write(
                st.session_state.health_error
            )


# ------------------------------------------------------
# Main header
# ------------------------------------------------------

st.title("🤖 GitHub AI Assistant")

st.markdown(
    "Explore public GitHub repositories, understand "
    "source code and discover implementation details "
    "using an AI-powered repository assistant."
)

active_repository = (
    st.session_state.active_repository
)

if active_repository:

    st.caption(
        f"Active repository: {active_repository}"
    )

else:

    st.info(
        "Enter a public GitHub repository URL in "
        "the sidebar and select Index repository "
        "to get started."
    )


# ------------------------------------------------------
# Main navigation
# ------------------------------------------------------

chat_tab, search_tab, about_tab = st.tabs(
    [
        "💬 AI Assistant",
        "🔎 Code Search",
        "ℹ️ About",
    ]
)


# ------------------------------------------------------
# Suggested questions
# ------------------------------------------------------

SUGGESTED_QUESTIONS = [
    "Explain the architecture of this repository.",
    "What are the main technologies used?",
    "Show the latest 5 commits.",
    "List open issues.",
    "Explain the main implementation.",
    "Identify potential bugs in the source code.",
]


# ------------------------------------------------------
# Chat interface
# ------------------------------------------------------

with chat_tab:

    if not active_repository:

        st.subheader(
            "Understand any supported public repository"
        )

        st.write(
            "Index a repository to begin asking "
            "questions about its implementation."
        )

    else:

        if not st.session_state.messages:

            st.subheader(
                "What would you like to explore?"
            )

            st.caption(
                "Select a suggested question "
                "or enter your own below."
            )

            columns = st.columns(2)

            for index, question in enumerate(
                SUGGESTED_QUESTIONS
            ):

                with columns[index % 2]:

                    if st.button(
                        question,
                        key=f"suggestion_{index}",
                        use_container_width=True,
                    ):

                        st.session_state.pending_question = (
                            question
                        )

        # Render existing conversation.

        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):

                if message["role"] == "user":

                    st.text(
                        message["content"]
                    )

                else:

                    render_assistant_response(
                        message["response"]
                    )

        # Accept user question.

        user_question = st.chat_input(
            "Ask about this repository...",
            max_chars=2000,
        )

        pending_question = (
            st.session_state.pending_question
        )

        question = (
            user_question
            or pending_question
        )

        if question:

            question = question.strip()

            st.session_state.pending_question = None

            if question:

                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": question,
                    }
                )

                with st.chat_message("user"):

                    st.text(question)

                with st.chat_message("assistant"):

                    try:

                        with st.spinner(
                            "Analyzing repository..."
                        ):

                            response = api.chat(
                                repository_url=(
                                    active_repository
                                ),
                                question=question,
                            )

                        render_assistant_response(
                            response
                        )

                    except APIError as error:

                        response = {
                            "status": "error",
                            "answer": str(error),
                            "sources": [],
                            "timings": {},
                            "execution_trace": [],
                        }

                        st.error(str(error))

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "response": response,
                        }
                    )

                st.rerun()


# ------------------------------------------------------
# Code search interface
# ------------------------------------------------------

with search_tab:

    st.subheader(
        "Hybrid source code search"
    )

    st.caption(
        "Search functions, classes, identifiers "
        "and implementation details using semantic "
        "and lexical retrieval."
    )

    if not active_repository:

        st.info(
            "Index a repository before searching."
        )

    else:

        with st.form("code_search_form"):

            query = st.text_input(
                "Search query",
                placeholder=(
                    "Function name, class name "
                    "or implementation description"
                ),
                max_chars=2000,
            )

            col1, col2 = st.columns(2)

            with col1:

                language = st.selectbox(
                    "Language",
                    [
                        "All languages",
                        "python",
                        "java",
                        "javascript",
                        "typescript",
                        "c",
                        "cpp",
                        "csharp",
                        "go",
                        "rust",
                        "sql",
                        "markdown",
                    ],
                )

            with col2:

                top_k = st.slider(
                    "Maximum results",
                    min_value=1,
                    max_value=20,
                    value=5,
                )

            path = st.text_input(
                "File path filter (optional)",
                placeholder="e.g. clustering.py",
                max_chars=500,
            )

            submitted = st.form_submit_button(
                "Search source code",
                type="primary",
                use_container_width=True,
            )

        if submitted:

            st.session_state.search_result = None

            if not query.strip():

                st.warning(
                    "Please enter a search query."
                )

            else:

                try:

                    with st.spinner(
                        "Searching repository..."
                    ):

                        result = api.search(
                            repository_url=(
                                active_repository
                            ),
                            query=query.strip(),
                            top_k=top_k,
                            language=(
                                None
                                if language
                                == "All languages"
                                else language
                            ),
                            path=(
                                path.strip()
                                or None
                            ),
                        )

                    st.session_state.search_result = (
                        result
                    )

                except APIError as error:

                    st.error(str(error))

        result = (
            st.session_state.search_result
        )

        if result:

            matches = result.get(
                "matches", []
            )

            if not matches:

                st.info(
                    "No matching source code found."
                )

            else:

                timings = result.get(
                    "timings", {}
                )

                elapsed = timings.get(
                    "request_total_seconds",
                    timings.get(
                        "total_seconds", 0
                    ),
                )

                st.success(
                    f"Found {len(matches)} results "
                    f"in {elapsed:.2f} seconds."
                )

                for index, match in enumerate(
                    matches, start=1
                ):

                    file_path = match.get(
                        "path",
                        "Unknown file",
                    )

                    symbol = match.get(
                        "symbol"
                    )

                    start_line = match.get(
                        "start_line", "?"
                    )

                    end_line = match.get(
                        "end_line", "?"
                    )

                    with st.container(
                        border=True
                    ):

                        st.text(
                            f"{index}. {file_path}"
                        )

                        st.caption(
                            f"Lines {start_line}–"
                            f"{end_line}"
                        )

                        if symbol:

                            st.text(
                                f"Symbol: {symbol}"
                            )

                        score = match.get(
                            "rerank_score"
                        )

                        if isinstance(
                            score,
                            (int, float),
                        ):

                            st.caption(
                                f"Ranking score: "
                                f"{score:.4f}"
                            )

                        content = match.get(
                            "content", ""
                        )

                        code_language = match.get(
                            "language",
                            "text",
                        )

                        if content:

                            st.code(
                                content,
                                language=(
                                    code_language
                                ),
                                line_numbers=True,
                            )

                        url = match.get("url")

                        if is_valid_github_url(url):

                            st.markdown(
                                f"[View on GitHub]({url})"
                            )

                with st.expander(
                    "Retrieval statistics"
                ):

                    st.json(
                        result.get(
                            "statistics", {}
                        )
                    )


# ------------------------------------------------------
# About page
# ------------------------------------------------------

with about_tab:

    st.subheader(
        "About GitHub AI Assistant"
    )

    st.write(
        "An agentic AI application designed to "
        "help developers understand and explore "
        "public GitHub repositories through "
        "natural language."
    )

    st.markdown(
        """
        ### Core capabilities

        - Automatic repository ingestion and indexing
        - Python AST-based source code parsing
        - Structure-aware code chunking
        - Semantic and BM25 keyword retrieval
        - Reciprocal Rank Fusion
        - Code-aware reranking
        - Source-grounded repository question answering
        - LangGraph-based intent routing
        - GitHub commit, issue and pull request tools
        - Experimental static code analysis
        - Experimental unit test generation

        ### Architecture
        """
    )

    st.code(
        """
Streamlit Frontend
        |
        v
FastAPI Backend
        |
        v
LangGraph Agent
        |
        +-- GitHub REST API
        |
        +-- Hybrid RAG Pipeline
        |       |
        |       +-- BM25 Keyword Search
        |       +-- Qdrant Vector Search
        |       +-- Reciprocal Rank Fusion
        |       +-- Code-aware Reranking
        |
        +-- Code Analysis Tools
        |
        v
Ollama Language Model
        """,
        language=None,
    )

    st.markdown(
        """
        ### Current limitations

        - Only supported public GitHub repositories
          can be indexed.
        - Large repositories may be partially indexed
          because of file size and count limits.
        - AI-generated answers may contain inaccuracies.
        - Citation validation checks references but does
          not guarantee factual correctness.
        - Generated tests are not automatically executed.
        - Conversation history is displayed in the UI,
          but previous messages are not currently
          supplied to the language model.
        - Repository content is treated as untrusted data.

        ### Developer

        **K Ramanath**

        Built using Python, LangGraph, FastAPI,
        Streamlit, Ollama and Qdrant.
        """
    )

    st.markdown(
        "[GitHub Profile]"
        "(https://github.com/kiniramnath21)"
    )


# ------------------------------------------------------
# Footer
# ------------------------------------------------------

st.divider()

st.caption(
    "GitHub AI Assistant | "
    "Hybrid RAG · Agentic AI · Source-grounded retrieval"
)
