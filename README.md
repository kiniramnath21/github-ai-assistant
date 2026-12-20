
# GitHub AI Assistant

A self-hosted, agentic AI assistant for understanding, exploring, and analyzing GitHub repositories using Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), hybrid code retrieval, and intelligent tool orchestration.

Built with LangChain, LangGraph, Ollama, Qdrant, FastAPI, Streamlit, and Docker.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-green)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-red)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Tests](https://img.shields.io/badge/Tests-17%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Local LLM inference | Hybrid RAG | Agentic workflows | Source citations | Containerized application**

---

## Table of Contents

- [Overview](#overview)
- [Project Highlights](#project-highlights)
- [Key Features](#key-features)
- [Application Screenshots](#application-screenshots)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Repository Ingestion and Indexing](#repository-ingestion-and-indexing)
- [Hybrid Retrieval Pipeline](#hybrid-retrieval-pipeline)
- [LangGraph Agent Workflow](#langgraph-agent-workflow)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [Docker Deployment](#docker-deployment)
- [Application Usage](#application-usage)
- [REST API](#rest-api)
- [Retrieval Evaluation](#retrieval-evaluation)
- [Testing](#testing)
- [Security and Resource Management](#security-and-resource-management)
- [Configuration](#configuration)
- [Development Environment](#development-environment)
- [Known Limitations](#known-limitations)
- [Future Enhancements](#future-enhancements)
- [License](#license)
- [Author](#author)
- [Acknowledgements](#acknowledgements)

---

## Overview

Understanding an unfamiliar codebase often requires manually exploring multiple files, identifying dependencies, reading documentation, and reviewing repository history.

GitHub AI Assistant simplifies this process by combining repository-aware retrieval with agentic AI workflows.

The application ingests public GitHub repositories, parses and indexes source code, retrieves relevant evidence using hybrid search, and generates context-aware responses with source citations.

Users can interact with repositories through natural-language questions, locate specific implementations, understand architectural components, inspect GitHub commits, and explore repository metadata through a unified interface.

Unlike applications that depend entirely on commercial LLM APIs, this project supports local inference through Ollama and can operate without a paid LLM subscription.

### Project Objectives

- Simplify the process of understanding unfamiliar codebases.
- Improve source code retrieval through semantic and lexical search.
- Generate repository-aware responses supported by source references.
- Explore agentic AI workflows using specialized tools and deterministic routing.
- Build an end-to-end AI application with modular backend and frontend components.
- Enable self-hosted execution without requiring commercial inference APIs.

---

## Project Highlights

| Metric | Observed Result |
|---|---:|
| Final Mean Reciprocal Rank (MRR) | 0.8646 |
| Relative MRR improvement over original hybrid baseline | 19.94% |
| Hit Rate@1 | 81.25% |
| Hit Rate@5 | 93.75% |
| Regression tests passed | 17/17 |
| Embedding dimension | 768 |
| Paid LLM API requirement | None |

Retrieval metrics were obtained using a development benchmark of 16 queries against a single GitHub repository. They are not independent cross-repository benchmark results.

---

## Key Features

### Repository Intelligence

- Ingest public GitHub repositories using the GitHub REST API.
- Automatically discover the default branch.
- Filter unsupported, oversized, and unnecessary files.
- Extract repository metadata and source code.
- Cache repository indexes and detect repository updates.
- Support switching between multiple repositories.
- Preserve repository, branch, file, and source line metadata.

### Agentic AI

- LangGraph-based agent orchestration.
- Deterministic intent-based routing to specialized tools.
- Repository question answering.
- Architecture and implementation explanations.
- Semantic and keyword-based code search.
- GitHub commit, issue, and pull request inspection.
- Experimental static code review and test generation.
- Execution traces and tool-level timing information.

### Retrieval-Augmented Generation

- Python AST-based source code parsing.
- Text-based fallback for other supported languages.
- Structure-aware code chunking.
- Dense vector embeddings using Nomic Embed Text.
- Persistent vector storage using Qdrant.
- BM25 lexical retrieval.
- Weighted Reciprocal Rank Fusion (RRF).
- Optional query-adaptive retrieval weighting.
- Custom enhanced reranking.
- Source-grounded answer generation.
- Structural citation validation and controlled retry mechanisms.

### Application Engineering

- FastAPI REST backend.
- Interactive Streamlit frontend.
- Docker-based local deployment.
- Repository-scoped retrieval.
- Persistent repository indexing.
- Agent caching and eviction.
- Configurable rate limiting and concurrency controls.
- Request size and indexing limits.
- Optional backend API key authentication.
- Health monitoring and service availability checks.

---

## Application Screenshots

### Application Overview

An interactive Streamlit interface for repository exploration, question answering, and code search.

![Application Overview](docs/screenshots/01-application-overview.png)

### Repository Indexing

Repository ingestion, indexing statistics, branch information, and cached index reuse.

![Repository Indexing](docs/screenshots/02-repository-indexing.png)

### Repository Question Answering

Context-aware answers grounded in retrieved repository source code, with source references.

![Repository Question Answering](docs/screenshots/03-repository-qa.png)

### Hybrid Code Search

Source code retrieval combining dense semantic search, BM25, rank fusion, and enhanced reranking.

![Hybrid Code Search](docs/screenshots/04-hybrid-code-search.png)

### GitHub Commit Inspection

Agent-driven commit inspection using GitHub REST API data.

![Commit Inspection](docs/screenshots/05-commit-inspection.png)

### Repository Architecture Explanation

Repository-aware architecture analysis demonstrating support for different public GitHub repositories.

![Architecture Explanation](docs/screenshots/06-architecture-explanation.png)

---

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Frontend]
    UI --> SEC[Security Middleware]
    SEC --> API[FastAPI Endpoints]
    API --> AM[Agent Manager]

    AM --> IDX[Repository Indexing Service]
    AM --> AG[LangGraph Agent]

    IDX --> GH[GitHub REST API]
    IDX --> PARSER[Source Code Parser]
    PARSER --> CHUNK[Code Chunker]
    CHUNK --> EMB[Embedding Service]
    EMB <--> OLLAMA[Ollama Inference Server]
    EMB --> QD[(Qdrant Vector Database)]

    AG --> ROUTER[Intent Router]

    ROUTER --> RAG[RAG Pipeline]
    ROUTER --> SEARCH[Code Search Tool]
    ROUTER --> GHT[GitHub Tools]
    ROUTER --> CT[Code Analysis Tools]

    RAG --> HR[Hybrid Retriever]
    SEARCH --> HR
    CT --> HR

    HR --> QD
    HR --> BM25[BM25 Keyword Search]
    HR --> RR[Rank Fusion and Reranking]

    RR --> TOP[Retrieved Source Chunks]

    TOP --> CB[Context Builder]
    TOP --> SR[Code Search Results]

    CB --> GEN[Task-Specific Generation]
    GEN <--> OLLAMA
    GEN --> CV[Citation Validation]

    GHT --> GH
    CV --> RESP[Structured Response]
    GHT --> RESP
    SR --> RESP

    RESP --> API
    API --> UI
```

The system separates repository ingestion, retrieval, agent orchestration, inference, and presentation into modular components.

### Architectural Components

| Component | Responsibility |
|---|---|
| Streamlit Frontend | User interaction, repository selection, chat, and code search |
| FastAPI Backend | REST endpoints and application request handling |
| Security Middleware | Authentication, rate limiting, request validation, and concurrency controls |
| Agent Manager | Repository preparation, agent initialization, caching, and eviction |
| Indexing Service | Repository ingestion, chunking, embedding, and persistent index management |
| LangGraph Agent | Intent routing, tool execution, and response finalization |
| Hybrid Retriever | Semantic retrieval, BM25 retrieval, rank fusion, and reranking |
| Ollama | Local generation and embedding inference |
| Qdrant | Persistent vector storage and repository-scoped retrieval |
| GitHub REST API | Repository source code, metadata, commits, issues, and pull requests |

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Agent Orchestration | LangGraph |
| Local Inference | Ollama |
| Generation Model | Qwen2.5-Coder 3B |
| Embedding Model | Nomic Embed Text |
| Vector Database | Qdrant |
| Lexical Retrieval | BM25 |
| Rank Fusion | Weighted Reciprocal Rank Fusion |
| Reranking | Custom enhanced reranker |
| Source Code Parsing | Python AST |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Data Validation | Pydantic |
| HTTP Communication | Requests |
| GitHub Integration | GitHub REST API |
| Configuration | Environment variables, python-dotenv |
| Containerization | Docker, Docker Compose |
| Testing | Python unittest |
| Version Control | Git, GitHub |

### Model Configuration

| Model | Purpose |
|---|---|
| `qwen2.5-coder:3b` | Repository-aware answer generation |
| `nomic-embed-text` | Query and source code embeddings |

The default generation model was selected to balance response quality, memory consumption, and inference latency on a system with 16 GB RAM and integrated graphics.

---

## Repository Ingestion and Indexing

```mermaid
flowchart TD
    A[GitHub Repository URL] --> B[URL Validation]
    B --> C[Repository Metadata]
    C --> D[Default Branch Discovery]

    D --> CACHE{Valid Existing Index?}

    CACHE -->|Yes| REUSE[Reuse Repository Index]
    CACHE -->|No| E[Repository File Tree]

    E --> F[File Filtering]
    F --> G[Source Code Loading]
    G --> H[Language Detection]

    H --> I{Python File?}

    I -->|Yes| J[AST Parsing]
    I -->|No| K[Text-Based Parsing]

    J --> L[Structure-Aware Chunking]
    K --> L

    L --> LIMIT{Indexing Limits Satisfied?}

    LIMIT -->|No| REJECT[Reject Indexing Request]
    LIMIT -->|Yes| M[Embedding Generation]

    M --> N[Qdrant Vector Storage]
    N --> O[Index Manifest]

    O --> P[Repository Ready]
    REUSE --> P
```

### Repository Loading

The repository ingestion pipeline retrieves metadata and source files through the GitHub REST API.

The loader applies filtering rules to avoid indexing unnecessary or unsupported files, including generated files, dependency directories, environment files, oversized files, and binary content.

Repository ingestion is bounded by file count, individual file size, and total loaded source size.

### Source Code Parsing

Python files are analyzed using the built-in Abstract Syntax Tree module to extract:

- Imports
- Functions
- Asynchronous functions
- Classes
- Methods
- Decorators
- Function parameters
- Source line ranges

Other supported languages use text-based parsing and chunking.

The text-based fallback also allows the pipeline to handle source files that cannot be structurally parsed.

### Code Chunking

Source code is divided into smaller, retrieval-friendly chunks while preserving metadata such as:

- Repository and branch
- File path
- Programming language
- Source symbol
- Chunk type
- Start and end line numbers
- Source content
- File SHA

Python functions and methods are preserved as structural units where possible. Larger source sections are divided into bounded chunks with line overlap.

Deterministic chunk identifiers support consistent indexing and reduce duplicate vector records.

### Embedding Generation

Source code chunks are converted into dense vector representations using the Nomic Embed Text model through Ollama.

The embedding pipeline incorporates source content and associated metadata to improve retrieval relevance.

The generated embeddings have a dimension of 768.

### Index Management

Repository indexes are reused when their manifests and stored metadata remain valid.

The indexing service checks:

- Repository identity
- Default branch
- Repository update metadata
- Index version
- Embedding model
- Embedding dimension
- Stored chunk counts

If the existing index is invalid or outdated, the repository is processed again.

Index manifests and vector storage persist across application restarts when their corresponding storage locations are retained.

---

## Hybrid Retrieval Pipeline

Pure semantic retrieval may struggle with exact function names, identifiers, and file paths. Pure keyword retrieval may struggle with conceptual or natural-language questions.

This project combines both approaches.

```mermaid
flowchart TD
    Q[User Query] --> QA[Query Analysis and Retrieval Configuration]

    QA --> DS[Dense Semantic Search]
    QA --> LS[BM25 Lexical Search]

    DS --> QD[(Qdrant)]
    LS --> KI[In-Memory Keyword Index]

    QD --> RRF[Weighted Reciprocal Rank Fusion]
    KI --> RRF

    RRF --> ER[Enhanced Reranking]
    ER --> TOP[Top Relevant Chunks]

    TOP --> TASK{Requested Operation?}

    TASK -->|Code Search| SEARCH[Ranked Source Code Results]
    TASK -->|Answer Generation| CB[Context Builder]

    CB --> LLM[Local LLM Generation]
    LLM --> CV{Citation Validation}

    CV -->|Valid| OUT[Response with Source References]
    CV -->|Invalid| RETRY[Controlled Generation Retry]

    RETRY --> CV2{Validation Result}
    CV2 -->|Valid| OUT
    CV2 -->|Invalid| SAFE[Safe Fallback]
```

### Dense Retrieval

Queries and source code chunks are represented using Nomic Embed Text embeddings.

Qdrant performs vector similarity search using cosine similarity.

Dense retrieval helps identify semantically related source code even when the query does not contain exact identifiers.

### Lexical Retrieval

BM25 ranks source code chunks based on lexical relevance.

The tokenizer supports code-oriented identifiers, including:

- camelCase
- snake_case
- PascalCase
- Acronyms
- Numeric components

Lexical retrieval is particularly useful for exact function names, class names, filenames, and implementation-specific terminology.

### Reciprocal Rank Fusion

Semantic and lexical rankings are combined using weighted Reciprocal Rank Fusion.

For a candidate document \(d\), the combined score is calculated as:

$$
RRF(d) =
\frac{w_s}{k + r_s(d)}
+
\frac{w_l}{k + r_l(d)}
$$

Where:

- \(w_s\) represents the semantic retrieval weight.
- \(w_l\) represents the lexical retrieval weight.
- \(r_s(d)\) represents the semantic rank.
- \(r_l(d)\) represents the lexical rank.
- \(k\) is the rank smoothing constant.

A retrieval method contributes zero when the candidate is absent from its ranked results.

The fusion mechanism combines ranked results without requiring semantic and lexical relevance scores to share the same numerical scale.

### Query Analysis

The query analyzer supports different retrieval profiles, including:

- Exact filename queries
- Exact identifier queries
- Documentation queries
- Dependency queries
- Implementation queries
- Architecture queries
- Natural-language queries

An optional adaptive weighting mechanism adjusts semantic and lexical retrieval weights according to query characteristics.

### Enhanced Reranking

The enhanced reranker incorporates additional relevance signals, including:

- Exact symbol matches
- Filename matches
- Identifier matches
- Morphological symbol similarity
- Documentation relevance
- Dependency relevance
- Semantic relevance
- Query term coverage

The evaluated default configuration uses enhanced reranking with static retrieval weights.

### Context Construction and Citations

Retrieved chunks are converted into bounded, repository-scoped context with source identifiers.

Generated answers can reference these identifiers, which are mapped to GitHub file URLs and source line ranges.

Example citation format:

```text
The recommendation function computes cosine similarity
between the selected show and the available show vectors. [S1]
```

The corresponding source reference can include:

- File path
- Source symbol
- Programming language
- Start and end line numbers
- GitHub source URL

Citation validation checks citation presence and identifier validity. A controlled retry can be attempted when validation fails.

Citation validation does not guarantee that every generated claim is semantically correct.

---

## LangGraph Agent Workflow

The application uses a single orchestrated agent with specialized tools.

```mermaid
flowchart TD
    START([User Question]) --> ROUTE[Intent Classification]

    ROUTE -->|Repository Q and A| RAG[RAG Tool]
    ROUTE -->|Architecture| RAG
    ROUTE -->|Code Search| SEARCH[Search Tool]
    ROUTE -->|GitHub Operations| GITHUB[GitHub Tool]
    ROUTE -->|Code Review| CODE[Code Analysis Tool]
    ROUTE -->|Test Generation| CODE

    RAG --> FINAL[Response Finalization]
    SEARCH --> FINAL
    GITHUB --> FINAL
    CODE --> FINAL

    FINAL --> END([Structured Response])
```

The agent selects a specialized tool using deterministic intent-routing logic.

This design avoids requiring an additional LLM inference call solely for intent classification.

### Supported Agent Operations

| Operation | Description |
|---|---|
| Repository Question Answering | Generate answers using retrieved repository evidence |
| Architecture Explanation | Explain major components and implementation relationships |
| Code Search | Retrieve relevant source code without requiring answer generation |
| Repository Metadata | Retrieve repository information from GitHub |
| Commit History | Retrieve recent repository commits |
| Commit Inspection | Inspect commit metadata and changed files |
| Issue Inspection | Retrieve and inspect GitHub issues |
| Pull Request Inspection | Retrieve and inspect pull requests |
| Static Code Review | Experimental evidence-based code analysis |
| Test Generation | Experimental generation of draft unit tests |

### Structured Agent Response

Each response can include:

- Detected intent
- Routing reason
- Selected tool
- Tool arguments
- Answer
- Source references
- Execution trace
- Timing information
- Cache information
- Response status

### Example Queries

| Capability | Example |
|---|---|
| Repository understanding | Explain the architecture of this repository. |
| Technology discovery | What technologies are used in this project? |
| Function explanation | How does get_recommendations work? |
| Code search | Find the apply_pca function. |
| Commit history | Show the latest five commits. |
| Commit inspection | Explain commit cb6a771. |
| Issue inspection | List open issues. |
| Pull requests | Show open pull requests. |
| Code review | Identify potential bugs in a function. |
| Test generation | Generate unit tests for a function. |

Code review and test generation are experimental capabilities. Generated code is not automatically executed.

---

## Repository Structure

```text
github-ai-assistant/
├── app/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── router.py
│   │   └── state.py
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── agent_manager.py
│   │   ├── config.py
│   │   ├── indexing_service.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── security.py
│   ├── frontend/
│   │   ├── __init__.py
│   │   ├── api_client.py
│   │   └── main.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── file_filter.py
│   │   ├── github_client.py
│   │   ├── repository_loader.py
│   │   └── url_parser.py
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── code_parser.py
│   │   └── python_parser.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── citation_validator.py
│   │   ├── context_builder.py
│   │   ├── embeddings.py
│   │   ├── enhanced_reranker.py
│   │   ├── hybrid_retriever.py
│   │   ├── keyword_search.py
│   │   ├── prompts.py
│   │   ├── query_analyzer.py
│   │   ├── rag_pipeline.py
│   │   ├── rank_fusion.py
│   │   ├── reranker.py
│   │   ├── tokenizer.py
│   │   └── vector_store.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── code_tools.py
│   │   ├── github_tools.py
│   │   └── repository_tools.py
│   └── llm.py
├── evaluation/
│   ├── __init__.py
│   ├── adaptive_evaluator.py
│   ├── reranker_evaluator.py
│   ├── retrieval_evaluator.py
│   ├── rrf_optimizer.py
│   └── weight_optimizer.py
├── tests/
│   ├── test_python_parser.py
│   └── test_vector_store_integration.py
├── docs/
│   └── screenshots/
│       ├── 01-application-overview.png
│       ├── 02-repository-indexing.png
│       ├── 03-repository-qa.png
│       ├── 04-hybrid-code-search.png
│       ├── 05-commit-inspection.png
│       └── 06-architecture-explanation.png
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── docker-compose.local.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
├── .dockerignore
├── LICENSE
└── README.md
```

Local environment files, virtual environments, generated indexes, cached files, and evaluation output artifacts are excluded from version control.

---

## Installation and Setup

### Prerequisites

- Git
- Docker with Docker Compose
- Ollama for the recommended host-based inference configuration
- Internet connectivity for GitHub repository access and initial model downloads
- Python 3.14 for native development and testing

### Recommended Hardware

| Component | Recommended Configuration |
|---|---|
| RAM | 16 GB |
| Processor | Modern multicore CPU |
| GPU | Optional |
| Storage | Sufficient space for Docker images, models, and repository indexes |
| Operating System | Windows, Linux, or macOS with compatible Docker and Ollama installations |

The primary execution mode has been validated on Windows 11 with Docker Desktop.

A dedicated GPU is not required, although inference performance depends on available hardware.

### 1. Clone the Repository

```bash
git clone https://github.com/kiniramnath21/github-ai-assistant.git
cd github-ai-assistant
```

### 2. Configure Environment Variables

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Configure the following values in `.env`:

```env
GITHUB_TOKEN=
LLM_MODEL=qwen2.5-coder:3b
PUBLIC_DEPLOYMENT=false
BACKEND_API_KEY=
QDRANT_API_KEY=
```

A GitHub token is optional but recommended to increase the available GitHub API rate limit.

Use a minimally privileged token appropriate for read-only access to public repositories.

GitHub token settings:

https://github.com/settings/personal-access-tokens

For the default local configuration, backend and Qdrant API keys may remain empty.

Never commit the actual `.env` file or share its credential values.

### 3. Install Ollama and Download Models

For Docker with native Ollama, install Ollama from:

https://ollama.com/download

Download the generation model:

```bash
ollama pull qwen2.5-coder:3b
```

Download the embedding model:

```bash
ollama pull nomic-embed-text
```

Verify the installed models:

```bash
ollama list
```

Ensure Ollama is running before starting the application.

If Ollama is not already running, start it using:

```bash
ollama serve
```

This command is unnecessary if the Ollama service is already active.

For the fully containerized execution mode, models are downloaded inside the Ollama container instead.

---

## Docker Deployment

The project provides two Docker-based execution configurations.

| Execution Mode | Description | Validation Status |
|---|---|---|
| Docker with Native Ollama | Frontend, backend, and Qdrant in Docker; Ollama on the host | Locally validated |
| Fully Containerized | Frontend, backend, Qdrant, and Ollama in Docker | Provided; full end-to-end validation pending |

### Mode 1: Docker with Native Ollama

This is the recommended and primary locally validated execution mode.

The frontend, backend, and Qdrant run inside Docker containers. Ollama runs directly on the host machine.

```mermaid
flowchart LR
    subgraph HOST[Host Machine]
        B[Web Browser]
        O[Native Ollama]

        subgraph DOCKER[Docker Network]
            UI[Streamlit Container]
            API[FastAPI Container]
            QD[(Qdrant Container)]

            UI --> API
            API --> QD
        end

        B --> UI
        API --> O
    end

    API --> GH[GitHub REST API]
```

#### Step 1: Create Persistent Storage

Create the external Qdrant storage volume:

```bash
docker volume create qdrant_storage
```

Create the local index manifest directory.

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path data/index_manifests
```

Linux or macOS:

```bash
mkdir -p data/index_manifests
```

Ensure no other running Qdrant container is using the same storage volume or port.

#### Step 2: Build and Start the Application

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
```

The initial build may take several minutes depending on network connectivity and available hardware.

#### Step 3: Check Container Status

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml ps
```

The following services should be running:

- Frontend
- Backend
- Qdrant

Ollama should be running separately on the host machine.

#### Step 4: Verify Backend Health

Open:

http://localhost:8000/health

Alternatively, use Windows PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

The expected application status is `healthy`, with Qdrant, Ollama, and both required models available.

#### Step 5: Access the Application

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger API Documentation | http://localhost:8000/docs |
| Health Endpoint | http://localhost:8000/health |
| Qdrant | http://localhost:6333 |

The local configuration uses `host.docker.internal` to access native Ollama.

This configuration has been validated on Windows with Docker Desktop. Native Linux Docker installations may require additional host networking configuration and an Ollama listener accessible from the Docker network.

#### View Application Logs

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml logs -f
```

View backend logs only:

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml logs -f backend
```

#### Stop the Application

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml down
```

#### Restart the Application

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d
```

Avoid deleting persistent volumes or the local manifest directory unless you intentionally want to remove stored data.

### Mode 2: Fully Containerized Configuration

The project also includes a Docker Compose profile for running Ollama inside Docker.

This configuration runs all four application services inside Docker containers.

```mermaid
flowchart LR
    B[Web Browser] --> UI

    subgraph DOCKER[Docker Network]
        UI[Streamlit Container]
        API[FastAPI Container]
        QD[(Qdrant Container)]
        O[Ollama Container]

        UI --> API
        API --> QD
        API --> O
    end

    API --> GH[GitHub REST API]
```

Ensure the local Docker configuration is stopped before switching modes to avoid container and port conflicts.

Start the fully containerized configuration:

```bash
docker compose --profile full up -d --build
```

Download the required models inside the Ollama container:

```bash
docker compose exec ollama ollama pull qwen2.5-coder:3b
docker compose exec ollama ollama pull nomic-embed-text
```

Verify the installed models:

```bash
docker compose exec ollama ollama list
```

Check the running services:

```bash
docker compose --profile full ps
```

Verify backend health from inside the backend container:

```bash
docker compose exec backend python -c "import requests; print(requests.get('http://127.0.0.1:8000/health', timeout=10).json())"
```

Access the Streamlit frontend at:

http://localhost:8501

In this configuration, backend, Qdrant, and Ollama communicate through the internal Docker network.

Stop the application:

```bash
docker compose --profile full down
```

This configuration is provided as an additional deployment option. Full end-to-end validation of this mode has not yet been completed.

Cloud deployment is intentionally deferred.

### Troubleshooting

| Issue | Suggested Action |
|---|---|
| Backend reports degraded health | Verify Qdrant, Ollama, and required model availability |
| Ollama is unreachable | Ensure Ollama is running and accessible from the backend |
| Generation model is unavailable | Download the configured generation model |
| Embedding model is unavailable | Download `nomic-embed-text` |
| GitHub API rate limit exceeded | Configure a valid GitHub token or wait for the rate limit to reset |
| Qdrant port is already in use | Stop the conflicting Qdrant container |
| External Qdrant volume is missing | Run `docker volume create qdrant_storage` |
| Index manifest directory is inaccessible | Verify the directory exists and is writable by the backend container |
| Application responds slowly | Allow sufficient inference time and reduce competing memory-intensive workloads |
| Repository exceeds indexing limits | Use a smaller repository or review the configured resource limits |

---

## Application Usage

1. Start the application using the Docker configuration.
2. Open the Streamlit frontend.
3. Enter a public GitHub repository URL.
4. Index the repository.
5. Wait for repository ingestion and indexing to complete.
6. Ask questions about the repository.
7. Explore source references and execution details.
8. Use the Code Search tab to locate relevant source code.
9. Switch repositories when required.

### Example Repositories

Netflix Show Clustering:

https://github.com/kiniramnath21/Netflix_Show_Clustering

Ice Cream Sales Predictor:

https://github.com/kiniramnath21/ice-cream-sales-predictor

### Repository Question Answering

Example:

```text
How does the get_recommendations function work?
```

The agent retrieves relevant source code, constructs repository-aware context, and generates an answer with source references when sufficient evidence is available.

### Code Search

Example:

```text
apply_pca
```

The Code Search interface supports:

- Natural-language and identifier-based queries
- Programming language filtering
- File path filtering
- Configurable result count
- Retrieved source code previews
- Relevance scores
- GitHub source links

### GitHub Operations

Example:

```text
Explain commit cb6a771.
```

The agent retrieves commit information through the GitHub REST API and presents relevant metadata and changed-file details.

### Repository Switching

Users can index and switch between different public repositories.

Repository-scoped retrieval and agent caching help maintain separation between repository contexts.

---

## REST API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Service health and availability |
| POST | `/repositories/index` | Index or reuse a repository |
| GET | `/repositories/status` | Repository indexing status |
| POST | `/chat` | Repository-aware agent interaction |
| POST | `/search` | Hybrid source code search |

The following examples use the locally exposed FastAPI backend.

Base URL:

```text
http://localhost:8000
```

### Index Repository

Endpoint:

```text
POST /repositories/index
```

Request body:

```json
{
  "repository_url": "https://github.com/kiniramnath21/Netflix_Show_Clustering",
  "force_reindex": false
}
```

The response includes repository information, indexed chunk counts, cache status, indexing statistics, and timing information.

### Repository Status

Endpoint:

```text
GET /repositories/status
```

Query parameter:

```text
repository_url=https://github.com/kiniramnath21/Netflix_Show_Clustering
```

The response provides information about index availability, indexed chunks, cached agents, and whether an index refresh is required.

### Chat Request

Endpoint:

```text
POST /chat
```

Request body:

```json
{
  "repository_url": "https://github.com/kiniramnath21/Netflix_Show_Clustering",
  "question": "How does the get_recommendations function work?"
}
```

The response includes the selected intent, tool information, answer, source references, execution trace, and timing information.

### Code Search Request

Endpoint:

```text
POST /search
```

Request body:

```json
{
  "repository_url": "https://github.com/kiniramnath21/Netflix_Show_Clustering",
  "query": "apply_pca",
  "top_k": 5,
  "language": "python"
}
```

The response includes ranked source code matches, source metadata, relevance scores, retrieval statistics, and timing information.

### Interactive API Documentation

Swagger UI:

http://localhost:8000/docs

ReDoc:

http://localhost:8000/redoc

Interactive API documentation is available in local mode.

If backend API key authentication is configured, protected requests must include the `X-API-Key` header.

---

## Retrieval Evaluation

The retrieval pipeline was evaluated using a development benchmark containing 16 queries against the Netflix Show Clustering repository.

The evaluation examined:

- Exact identifier retrieval
- File discovery
- Documentation retrieval
- Implementation questions
- Dependency-related queries
- Conceptual queries

Multiple retrieval configurations were compared to evaluate the impact of semantic retrieval, lexical retrieval, rank fusion, adaptive weighting, and enhanced reranking.

### Mean Reciprocal Rank Comparison

| Retrieval Configuration | MRR |
|---|---:|
| Original hybrid baseline | 0.7208 |
| Semantic retrieval | 0.8281 |
| Optimized static hybrid | 0.8438 |
| Enhanced adaptive hybrid | 0.8490 |
| **Enhanced static hybrid** | **0.8646** |

```mermaid
xychart-beta
    title "Retrieval Configuration - MRR Comparison"
    x-axis ["Original Hybrid", "Semantic", "Optimized Static", "Enhanced Adaptive", "Enhanced Static"]
    y-axis "MRR" 0 --> 1
    bar [0.7208, 0.8281, 0.8438, 0.8490, 0.8646]
```

The enhanced static hybrid configuration achieved approximately **19.94% relative improvement in MRR** compared with the original hybrid baseline.

This improvement reflects the combined retrieval optimization and reranking changes rather than an isolated reranker contribution.

The enhanced static configuration also achieved approximately 2.47% relative MRR improvement over the optimized static hybrid configuration.

### Final Retrieval Metrics

| Metric | Result |
|---|---:|
| Mean Reciprocal Rank | **0.8646** |
| Hit Rate@1 | **81.25%** |
| Hit Rate@3 | **93.75%** |
| Hit Rate@5 | **93.75%** |
| Precision@5 | **26.25%** |
| Recall@5 | **87.08%** |

### Evaluation Metric Definitions

| Metric | Description |
|---|---|
| Mean Reciprocal Rank | Average reciprocal rank of the first relevant retrieved result |
| Hit Rate@K | Proportion of queries with at least one relevant result among the top K results |
| Precision@K | Proportion of retrieved top-K results that are relevant |
| Recall@K | Proportion of relevant results retrieved within the top K results |

These results represent development-set performance on a single repository.

They should not be interpreted as independent, cross-repository benchmark results or as a measurement of generated answer accuracy.

### Repository Indexing Statistics

The following measurements were observed while indexing the Netflix Show Clustering repository.

| Metric | Observed Result |
|---|---:|
| Repository files | 12 |
| Loaded files | 7 |
| Excluded files | 5 |
| Loaded source size | 23,311 bytes |
| Generated chunks | 37 |
| Embedding dimension | 768 |
| BM25 vocabulary size | 871 |
| BM25 total tokens | 3,763 |

### Latest Regression Measurements

| Metric | Observed Result |
|---|---:|
| Retrieved Qdrant chunks | 37/37 |
| Payload retrieval time | 0.0153 seconds |
| Regression tests passed | 17/17 |
| Regression execution time | 0.086 seconds |

For the query `get_recommendations`, BM25 retrieved the corresponding function in `app.py` at rank 1 with a score of 9.0077.

### Evaluation Summary

The evaluation demonstrated that combining semantic and lexical retrieval with optimized rank fusion and enhanced reranking improved retrieval ranking on the development benchmark.

The enhanced static hybrid configuration was selected as the default retrieval configuration based on the observed results.

Independent cross-repository evaluation remains future work.

The timing measurements are specific to the local development environment and are not production latency guarantees.

---

## Testing

The project includes Python AST parser unit tests and Qdrant integration tests.

### Test Results

| Test Suite | Tests Passed |
|---|---:|
| Python AST parser | 7/7 |
| Qdrant integration | 10/10 |
| **Total** | **17/17** |

### Test Coverage

Python AST parser tests validate:

- Import extraction
- Function extraction
- Asynchronous function extraction
- Class and method extraction
- Decorator extraction
- Empty source handling
- Invalid Python source handling

Qdrant integration tests validate:

- Repository chunk counts
- Unique chunk identifiers
- Repository and branch isolation
- Required metadata
- Nonempty source content
- Payload-only retrieval
- File path filtering
- Programming language filtering
- Unknown repository handling
- BM25 index construction from Qdrant payloads

### Create a Development Environment

Ensure Python 3.14 is available.

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Verify dependency consistency:

```bash
python -m pip check
```

### Run Parser Unit Tests

```bash
python -m unittest discover -s tests -p "test_python_parser.py" -v
```

These tests do not require a running Qdrant or Ollama service.

### Run Integration Tests

The integration tests require a running Qdrant instance accessible from the host.

The locally validated Docker configuration exposes Qdrant at:

```text
http://127.0.0.1:6333
```

Ensure the host-side `.env` configuration points to the appropriate Qdrant instance and collection.

Index the following repository through the application before running the tests:

```text
Repository: kiniramnath21/Netflix_Show_Clustering
Branch: main
```

Run:

```bash
python -m unittest discover -s tests -p "test_vector_store_integration.py" -v
```

The integration tests are read-only and depend on the existing repository index.

### Run All Tests

```bash
python -m unittest discover -s tests -v
```

Observed regression result:

```text
Ran 17 tests in 0.086s

OK
```

Execution time may vary across environments.

### Python Syntax Validation

```bash
python -m compileall -q app evaluation tests
```

### Docker Configuration Validation

```bash
docker compose -f docker-compose.yml -f docker-compose.local.yml config --quiet
```

### Additional Functional Validation

The local Docker deployment was functionally validated for:

- Frontend accessibility
- Backend health
- Repository index reuse
- Repository question answering
- Hybrid code search
- Commit inspection
- Repository switching
- Architecture explanation

Additional middleware checks were performed during development for API key handling, oversized requests, and per-client rate limiting.

These middleware checks are separate from the 17 tests included in the final regression suite.

---

## Security and Resource Management

The application includes several configurable safeguards:

- GitHub repository URL validation
- Public repository access restrictions
- Read-only GitHub operations
- Optional backend API key authentication
- Per-client and global rate limiting
- Concurrent operation limits
- Request body size limits
- Repository file and chunk limits
- Total vector storage limits
- Bounded agent caching
- Configurable force-reindex restrictions
- Environment-based credential management
- Non-root frontend and backend containers
- Localhost-bound service ports

Repository content is treated as untrusted input.

The application does not automatically execute repository code or generated tests.

### Credential Management

Sensitive configuration is managed through environment variables.

The actual `.env` file is excluded from version control. The repository includes `.env.example` as a configuration template without actual credentials.

### Resource Limits

The default configuration includes the following limits:

| Resource | Default Limit |
|---|---:|
| Per-client requests per minute | 15 |
| Global requests per minute | 60 |
| Concurrent expensive operations | 1 |
| Maximum request body size | 16,384 bytes |
| Maximum tracked rate-limit clients | 1,000 |
| Maximum chunks per repository | 1,000 |
| Maximum total vector points | 10,000 |
| Maximum cached agents | 2 |
| Maximum question length | 2,000 characters |
| Maximum code search results | 20 |

The indexing service checks the projected vector count before storing new repository embeddings.

When replacing an existing repository index, its current vector count is subtracted from the projected collection size.

The agent manager uses bounded caching and eviction to limit the number of initialized repository agents retained in memory.

### Deployment Security

The application is designed primarily for local, single-user operation.

Backend API key authentication does not provide individual end-user authentication.

Qdrant client authentication is configurable, but enabling a client API key alone does not configure authentication on the Qdrant server.

The implemented safeguards have not undergone a comprehensive security audit or production-scale concurrency testing.

Do not expose the application directly to the public internet without additional authentication, network security, deployment hardening, and security validation.

---

## Configuration

Configuration is managed through environment variables.

### Service Configuration

| Variable | Default Value | Purpose |
|---|---|---|
| `GITHUB_TOKEN` | Empty | Optional GitHub API authentication |
| `LLM_MODEL` | `qwen2.5-coder:3b` | Ollama generation model |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server URL |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | Empty | Optional Qdrant client authentication |
| `QDRANT_COLLECTION` | `github_code_chunks` | Vector collection name |
| `API_HOST` | `127.0.0.1` | Native backend host |
| `API_PORT` | `8000` | Native backend port |
| `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI backend URL |
| `INDEX_MANIFEST_DIRECTORY` | `data/index_manifests` | Persistent index manifest directory |

Docker Compose overrides the relevant service addresses for container-to-container communication.

### Security and Resource Configuration

| Variable | Default Value | Purpose |
|---|---|---|
| `PUBLIC_DEPLOYMENT` | `false` | Enable additional backend deployment restrictions |
| `BACKEND_API_KEY` | Empty | Optional backend authentication |
| `RATE_LIMIT_PER_MINUTE` | `15` | Per-client request limit |
| `GLOBAL_RATE_LIMIT_PER_MINUTE` | `60` | Global request limit |
| `MAX_CONCURRENT_OPERATIONS` | `1` | Concurrent operation limit |
| `MAX_REQUEST_BODY_BYTES` | `16384` | Maximum request body size |
| `MAX_RATE_LIMIT_CLIENTS` | `1000` | Maximum tracked rate-limit clients |
| `MAX_CHUNKS_PER_REPOSITORY` | `1000` | Repository indexing limit |
| `MAX_TOTAL_VECTOR_POINTS` | `10000` | Total vector storage limit |
| `MAX_CACHED_AGENTS` | `2` | Maximum cached agents |
| `ALLOW_FORCE_REINDEX` | `true` | Force-reindex permission |

Refer to `.env.example` for the complete environment configuration.

The `PUBLIC_DEPLOYMENT` setting enables additional backend restrictions but does not make the application production-ready.

---

## Development Environment

The project was developed and locally validated using:

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Processor | Intel Core i5-1240P |
| RAM | 16 GB |
| Graphics | Intel integrated graphics |
| Python | 3.14.3 |
| Development Environment | Visual Studio Code |
| Container Runtime | Docker Desktop |
| Container Orchestration | Docker Compose |
| Local Inference | Ollama |
| Generation Model | Qwen2.5-Coder 3B |
| Embedding Model | Nomic Embed Text |

Local LLM inference was performed without requiring a dedicated GPU or paid inference API.

The project prioritizes accessibility on consumer hardware while exploring end-to-end AI application engineering.

---

## Known Limitations

- Only public GitHub repositories are supported.
- Repository ingestion is bounded by file count, file size, total source size, and configurable chunk limits. Large repositories may be partially indexed.
- Python receives AST-based structural parsing; other supported languages use text-based fallback.
- Local inference latency depends on hardware and model size.
- Small language models may produce incomplete or inaccurate responses.
- Citation validation verifies citation structure rather than factual correctness.
- Source links reference repository branches and may change when files are updated.
- Repository index refresh relies on repository update metadata rather than immutable commit-pinned snapshots.
- Repository reindexing is not an atomic replacement operation.
- Code review and test generation remain experimental.
- Generated tests are not executed automatically.
- Retrieval evaluation was conducted on a limited development dataset.
- Retrieval metrics do not directly measure generated answer accuracy.
- Conversation history is displayed in the frontend but is not used as full multi-turn model memory.
- The agent selects a specialized tool per request rather than performing unrestricted autonomous multi-tool planning.
- Integration tests depend on a previously indexed repository.
- Runtime quota enforcement and production-scale concurrency testing remain incomplete.
- Security controls have not been independently audited.
- Public cloud deployment and fully containerized end-to-end validation remain future work.

---

## Future Enhancements

### Repository Intelligence

- GitHub OAuth and private repository support
- Commit-pinned repository snapshots
- Additional language-specific parsers
- Incremental repository indexing
- Improved repository update detection
- More robust index replacement and recovery

### Retrieval and Generation

- Cross-repository retrieval evaluation
- Independent retrieval benchmarks
- Improved code-aware reranking
- Stronger semantic citation verification
- Generated answer quality evaluation
- Improved context selection for large repositories

### Agentic AI

- Multi-turn conversational memory
- Multi-tool orchestration
- More reliable static code analysis
- Improved test generation and validation
- Repository dependency and call-graph analysis

### Application Engineering

- Automated integration testing
- Continuous integration workflows
- Production-grade authentication
- Enhanced observability and monitoring
- Improved concurrency and resource management
- Fully containerized deployment validation
- Public cloud deployment

---

## License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

Third-party dependencies, frameworks, and models remain subject to their
respective licenses.

---

## Author

**K Ramanath**

Software Engineer | AI/ML and Software Development Enthusiast

- GitHub: https://github.com/kiniramnath21
- LinkedIn: https://www.linkedin.com/in/k-ramanath/

Built as an end-to-end AI engineering project exploring agentic workflows, repository intelligence, hybrid retrieval, local LLM inference, backend development, and containerized application deployment.

---

## Acknowledgements

This project builds upon the following frameworks, models, platforms, and developer tools:

- [LangChain](https://github.com/langchain-ai/langchain)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Ollama](https://github.com/ollama/ollama)
- [Qwen2.5-Coder](https://github.com/QwenLM/Qwen2.5-Coder)
- [Nomic Embed Text](https://ollama.com/library/nomic-embed-text)
- [Qdrant](https://github.com/qdrant/qdrant)
- [FastAPI](https://github.com/fastapi/fastapi)
- [Streamlit](https://github.com/streamlit/streamlit)
- [GitHub REST API](https://docs.github.com/en/rest)
- [Docker](https://www.docker.com/)

---

If you find this project useful or interesting, consider giving the repository a star.
