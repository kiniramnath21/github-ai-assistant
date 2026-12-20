
import time

from collections import OrderedDict
from threading import RLock

from app.agents.graph import GitHubAgent

from app.backend.config import (
    MODEL_NAME,
    MAX_CACHED_AGENTS,
)

from app.backend.indexing_service import (
    IndexingService,
)


class AgentManager:

    def __init__(self):

        self.indexing_service = (
            IndexingService()
        )

        self.agents = OrderedDict()

        self.lock = RLock()

        self.max_cached_agents = (
            MAX_CACHED_AGENTS
        )

    # --------------------------------------------------
    # Cache key
    # --------------------------------------------------

    @staticmethod
    def _cache_key(
        repository,
        branch,
    ):

        return repository, branch

    # --------------------------------------------------
    # Remove cached agent
    # --------------------------------------------------

    def _remove_agent(self, key):

        agent = self.agents.pop(
            key,
            None,
        )

        if agent is not None:

            agent.close()

    # --------------------------------------------------
    # Limit cached agents
    # --------------------------------------------------

    def _evict_if_required(self):

        while (
            len(self.agents)
            >= self.max_cached_agents
        ):

            oldest_key = next(
                iter(self.agents)
            )

            self._remove_agent(
                oldest_key
            )

    # --------------------------------------------------
    # Initialize or reuse agent
    # --------------------------------------------------

    def _get_or_create_agent(
        self,
        repository,
        branch,
    ):

        key = self._cache_key(
            repository,
            branch,
        )

        if key in self.agents:

            agent = self.agents[key]

            self.agents.move_to_end(key)

            return agent, True

        self._evict_if_required()

        agent = GitHubAgent(
            repository=repository,
            branch=branch,
            model_name=MODEL_NAME,
        )

        try:

            agent.initialize()

        except Exception:

            agent.close()

            raise

        self.agents[key] = agent

        return agent, False

    # --------------------------------------------------
    # Prepare repository and agent
    # --------------------------------------------------

    def _prepare_repository(
        self,
        repository_url,
        force_reindex=False,
    ):

        index_result = (
            self.indexing_service.index_repository(
                repository_url=repository_url,
                force_reindex=force_reindex,
            )
        )

        repository = index_result["repository"]

        branch = index_result["branch"]

        key = self._cache_key(
            repository,
            branch,
        )

        # Reinitialize the agent if its underlying
        # repository index has been rebuilt.

        if not index_result["cache_hit"]:

            self._remove_agent(key)

        agent, agent_cache_hit = (
            self._get_or_create_agent(
                repository,
                branch,
            )
        )

        return (
            index_result,
            agent,
            agent_cache_hit,
        )

    # --------------------------------------------------
    # Public repository indexing
    # --------------------------------------------------

    def index_repository(
        self,
        repository_url,
        force_reindex=False,
    ):

        with self.lock:

            start = time.perf_counter()

            (
                result,
                agent,
                agent_cache_hit,
            ) = self._prepare_repository(
                repository_url=repository_url,
                force_reindex=force_reindex,
            )

            result["statistics"] = {
                **result["statistics"],
                "agent_cache_hit": agent_cache_hit,
                "agent_initialized": agent.initialized,
            }

            result["timings"][
                "total_seconds"
            ] = (
                time.perf_counter() - start
            )

            return result

    # --------------------------------------------------
    # Repository status
    # --------------------------------------------------

    def get_repository_status(
        self,
        repository_url,
    ):

        with self.lock:

            result = (
                self.indexing_service.get_status(
                    repository_url
                )
            )

            key = self._cache_key(
                result["repository"],
                result["branch"],
            )

            result["agent_cached"] = (
                key in self.agents
                and self.agents[key].initialized
                and result["indexed"]
            )

            return result

    # --------------------------------------------------
    # Ask LangGraph agent
    # --------------------------------------------------

    def ask(
        self,
        repository_url,
        question,
    ):

        with self.lock:

            start = time.perf_counter()

            (
                index_result,
                agent,
                agent_cache_hit,
            ) = self._prepare_repository(
                repository_url
            )

            preparation_seconds = (
                time.perf_counter() - start
            )

            response = agent.ask(
                question
            )

            response["timings"][
                "preparation_seconds"
            ] = preparation_seconds

            response["timings"][
                "request_total_seconds"
            ] = (
                time.perf_counter() - start
            )

            response["tool_result"] = {
                **(
                    response.get("tool_result")
                    or {}
                ),
                "backend": {
                    "index_cache_hit": (
                        index_result["cache_hit"]
                    ),
                    "agent_cache_hit": (
                        agent_cache_hit
                    ),
                },
            }

            return response

    # --------------------------------------------------
    # Direct repository search
    # --------------------------------------------------

    def search(
        self,
        repository_url,
        query,
        top_k=5,
        language=None,
        path=None,
    ):

        with self.lock:

            start = time.perf_counter()

            (
                index_result,
                agent,
                agent_cache_hit,
            ) = self._prepare_repository(
                repository_url
            )

            result = (
                agent.repository_tools.search_code(
                    query=query,
                    top_k=top_k,
                    language=language,
                    path=path,
                )
            )

            result["repository"] = (
                index_result["repository"]
            )

            result["branch"] = (
                index_result["branch"]
            )

            result["statistics"] = {
                **result.get("statistics", {}),
                "index_cache_hit": (
                    index_result["cache_hit"]
                ),
                "agent_cache_hit": (
                    agent_cache_hit
                ),
            }

            result.setdefault(
                "timings",
                {},
            )

            result["timings"][
                "request_total_seconds"
            ] = (
                time.perf_counter() - start
            )

            return result

    # --------------------------------------------------
    # Cache statistics
    # --------------------------------------------------

    def get_cache_stats(self):

        with self.lock:

            return {
                "cached_agents": len(
                    self.agents
                ),
                "maximum_cached_agents": (
                    self.max_cached_agents
                ),
                "repositories": [
                    {
                        "repository": repository,
                        "branch": branch,
                    }
                    for repository, branch
                    in self.agents.keys()
                ],
            }

    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    def close(self):

        with self.lock:

            for key in list(
                self.agents.keys()
            ):

                self._remove_agent(key)
