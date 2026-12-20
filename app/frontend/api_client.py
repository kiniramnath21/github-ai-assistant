
import os

import requests

from dotenv import load_dotenv


load_dotenv()


class APIError(Exception):

    """Raised when a backend API request fails."""

    pass


class APIClient:

    def __init__(self, base_url=None):

        self.base_url = (
            base_url
            or os.getenv(
                "BACKEND_URL",
                "http://127.0.0.1:8000",
            )
        ).rstrip("/")

        # Server-side API authentication.
        # The key is never exposed to the browser.

        self.api_key = os.getenv(
            "BACKEND_API_KEY",
            "",
        ).strip()

    # --------------------------------------------------
    # Shared HTTP request handler
    # --------------------------------------------------

    def _request(
        self,
        method,
        endpoint,
        timeout=180,
        **kwargs,
    ):

        url = f"{self.base_url}{endpoint}"

        # Preserve any existing request headers.

        headers = dict(
            kwargs.pop("headers", {}) or {}
        )

        # Attach the backend API key when configured.

        if self.api_key:

            headers["X-API-Key"] = self.api_key

        try:

            response = requests.request(
                method=method,
                url=url,
                timeout=timeout,
                headers=headers,
                allow_redirects=False,
                **kwargs,
            )

        except requests.exceptions.Timeout:

            raise APIError(
                "The backend request timed out. "
                "Please try again later."
            ) from None

        except requests.exceptions.ConnectionError:

            raise APIError(
                "Unable to connect to the backend. "
                "Ensure the backend server is running."
            ) from None

        except requests.exceptions.RequestException:

            raise APIError(
                "The backend request failed. "
                "Please try again."
            ) from None

        # ----------------------------------------------
        # Handle unexpected redirects
        # ----------------------------------------------

        if 300 <= response.status_code < 400:

            raise APIError(
                "The backend returned an unexpected "
                "redirect. Check the backend URL."
            )

        # ----------------------------------------------
        # Parse JSON response
        # ----------------------------------------------

        try:

            data = response.json()

        except ValueError:

            raise APIError(
                f"The backend returned an invalid "
                f"response (HTTP {response.status_code})."
            ) from None

        # ----------------------------------------------
        # Handle unsuccessful HTTP responses
        # ----------------------------------------------

        if not response.ok:

            detail = (
                data.get("detail")
                if isinstance(data, dict)
                else None
            )

            # Handle FastAPI validation errors.

            if isinstance(detail, list):

                detail = "; ".join(
                    str(
                        item.get(
                            "msg",
                            "Invalid request.",
                        )
                    )
                    if isinstance(item, dict)
                    else str(item)
                    for item in detail
                )

            # Authentication failure.

            if response.status_code == 401:

                raise APIError(
                    "Backend authentication failed. "
                    "Check the BACKEND_API_KEY "
                    "configuration."
                )

            # Request rate limit exceeded.

            if response.status_code == 429:

                retry_after = response.headers.get(
                    "Retry-After",
                    "60",
                )

                raise APIError(
                    f"{detail or 'Rate limit exceeded.'} "
                    f"Please retry after "
                    f"{retry_after} seconds."
                )

            # Backend busy or unavailable.

            if response.status_code == 503:

                raise APIError(
                    detail
                    or (
                        "The assistant is currently busy "
                        "or unavailable. Please try again "
                        "shortly."
                    )
                )

            # Request body exceeds allowed size.

            if response.status_code == 413:

                raise APIError(
                    "The request exceeds the maximum "
                    "allowed size. Shorten your input."
                )

            # Access denied or disabled operation.

            if response.status_code == 403:

                raise APIError(
                    detail
                    or "This operation is not permitted."
                )

            # Other HTTP errors.

            raise APIError(
                f"HTTP {response.status_code}: "
                f"{detail or 'Backend request failed.'}"
            )

        if not isinstance(data, dict):

            raise APIError(
                "The backend returned an unexpected "
                "response format."
            )

        return data

    # --------------------------------------------------
    # Backend health check
    # --------------------------------------------------

    def health(self):

        return self._request(
            method="GET",
            endpoint="/health",
            timeout=10,
        )

    # --------------------------------------------------
    # Repository indexing
    # --------------------------------------------------

    def index_repository(
        self,
        repository_url,
        force_reindex=False,
    ):

        return self._request(
            method="POST",
            endpoint="/repositories/index",
            timeout=900,
            json={
                "repository_url": repository_url,
                "force_reindex": force_reindex,
            },
        )

    # --------------------------------------------------
    # Repository indexing status
    # --------------------------------------------------

    def repository_status(
        self,
        repository_url,
    ):

        return self._request(
            method="GET",
            endpoint="/repositories/status",
            timeout=60,
            params={
                "repository_url": repository_url,
            },
        )

    # --------------------------------------------------
    # GitHub AI Assistant chat
    # --------------------------------------------------

    def chat(
        self,
        repository_url,
        question,
    ):

        return self._request(
            method="POST",
            endpoint="/chat",
            timeout=900,
            json={
                "repository_url": repository_url,
                "question": question,
            },
        )

    # --------------------------------------------------
    # Direct repository code search
    # --------------------------------------------------

    def search(
        self,
        repository_url,
        query,
        top_k=5,
        language=None,
        path=None,
    ):

        payload = {
            "repository_url": repository_url,
            "query": query,
            "top_k": top_k,
        }

        if language is not None:

            payload["language"] = language

        if path is not None:

            payload["path"] = path

        return self._request(
            method="POST",
            endpoint="/search",
            timeout=900,
            json=payload,
        )
