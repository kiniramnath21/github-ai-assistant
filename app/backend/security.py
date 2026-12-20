
import hmac
import time

from collections import deque
from threading import Lock

from starlette.responses import JSONResponse

from app.backend.config import (
    BACKEND_API_KEY,
    RATE_LIMIT_PER_MINUTE,
    GLOBAL_RATE_LIMIT_PER_MINUTE,
    MAX_CONCURRENT_OPERATIONS,
    MAX_REQUEST_BODY_BYTES,
    MAX_RATE_LIMIT_CLIENTS,
)


class SecurityMiddleware:

    PROTECTED_PATHS = {
        "/repositories/index",
        "/repositories/status",
        "/chat",
        "/search",
    }

    EXPENSIVE_PATHS = {
        "/repositories/index",
        "/repositories/status",
        "/chat",
        "/search",
        "/health",
    }

    def __init__(self, app):

        self.app = app

        self.lock = Lock()

        self.client_requests = {}

        self.global_requests = deque()

        self.active_operations = 0

        self.window_seconds = 60


    @staticmethod
    async def reject(
        scope,
        receive,
        send,
        status_code,
        detail,
        retry_after=None,
    ):

        headers = {}

        if retry_after is not None:

            headers["Retry-After"] = str(
                retry_after
            )

        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
            headers=headers,
        )

        await response(scope, receive, send)


    def authenticate(self, headers):

        if not BACKEND_API_KEY:
            return True

        supplied_key = headers.get(
            b"x-api-key",
            b"",
        )

        return hmac.compare_digest(
            supplied_key,
            BACKEND_API_KEY.encode("utf-8"),
        )


    def check_rate_limit(self, client_id):

        now = time.monotonic()

        cutoff = now - self.window_seconds

        with self.lock:

            # Remove expired global requests.

            while (
                self.global_requests
                and self.global_requests[0] <= cutoff
            ):

                self.global_requests.popleft()

            if (
                len(self.global_requests)
                >= GLOBAL_RATE_LIMIT_PER_MINUTE
            ):

                return False

            # Remove expired client records.

            expired_clients = []

            for key, timestamps in (
                self.client_requests.items()
            ):

                while (
                    timestamps
                    and timestamps[0] <= cutoff
                ):

                    timestamps.popleft()

                if not timestamps:

                    expired_clients.append(key)

            for key in expired_clients:

                del self.client_requests[key]

            # Bound rate limiter memory consumption.

            if client_id not in self.client_requests:

                if (
                    len(self.client_requests)
                    >= MAX_RATE_LIMIT_CLIENTS
                ):

                    return False

                self.client_requests[
                    client_id
                ] = deque()

            timestamps = self.client_requests[
                client_id
            ]

            if (
                len(timestamps)
                >= RATE_LIMIT_PER_MINUTE
            ):

                return False

            timestamps.append(now)

            self.global_requests.append(now)

            return True


    def acquire_operation(self):

        with self.lock:

            if (
                self.active_operations
                >= MAX_CONCURRENT_OPERATIONS
            ):

                return False

            self.active_operations += 1

            return True


    def release_operation(self):

        with self.lock:

            self.active_operations -= 1


    async def __call__(
        self,
        scope,
        receive,
        send,
    ):

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        path = scope.get(
            "path",
            "",
        ).rstrip("/") or "/"

        headers = dict(
            scope.get("headers", [])
        )

        protected = (
            path in self.PROTECTED_PATHS
        )

        expensive = (
            path in self.EXPENSIVE_PATHS
        )

        # Step 1: Authenticate protected endpoints.

        if protected:

            if not self.authenticate(headers):

                await self.reject(
                    scope,
                    receive,
                    send,
                    401,
                    "Invalid or missing API key.",
                )

                return

        # Step 2: Apply rate limits.
        #
        # Do not trust arbitrary forwarded IP headers.

        if protected or expensive:

            client = scope.get("client")

            client_id = (
                client[0]
                if client
                else "unknown"
            )

            if not self.check_rate_limit(client_id):

                await self.reject(
                    scope,
                    receive,
                    send,
                    429,
                    "Request rate limit exceeded. "
                    "Please try again later.",
                    retry_after=60,
                )

                return

        # Step 3: Check declared body size.

        content_length = headers.get(
            b"content-length"
        )

        if content_length is not None:

            try:

                declared_size = int(
                    content_length
                )

                if declared_size < 0:

                    raise ValueError

            except ValueError:

                await self.reject(
                    scope,
                    receive,
                    send,
                    400,
                    "Invalid Content-Length header.",
                )

                return

            if (
                declared_size
                > MAX_REQUEST_BODY_BYTES
            ):

                await self.reject(
                    scope,
                    receive,
                    send,
                    413,
                    "Request body is too large.",
                )

                return

        # Step 4: Bound actual request body size.
        #
        # This also handles requests without
        # a Content-Length header.

        if scope.get("method") in {
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }:

            body = bytearray()

            while True:

                message = await receive()

                if message["type"] == "http.disconnect":
                    return

                if message["type"] != "http.request":
                    continue

                chunk = message.get(
                    "body",
                    b"",
                )

                if (
                    len(body) + len(chunk)
                    > MAX_REQUEST_BODY_BYTES
                ):

                    await self.reject(
                        scope,
                        receive,
                        send,
                        413,
                        "Request body is too large.",
                    )

                    return

                body.extend(chunk)

                if not message.get(
                    "more_body",
                    False,
                ):

                    break

            original_receive = receive

            delivered = False

            async def replay_receive():

                nonlocal delivered

                if not delivered:

                    delivered = True

                    return {
                        "type": "http.request",
                        "body": bytes(body),
                        "more_body": False,
                    }

                return await original_receive()

            receive = replay_receive

        # Step 5: Reject excess expensive operations.

        acquired = False

        if expensive:

            acquired = self.acquire_operation()

            if not acquired:

                await self.reject(
                    scope,
                    receive,
                    send,
                    503,
                    "The assistant is currently busy. "
                    "Please try again shortly.",
                    retry_after=5,
                )

                return

        # Step 6: Process request and release capacity.

        try:

            await self.app(
                scope,
                receive,
                send,
            )

        finally:

            if acquired:

                self.release_operation()
