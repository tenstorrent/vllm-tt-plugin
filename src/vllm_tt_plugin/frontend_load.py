# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Generation requests the API server holds, for the scheduler in the engine.

The engine learns of a request only when the API server has parsed and
tokenized it. A burst of long prompts therefore reaches the engine one request
at a time, seconds apart (a 1M-token prompt tokenizes in ~2.6 s), and a
scheduler that only sees arrivals cannot tell the first of 32 from a request
that is alone. The API server knows: every request of the burst is already in
its hands.

``InFlightMiddleware`` (vLLM ``--middleware
vllm_tt_plugin.frontend_load.InFlightMiddleware``) counts the generation
requests the API server has accepted and the ones it has finished, in a small
memory-mapped file. ``FrontendLoadReader`` reads the two counters in the engine
process. Their difference is the number of requests in flight: the ones still
being prepared plus the ones the engine already has.

The file's path travels in the environment (``FRONTEND_LOAD_FILE_ENV``).
``announce`` sets it in the API server before the engine process starts, so
the engine inherits it. Without the middleware the file never exists and the
reader reports nothing.
"""

from __future__ import annotations

import atexit
import contextlib
import mmap
import os
import struct
import tempfile

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

FRONTEND_LOAD_FILE_ENV = "VLLM_TT_FRONTEND_LOAD_FILE"
# The endpoints whose requests become engine requests.
GENERATE_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
    }
)
# started, ended: requests accepted and requests finished since the server began.
_COUNTERS = struct.Struct("<QQ")


def announce() -> str:
    """Name the counter file in this process's environment, once -> its path.

    Runs in every vLLM process (the plugin's ``register``). The first one is the
    API server, before it starts the engine: the engine and every later process
    inherit the path and keep it.
    """
    path = os.environ.get(FRONTEND_LOAD_FILE_ENV)
    if not path:
        path = os.path.join(
            tempfile.gettempdir(), f"vllm-tt-frontend-load-{os.getpid()}.bin"
        )
        os.environ[FRONTEND_LOAD_FILE_ENV] = path
    return path


class FrontendLoadWriter:
    """The API server's side: the two counters, zeroed when it starts."""

    def __init__(self, path: str):
        self.path = path
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, bytes(_COUNTERS.size))
            self._map = mmap.mmap(fd, _COUNTERS.size)
        finally:
            os.close(fd)
        self._started = self._ended = 0
        atexit.register(self.close)

    def started(self) -> None:
        self._started += 1
        struct.pack_into("<Q", self._map, 0, self._started)

    def ended(self) -> None:
        self._ended += 1
        struct.pack_into("<Q", self._map, 8, self._ended)

    def close(self) -> None:
        """Remove the file: a reader then reports nothing."""
        if self._map is None:
            return
        self._map.close()
        self._map = None
        with contextlib.suppress(OSError):
            os.unlink(self.path)


class FrontendLoadReader:
    """The engine's side: how many generation requests the API server holds."""

    def __init__(self, path: str | None):
        self.path = path
        self._map: mmap.mmap | None = None

    @classmethod
    def from_env(cls) -> FrontendLoadReader:
        return cls(os.environ.get(FRONTEND_LOAD_FILE_ENV))

    def in_flight(self) -> int | None:
        """Requests accepted and not finished, or None while the API server
        does not count them (no middleware, or it has not started yet)."""
        if self._map is None and not self._open():
            return None
        started, ended = _COUNTERS.unpack_from(self._map, 0)
        # The two counters are written one after the other.
        return max(0, started - ended)

    def _open(self) -> bool:
        if not self.path:
            return False
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except OSError:
            return False
        try:
            if os.fstat(fd).st_size < _COUNTERS.size:
                return False
            self._map = mmap.mmap(fd, _COUNTERS.size, prot=mmap.PROT_READ)
        finally:
            os.close(fd)
        return True


class InFlightMiddleware:
    """ASGI middleware: count a generation request from the moment the API
    server accepts it until its response is complete (or the client is gone)."""

    def __init__(self, app):
        self.app = app
        self.writer = FrontendLoadWriter(announce())
        logger.info(
            "Counting the generation requests in flight for the scheduler (%s)",
            self.writer.path,
        )

    async def __call__(self, scope, receive, send):
        counted = (
            scope["type"] == "http"
            and scope.get("method") == "POST"
            and scope.get("path") in GENERATE_PATHS
        )
        if not counted:
            await self.app(scope, receive, send)
            return
        self.writer.started()
        try:
            await self.app(scope, receive, send)
        finally:
            self.writer.ended()
