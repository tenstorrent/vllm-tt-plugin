# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

import asyncio
import os

import pytest

from vllm_tt_plugin import frontend_load
from vllm_tt_plugin.frontend_load import (
    FRONTEND_LOAD_FILE_ENV,
    FrontendLoadReader,
    FrontendLoadWriter,
    InFlightMiddleware,
)


@pytest.fixture
def path(tmp_path, monkeypatch):
    path = str(tmp_path / "load.bin")
    monkeypatch.setenv(FRONTEND_LOAD_FILE_ENV, path)
    return path


def test_the_reader_sees_what_the_writer_counts(path):
    writer, reader = FrontendLoadWriter(path), FrontendLoadReader.from_env()
    assert reader.in_flight() == 0
    writer.started()
    writer.started()
    assert reader.in_flight() == 2
    writer.ended()
    assert reader.in_flight() == 1
    writer.close()


def test_no_count_without_the_writer(path):
    """No middleware: the file never exists. No path: nothing to read."""
    assert FrontendLoadReader.from_env().in_flight() is None
    assert FrontendLoadReader(None).in_flight() is None


def test_the_reader_finds_a_writer_that_starts_later(path):
    """The engine starts before the API server builds its app."""
    reader = FrontendLoadReader.from_env()
    assert reader.in_flight() is None
    writer = FrontendLoadWriter(path)
    writer.started()
    assert reader.in_flight() == 1
    writer.close()


def test_a_new_writer_starts_from_zero(path):
    first = FrontendLoadWriter(path)
    first.started()
    second = FrontendLoadWriter(path)
    assert FrontendLoadReader(path).in_flight() == 0
    second.close()
    first._map.close()
    first._map = None


def test_closing_the_writer_removes_the_file(path):
    writer = FrontendLoadWriter(path)
    writer.close()
    writer.close()
    assert not os.path.exists(path)


def test_announce_names_the_file_once(monkeypatch):
    monkeypatch.delenv(FRONTEND_LOAD_FILE_ENV, raising=False)
    path = frontend_load.announce()
    assert str(os.getpid()) in path and os.environ[FRONTEND_LOAD_FILE_ENV] == path
    assert frontend_load.announce() == path  # a child process keeps its parent's


def _scope(path="/v1/chat/completions", method="POST", kind="http"):
    return {"type": kind, "method": method, "path": path}


def _middleware(path, app):
    middleware = InFlightMiddleware(app)
    assert middleware.writer.path == path
    return middleware, FrontendLoadReader(path)


def test_a_generation_request_counts_until_its_response_is_complete(path):
    seen = []

    async def app(scope, receive, send):
        seen.append(reader.in_flight())

    middleware, reader = _middleware(path, app)
    asyncio.run(middleware(_scope(), None, None))
    assert seen == [1] and reader.in_flight() == 0
    middleware.writer.close()


def test_a_failed_request_is_counted_out(path):
    async def app(scope, receive, send):
        raise RuntimeError("client gone")

    middleware, reader = _middleware(path, app)
    with pytest.raises(RuntimeError):
        asyncio.run(middleware(_scope(), None, None))
    assert reader.in_flight() == 0
    assert reader.counts() == (1, 1, 1)  # ended without a response: refused
    middleware.writer.close()


def _served(path, messages, disconnect_first=False):
    """Run one generation request whose app sends ``messages`` (after the
    client disconnected, with ``disconnect_first``) -> the counts."""
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.disconnect"}

    async def app(scope, receive, send):
        if disconnect_first:
            await receive()
        for message in messages:
            await send(message)

    middleware, reader = _middleware(path, app)
    asyncio.run(middleware(_scope(), receive, send))
    counts = reader.counts()
    middleware.writer.close()
    assert sent == messages  # passed through untouched
    return counts


def _start(status=200):
    return {"type": "http.response.start", "status": status}


def _body(body):
    return {"type": "http.response.body", "body": body}


@pytest.mark.parametrize("status, rejected", [(200, 0), (400, 1), (503, 1)])
def test_only_a_successful_response_counts_as_served(path, status, rejected):
    assert _served(path, [_start(status), _body(b'{"id": "x"}')]) == (1, 1, rejected)


def test_a_stream_that_sent_tokens_counts_as_served(path):
    messages = [_start(), _body(b'data: {"id": "x"}\n\n'), _body(b"data: [DONE]\n\n")]
    assert _served(path, messages) == (1, 1, 0)


def test_a_stream_dropped_after_its_headers_was_not_served(path):
    """vLLM sends a stream's 200 headers before the request reaches the engine:
    a client that drops then never gets a body, and the request never arrives."""
    assert _served(path, [_start()]) == (1, 1, 1)
    assert _served(path, [_start(), _body(b"")]) == (1, 1, 1)


def test_a_stream_that_only_carries_an_error_was_not_served(path):
    """The engine's intake refused the request after the 200 headers."""
    error = b'data: {"error": {"message": "too long", "code": 400}}\n\n'
    assert _served(path, [_start(), _body(error), _body(b"data: [DONE]\n\n")]) == (
        1,
        1,
        1,
    )


def test_an_error_after_tokens_does_not_undo_a_served_stream(path):
    messages = [
        _start(),
        _body(b'data: {"id": "x"}\n\n'),
        _body(b'data: {"error": {}}\n\n'),
    ]
    assert _served(path, messages) == (1, 1, 0)


def test_a_response_sent_after_the_client_left_was_not_served(path):
    """A non-streaming request whose client drops is cancelled and answered
    with an empty 200 nobody reads."""
    assert _served(path, [_start(), _body(b"null")], disconnect_first=True) == (1, 1, 1)


@pytest.mark.parametrize(
    "scope",
    [
        _scope("/metrics", "GET"),
        _scope("/health", "GET"),
        _scope("/tokenize"),
        _scope("/v1/chat/completions", "OPTIONS"),
        _scope(kind="lifespan"),
    ],
)
def test_other_requests_are_not_counted(path, scope):
    seen = []

    async def app(scope, receive, send):
        seen.append(reader.in_flight())

    middleware, reader = _middleware(path, app)
    asyncio.run(middleware(scope, None, None))
    assert seen == [0]
    middleware.writer.close()


def test_requests_in_flight_together_add_up(path):
    async def run():
        release = asyncio.Event()

        async def app(scope, receive, send):
            await release.wait()

        middleware, reader = _middleware(path, app)
        tasks = [
            asyncio.create_task(middleware(_scope(), None, None)) for _ in range(3)
        ]
        await asyncio.sleep(0)
        during = reader.in_flight()
        release.set()
        await asyncio.gather(*tasks)
        after = reader.in_flight()
        middleware.writer.close()
        return during, after

    assert asyncio.run(run()) == (3, 0)
