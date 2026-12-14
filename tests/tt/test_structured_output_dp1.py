# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Checks structured-output answers from a running TT server.

Each test sends a batch that mixes choice, regex, JSON-schema and plain chat
requests and checks every answer against its constraint. All requests are
greedy, send neutral penalties so server defaults cannot add one, and set no
logprobs or host-only sampling option. So on a model that declares
``supports_device_grammar``, every decode step can use device grammar;
structured prefill always samples on host.

The tests check answers, not the sampling path. The same tests run for the
host-grammar baseline and for the device-grammar run. To show that device
grammar ran, count ``TT device grammar sampling active`` lines in the server log
at ``VLLM_LOGGING_LEVEL=DEBUG``.

tt-metal's vLLM Model Tests workflow runs this module when an entry sets
``sampling-tests: true`` with ``sampling-test-filter: structured_output``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import openai
import regex as re


def test_dp1_full_capacity_mixes_structured_and_plain_requests(
    tt_server: AsyncClientSource,
    tt_model_name: str,
    max_batch_size: int,
    reasoning_token_budget: int,
) -> None:
    """One request per slot, at most 32: every kind decodes in the same batch."""
    asyncio.run(
        _run_mixed_requests(
            tt_server, tt_model_name, min(max_batch_size, 32), reasoning_token_budget
        )
    )


def test_dp1_reuses_slots_with_mixed_requests(
    tt_server: AsyncClientSource,
    tt_model_name: str,
    max_batch_size: int,
    reasoning_token_budget: int,
) -> None:
    """Twice the slots: queued requests take over slots freed mid-batch."""
    asyncio.run(
        _run_mixed_requests(
            tt_server, tt_model_name, 2 * max_batch_size, reasoning_token_budget
        )
    )


async def request_checked_answer(
    client: openai.AsyncOpenAI,
    model: str,
    kind: RequestKind,
    request_id: int,
    reasoning_token_budget: int = 0,
) -> str | None:
    """Send one greedy chat request of ``kind`` and check its answer.

    The request sends neutral penalties explicitly. vLLM fills an omitted
    penalty from the server defaults, and a penalty on a model without device
    penalties moves every step to host sampling.

    Parameters
    ----------
    client : openai.AsyncOpenAI
        Client of the server under test.
    model : str
        Served model name.
    kind : RequestKind
        Prompt, cap and constraint of the request.
    request_id : int
        Varies the prompt between requests.
    reasoning_token_budget : int, optional
        Tokens added to ``kind.max_completion_tokens`` for reasoning models.

    Returns
    -------
    str or None
        The checked answer.

    Raises
    ------
    AssertionError
        The answer is missing or breaks the constraint.
    ValueError
        A JSON answer does not parse.
    """
    extra_body: dict[str, Any] = {"repetition_penalty": 1.0}
    if kind.structured_outputs is not None:
        extra_body["structured_outputs"] = kind.structured_outputs
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": kind.prompt(request_id)}],
        max_completion_tokens=kind.max_completion_tokens + reasoning_token_budget,
        temperature=0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        extra_body=extra_body,
    )
    content = response.choices[0].message.content
    _check_answer(kind, content)
    return content


class RequestKind(NamedTuple):
    """One kind of request in the mixed batch.

    Attributes
    ----------
    name : str
        ``choice``, ``regex``, ``json`` or ``plain``; selects the answer check.
    prompt : Callable[[int], str]
        Builds the user message for a request ID.
    max_completion_tokens : int
        Generation cap before the reasoning allowance is added.
    structured_outputs : dict[str, Any] | None
        vLLM ``structured_outputs`` request body, or ``None`` for a plain
        request.
    """

    name: str
    prompt: Callable[[int], str]
    max_completion_tokens: int
    structured_outputs: dict[str, Any] | None


CHOICES = ["red", "green", "blue", "yellow"]
"""Allowed answers of a choice request."""

REGEX = r"LANE-[0-9]"
"""Pattern a regex request's answer must fully match."""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok"]},
        "lane": {"type": "integer", "minimum": 0, "maximum": 31},
    },
    "required": ["status", "lane"],
    "additionalProperties": False,
}
"""Schema a JSON request's answer must satisfy."""

REQUEST_KINDS = (
    RequestKind(
        name="choice",
        prompt=lambda request_id: f"Pick one color for request {request_id}.",
        max_completion_tokens=8,
        structured_outputs={"choice": CHOICES},
    ),
    RequestKind(
        name="regex",
        prompt=lambda request_id: (
            f"Return one code matching {REGEX} for request {request_id}."
        ),
        max_completion_tokens=16,
        structured_outputs={"regex": REGEX},
    ),
    RequestKind(
        name="json",
        prompt=lambda request_id: (
            f"Return a compact JSON object with status ok and lane {request_id % 32}."
        ),
        max_completion_tokens=64,
        structured_outputs={"json": JSON_SCHEMA},
    ),
    RequestKind(
        name="plain",
        prompt=lambda request_id: (
            f"Reply with a short sentence for request {request_id}."
        ),
        max_completion_tokens=16,
        structured_outputs=None,
    ),
)
"""Request kinds of the mixed batch; request ``i`` uses kind ``i % 4``."""


class AsyncClientSource(Protocol):
    """Supplies an OpenAI client for the server under test, as ``tt_server`` does."""

    def get_async_client(self) -> openai.AsyncOpenAI:
        """Return a client bound to the server's ``/v1`` API."""
        ...


async def _run_mixed_requests(
    tt_server: AsyncClientSource,
    tt_model_name: str,
    request_count: int,
    reasoning_token_budget: int,
) -> None:
    """Send ``request_count`` concurrent requests cycling through ``REQUEST_KINDS``."""
    client = tt_server.get_async_client()
    results = await asyncio.gather(
        *(
            request_checked_answer(
                client,
                tt_model_name,
                REQUEST_KINDS[request_id % len(REQUEST_KINDS)],
                request_id,
                reasoning_token_budget,
            )
            for request_id in range(request_count)
        )
    )
    assert len(results) == request_count


def _check_answer(kind: RequestKind, content: str | None) -> None:
    """Raise when ``content`` is missing or breaks the constraint of ``kind``."""
    assert content
    if kind.name == "choice":
        assert content in CHOICES
    elif kind.name == "regex":
        assert re.fullmatch(REGEX, content) is not None
    elif kind.name == "json":
        parsed = json.loads(content)
        assert set(parsed) == {"status", "lane"}
        assert parsed["status"] == "ok"
        assert isinstance(parsed["lane"], int)
        assert 0 <= parsed["lane"] <= 31
    elif kind.name != "plain":
        raise ValueError(f"unknown request kind: {kind.name!r}")
