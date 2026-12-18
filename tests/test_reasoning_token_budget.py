# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Exercise the real request builders and assertions without a model/server."""

import asyncio
from types import SimpleNamespace as NS

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

from tests.tt import test_host_only_params as host
from tests.tt import test_structured_output_dp1 as structured
from tests.tt.conftest import reasoning_token_budget


@pytest.mark.parametrize(
    "kind,base_cap,valid_content",
    [
        (structured.REQUEST_KINDS[0], 8, "red"),
        (structured.REQUEST_KINDS[1], 16, "LANE-0"),
        (structured.REQUEST_KINDS[2], 64, '{"status":"ok","lane":0}'),
        (structured.REQUEST_KINDS[3], 16, "A short sentence."),
    ],
    ids=["choice", "regex", "json", "plain"],
)
def test_reasoning_allowance_reaches_final_without_weakening_assertions(
    kind, base_cap, valid_content
):
    requests = []
    allowance = 512
    content = valid_content

    async def create(**kwargs):
        requests.append(kwargs)
        completed = kwargs["max_completion_tokens"] >= base_cap + allowance
        return NS(choices=[NS(message=NS(content=content if completed else None))])

    client = NS(chat=NS(completions=NS(create=create)))
    with pytest.raises(AssertionError):
        asyncio.run(structured.request_checked_answer(client, "reference", kind, 0))
    asyncio.run(
        structured.request_checked_answer(client, "reference", kind, 0, allowance)
    )
    before, after = requests
    assert before["max_completion_tokens"] == base_cap
    assert after["max_completion_tokens"] == base_cap + allowance
    assert {k: v for k, v in before.items() if k != "max_completion_tokens"} == {
        k: v for k, v in after.items() if k != "max_completion_tokens"
    }

    content = ""
    with pytest.raises((AssertionError, ValueError)):
        asyncio.run(
            structured.request_checked_answer(client, "reference", kind, 0, allowance)
        )


def test_bad_word_allowance_preserves_masks_seeds_and_output_assertion(monkeypatch):
    seen = []
    result_text = "Greetings."

    def run_batch(server, model, configs, **kwargs):
        seen.append((configs, kwargs))
        return [result_text if c.max_tokens >= 612 else None for c in configs]

    monkeypatch.setattr(host, "run_concurrent_batch", run_batch)
    test = host.TestHostOnlyParameters().test_bad_words
    with pytest.raises(AssertionError, match="content is None"):
        test(None, "reference", 32, 0)
    test(None, "reference", 32, 512)
    before, before_kwargs = seen[0]
    after, after_kwargs = seen[1]
    assert before_kwargs == after_kwargs == {"use_chat": True}
    assert len(after) == 5
    for first, second in zip(before, after):
        assert first.max_tokens == 100
        assert second.max_tokens == 612
        assert {k: v for k, v in vars(first).items() if k != "max_tokens"} == {
            k: v for k, v in vars(second).items() if k != "max_tokens"
        }
    result_text = "Hello"
    with pytest.raises(AssertionError, match="bad_word"):
        test(None, "reference", 32, 512)


def test_negative_reasoning_allowance_is_rejected():
    request = NS(config=NS(getoption=lambda name: -1))
    with pytest.raises(pytest.UsageError, match="non-negative"):
        reasoning_token_budget.__wrapped__(request)


@pytest.mark.parametrize("batch_size", [1, 32, 64])
def test_mixed_batch_forwards_budget_to_every_request(batch_size):
    requests = []

    async def create(**kwargs):
        requests.append(kwargs)
        body = kwargs.get("extra_body", {}).get("structured_outputs", {})
        if "choice" in body:
            content, answer_budget = "red", 8
        elif "regex" in body:
            content, answer_budget = "LANE-0", 16
        elif "json" in body:
            content, answer_budget = '{"status":"ok","lane":0}', 64
        else:
            content, answer_budget = "A short sentence.", 16
        if kwargs["max_completion_tokens"] < answer_budget + 512:
            content = None
        return NS(choices=[NS(message=NS(content=content))])

    client = NS(chat=NS(completions=NS(create=create)))
    server = NS(get_async_client=lambda: client)
    structured.test_dp1_full_capacity_mixes_structured_and_plain_requests(
        server, "reference", batch_size, 512
    )
    assert len(requests) == min(batch_size, 32)
    host_only = {"logprobs", "logit_bias"}
    assert all(r["temperature"] == 0 and not host_only & r.keys() for r in requests)


@pytest.mark.parametrize(
    "kind,valid_content",
    [
        (structured.REQUEST_KINDS[0], "red"),
        (structured.REQUEST_KINDS[1], "LANE-0"),
        (structured.REQUEST_KINDS[2], '{"status":"ok","lane":0}'),
        (structured.REQUEST_KINDS[3], "A short sentence."),
    ],
    ids=["choice", "regex", "json", "plain"],
)
def test_requests_keep_neutral_penalties_under_server_defaults(
    kind: structured.RequestKind, valid_content: str
) -> None:
    """Explicit neutral penalties override non-neutral server defaults.

    vLLM fills an omitted penalty from the server defaults, which a model's
    generation config or ``--override-generation-config`` can set. On a model
    without device penalties, a penalty moves every step to host sampling.
    """
    requests = []

    async def create(**kwargs):
        """Record the request and return a valid answer."""
        requests.append(kwargs)
        return NS(choices=[NS(message=NS(content=valid_content))])

    client = NS(chat=NS(completions=NS(create=create)))
    asyncio.run(structured.request_checked_answer(client, "reference", kind, 0))
    [sent] = requests
    body = {k: v for k, v in sent.items() if k != "extra_body"}
    body.update(sent.get("extra_body", {}))

    params = ChatCompletionRequest(**body).to_sampling_params(
        max_tokens=sent["max_completion_tokens"],
        default_sampling_params={
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "repetition_penalty": 1.1,
        },
    )

    assert params.temperature == 0
    assert params.presence_penalty == 0.0
    assert params.frequency_penalty == 0.0
    assert params.repetition_penalty == 1.0
    assert (params.structured_outputs is None) == (kind.structured_outputs is None)
