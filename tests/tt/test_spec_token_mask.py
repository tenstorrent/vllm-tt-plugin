# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""JSON-schema requests on a speculating server.

On a model declaring ``supports_spec_device_mask`` a greedy JSON request
verifies as an ``argmax_ids`` verify under a device token mask, while the same
request with logprobs verifies in ``logits`` mode and applies its grammar on the
host (docs/SPEC_DECODE_CONTRACT.md, sections 4h and 4j). Both must give valid
JSON, and greedy decoding must give the same tokens either way, up to a
near-tie: the two modes replay different verify traces, so a bf16 near-tie can
round the other way. At the first token that differs, the masked token must be
one of the logits path's candidates, with a raw logprob within
``NEAR_TIE_NATS`` of the logits path's token. Without the capability both
requests take the ``logits`` path and the comparison holds trivially.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "detail": {"type": "string"},
                },
                "required": ["topic", "detail"],
                "additionalProperties": False,
            },
            "minItems": 3,
            "maxItems": 3,
        },
    },
    "required": ["city", "facts"],
    "additionalProperties": False,
}
PROMPT = "Describe Prague as JSON: its name and three facts about it."
# Raw logprob gap below which the first divergent token counts as a near-tie.
NEAR_TIE_NATS = 0.5


def _json_request(client, model: str, vllm: dict | None = None, **sampling):
    """A chat request for ``SCHEMA``; ``vllm`` holds vLLM's own request fields."""
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        max_completion_tokens=256,
        extra_body={"structured_outputs": {"json": SCHEMA}, **(vllm or {})},
        **sampling,
    )


def _assert_schema(content: str) -> None:
    parsed = json.loads(content)
    assert set(parsed) == {"city", "facts"}
    assert len(parsed["facts"]) == 3
    assert all(set(fact) == {"topic", "detail"} for fact in parsed["facts"])


def _divergence(masked_ids: list[int], host_tokens) -> tuple[int, float] | None:
    """Where the masked output first leaves the logits-path output, and by how much.

    Parameters
    ----------
    masked_ids
        The masked request's generated token ids (``return_token_ids``).
    host_tokens
        The logits-path response's ``logprobs.content``: one entry per
        generated token, its token and its ``top_logprobs`` candidates as
        ``token_id:N`` strings (``return_tokens_as_token_ids``).

    Returns
    -------
    tuple[int, float] or None
        ``None`` when both outputs have the same ids. Otherwise the first
        position whose ids differ and the logits path's raw logprob there
        minus the raw logprob of the masked output's token, taken from the
        same position's candidates. The gap is infinite when the masked token
        is not a candidate, or when one output is a prefix of the other: no
        near-tie can be established.
    """
    host_ids = [int(entry.token.removeprefix("token_id:")) for entry in host_tokens]
    for position, (token, entry) in enumerate(zip(masked_ids, host_tokens)):
        if token == host_ids[position]:
            continue
        candidates = {
            int(alt.token.removeprefix("token_id:")): alt.logprob
            for alt in entry.top_logprobs
        }
        if token not in candidates:
            return position, math.inf
        return position, entry.logprob - candidates[token]
    if len(masked_ids) == len(host_ids):
        return None
    return min(len(masked_ids), len(host_ids)), math.inf


def test_a_greedy_json_request_gives_its_logits_path_output(
    tt_server, tt_model_name, server_speculates
):
    if not server_speculates:
        pytest.skip("the token mask serves speculative verifies only")
    client = tt_server.get_client()
    masked = _json_request(
        client, tt_model_name, {"return_token_ids": True}, temperature=0
    )
    host = _json_request(
        client,
        tt_model_name,
        {"return_tokens_as_token_ids": True},
        temperature=0,
        logprobs=True,
        top_logprobs=20,
    )
    text, reference = masked.choices[0].message.content, host.choices[0].message.content
    _assert_schema(text)
    _assert_schema(reference)
    divergence = _divergence(
        masked.choices[0].token_ids, host.choices[0].logprobs.content
    )
    if divergence is None:
        return
    position, gap = divergence
    assert abs(gap) < NEAR_TIE_NATS, (
        f"greedy JSON output differs from the logits path at token {position}, "
        f"where the two tokens' raw logprobs differ by {gap:.3f} nats:\n"
        f"masked: {text!r}\nlogits: {reference!r}"
    )


def _entry(token: int, logprob: float, *candidates: tuple[int, float]):
    """A ``logprobs.content`` entry as ``return_tokens_as_token_ids`` gives it."""
    return SimpleNamespace(
        token=f"token_id:{token}",
        logprob=logprob,
        top_logprobs=[
            SimpleNamespace(token=f"token_id:{alt}", logprob=value)
            for alt, value in candidates
        ],
    )


@pytest.mark.parametrize(
    "masked_ids, divergence",
    [
        pytest.param([7, 1, 9], None, id="same"),
        pytest.param([7, 2, 9], (1, 0.25), id="runner-up"),
        pytest.param([7, 3, 9], (1, math.inf), id="not-a-candidate"),
        pytest.param([7, 1], (2, math.inf), id="prefix"),
    ],
)
def test_only_a_logits_path_candidate_can_be_a_near_tie(masked_ids, divergence):
    """A control of ``_divergence``, which needs no server: the logits path's
    two leading candidates at token 1 are close, so its runner-up is a
    near-tie, but a token that is not a candidate has no gap to tolerate."""
    host = [
        _entry(7, -0.125, (7, -0.125)),
        _entry(1, -0.25, (1, -0.25), (2, -0.5)),
        _entry(9, -1.0, (9, -1.0)),
    ]
    assert _divergence(masked_ids, host) == divergence


def test_sampled_json_requests_stay_valid(tt_server, tt_model_name, server_speculates):
    if not server_speculates:
        pytest.skip("the token mask serves speculative verifies only")
    client = tt_server.get_client()
    for seed in range(3):
        # top_k within the device sampler's bound, so the step samples on the
        # device and verifies under the token mask.
        response = _json_request(
            client, tt_model_name, {"top_k": 20}, temperature=0.8, top_p=0.95, seed=seed
        )
        _assert_schema(response.choices[0].message.content)
