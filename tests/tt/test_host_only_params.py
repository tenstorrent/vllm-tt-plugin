# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""
Tests for sampling parameters that may require host sampling.
"""

import asyncio
import string

import httpx
import openai
import pytest

from tests.tt.utils import RequestConfig, run_concurrent_batch


def _assert_refused(tt_server, tt_model_name, config):
    """vLLM's ``SamplingParams`` validation refuses min_p and logit_bias when
    ``speculative_config`` is set, so a speculating server must answer 400
    rather than serve the request without them."""
    with pytest.raises(openai.BadRequestError) as refused:
        run_concurrent_batch(tt_server, tt_model_name, [config])
    assert refused.value.status_code == 400


def test_min_p_mixed_top_k(
    tt_server_url: str, tt_model_name: str, server_speculates: bool
) -> None:
    """Submit different sampling controls concurrently and check CPU fallback."""
    if server_speculates:
        pytest.skip("vLLM rejects min_p with speculative decoding")

    async def exercise() -> None:
        """Check token IDs without asking for logprobs, which can change routing."""
        async with httpx.AsyncClient(base_url=tt_server_url, timeout=120) as client:

            async def generate(
                top_k: int, min_p: float = 0.0, allowed: list[int] | None = None
            ) -> None:
                """Verify each completion, including the host-only allowlist."""
                response = await client.post(
                    "/v1/completions",
                    json={
                        "model": tt_model_name,
                        "prompt": f"Count to {top_k + 10} starting at one: ",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": top_k,
                        "min_p": min_p,
                        "max_tokens": 12,
                        "ignore_eos": True,
                        "return_token_ids": True,
                        **({"allowed_token_ids": allowed} if allowed else {}),
                    },
                )
                response.raise_for_status()
                choice = response.json()["choices"][0]
                ids = choice["token_ids"]
                assert choice["finish_reason"] == "length"
                assert len(ids) == 12
                assert all(isinstance(token, int) and token >= 0 for token in ids)
                if allowed:
                    assert set(ids) <= set(allowed)

            await asyncio.gather(generate(32), generate(100, 0.05), generate(0))
            await generate(100, 0.05, allowed=[1111, 1112])
            await generate(32)

    asyncio.run(exercise())


class TestHostOnlyParameters:
    def test_min_p(self, tt_server, tt_model_name, max_batch_size, server_speculates):
        """Test min_p parameter (smoke test - verifies it doesn't error)."""
        if server_speculates:
            _assert_refused(
                tt_server,
                tt_model_name,
                RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.1),
            )
            return
        configs = [
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.1),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.2),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.3),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.4),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.5),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.6),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.7),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.8),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=0.9),
            RequestConfig(prompt="Random: ", max_tokens=10, min_p=1.0),
        ]
        results = run_concurrent_batch(tt_server, tt_model_name, configs)
        assert len(results) == len(configs)
        # min_p affects sampling distribution - just verify we get output
        assert results[0] is not None and len(results[0]) > 0, (
            "should produce non-empty output"
        )

    def test_bad_words(
        self, tt_server, tt_model_name, max_batch_size, reasoning_token_budget
    ):
        """Test bad_words parameter prevents specified words from appearing."""
        bad_words = ["hello", "Hello", "hi", "Hi", "hey", "Hey"]
        configs = [
            # Run multiple times with high temperature to increase coverage
            RequestConfig(
                prompt="Say hello to me",
                max_tokens=100 + reasoning_token_budget,
                bad_words=bad_words,
                temperature=1.0,
                seed=i,
            )
            for i in range(5)
        ]
        # bad_words is only available in chat completions API
        results = run_concurrent_batch(tt_server, tt_model_name, configs, use_chat=True)
        assert len(results) == len(configs)

        for i, text in enumerate(results):
            assert text is not None, f"Response {i} content is None"
            # Strip punctuation except '>' to avoid false positives from
            # BPE-merged tokens like ">Hello" (a single token distinct from "Hello")
            punct = string.punctuation.replace(">", "")
            words = [word.strip(punct) for word in text.split()]

            # Check if any bad word appears as a whole word (case-insensitive)
            for bad_word in bad_words:
                assert bad_word not in words, (
                    f"bad_word '{bad_word}' found as whole word"
                    f"in response {i}: {text!r}"
                )

    def test_logit_bias(
        self, tt_server, tt_model_name, max_batch_size, server_speculates
    ):
        """Test logit_bias parameter (smoke test)."""
        if server_speculates:
            _assert_refused(
                tt_server,
                tt_model_name,
                RequestConfig(
                    prompt="Logit bias: ", max_tokens=10, logit_bias={1: 0.1}
                ),
            )
            return
        configs = [
            RequestConfig(prompt="Logit bias: ", max_tokens=10, logit_bias={1: 0.1}),
            RequestConfig(prompt="Logit bias: ", max_tokens=10, logit_bias={4: 0.2}),
            RequestConfig(prompt="Logit bias: ", max_tokens=10, logit_bias={2: 0.3}),
            RequestConfig(prompt="Logit bias: ", max_tokens=10, logit_bias={16: 0.4}),
            RequestConfig(prompt="Logit bias: ", max_tokens=10, logit_bias={7: 0.5}),
        ]
        results = run_concurrent_batch(tt_server, tt_model_name, configs)
        assert len(results) == len(configs)
        assert results[0] is not None, "should produce output with logit_bias"

    def test_allowed_token_ids(self, tt_server, tt_model_name, max_batch_size):
        """Test allowed_token_ids parameter (smoke test)."""
        configs = [
            RequestConfig(
                prompt="Allowed: ", max_tokens=10, allowed_token_ids=[1, 2, 3]
            ),
            RequestConfig(
                prompt="Allowed: ", max_tokens=10, allowed_token_ids=[4, 5, 6]
            ),
            RequestConfig(
                prompt="Allowed: ", max_tokens=10, allowed_token_ids=[7, 8, 9]
            ),
            RequestConfig(
                prompt="Allowed: ", max_tokens=10, allowed_token_ids=[10, 11, 12]
            ),
            RequestConfig(
                prompt="Allowed: ", max_tokens=10, allowed_token_ids=[13, 14, 15]
            ),
        ]
        results = run_concurrent_batch(tt_server, tt_model_name, configs)
        assert len(results) == len(configs)
        # With only 3 allowed tokens, output should be limited
        for i, result in enumerate(results):
            assert result is not None, f"should produce output for request {i}"
            assert len(result) > 0, f"should produce non-empty output for request {i}"

    def test_min_tokens(self, tt_server, tt_model_name, max_batch_size):
        """Test min_tokens parameter ensures minimum output length."""
        min_tokens = 5
        configs = [
            # Use a prompt that might naturally produce short output
            RequestConfig(prompt="Say OK.", max_tokens=100, min_tokens=min_tokens),
        ]
        results = run_concurrent_batch(
            tt_server, tt_model_name, configs, return_full_response=True
        )
        assert len(results) == len(configs)

        response = results[0]
        # Check usage stats for token count
        assert response.usage is not None, "usage stats should be returned"
        assert response.usage.completion_tokens >= min_tokens, (
            f"should produce at least {min_tokens} tokens, "
            f"got {response.usage.completion_tokens}"
        )
