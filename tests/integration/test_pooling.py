# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Check native pooling execution and admission through the TT runner.

Real upstream token poolers consume deterministic adapter outputs. Model setup
runs inside tests, with the root host fixture restoring global vLLM state.
"""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from vllm.config import PoolerConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.pooler.activations import PoolerClassify
from vllm.model_executor.layers.pooler.tokwise.heads import TokenClassifierPoolerHead
from vllm.model_executor.layers.pooler.tokwise.methods import get_tok_pooling_method
from vllm.model_executor.layers.pooler.tokwise.poolers import TokenPooler
from vllm.pooling_params import PoolingParams
from vllm.v1.outputs import ModelRunnerOutput

from vllm_tt_plugin.exceptions import VTTRuntimeError, VTTValueError
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.pooling import supported_pooling_tasks

LOGITS = (1.0, 2.0, 3.0)
"""Distinct class scores distinguish activated probabilities from raw output."""


class _PrefillCall(NamedTuple):
    """Record submitted inputs with named fields for request-isolation checks."""

    tokens: torch.Tensor
    prompt_lens: list[int]
    kwargs: dict[str, object]


class _TokenClassifier:
    """Return fixed per-token logits for a real upstream classification pooler."""

    is_pooling_model = True

    def __init__(self, pooling_type: str = "ALL") -> None:
        """Build the selected token pooler within a scoped vLLM configuration."""
        with set_current_vllm_config(VllmConfig()):
            self.pooler = TokenPooler(
                pooling=get_tok_pooling_method(pooling_type),
                head=TokenClassifierPoolerHead(
                    head_dtype=torch.float32, activation=PoolerClassify()
                ),
            )
        self.calls: list[_PrefillCall] = []

    def prefill_forward(
        self,
        tokens: torch.Tensor,
        prompt_lens: list[int],
        **kwargs: object,
    ) -> list[torch.Tensor]:
        """Record the request inputs and return one logit row per prompt token."""
        self.calls.append(_PrefillCall(tokens, prompt_lens, kwargs))
        return [torch.tensor([LOGITS] * prompt_lens[0])]


class _PositionClassifier(_TokenClassifier):
    """Row j of its logits is [prompt[j], j, 0], so pooled rows show their source."""

    def prefill_forward(
        self,
        tokens: torch.Tensor,
        prompt_lens: list[int],
        **kwargs: object,
    ) -> list[torch.Tensor]:
        """Encode each token ID and position in its output row."""
        (prompt,) = tokens.tolist()
        return [torch.tensor([[t, j, 0.0] for j, t in enumerate(prompt)])]


def _params(
    pooler_config: PoolerConfig | None = None,
    *,
    use_activation: bool | None = None,
) -> PoolingParams:
    """Validate token-classification parameters as the frontend does."""
    params = PoolingParams(task="token_classify", use_activation=use_activation)
    params.verify(SimpleNamespace(pooler_config=pooler_config))
    return params


def _new_req(
    req_id: str,
    prompt: list[int],
    mel: torch.Tensor | None = None,
    params: PoolingParams | None = None,
) -> SimpleNamespace:
    """Build a new pooling request with optional audio features."""
    features = []
    if mel is not None:
        features = [
            SimpleNamespace(data={"input_audio_features": SimpleNamespace(data=mel)})
        ]
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=features,
        sampling_params=None,
        pooling_params=params or _params(),
        num_computed_tokens=0,
    )


def _step(
    new_reqs: list[SimpleNamespace],
    scheduled: dict[str, int] | None = None,
    cached: Sequence[str] = (),
) -> SimpleNamespace:
    """Schedule complete prompts unless the test supplies different work."""
    return SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=SimpleNamespace(req_ids=list(cached)),
        num_scheduled_tokens=(
            scheduled or {r.req_id: len(r.prompt_token_ids) for r in new_reqs}
        ),
    )


def _execute(
    model: _TokenClassifier,
    scheduler_output: SimpleNamespace,
) -> ModelRunnerOutput:
    """Submit pooling work through the runner's real execution entry point."""
    runner = SimpleNamespace(runs_pooling=True, model=model)
    return TTModelRunner.execute_model(runner, scheduler_output)


@pytest.fixture
def classifier() -> _TokenClassifier:
    """Build a native adapter after the host state-isolation fixture starts."""
    return _TokenClassifier()


class TestNativePoolingExecution:
    """Check output semantics and request isolation with real upstream poolers."""

    @pytest.mark.parametrize(
        "use_activation", [None, True, False], ids=["default", "activated", "raw"]
    )
    def test_requested_activation(
        self,
        classifier: _TokenClassifier,
        use_activation: bool | None,
    ) -> None:
        """The runner preserves default, enabled, and disabled activation."""
        params = _params(use_activation=use_activation)
        out = _execute(classifier, _step([_new_req("a", [7, 8], params=params)]))

        logits = torch.tensor(LOGITS)
        expected = logits if use_activation is False else logits.softmax(dim=-1)
        (pooled,) = out.pooler_output
        assert pooled.shape == (2, 3)
        torch.testing.assert_close(pooled, expected.expand(2, 3))

    def test_each_request_receives_its_own_audio(
        self,
        classifier: _TokenClassifier,
    ) -> None:
        """Mixed-length prompts retain their row order and per-request audio."""
        mel = torch.ones(128, 40)
        out = _execute(
            classifier, _step([_new_req("a", [7, 8, 9], mel), _new_req("b", [5, 6])])
        )

        assert out.req_ids == ["a", "b"]
        assert out.req_id_to_index == {"a": 0, "b": 1}

        assert [row.shape for row in out.pooler_output] == [(3, 3), (2, 3)]

        first, second = classifier.calls
        assert first.tokens.tolist() == [[7, 8, 9]]
        assert first.prompt_lens == [3]
        assert first.kwargs["input_audio_features"][0][0] is mel
        assert second.tokens.tolist() == [[5, 6]]
        assert second.prompt_lens == [2]
        assert second.kwargs == {}

    def test_step_selection_preserves_request_order(self) -> None:
        """STEP pooling selects each tag's token and position from its own prompt."""
        config = PoolerConfig(tok_pooling_type="STEP", step_tag_id=8)
        requests = [
            _new_req("a", [7, 8, 9, 8], params=_params(config, use_activation=False)),
            _new_req("b", [8, 5], params=_params(config, use_activation=False)),
        ]
        out = _execute(_PositionClassifier("STEP"), _step(requests))

        assert out.req_ids == ["a", "b"]

        first, second = out.pooler_output
        torch.testing.assert_close(
            first, torch.tensor([[8.0, 1.0, 0.0], [8.0, 3.0, 0.0]])
        )
        torch.testing.assert_close(second, torch.tensor([[8.0, 0.0, 0.0]]))

    def test_tasks_come_from_the_pooler(self, classifier: _TokenClassifier) -> None:
        """Task discovery reflects the attached pooler and handles its absence."""
        assert supported_pooling_tasks(classifier) == ["token_classify"]
        assert supported_pooling_tasks(SimpleNamespace()) == []


class TestPoolingAdmission:
    """Check that invalid scheduled work propagates shared plugin exceptions."""

    def test_unsupported_task(self, classifier: _TokenClassifier) -> None:
        """The runner propagates value errors for tasks the pooler cannot serve."""
        request = _new_req("a", [1, 2], params=PoolingParams(task="embed"))
        with pytest.raises(VTTValueError):
            _execute(classifier, _step([request]))

    def test_partial_prompt(self, classifier: _TokenClassifier) -> None:
        """The runner propagates runtime errors for incomplete prompt scheduling."""
        with pytest.raises(VTTRuntimeError):
            _execute(classifier, _step([_new_req("a", [1, 2, 3])], scheduled={"a": 2}))

    def test_continuing_request(self, classifier: _TokenClassifier) -> None:
        """The runner propagates runtime errors for continuing pooling work."""
        with pytest.raises(VTTRuntimeError):
            _execute(classifier, _step([], cached=["a"]))
