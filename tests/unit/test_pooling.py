# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Pooling failures expose shared plugin categories and useful diagnostics."""

from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch

from vllm_tt_plugin.exceptions import VTTRuntimeError, VTTValueError
from vllm_tt_plugin.pooling import execute_pooling_step


class _PoolingStep(NamedTuple):
    """Keep the isolated adapter and scheduled requests in named fixture fields."""

    model: SimpleNamespace
    scheduler_output: SimpleNamespace


@pytest.fixture
def pooling_step() -> _PoolingStep:
    """Provide a complete request and adapter doubles for boundary validation."""
    request = SimpleNamespace(
        req_id="doc",
        prompt_token_ids=[10, 20, 30],
        num_computed_tokens=0,
        pooling_params=SimpleNamespace(task="embed"),
        mm_features=[],
        block_ids=([7],),
    )
    step = SimpleNamespace(
        scheduled_new_reqs=[request],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"doc": 3},
    )
    model = SimpleNamespace(
        pooler=Mock(), prefill_forward=Mock(return_value=torch.zeros(1, 4))
    )
    model.pooler.get_supported_tasks.return_value = {"embed"}
    return _PoolingStep(model=model, scheduler_output=step)


def test_continuing_requests_raise_plugin_runtime_error(
    pooling_step: _PoolingStep,
) -> None:
    """Continuing requests fail before model execution."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    step.scheduled_cached_reqs.req_ids = ["cached-doc"]

    with pytest.raises(VTTRuntimeError):
        execute_pooling_step(model, step)
    model.prefill_forward.assert_not_called()


@pytest.mark.parametrize("task", [None, "classify"], ids=["missing", "unsupported"])
def test_invalid_pooling_task_raises_plugin_value_error(
    pooling_step: _PoolingStep, task: str | None
) -> None:
    """Missing and unsupported tasks fail before model execution."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    step.scheduled_new_reqs[0].pooling_params = (
        SimpleNamespace(task=task) if task is not None else None
    )

    with pytest.raises(VTTValueError):
        execute_pooling_step(model, step)
    model.prefill_forward.assert_not_called()


@pytest.mark.parametrize(
    "scheduled,computed", [(2, 0), (3, 1)], ids=["chunked", "resumed"]
)
def test_partial_prompts_raise_plugin_runtime_error(
    pooling_step: _PoolingStep,
    scheduled: int,
    computed: int,
) -> None:
    """Chunked and resumed work fails before model execution."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    step.scheduled_new_reqs[0].num_computed_tokens = computed
    step.num_scheduled_tokens["doc"] = scheduled

    with pytest.raises(VTTRuntimeError):
        execute_pooling_step(model, step)
    model.prefill_forward.assert_not_called()


@pytest.mark.parametrize("blocks", [(), ([7], [8])], ids=["none", "multiple"])
def test_conversion_requires_one_kv_group(
    pooling_step: _PoolingStep,
    blocks: tuple[list[int], ...],
) -> None:
    """Unsupported KV layouts fail before model execution."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    step.scheduled_new_reqs[0].block_ids = blocks

    with pytest.raises(VTTValueError):
        execute_pooling_step(model, step, last_token_only=True, max_num_blocks=2)
    model.prefill_forward.assert_not_called()


def test_page_table_overflow_raises_plugin_runtime_error(
    pooling_step: _PoolingStep,
) -> None:
    """An allocation wider than the prepared page table reports both sizes."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    step.scheduled_new_reqs[0].block_ids = ([7, 8, 9],)

    with pytest.raises(VTTRuntimeError) as error:
        execute_pooling_step(model, step, last_token_only=True, max_num_blocks=2)
    message = str(error.value)
    assert "Request 'doc'" in message
    assert "3 KV blocks" in message
    assert "page-table width 2" in message
    model.prefill_forward.assert_not_called()


@pytest.mark.parametrize(
    "state",
    [
        None,
        [],
        torch.tensor(1.0),
        torch.zeros(4),
        torch.zeros(2, 4),
        torch.zeros(1, 1, 4),
        torch.zeros(0, 4),
    ],
    ids=["none", "list", "scalar", "vector", "multiple-rows", "rank-three", "empty"],
)
def test_broken_hidden_states_raise_plugin_runtime_error(
    pooling_step: _PoolingStep, state: object
) -> None:
    """Malformed prefill output raises a shared plugin runtime error."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    model.prefill_forward.return_value = state

    with pytest.raises(VTTRuntimeError):
        execute_pooling_step(model, step, last_token_only=True, max_num_blocks=2)


def test_adapter_errors_propagate_unchanged(
    pooling_step: _PoolingStep,
) -> None:
    """The pooling boundary categorizes its own failures without wrapping others."""
    model, step = pooling_step.model, pooling_step.scheduler_output
    original = ValueError("adapter failure")
    model.prefill_forward.side_effect = original

    with pytest.raises(ValueError) as error:
        execute_pooling_step(model, step, last_token_only=True, max_num_blocks=2)
    assert error.value is original
