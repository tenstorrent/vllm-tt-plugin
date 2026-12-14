# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Host-only tests for ``TTModelRunner`` (non-lane path)."""

from collections import deque
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import input_batch as input_batch_module
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.host_sampler import create_host_sampler
from vllm_tt_plugin.input_batch import InputBatch, TTLaneInputBatch
from vllm_tt_plugin.lane_scheduler import TTStepPlan
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.request_state import CachedRequestState
from vllm_tt_plugin.sample.bad_words import apply_bad_words
from vllm_tt_plugin.worker import TTWorker

# region Constants
VOCAB_SIZE = 64
BLOCK_SIZE = 16
MAX_MODEL_LEN = 32
MAX_NUM_SEQS = MAX_NUM_REQS = 4
DP_SIZE = 1
SAMPLED_TOKEN_ID = 42
# endregion Constants

# region Test helpers


def _batch_with_one_request(
    prompt_len: int,
    output_len: int,
    num_computed_tokens: int,
    sampling_params: SamplingParams | None = None,
) -> tuple[InputBatch, CachedRequestState]:
    """Creates a batch with a single request, for testing purposes."""
    batch = InputBatch(
        max_num_reqs=MAX_NUM_REQS,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=VOCAB_SIZE,
        block_sizes=[BLOCK_SIZE],
    )
    request = CachedRequestState(
        req_id="r",
        prompt_token_ids=list(range(prompt_len)),
        mm_features=None,
        sampling_params=(
            sampling_params
            if sampling_params is not None
            else SamplingParams(temperature=0.0)
        ),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=num_computed_tokens,
        output_token_ids=list(range(prompt_len, prompt_len + output_len)),
    )
    batch.add_request(request)
    return batch, request


def _fake_runner(batch: InputBatch, request: CachedRequestState) -> SimpleNamespace:
    """Creates a fake runner with the given batch and request, for testing purposes."""
    runner = SimpleNamespace(
        input_batch=batch,
        requests={"r": request},
        _num_speculative_tokens=0,
        _output_tokens_per_step=1,
        _is_adaptive_block_output=False,
        tt_per_lane_max_num_seqs=MAX_NUM_SEQS,
        tt_data_parallel_size=DP_SIZE,
        max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK_SIZE,
        supports_stage_inputs=False,
        supports_prefill_next_token_ids=False,
        model_config=SimpleNamespace(is_multimodal_model=False),
        check_perform_device_sampling=lambda **_: False,
        _block_tables_per_layer=lambda _: None,
        _alloc_prefill_state_slots=lambda row_req_ids: list(range(len(row_req_ids))),
        _decode_state_slot_remap=lambda row_req_ids: None,
        _sampling_params_for_padded_decode=lambda params, req_indices, n: params,
        _decode_layout_changed_since_last_decode=False,
        _build_host_generators=TTModelRunner._build_host_generators,
        _mamba_groups=None,
    )
    # The output-commit methods resolve the step's committed width through
    # _tt_committed_width (reads _is_adaptive_block_output + _output_tokens_per_step).
    runner._tt_committed_width = lambda toks: TTModelRunner._tt_committed_width(
        runner, toks
    )
    # The builder asks the speculative row helpers on every step; on a launch
    # that does not speculate they return the rows unchanged.
    for name in (
        "_spec_decode_rows",
        "_decode_device_sampled",
        "_reset_spec_state_for_prefill",
        "_spec_grammar_rows_per_request",
    ):
        setattr(runner, name, getattr(TTModelRunner, name).__get__(runner))
    return runner


def _async_decode_runner(
    batch: InputBatch, request: CachedRequestState
) -> TTModelRunner:
    """Build a runner that schedules asynchronously and samples decode on device.

    The input batch comes from ``_fake_runner``; sampling decisions are the
    production ones. The caller sets ``supports_device_grammar``,
    ``trace_mode`` and the model.
    """
    runner = TTModelRunner.__new__(TTModelRunner)
    runner.__dict__.update(vars(_fake_runner(batch, request)))
    del runner.check_perform_device_sampling
    del runner._decode_device_sampled
    del runner._sampling_params_for_padded_decode
    runner.model_config.logits_processors = []
    runner.model_config.max_model_len = MAX_MODEL_LEN
    runner.encoder_cache = {}
    runner.kv_caches = object()
    runner.request_specific_rope = False
    runner.supports_stage_outputs = False
    runner.supports_topk_logprobs = False
    runner.sample_on_device_mode = "decode_only"
    runner.seeded_sampling_policy = "auto"
    runner.num_devices = 1
    runner.vocab_size = VOCAB_SIZE
    runner.bitmask_size = VOCAB_SIZE // 32
    runner.async_decode_scheduling = True
    runner.scheduler_config = SimpleNamespace(async_scheduling=True)
    runner._steady_decode_lock = Lock()
    runner._pending_samples = deque()
    runner._pending_async_steps = deque()
    runner._pending_async_overlap_ok = deque()
    runner._completed_decode_steps = deque()
    runner._pending_state_slot_settle = None
    runner._pending_decode_state_slot_remap = None
    runner._pending_state_slot_moves = None
    return runner


def test_hybrid_kv_cache_uses_v029_tensor_layers():
    spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=1024,
                layers=["model.layers.0.self_attn", "model.layers.1.self_attn"],
                layer_stride=512,
                block_stride=256,
            ),
            KVCacheTensor(
                size=1024,
                layers=["model.layers.2.self_attn"],
                layer_stride=512,
                block_stride=256,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.self_attn", "model.layers.1.self_attn"], spec
            ),
            KVCacheGroupSpec(["model.layers.2.self_attn"], spec),
        ],
    )
    runner = SimpleNamespace(
        num_devices=1,
        tt_data_parallel_size=1,
    )
    runner._kv_cache_shape = lambda spec, num_blocks: TTModelRunner._kv_cache_shape(
        runner, spec, num_blocks
    )

    per_layer = TTModelRunner._build_per_layer_specs(runner, config, 3)

    # Groups alias from byte 0: the i-th layer of each group shares buffer i.
    assert [entry[2] for entry in per_layer] == [0, 1, 0]


def test_kv_cache_layout_resolves_to_lbnhc_for_mixed_specs():
    specs = [
        FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=num_kv_heads,
            head_size=8,
            dtype=torch.float32,
        )
        for num_kv_heads in (1, 4)
    ]
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_layout=None, enable_extensible_kv_cache=False
        ),
        kv_transfer_config=None,
    )
    supported = TTWorker.get_supported_kv_cache_layouts(TTWorker.__new__(TTWorker))

    layout = resolve_kv_cache_layout(vllm_config, [supported], specs)

    assert supported == ["LBNHC"]
    assert layout.name == "LBNHC"


def _prepare(runner, *rows):
    """Run _prepare_model_inputs for cached rows of
    (req_id, num_scheduled, num_computed, num_output)."""
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens = {r: s for r, s, _, _ in rows}
    out.total_num_scheduled_tokens = sum(s for _, s, _, _ in rows)
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=[r for r, *_ in rows],
        new_token_ids=[[] for _ in rows],
        new_block_ids=[None for _ in rows],
        num_computed_tokens=[c for _, _, c, _ in rows],
        num_output_tokens=[o for *_, o in rows],
    )
    return TTModelRunner._prepare_model_inputs(runner, out)


# endregion Test helpers

# region Prefill classification


@pytest.mark.parametrize(
    "num_computed_tokens, intermediate_prefill_mask",
    [(0, True), (2, True), (5, True), (6, False)],
)
def test_cached_chunked_prefill_classification(
    num_computed_tokens: int,
    intermediate_prefill_mask: bool,
):
    """Classify a cached chunked-prefill continuation and its boundary."""
    batch, request = _batch_with_one_request(
        prompt_len=8,
        output_len=0,
        num_computed_tokens=num_computed_tokens,
    )
    runner = _fake_runner(batch, request)
    num_scheduled_tokens = 2

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"r": num_scheduled_tokens}
    scheduler_output.total_num_scheduled_tokens = num_scheduled_tokens
    scheduler_output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[num_computed_tokens],
        num_output_tokens=[0],
    )
    model_input = TTModelRunner._prepare_model_inputs(runner, scheduler_output)

    assert model_input is not None
    assert model_input.prompt_lens.tolist() == [
        num_computed_tokens + num_scheduled_tokens
    ]
    assert model_input.intermediate_prefill_mask.tolist() == [intermediate_prefill_mask]


@pytest.mark.parametrize(
    "rows, next_token_ids",
    [
        ([(8, 0, 0, 2)], [2]),
        ([(8, 0, 4, 2)], [6]),
        ([(8, 0, 6, 2)], [-1]),
        # Resumed replay of a 4-token prompt and 6 outputs: the chunk ending at
        # 6 hands the output token there.
        ([(4, 6, 4, 2)], [6]),
        # An intermediate row next to a final one, front-packed in one step.
        ([(8, 0, 4, 2), (3, 0, 0, 3)], [6, -1]),
    ],
)
@pytest.mark.parametrize("declared", [True, False])
def test_prefill_next_token_ids_for_a_declaring_model(
    rows: list[tuple[int, int, int, int]], next_token_ids: list[int], declared: bool
):
    """``prefill_next_token_ids``: an intermediate row carries its next token.

    Each row is ``(prompt_len, output_len, num_computed, num_scheduled)`` of
    one request, whose token at position p is p, so a chunk ending at e short
    of the request's length hands the model e (the next chunk's first token);
    a chunk that ends the scheduled sequence hands -1. ``tokens`` stops at the
    step's largest chunk end. Without the declaration nothing is built.
    """
    (prompt_len, output_len, num_computed, num_scheduled), *others = rows
    batch, request = _batch_with_one_request(
        prompt_len=prompt_len,
        output_len=output_len,
        num_computed_tokens=num_computed,
    )
    runner = _fake_runner(batch, request)
    runner.supports_prefill_next_token_ids = declared
    scheduled = [("r", num_scheduled, num_computed, output_len)]
    for i, (prompt_len, output_len, num_computed, num_scheduled) in enumerate(
        others, start=1
    ):
        _, other = _batch_with_one_request(
            prompt_len=prompt_len,
            output_len=output_len,
            num_computed_tokens=num_computed,
        )
        other.req_id = f"r{i}"
        batch.add_request(other)
        runner.requests[other.req_id] = other
        scheduled.append((other.req_id, num_scheduled, num_computed, output_len))

    model_input = _prepare(runner, *scheduled)

    ends = [
        num_computed + num_scheduled for _, num_scheduled, num_computed, _ in scheduled
    ]
    assert model_input.prompt_lens.tolist() == ends
    assert model_input.input_tokens[0].tolist() == list(range(max(ends)))
    if declared:
        assert model_input.prefill_next_token_ids.dtype == torch.int64
        assert model_input.prefill_next_token_ids.tolist() == next_token_ids
    else:
        assert model_input.prefill_next_token_ids is None


def test_resumed_replay_past_prompt_length_remains_prefill():
    """Resumed replay past the prompt length remains prefill."""
    # 4-token prompt, 6 previously generated tokens (num_tokens=10). Resumed
    # from preemption and already replayed its first chunk up to position 5,
    # which is past the prompt but short of num_tokens: still mid-replay.
    num_computed_tokens = 5
    batch, request = _batch_with_one_request(
        prompt_len=4,
        output_len=6,
        num_computed_tokens=num_computed_tokens,
    )
    runner = _fake_runner(batch, request)
    num_scheduled_tokens = 3

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"r": num_scheduled_tokens}
    scheduler_output.total_num_scheduled_tokens = num_scheduled_tokens

    scheduler_output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[num_computed_tokens],
        num_output_tokens=[6],
    )

    model_input = TTModelRunner._prepare_model_inputs(runner, scheduler_output)

    assert model_input is not None
    # A decode step would set `prompt_lens=None` and sample a token.
    # This step must still be a prefill chunk (position 5..8 of a 10-token replay).
    assert model_input.prompt_lens is not None
    assert model_input.prompt_lens.tolist() == [
        num_computed_tokens + num_scheduled_tokens
    ]
    assert model_input.intermediate_prefill_mask.tolist() == [True]


# endregion Prefill classification


class _RecordingLogger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg: str, *args) -> None:
        self.lines.append(msg % args)


@pytest.fixture
def chunk_log(monkeypatch) -> list[str]:
    """Lines the runner logs while building inputs."""
    recorder = _RecordingLogger()
    monkeypatch.setattr(input_batch_module, "logger", recorder)
    return recorder.lines


@pytest.mark.parametrize(
    "num_computed_tokens, num_scheduled_tokens, expected",
    [
        (0, 2, ["Prefill chunk for request r: tokens [0, 2) of 8."]),
        (2, 4, ["Prefill chunk for request r: tokens [2, 6) of 8."]),
        (6, 2, ["Prefill chunk for request r: tokens [6, 8) of 8, final."]),
        (0, 8, []),
    ],
)
def test_each_chunk_of_a_split_prompt_is_logged(
    chunk_log, num_computed_tokens, num_scheduled_tokens, expected
):
    """Every chunk of a split prompt leaves one line; an unsplit prompt none.

    An intermediate chunk emits no token, so this line is the only per-request
    evidence outside the process that the prompt was split.
    """
    batch, request = _batch_with_one_request(8, 0, num_computed_tokens)

    _prepare(
        _fake_runner(batch, request),
        ("r", num_scheduled_tokens, num_computed_tokens, 0),
    )

    assert chunk_log == expected


@pytest.mark.parametrize(
    "num_computed_tokens, num_scheduled_tokens, expected",
    [
        (0, 16, ["Prefill chunk for request r: tokens [0, 16) of 20."]),
        (16, 4, ["Prefill chunk for request r: tokens [16, 20) of 20, final."]),
    ],
)
def test_each_chunk_of_a_replay_past_the_prompt_is_logged(
    chunk_log, num_computed_tokens, num_scheduled_tokens, expected
):
    """After preemption vLLM replays the 8 prompt tokens and the 12 generated
    ones to rebuild the KV cache. The final replay chunk starts past the prompt
    but is still prefill work, so it is logged like a prompt's final chunk."""
    batch, request = _batch_with_one_request(8, 12, num_computed_tokens)

    _prepare(
        _fake_runner(batch, request),
        ("r", num_scheduled_tokens, num_computed_tokens, 12),
    )

    assert chunk_log == expected


def test_decode_row_beside_a_chunk_is_not_logged(chunk_log):
    batch, chunking = _batch_with_one_request(8, 0, num_computed_tokens=2)
    batch.add_request(
        CachedRequestState(
            req_id="r2",
            prompt_token_ids=list(range(8)),
            mm_features=None,
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            block_ids=([1],),
            num_computed_tokens=8,
            output_token_ids=[100],
        )
    )

    _prepare(_fake_runner(batch, chunking), ("r", 2, 2, 0), ("r2", 1, 8, 1))

    assert chunk_log == ["Prefill chunk for request r: tokens [2, 4) of 8."]


def test_prefix_cache_hit_on_a_new_request_is_not_a_chunk(chunk_log):
    """A new request that starts at a cached offset and finishes its prompt
    in one step was not split."""
    batch, _ = _batch_with_one_request(8, 0, num_computed_tokens=4)
    no_running = CachedRequestData.make_empty()

    input_batch_module.log_prefill_chunks(
        batch,
        [0],
        np.array([4]),
        np.array([8]),
        torch.tensor([False]),
        no_running,
        output_tokens_per_step=1,
    )

    assert chunk_log == []


# region Decode input construction


@pytest.mark.parametrize("output_len", [0, 1, 2, 5])
def test_completed_cached_request_builds_decode_input(output_len: int):
    """Classify a cached request that has computed everything but its last token."""
    prompt_len = 8
    num_tokens = prompt_len + output_len
    num_computed_tokens = max(prompt_len, num_tokens - 1)
    batch, request = _batch_with_one_request(
        prompt_len=prompt_len,
        output_len=output_len,
        num_computed_tokens=num_computed_tokens,
    )
    runner = _fake_runner(batch, request)
    num_scheduled_tokens = 1

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"r": num_scheduled_tokens}
    scheduler_output.total_num_scheduled_tokens = num_scheduled_tokens
    scheduler_output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[num_computed_tokens],
        num_output_tokens=[output_len],
    )

    model_input = TTModelRunner._prepare_model_inputs(runner, scheduler_output)

    assert model_input is not None
    assert model_input.prompt_lens is None
    assert model_input.input_positions.tolist() == [num_tokens - 1] + [-1] * (
        MAX_NUM_SEQS - 1
    )
    assert model_input.input_tokens.shape == (MAX_NUM_SEQS, 1)
    assert model_input.input_tokens[0, 0] == batch.token_ids_cpu[0, num_tokens - 1]


def test_structured_decode_build_captures_expected_grammar_request_ids():
    prompt_len = 8
    output_len = 1
    num_computed_tokens = prompt_len
    batch, request = _batch_with_one_request(
        prompt_len=prompt_len,
        output_len=output_len,
        num_computed_tokens=num_computed_tokens,
        sampling_params=SamplingParams(
            temperature=0.0,
            structured_outputs=StructuredOutputsParams(json_object=True),
        ),
    )
    runner = _fake_runner(batch, request)
    runner.check_perform_device_sampling = lambda **_: True

    model_input = _prepare(
        runner,
        ("r", 1, num_computed_tokens, output_len),
    )

    assert model_input.prompt_lens is None
    assert model_input.grammar_bitmask == [None]
    assert model_input.structured_output_req_ids == frozenset({"r"})
    assert model_input.defer_device_sampling is True


def test_final_one_token_prompt_chunk_stays_prefill():
    """Even a one-token prompt remainder is prefill work: the prefill path
    owns chunk bookkeeping (intermediate mask, vision rope state)."""
    batch, request = _batch_with_one_request(8, 0, num_computed_tokens=7)

    model_input = _prepare(_fake_runner(batch, request), ("r", 1, 7, 0))

    assert model_input.prompt_lens.tolist() == [8]
    assert model_input.intermediate_prefill_mask.tolist() == [False]


def test_mixed_prefill_batch_keeps_scheduled_decode_row():
    """A scheduled row must never be dropped from a prefill step: the output
    row count desyncs and the dropped token is never rescheduled."""
    batch, chunking = _batch_with_one_request(8, 0, num_computed_tokens=2)
    steady = CachedRequestState(
        req_id="r2",
        prompt_token_ids=list(range(8)),
        mm_features=None,
        sampling_params=SamplingParams(temperature=0.0),
        generator=None,
        block_ids=([1],),
        num_computed_tokens=8,
        output_token_ids=[100],
    )
    batch.add_request(steady)

    model_input = _prepare(
        _fake_runner(batch, chunking), ("r", 2, 2, 0), ("r2", 1, 8, 1)
    )

    # Chunk end 2+2=4 (mid-prompt) and the steady row's 8+1=9 both stay.
    assert sorted(model_input.prompt_lens.tolist()) == [4, 9]


def test_steady_block_step_builds_decode_input():
    """One whole canvas outstanding is the block steady state; dispatching it
    as prompt work re-encodes the entire session per canvas."""
    batch, request = _batch_with_one_request(8, 16, num_computed_tokens=8)
    runner = _fake_runner(batch, request)
    runner._output_tokens_per_step = 16

    model_input = _prepare(runner, ("r", 16, 8, 16))

    assert model_input.prompt_lens is None


def test_block_resume_replay_past_one_canvas_remains_prefill():
    """More than one canvas outstanding is uncomputed replay history."""
    batch, request = _batch_with_one_request(8, 16, num_computed_tokens=8)
    runner = _fake_runner(batch, request)
    runner._output_tokens_per_step = 8

    model_input = _prepare(runner, ("r", 8, 8, 16))

    assert model_input.prompt_lens.tolist() == [16]


def test_decode_with_bad_words_carries_the_output_history_without_penalties():
    """The bad-words op bans a word's last token only after the rest of it.

    It reads the rest of the word from the output history the host sampler is
    handed, so a decode with bad words carries that history even when no row
    has a penalty.
    """
    params = SamplingParams(temperature=1.0)
    params._bad_words_token_ids = [[9, 10]]
    batch, request = _batch_with_one_request(
        prompt_len=8, output_len=2, num_computed_tokens=9, sampling_params=params
    )
    assert batch.no_penalties

    model_input = _prepare(_fake_runner(batch, request), ("r", 1, 9, 2))

    assert model_input.output_tokens is not None
    history = [[t for t in model_input.output_tokens[0].tolist() if t != -1]]
    assert history == [[8, 9]]
    logits = torch.zeros(1, VOCAB_SIZE)
    apply_bad_words(logits, model_input.bad_words_token_ids_list[0], history)
    assert logits[0, 10] == -torch.inf
    assert torch.isfinite(logits[0, :10]).all()


# endregion Decode input construction

# region Output state


def test_apply_sampled_token_updates_request_state():
    try:
        import torch
    except ImportError:
        pytest.xfail("torch is required for sampled-token tensor inputs")

    prompt_len = 8
    batch, request = _batch_with_one_request(
        prompt_len=prompt_len,
        output_len=0,
        num_computed_tokens=prompt_len,
    )
    runner = _fake_runner(batch, request)
    runner.model_config.max_model_len = MAX_MODEL_LEN
    runner._apply_sampled_tokens_to_state = lambda **kwargs: (
        TTModelRunner._apply_sampled_tokens_to_state(runner, **kwargs)
    )
    runner._build_runner_output = lambda **kwargs: TTModelRunner._build_runner_output(
        runner, **kwargs
    )

    output = TTModelRunner.apply_and_build_runner_output(
        runner,
        sampled_token_ids=torch.tensor([[SAMPLED_TOKEN_ID]], dtype=torch.int32),
    )

    assert batch.num_tokens[0] == prompt_len + 1
    assert batch.token_ids_cpu[0, prompt_len] == SAMPLED_TOKEN_ID
    assert request.output_token_ids == [SAMPLED_TOKEN_ID]
    assert output.req_ids == ["r"]
    assert output.sampled_token_ids == [[SAMPLED_TOKEN_ID]]


# endregion Output state


@pytest.mark.parametrize("declared", [None, True, False])
@pytest.mark.parametrize("has_penalties", [False, True])
def test_device_penalties_follow_model_capability(
    declared: bool | None, has_penalties: bool
) -> None:
    """Only explicit penalty opt-outs send a penalized request to the host."""
    batch, _ = _batch_with_one_request(
        prompt_len=8,
        output_len=0,
        num_computed_tokens=8,
        sampling_params=SamplingParams(presence_penalty=float(has_penalties)),
    )
    capabilities = {"supports_sample_on_device": True}
    if declared is not None:
        capabilities["supports_device_penalties"] = declared
    runner = SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        model=SimpleNamespace(model_capabilities=capabilities),
        input_batch=batch,
    )
    expected = not (has_penalties and declared is False)
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is expected


@pytest.mark.parametrize("lane", [False, True], ids=["front-packed", "lane"])
@pytest.mark.parametrize("transition", ["steady", "page-table", "layout"])
def test_structured_decode_submits_next_forward_before_readback(
    monkeypatch, lane: bool, transition: str
) -> None:
    """Check when the next forward must wait for a sampled token's host copy.

    Run a forward, sample a token using a grammar mask, and start
    copying that token from device to host without finishing the copy.
    It checks that the next forward runs while the copy is pending for an
    unchanged batch or a KV block mapping update, but waits for the copy and
    reloads inputs when the batch layout is marked as changed.
    """
    # region Build batch and request
    batch, request = _batch_with_one_request(
        prompt_len=4,
        output_len=1,
        num_computed_tokens=4,
        sampling_params=SamplingParams(
            temperature=0,
            structured_outputs=StructuredOutputsParams(regex="4567"),
        ),
    )

    slot = 3 if lane else 0  # Batch row occupied by `request`.
    if lane:
        batch = TTLaneInputBatch(
            num_lanes=2,
            per_lane=2,
            max_model_len=MAX_MODEL_LEN,
            vocab_size=VOCAB_SIZE,
            block_sizes=[BLOCK_SIZE],
        )
        batch.add_request_to_row(request, slot)
    # endregion

    # region Simulate model runner
    runner = _async_decode_runner(batch, request)
    runner.supports_device_grammar = True
    runner.trace_mode = "decode_only"
    # endregion

    # region Simulate device forward, sampling, and readback
    state = SimpleNamespace(tokens=None, payload=None)
    forwards, reads = [], []
    page_reloads = []
    drain_allowed = Event()
    waits = []

    def decode_forward(*, tokens, reload_inputs, **kwargs):
        assert state.payload is None, "Previous logits were not sampled."
        assert kwargs["defer_device_sampling"], (
            "Forward should defer device sampling until grammar is supplied."
        )

        if reload_inputs:
            state.tokens = tokens.clone()

        forwards.append((int(state.tokens[slot, 0]), reload_inputs))
        page_reloads.append(kwargs["reload_page_table"])

        state.payload = object()
        return state.payload

    def sample_deferred_decode(payload, *, grammar_bitmask, sampling_params):
        assert payload is state.payload, (
            "Sampling should consume the current forward's logits payload."
        )

        token = int(state.tokens[slot, 0]) + 1
        assert int(grammar_bitmask[slot, 0]) == 1 << token, (
            f"Grammar at row {slot} should allow only token {token}."
        )

        state.tokens[slot, 0] = token
        state.payload = None

        return state.tokens

    def read_decode_output(tokens, *, async_read):
        assert async_read, "Token readback should be asynchronous."

        host = torch.full_like(tokens, -99)
        event = Event()
        reads.append((host, tokens.clone(), event))

        return host, [event]

    def synchronize(event):
        if not event.is_set():
            assert drain_allowed.is_set(), (
                "forward waited for a deliberately held readback"
            )

            release(next(i for i, read in enumerate(reads) if read[2] is event))

        waits.append((event, len(forwards)))

    runner.model = SimpleNamespace(
        decode_input_update_contract=1,
        model_capabilities={
            "supports_async_decode": True,
            "supports_sample_on_device": True,
            "supports_device_grammar": True,
        },
        decode_forward=decode_forward,
        sample_deferred_decode=sample_deferred_decode,
        read_decode_output=read_decode_output,
    )
    runner.async_decode = TTAsyncDecodeController(runner)
    monkeypatch.setattr(
        "vllm_tt_plugin.async_decode.ttnn.event_synchronize", synchronize
    )
    # endregion

    # region Define helpers to forward, sample, and finish readback
    def forward(step):
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = {"r": 1}
        output.total_num_scheduled_tokens = 1
        output.scheduled_cached_reqs = CachedRequestData(
            req_ids=["r"],
            new_token_ids=[[]],
            new_block_ids=[None],
            num_computed_tokens=[4 + step],
            num_output_tokens=[1 + step],
        )
        if step == 2 and transition == "page-table":
            output.scheduled_cached_reqs.new_block_ids = [([1],)]
        output.pending_structured_output_tokens = step > 0
        if lane:
            output._tt_step_state = SimpleNamespace(
                plan=TTStepPlan(
                    is_decode=True,
                    capacity=MAX_NUM_REQS,
                    scheduled_req_ids=("r",),
                    scheduled_rows=(slot,),
                    input_rows=tuple(range(MAX_NUM_REQS)),
                    req_id_to_row={"r": slot},
                    batch_size_per_dp=(2, 2),
                    prefill_empty_slots=None,
                )
            )

        assert runner.execute_model(output) is None, (
            "Forward should leave sampling to sample_tokens()."
        )

    def sample(token):
        mask = np.zeros((1, VOCAB_SIZE // 32), dtype=np.int32)
        mask[0, 0] = 1 << token
        return runner.sample_tokens(GrammarOutput(["r"], mask))

    def release(index):
        host, snapshot, event = reads[index]
        host.copy_(snapshot)
        event.set()

    # endregion

    # region Run first forward, finish readback
    forward(0)
    first = sample(5)
    release(0)
    assert first.get_output().sampled_token_ids == [[5]], (
        "Readback should be finished, with host output storing token 5."
    )
    # endregion

    # region Run second forward, leave readback pending
    forward(1)
    second = sample(6)
    assert not reads[1][2].is_set(), "Token 6 sampled but readback should be pending."
    # endregion

    # region Run third forward, check whether it waited for readback
    if transition == "layout":
        runner._decode_layout_changed_since_last_decode = True
        drain_allowed.set()

    forward(2)
    assert forwards == [(4, True), (5, False), (6, transition == "layout")], (
        "Tokens 4, 5, 6 should've been forwarded."
    )
    assert page_reloads == [False, False, transition == "page-table"], (
        "Only the third forward in the 'page-table' case should reload "
        "the KV block mapping."
    )

    if transition == "layout":
        assert reads[1][2].is_set(), "Token 6 readback is finished."
        assert (reads[1][2], 2) in waits, (
            "Layout change should drain token 6 readback before the third forward."
        )
        assert request.output_token_ids == [4, 5, 6], (
            "Host should store tokens 4, 5, 6."
        )
    else:
        assert not reads[1][2].is_set(), (
            "Third forward should consume token 6 while its readback is pending."
        )
        assert request.output_token_ids == [4, 5], (
            "Host should still store only tokens 4, 5 while device consumes token 6."
        )
    # endregion

    # region Finish second readback, sample and read back third output
    release(1)
    assert second.get_output().sampled_token_ids == [[6]], (
        "Finished second readback should return host output storing token 6."
    )

    third = sample(7)
    release(2)
    assert third.get_output().sampled_token_ids == [[7]], (
        "Finished third readback should return host output storing token 7."
    )
    # endregion


def test_a_grammar_only_vllm_tracks_keeps_decode_on_the_host() -> None:
    """Sample on the host when vLLM has a grammar the runner cannot see.

    A streaming continuation may replace a request's sampling parameters with
    plain ones while vLLM keeps its grammar. The runner then holds plain
    parameters, but vLLM marks the step's structured token as pending and
    supplies a mask after the forward. Once the model has sampled on device,
    that mask can no longer be applied, so the step must keep the logits for
    the host. The model favors token 6; the grammar allows only token 5.
    """
    batch, request = _batch_with_one_request(
        prompt_len=4,
        output_len=1,
        num_computed_tokens=4,
        sampling_params=SamplingParams(temperature=0, max_tokens=8),
    )
    runner = _async_decode_runner(batch, request)
    runner.supports_device_grammar = False
    runner.trace_mode = "none"
    runner.host_sampler = create_host_sampler()
    runner.structured_output_arange = torch.arange(0, 32)
    runner._is_block_output_model = False
    routes: list[str] = []

    def decode_forward(*, tokens: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Return token 6 when sampling on device, else logits favoring it."""
        if kwargs.get("sampling_params") is not None:
            routes.append("device")
            return torch.full((tokens.shape[0], 1), 6, dtype=torch.int32)
        routes.append("host")
        logits = torch.full((tokens.shape[0], 1, VOCAB_SIZE), -10.0)
        logits[..., 6] = 5.0
        logits[..., 5] = 4.0
        return logits

    runner.model = SimpleNamespace(
        decode_input_update_contract=1,
        model_capabilities={
            "supports_async_decode": True,
            "supports_sample_on_device": True,
        },
        decode_forward=decode_forward,
    )
    runner.async_decode = TTAsyncDecodeController(runner)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"r": 1}
    output.total_num_scheduled_tokens = 1
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[4],
        num_output_tokens=[1],
    )
    output.pending_structured_output_tokens = True
    mask = np.zeros((1, VOCAB_SIZE // 32), dtype=np.int32)
    mask[0, 0] = 1 << 5

    assert runner.execute_model(output) is None
    sampled = runner.sample_tokens(GrammarOutput(["r"], mask)).get_output()

    assert routes == ["host"]
    assert sampled.sampled_token_ids == [[5]]
