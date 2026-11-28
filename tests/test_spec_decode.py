# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Model-owned speculative decoding (vllm_tt_plugin.spec_decode): the config gate, the runner's variable-token output
and its accounting in vLLM 0.24's own scheduler (a real TTLaneCoordinator)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.config import SpeculativeConfig

from vllm_tt_plugin.spec_decode import (
    MODEL_OWNED_PROPOSER,
    ModelOwnedDrafts,
    apply_emitted_tokens,
    build_spec_runner_output,
    check_speculative_config,
    draft_token_ids,
    model_owned_spec_tokens,
)


def _config(method="custom_class", model=MODEL_OWNED_PROPOSER, k=3, async_scheduling=False, spec=True):
    speculative_config = (
        SimpleNamespace(method=method, model=model, num_speculative_tokens=k) if spec else None
    )
    return SimpleNamespace(
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
    )


class _Model:
    model_capabilities = {"supports_model_owned_spec_decode": True}


class _OtherModel:
    model_capabilities = {}


def test_spec_tokens_of_the_config():
    assert model_owned_spec_tokens(_config(spec=False)) == 0
    assert model_owned_spec_tokens(_config(k=2)) == 2
    with pytest.raises(ValueError, match="only with drafts the model makes itself"):
        model_owned_spec_tokens(_config(method="ngram", model="ngram"))
    with pytest.raises(ValueError, match="only with drafts the model makes itself"):
        model_owned_spec_tokens(_config(model="my.Proposer"))
    with pytest.raises(ValueError, match="at least 1"):
        model_owned_spec_tokens(_config(k=0))


def test_the_proposer_marker_is_vllms_custom_class_and_never_runs():
    spec = SpeculativeConfig(model=MODEL_OWNED_PROPOSER, num_speculative_tokens=3)
    assert spec.method == "custom_class"
    assert model_owned_spec_tokens(SimpleNamespace(speculative_config=spec)) == 3
    with pytest.raises(RuntimeError, match="not a proposer a GPU runner can run"):
        ModelOwnedDrafts()


def test_check_needs_the_capability_and_device_sampling_and_turns_async_off():
    assert check_speculative_config(_config(spec=False), _OtherModel, None) == 0
    with pytest.raises(ValueError, match="does not declare"):
        check_speculative_config(_config(), _OtherModel, "all")
    with pytest.raises(ValueError, match="needs on-device sampling"):
        check_speculative_config(_config(), _Model, None)
    config = _config(async_scheduling=True)
    assert check_speculative_config(config, _Model, "decode_only") == 3
    assert config.scheduler_config.async_scheduling is False


def _runner(rows=4, width=64):
    batch = SimpleNamespace(
        token_ids_cpu=np.zeros((rows, width), dtype=np.int32),
        num_tokens=np.array([5, 7, 3, 0], dtype=np.int32),
        req_id_to_index={"a": 0, "b": 1, "c": 2},
    )
    requests = {r: SimpleNamespace(output_token_ids=[1]) for r in ("a", "b", "c")}
    return SimpleNamespace(input_batch=batch, requests=requests, model_config=SimpleNamespace(max_model_len=width))


def test_emitted_tokens_of_any_count_land_after_each_rows_tokens():
    runner = _runner()
    apply_emitted_tokens(runner, ["b", "a", "gone"][:2], [[11, 12, 13], [21]])
    batch = runner.input_batch
    assert batch.num_tokens.tolist() == [6, 10, 3, 0]
    assert batch.token_ids_cpu[1, 7:10].tolist() == [11, 12, 13]
    assert batch.token_ids_cpu[0, 5] == 21
    assert runner.requests["b"].output_token_ids == [1, 11, 12, 13]
    assert runner.requests["a"].output_token_ids == [1, 21]
    with pytest.raises(AssertionError, match="max model length"):
        apply_emitted_tokens(runner, ["c"], [list(range(70))])


def test_runner_output_and_drafts():
    out = build_spec_runner_output(["a", "b"], [[1, 2, 3], [4]])
    assert out.sampled_token_ids == [[1, 2, 3], [4]]
    assert out.req_id_to_index == {"a": 0, "b": 1}
    drafts = draft_token_ids(["a", "b"], [[5, 6], []])
    assert drafts.req_ids == ["a", "b"] and drafts.draft_token_ids == [[5, 6], []]


def test_runner_takes_drafts_once():
    from vllm_tt_plugin.model_runner import TTModelRunner

    runner = TTModelRunner.__new__(TTModelRunner)
    runner._draft_token_ids = None
    runner.input_batch = _runner().input_batch
    runner.requests = _runner().requests
    runner.model_config = SimpleNamespace(max_model_len=64)
    out = TTModelRunner._finish_spec_lane(runner, None, req_ids=["a"], emitted=[[3, 4]], drafts=[[9, 9, 9]])
    assert out.sampled_token_ids == [[3, 4]]
    drafts = runner.take_draft_token_ids()
    assert drafts.req_ids == ["a"] and drafts.draft_token_ids == [[9, 9, 9]]
    assert runner.take_draft_token_ids() is None


# ---------------------------------------------------------------------- vLLM's accounting (a real lane coordinator)

_BLOCK = 16


def _coordinator(tmp_path, monkeypatch, k=3, per_lane_max=2):
    """A one-lane coordinator of real TTSchedulers with the model-owned --speculative-config. The tiny stand-in model
    (a Llama config on disk) declares nothing, so the platform's speculative gate is skipped here: these tests are
    about vLLM's accounting."""
    import torch
    from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_tt_plugin import lane_scheduler
    from vllm_tt_plugin import platform as tt_platform
    from vllm_tt_plugin.lane_scheduler import TTLaneCoordinator

    # These tests add a request and schedule it at once: with the arrival gather on, that first step would wait
    # GATHER_QUIET_S for more arrivals (TTLaneCoordinator._gather). They are about vLLM's accounting, not arrivals.
    monkeypatch.setattr(lane_scheduler, "GATHER_QUIET_S", 0.0)

    monkeypatch.setattr(tt_platform, "check_speculative_config", lambda *args: 0)

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "vocab_size": 4096,
                "max_position_embeddings": 4096,
                "torch_dtype": "float16",
            }
        )
    )
    init_none_hash(sha256)
    cache_config = CacheConfig(block_size=_BLOCK, enable_prefix_caching=False)
    cache_config.num_gpu_blocks = 512
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, dtype="float16", max_model_len=2048)
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=per_lane_max,
            max_num_batched_tokens=2048 * per_lane_max,
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        cache_config=cache_config,
        speculative_config=SpeculativeConfig(
            model=MODEL_OWNED_PROPOSER,
            num_speculative_tokens=k,
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        ),
    )
    spec = FullAttentionSpec(block_size=_BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16)
    kv_cache_config = KVCacheConfig(
        num_blocks=512, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)]
    )
    coordinator = TTLaneCoordinator(
        vllm_config, kv_cache_config, StructuredOutputManager(vllm_config), _BLOCK, log_stats=True
    )
    return coordinator


def _request(req_id, n_prompt, max_tokens):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    return Request(
        request_id=req_id,
        prompt_token_ids=list(range(100, 100 + n_prompt)),
        sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0),
        pooling_params=None,
        block_hasher=get_request_block_hasher(_BLOCK, sha256),
    )


def test_vllm_schedules_the_drafts_and_takes_back_the_rejected_ones(tmp_path, monkeypatch):
    """A request's life as the runner reports it: prefill -> 1 token, no drafts; then steps that return k drafts and
    1 .. d + 1 tokens. vLLM schedules 1 + d tokens with the drafts as the request's speculative tokens, and after each
    step num_computed_tokens = num_tokens - 1: the next step's position (the runner's num_tokens - 1, the model's
    position after its commit)."""
    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_tt_plugin.spec_decode import merge_spec_decoding_stats

    coordinator = _coordinator(tmp_path, monkeypatch, k=3)
    request = _request("r", 10, max_tokens=50)
    coordinator.add_request(request)
    reported = []

    def step(emitted, drafts):
        out = coordinator.schedule()
        scheduled = out.num_scheduled_tokens["r"]
        spec = list(out.scheduled_spec_decode_tokens.get("r", []))
        engine_outputs = coordinator.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["r"], req_id_to_index={"r": 0}, sampled_token_ids=[emitted], prompt_logprobs_dict={}
            ),
        )
        stats = next(iter(engine_outputs.values())).scheduler_stats
        if stats.spec_decoding_stats is not None:
            reported.append(stats.spec_decoding_stats)
        coordinator.update_draft_token_ids(draft_token_ids(["r"], [drafts]))
        return scheduled, spec

    assert step([7], []) == (10, [])  # prefill
    assert request.num_computed_tokens == request.num_tokens - 1
    assert step([8], [1, 2, 3]) == (1, [])  # the first decode step: no drafts yet
    assert step([1, 9], [4, 5, 6]) == (4, [1, 2, 3])  # draft 1 accepted, 2 and 3 rejected
    assert request.num_computed_tokens == request.num_tokens - 1
    assert step([4, 5, 6, 10], [11]) == (4, [4, 5, 6])  # all accepted, + the bonus token
    assert request.num_computed_tokens == request.num_tokens - 1
    assert step([12], []) == (2, [11])  # a shorter draft list; rejected
    assert request.num_computed_tokens == request.num_tokens - 1
    assert list(request.output_token_ids) == [7, 8, 1, 9, 4, 5, 6, 10, 12]
    # vLLM's spec-decode metrics (acceptance per draft position) through the coordinator's stats: 3 verify steps
    # with drafts (3, 3 and 1 drafts; 1, 3 and 0 accepted). The lanes report no stats of their own.
    spec = None
    for each in reported:  # one report per step that verified drafts
        spec = merge_spec_decoding_stats(spec, each)
    assert len(reported) == 3
    assert (spec.num_drafts, spec.num_draft_tokens, spec.num_accepted_tokens) == (3, 7, 4)
    assert spec.num_accepted_tokens_per_pos == [2, 1, 1] and spec.num_draft_tokens_per_pos == [3, 2, 2]
    assert coordinator.make_stats().spec_decoding_stats is None  # reported once


def test_vllm_ends_a_request_at_max_tokens_inside_a_step(tmp_path, monkeypatch):
    """Emitted tokens past max_tokens are dropped by vLLM (the model ran ahead; the request ends)."""
    from vllm.v1.outputs import ModelRunnerOutput

    coordinator = _coordinator(tmp_path, monkeypatch, k=3)
    request = _request("r", 4, max_tokens=3)
    coordinator.add_request(request)
    for emitted, drafts in (([7], []), ([8], [1, 2, 3]), ([1, 2, 3, 4], [5, 6, 7])):
        out = coordinator.schedule()
        coordinator.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["r"], req_id_to_index={"r": 0}, sampled_token_ids=[emitted], prompt_logprobs_dict={}
            ),
        )
        coordinator.update_draft_token_ids(draft_token_ids(["r"], [drafts]))
    assert list(request.output_token_ids) == [7, 8, 1]
    assert request.is_finished()
