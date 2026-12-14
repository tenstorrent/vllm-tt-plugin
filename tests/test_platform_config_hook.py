# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``TTPlatform.check_and_update_config`` run inside a real ``VllmConfig``."""

import pickle
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from tests.support.platform import ResumingStubModel, stub_model_resolution
from tests.test_block_scheduler import LOCAL_MODEL_CONFIG, _stub_model_resolution
from vllm_tt_plugin.config import get_tt_supports_multimodal_prefill_resume
from vllm_tt_plugin.model_runner import TTModelRunner


def _sampling_config(**tt: object) -> VllmConfig:
    """Run TT platform validation for a model that supports device sampling."""

    class Model:
        model_capabilities = {
            "supports_sample_on_device": True,
            "supports_device_grammar": True,
        }

    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    with stub_model_resolution(Model):
        return VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=False,
                async_scheduling=False,
            ),
            cache_config=CacheConfig(block_size=128),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
            additional_config={"tt": tt},
        )


@pytest.mark.parametrize(
    "mode, other_mode",
    [("all", "decode_only"), ("decode_only", None), (None, "all")],
)
@pytest.mark.parametrize("delay_runner", [False, True])
@pytest.mark.parametrize("support", [True, False, None])
def test_engine_keeps_sampling_mode_during_runner_init_and_warmup(
    mode: str | None, other_mode: str | None, delay_runner: bool, support: bool | None
) -> None:
    """Another engine cannot change an existing runner or a worker starting later."""
    settings = {"sample_on_device_mode": mode} if mode else {}
    other_settings = {"sample_on_device_mode": other_mode} if other_mode else {}
    first = _sampling_config(always_compat_sampling=False, **settings)
    worker_config = pickle.loads(pickle.dumps(first))
    if delay_runner:
        _sampling_config(**other_settings)
    runner = TTModelRunner(
        vllm_config=worker_config,
        mesh_device=None,
        trace_mode="all",
        enable_model_warmup=True,
        num_devices=1,
    )
    if not delay_runner:
        _sampling_config(**other_settings)
    assert runner.sample_on_device_mode == mode
    assert runner.supports_device_grammar is (mode is not None)

    capabilities = {} if support is None else {"supports_sample_on_device": support}
    runner.model = Mock(model_capabilities=capabilities)
    runner.kv_caches = []
    runner.max_num_blocks_per_req = 4
    runner.warmup_model()
    decode = bool(support and mode)
    for call in runner.model.warmup_model_decode.call_args_list:
        assert call.kwargs.get("can_sample_device_grammar", False) is decode
    for warmup, enabled in (
        (runner.model.warmup_model_prefill, decode and mode == "all"),
        (runner.model.warmup_model_decode, decode),
    ):
        assert [
            (call.kwargs["enable_trace"], call.kwargs["can_sample_on_device"])
            for call in warmup.call_args_list
        ] == [(False, enabled), (True, enabled)]


@pytest.mark.parametrize(
    "key, value",
    [
        ("sample_on_device_mode", None),
        ("sample_on_device_mode", True),
        ("sample_on_device_mode", "off"),
        ("always_compat_sampling", True),
        ("always_compat_sampling", None),
        ("always_compat_sampling", 0),
    ],
)
def test_platform_rejects_invalid_sampling_options(key: str, value: object) -> None:
    """The platform rejects invalid modes and unsupported compatibility sampling."""
    with pytest.raises(ValueError, match=key):
        _sampling_config(**{key: value})


def test_the_tt_class_decides_multimodal_input_support(monkeypatch):
    # ModelConfig answers this question before the platform hook renames the
    # architecture to its TT class. Model an architecture whose upstream class
    # takes multimodal input while its TT class is text-only (Gemma4): the
    # answer must follow the TT class, or the renderer builds a multimodal
    # processor the TT class does not register.
    monkeypatch.setattr(
        ModelConfig,
        "_supports_multimodal_inputs",
        lambda self: not self.hf_config.architectures[0].startswith("TT"),
    )
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    assert model_config.supports_multimodal_inputs is True

    with _stub_model_resolution():
        config = VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=model_config.is_encoder_decoder,
            ),
            cache_config=CacheConfig(block_size=128),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )

    assert config.model_config.hf_config.architectures == ["TTQwen2ForCausalLM"]
    assert config.model_config.supports_multimodal_inputs is False


def _launch(
    monkeypatch, *, mamba: bool, multimodal: bool, capabilities: dict | None = None
) -> VllmConfig:
    """A launch with prefix caching and chunked prefill of a TT model class
    that declares both, and ``capabilities``, for an architecture vLLM gives a
    Mamba cache config.

    The class's ``get_kv_cache_spec`` returns an attention layer and, with
    ``mamba``, a ``MambaSpec`` layer. ``multimodal`` makes the launch accept
    multimodal input.
    """

    class Model:
        model_capabilities = {
            "supports_prefix_caching": True,
            "supports_chunked_prefill": True,
            **(capabilities or {}),
        }

        @staticmethod
        def get_kv_cache_spec(_vllm_config):
            specs = {
                "model.layers.0.self_attn": FullAttentionSpec(
                    block_size=1024, num_kv_heads=2, head_size=8, dtype=torch.float16
                )
            }
            if mamba:
                specs["model.layers.1.linear_attn"] = MambaSpec(
                    block_size=1024,
                    shapes=((3, 8),),
                    dtypes=(torch.float16,),
                    mamba_cache_mode="align",
                )
            return specs

    monkeypatch.setattr(
        ModelConfig, "is_multimodal_model", property(lambda self: multimodal)
    )
    monkeypatch.setattr(
        ModelConfig, "_supports_multimodal_inputs", lambda self: multimodal
    )
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    with (
        _stub_model_resolution(),
        patch(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            return_value=(Model, None),
        ),
    ):
        return VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=False,
                enable_chunked_prefill=True,
                max_num_batched_tokens=2048,
            ),
            cache_config=CacheConfig(
                block_size=1024,
                enable_prefix_caching=True,
                mamba_block_size=1024,
                mamba_cache_mode="align",
            ),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )


@pytest.mark.parametrize("supported", [False, True, None])
def test_multimodal_launch_of_a_mamba_model_keeps_align_and_chunking(
    monkeypatch, supported
):
    """The launch keeps both features for text whatever the model declares
    for supports_multimodal_prefill_resume; the platform stores the
    declaration, True when absent, for TTScheduler and the frontend."""
    config = _launch(
        monkeypatch,
        mamba=True,
        multimodal=True,
        capabilities=(
            None
            if supported is None
            else {"supports_multimodal_prefill_resume": supported}
        ),
    )

    assert config.cache_config.enable_prefix_caching is True
    assert config.cache_config.mamba_cache_mode == "align"
    assert config.scheduler_config.enable_chunked_prefill is True
    # VllmConfig.validate_block_size rejects the flag in mode align.
    assert config.scheduler_config.disable_chunked_mm_input is False
    assert get_tt_supports_multimodal_prefill_resume(config) is (supported is not False)


def test_a_non_boolean_multimodal_prefill_resume_is_rejected(monkeypatch):
    with pytest.raises(
        ValueError,
        match=r"model_capabilities\['supports_multimodal_prefill_resume'\] as a "
        "boolean, got 0",
    ):
        _launch(
            monkeypatch,
            mamba=True,
            multimodal=True,
            capabilities={"supports_multimodal_prefill_resume": 0},
        )


def test_text_only_launch_of_a_mamba_model_keeps_align_and_chunking(monkeypatch):
    config = _launch(monkeypatch, mamba=True, multimodal=False)

    assert config.cache_config.enable_prefix_caching is True
    assert config.cache_config.mamba_cache_mode == "align"
    assert config.scheduler_config.enable_chunked_prefill is True
    # VllmConfig.validate_block_size rejects the flag in mode align.
    assert config.scheduler_config.disable_chunked_mm_input is False


def test_multimodal_launch_of_a_model_without_mamba_spec_is_unchanged(monkeypatch):
    """A model class whose recurrent state is not declared through MambaSpec
    keeps both features and vLLM's multimodal chunking rule."""
    config = _launch(monkeypatch, mamba=False, multimodal=True)

    assert config.cache_config.enable_prefix_caching is True
    assert config.cache_config.mamba_cache_mode == "align"
    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.disable_chunked_mm_input is True
    assert get_tt_supports_multimodal_prefill_resume(config) is True


def _kv_transfer_launch(kv_transfer_config: KVTransferConfig) -> VllmConfig:
    """A launch with ``--kv-transfer-config`` of a model that resumes prefills."""
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    with stub_model_resolution(ResumingStubModel):
        return VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=model_config.is_encoder_decoder,
            ),
            cache_config=CacheConfig(block_size=128),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
            kv_transfer_config=kv_transfer_config,
        )


@pytest.mark.parametrize(
    ("connector", "patched"),
    [
        ("NixlConnector", True),
        ("NixlPushConnector", True),
        ("ExampleConnector", False),
    ],
)
def test_only_a_nixl_launch_patches_the_nixl_worker(connector, patched, monkeypatch):
    """The worker is rank 0 of 1, creates its UCX backend for dma-buf memory
    and registers a ``KVDramLayout``."""
    from vllm.distributed import parallel_state
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    # Without NIXL installed there is no agent class to patch.
    monkeypatch.setattr(base_worker, "NixlWrapper", object)
    _kv_transfer_launch(
        KVTransferConfig(
            kv_connector=connector, kv_role="kv_producer", kv_buffer_device="tt"
        )
    )

    for name in (
        "get_tensor_model_parallel_rank",
        "get_tensor_model_parallel_world_size",
    ):
        unchanged = getattr(base_worker, name) is getattr(parallel_state, name)
        assert unchanged is not patched
    assert hasattr(base_worker.NixlWrapper, "upstream") is patched
    worker_cls = base_worker.NixlBaseConnectorWorker
    for name in ("register_kv_caches", "add_remote_agent", "shutdown"):
        assert hasattr(getattr(worker_cls, name), "upstream") is patched


@pytest.mark.parametrize(
    ("connector", "chunked"), [("NixlPushConnector", True), ("NixlConnector", False)]
)
def test_only_a_push_launch_builds_the_chunked_push_classes(
    connector, chunked, monkeypatch
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        connector as nixl_connector,
    )

    from vllm_tt_plugin.kv.push import ChunkedPushScheduler, ChunkedPushWorker

    # Without NIXL installed there is no agent class to patch.
    monkeypatch.setattr(base_worker, "NixlWrapper", object)
    _kv_transfer_launch(
        KVTransferConfig(
            kv_connector=connector, kv_role="kv_producer", kv_buffer_device="tt"
        )
    )

    scheduler_cls = nixl_connector.NixlPushConnectorScheduler
    assert (scheduler_cls is ChunkedPushScheduler) is chunked
    worker_cls = nixl_connector.NixlPushConnectorWorker
    assert (worker_cls is ChunkedPushWorker) is chunked


def test_model_prefill_chunk_alignment_hook_sets_default_and_rejects_bad_budgets():
    """``get_prefill_chunk_alignment`` records the grid outside user ``tt`` config,
    rejects bad budgets/alignments with chunked prefill on, and allows 0 when off."""
    from types import SimpleNamespace

    from vllm_tt_plugin.config import (
        get_tt_model_prefill_chunk_alignment,
        get_tt_prefill_chunk_alignment,
    )
    from vllm_tt_plugin.platform import _apply_model_prefill_chunk_alignment

    class GridModel:
        @classmethod
        def get_prefill_chunk_alignment(cls, vllm_config):
            return 4096

    def _cfg(mnbt: int, align=None, *, chunked: bool = True, max_model_len: int = 8192):
        tt = {} if align is None else {"prefill_chunk_alignment": align}
        return SimpleNamespace(
            additional_config={"tt": tt},
            cache_config=SimpleNamespace(block_size=8192),
            model_config=SimpleNamespace(max_model_len=max_model_len),
            scheduler_config=SimpleNamespace(
                enable_chunked_prefill=chunked,
                max_num_batched_tokens=mnbt,
                max_num_scheduled_tokens=None,
                long_prefill_token_threshold=0,
            ),
        )

    ok_cfg = _cfg(mnbt=4096)
    _apply_model_prefill_chunk_alignment(ok_cfg, GridModel)
    assert get_tt_model_prefill_chunk_alignment(ok_cfg) == 4096
    assert "prefill_chunk_alignment" not in ok_cfg.additional_config["tt"]
    assert get_tt_prefill_chunk_alignment(ok_cfg) == 4096

    # Short-context launch where every prompt fits in one step is allowed.
    short_cfg = _cfg(mnbt=2048, max_model_len=2048)
    _apply_model_prefill_chunk_alignment(short_cfg, GridModel)
    assert get_tt_prefill_chunk_alignment(short_cfg) == 4096

    # When chunked prefill is disabled, tt.prefill_chunk_alignment=0 is allowed.
    disabled_cfg = _cfg(mnbt=1024, align=0, chunked=False)
    _apply_model_prefill_chunk_alignment(disabled_cfg, GridModel)
    assert get_tt_prefill_chunk_alignment(disabled_cfg) == 0

    # Step budget below both max_model_len and the 4,096-token grid fails at startup.
    with pytest.raises(ValueError, match="4096.*1024"):
        _apply_model_prefill_chunk_alignment(_cfg(mnbt=1024), GridModel)

    # Explicit alignment that is not a multiple of 4,096 fails at startup.
    with pytest.raises(ValueError, match="prefill_chunk_alignment.*128.*4096"):
        _apply_model_prefill_chunk_alignment(_cfg(mnbt=4096, align=128), GridModel)
