# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import os
import sys
from types import SimpleNamespace

import pytest
import torch

# `TTPlatform.check_and_update_config` records its results on the class rather
# than on the config it is handed, so one test that calls it configures every
# test that runs after it, across files.
_TT_PLATFORM_CONFIG_ATTRS = (
    "_standard_dp_visible_device_groups",
    "_standard_dp_mesh_grids",
    "sample_on_device_mode",
    "always_compat_sampling",
    "_tt_vllm_config",
)


@pytest.fixture(autouse=True)
def reset_tt_platform_class_state():
    # Deferred: importing the platform from conftest runs before vLLM has
    # finished resolving its platform plugins, and that import is circular.
    import vllm.v1.engine.async_llm as async_llm
    import vllm.v1.engine.core as engine_core
    import vllm.v1.engine.core_client as core_client
    import vllm.v1.engine.input_processor as input_processor
    from vllm.config import vllm as vllm_config_module
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.entrypoints.launchers.utils import server_utils
    from vllm.v1.structured_output import backend_xgrammar

    import vllm_tt_plugin.scheduler as tt_scheduler
    from vllm_tt_plugin.platform import _V2_MODEL_RUNNER_ENV, TTPlatform

    # A launch pins the V2 model runner in TTPlatform.pre_register_and_update,
    # before any VllmConfig exists. A test that builds a VllmConfig directly
    # skips that hook, so the pin is applied here. _pin_v2_model_runner writes
    # os.environ, so the value is restored after the test.
    saved_v2_env = os.environ.get(_V2_MODEL_RUNNER_ENV)
    os.environ[_V2_MODEL_RUNNER_ENV] = "1"
    saved_lifespan = server_utils.lifespan
    saved_lifespan_aliases = {
        name: module.lifespan
        for name in ("vllm.entrypoints.launchers.app",)
        if (module := sys.modules.get(name)) is not None and hasattr(module, "lifespan")
    }
    saved_empty_cache = torch.accelerator.empty_cache
    saved_sync_engine_id = kv_transfer_state._sync_engine_id_across_tp

    unset = object()
    saved = {
        name: TTPlatform.__dict__.get(name, unset) for name in _TT_PLATFORM_CONFIG_ATTRS
    }
    saved_validate_v2 = vllm_config_module.VllmConfig._validate_v2_model_runner
    saved_original_validate_v2 = vllm_config_module.__dict__.get(
        "_tt_original_validate_v2_model_runner", unset
    )
    saved_xgrammar_post_init = backend_xgrammar.XgrammarBackend.__post_init__
    saved_original_xgrammar_post_init = backend_xgrammar.__dict__.get(
        "_tt_original_xgrammar_post_init", unset
    )
    saved_process_inputs = input_processor.InputProcessor.process_inputs
    saved_original_process_inputs = input_processor.__dict__.get(
        "_tt_original_process_inputs", unset
    )
    saved_add_streaming_input_request = async_llm.AsyncLLM._add_streaming_input_request
    saved_original_add_streaming_input_request = async_llm.__dict__.get(
        "_tt_original_add_streaming_input_request", unset
    )
    # The engine-core patches read the strict width accessor, so a wrapper
    # leaked across tests raises for any config lacking the TT setup key.
    saved_reset_prefix_cache = engine_core.EngineCore.reset_prefix_cache
    saved_pause_scheduler = engine_core.EngineCore.pause_scheduler
    saved_proc_pause_scheduler = engine_core.EngineCoreProc.pause_scheduler
    saved_original_reset_prefix_cache = engine_core.__dict__.get(
        "_tt_original_reset_prefix_cache", unset
    )
    saved_original_pause_scheduler = engine_core.__dict__.get(
        "_tt_original_pause_scheduler", unset
    )
    # The DP routing patch wraps one method the load-balancing client defines
    # and one it inherits, so each is restored to its own class dict state.
    dp_client = core_client.DPLBAsyncMPClient
    saved_dp_client_methods = {
        name: dp_client.__dict__.get(name, unset)
        for name in ("get_core_engine_for_request", "reset_prefix_cache_async")
    }
    saved_dp_client_markers = {
        name: core_client.__dict__.get(name, unset)
        for name in (
            "_tt_original_get_core_engine_for_request",
            "_tt_original_dp_reset_prefix_cache_async",
        )
    }
    # The worker publishes the loaded model's prefix-hit confirmer as a module
    # global that every scheduler constructed afterwards takes.
    saved_published_confirmer = tt_scheduler._published_confirmer

    yield

    if saved_v2_env is None:
        os.environ.pop(_V2_MODEL_RUNNER_ENV, None)
    else:
        os.environ[_V2_MODEL_RUNNER_ENV] = saved_v2_env

    for name, value in saved_dp_client_methods.items():
        if value is unset:
            if name in dp_client.__dict__:
                delattr(dp_client, name)
        else:
            setattr(dp_client, name, value)
    for name, value in saved_dp_client_markers.items():
        if value is unset:
            core_client.__dict__.pop(name, None)
        else:
            setattr(core_client, name, value)

    server_utils.lifespan = saved_lifespan
    for name in ("vllm.entrypoints.launchers.app",):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "lifespan"):
            if name in saved_lifespan_aliases:
                module.lifespan = saved_lifespan_aliases[name]
            elif getattr(module.lifespan, "_tt_lifespan_gc_patch", False):
                module.lifespan = saved_lifespan
    torch.accelerator.empty_cache = saved_empty_cache
    kv_transfer_state._sync_engine_id_across_tp = saved_sync_engine_id
    # Loaded only once a test has built a NIXL connector or installed the patch.
    nixl_worker = sys.modules.get(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker"
    )
    if nixl_worker is not None:
        from vllm.distributed import parallel_state

        for name in (
            "get_tensor_model_parallel_rank",
            "get_tensor_model_parallel_world_size",
        ):
            setattr(nixl_worker, name, getattr(parallel_state, name))
        nixl_worker.NixlWrapper = getattr(
            nixl_worker.NixlWrapper, "upstream", nixl_worker.NixlWrapper
        )
        worker_cls = nixl_worker.NixlBaseConnectorWorker
        for name in (
            "register_kv_caches",
            "add_remote_agent",
            "shutdown",
        ):
            method = getattr(worker_cls, name)
            setattr(worker_cls, name, getattr(method, "upstream", method))
    nixl_connector = sys.modules.get(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector"
    )
    if nixl_connector is not None:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            push_scheduler,
            push_worker,
        )

        nixl_connector.NixlPushConnectorScheduler = (
            push_scheduler.NixlPushConnectorScheduler
        )
        nixl_connector.NixlPushConnectorWorker = push_worker.NixlPushConnectorWorker

    engine_core.EngineCore.reset_prefix_cache = saved_reset_prefix_cache
    engine_core.EngineCore.pause_scheduler = saved_pause_scheduler
    engine_core.EngineCoreProc.pause_scheduler = saved_proc_pause_scheduler
    if saved_original_reset_prefix_cache is unset:
        engine_core.__dict__.pop("_tt_original_reset_prefix_cache", None)
    else:
        engine_core._tt_original_reset_prefix_cache = saved_original_reset_prefix_cache
    if saved_original_pause_scheduler is unset:
        engine_core.__dict__.pop("_tt_original_pause_scheduler", None)
    else:
        engine_core._tt_original_pause_scheduler = saved_original_pause_scheduler
    tt_scheduler._published_confirmer = saved_published_confirmer

    async_llm.AsyncLLM._add_streaming_input_request = saved_add_streaming_input_request
    if saved_original_add_streaming_input_request is unset:
        async_llm.__dict__.pop("_tt_original_add_streaming_input_request", None)
    else:
        async_llm._tt_original_add_streaming_input_request = (
            saved_original_add_streaming_input_request
        )

    vllm_config_module.VllmConfig._validate_v2_model_runner = saved_validate_v2
    if saved_original_validate_v2 is unset:
        vllm_config_module.__dict__.pop("_tt_original_validate_v2_model_runner", None)
    else:
        vllm_config_module._tt_original_validate_v2_model_runner = (
            saved_original_validate_v2
        )

    backend_xgrammar.XgrammarBackend.__post_init__ = saved_xgrammar_post_init
    if saved_original_xgrammar_post_init is unset:
        backend_xgrammar.__dict__.pop("_tt_original_xgrammar_post_init", None)
    else:
        backend_xgrammar._tt_original_xgrammar_post_init = (
            saved_original_xgrammar_post_init
        )

    input_processor.InputProcessor.process_inputs = saved_process_inputs
    if saved_original_process_inputs is unset:
        input_processor.__dict__.pop("_tt_original_process_inputs", None)
    else:
        input_processor._tt_original_process_inputs = saved_original_process_inputs

    for name, value in saved.items():
        if value is unset:
            if name in TTPlatform.__dict__:
                delattr(TTPlatform, name)
        else:
            setattr(TTPlatform, name, value)


@pytest.fixture
def vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
            data_parallel_index=0,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            world_size=1,
            local_world_size=1,
            assigned_physical_gpu_ids=None,
            worker_cls="auto",
            data_parallel_backend="mp",
            nnodes=1,
            node_rank=0,
            # Seeded with vLLM's own default so the assertions below catch a
            # plugin-side override rather than the absence of one.
            dp_engine_core_proc_cls="vllm.v1.engine.core.DPEngineCoreProc",
        ),
        model_config=SimpleNamespace(
            model="dummy",
            hf_config=SimpleNamespace(architectures=["DummyModel"]),
            max_logprobs=10,
            max_model_len=4,
            original_max_model_len=None,
            is_moe=False,
            multimodal_config=None,
            logits_processors=None,
            enable_trace_replay=False,
            return_sampling_mask=False,
            get_sliding_window=lambda: None,
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=False,
            async_scheduling=False,
            scheduler_cls=None,
            max_num_seqs=4,
            max_num_batched_tokens=4,
            max_num_encoder_input_tokens=4,
            encoder_cache_size=4,
            verify_max_model_len=lambda _max_model_len: None,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
        watermark_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
