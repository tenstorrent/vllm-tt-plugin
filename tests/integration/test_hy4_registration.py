# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4-preview: the TT-prefixed HYV4 name resolves to the device engine.

A launch that names no class gets the engine the plugin's serving loop
schedules; the older adapter stays selectable through the operator's override.
"""

import json
import pickle
import sys
import types
from pathlib import Path

import torch
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)

import vllm_tt_plugin.platform as tt_platform
from tests.test_model_scheduled import _config
from vllm_tt_plugin.config import (
    TT_DEVICE_STEP_ENGINE_METHODS,
    TT_MODEL_SCHEDULED_WORKER_CLS,
    get_tt_schedules_device_steps,
)
from vllm_tt_plugin.hy4.vllm_loop import eos_of
from vllm_tt_plugin.hy4_vl_config import HYV4VLConfig

SERVE = "models.experimental.hy4_preview.fused.serve"
HY4_TARGET = f"{SERVE}.generator_vllm_board:HYV4BoardEngine"
OLDER_TARGET = f"{SERVE}.generator_vllm_engine:HYV4EngineForCausalLM"
UPSTREAM_HY4_TEXT_TARGET = "vllm.models.hy_v4:HYV4ForCausalLM"


def _registered(arch: str) -> str:
    from vllm.model_executor.models.registry import ModelRegistry

    entry = ModelRegistry.models[arch]
    return f"{entry.module_name}:{entry.class_name}"


def _register_on_a_copy(monkeypatch, overrides: str | None) -> None:
    """Run the plugin's registration on a copy of the registry without Hy4."""
    from vllm.model_executor.models.registry import ModelRegistry

    models = dict(ModelRegistry.models)
    models.pop("TTHYV4ForCausalLM", None)
    models.pop("HYV4VLForConditionalGeneration", None)
    models.pop("TTHYV4VLForConditionalGeneration", None)
    monkeypatch.setattr(ModelRegistry, "models", models)
    monkeypatch.delenv("TT_VLLM_BUILTIN_MODELS", raising=False)
    if overrides is None:
        monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
    else:
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", overrides)
    tt_platform.register_tt_models()


def test_hy4_tt_architecture_resolves_to_the_device_engine(monkeypatch):
    _register_on_a_copy(monkeypatch, None)

    assert _registered("TTHYV4ForCausalLM") == HY4_TARGET
    # The checkpoint's bare name stays upstream's: vLLM resolves it before the
    # platform prefixes the architecture, and the prefix selects the engine.
    assert _registered("HYV4ForCausalLM") not in (HY4_TARGET, OLDER_TARGET)


def test_an_operator_override_selects_the_older_adapter(monkeypatch):
    _register_on_a_copy(monkeypatch, f"TTHYV4ForCausalLM={OLDER_TARGET}")

    assert _registered("TTHYV4ForCausalLM") == OLDER_TARGET


def test_a_launch_without_an_override_is_served_by_the_loop(monkeypatch):
    """The declaration is read off the class the default registration names."""
    from vllm.model_executor.models.registry import ModelRegistry

    _register_on_a_copy(monkeypatch, None)
    # tt-metal is not on a host test's path: a module of the registered name
    # holds a stand-in class with the engine's declaration and its steps.
    module_name, class_name = HY4_TARGET.split(":")
    steps = {name: lambda self, *args: None for name in TT_DEVICE_STEP_ENGINE_METHODS}
    stand_in = types.ModuleType(module_name)
    stand_in.HYV4BoardEngine = type(
        class_name, (), {"model_capabilities": {"device_step_engine": True}, **steps}
    )
    monkeypatch.setitem(sys.modules, module_name, stand_in)

    model_class = ModelRegistry.models["TTHYV4ForCausalLM"].load_model_cls()
    config = _config(model_class)

    assert model_class is stand_in.HYV4BoardEngine
    assert get_tt_schedules_device_steps(config) is True
    assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS


def _hy4_vl_config_dict(*, nested_only: bool = False) -> dict:
    """Shape of the official ``tencent/Hy4`` ``config.json``."""
    num_layers = 78
    indexer_types = [
        "full" if i == 0 or (i - 1) % 4 == 0 else "shared" for i in range(num_layers)
    ]
    text_config = {
        "architectures": ["HYV4VLForConditionalGeneration"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 120000,
        "enable_ihc": True,
        "enable_lm_head_fp32": True,
        "eos_token_id": 120025,
        "first_k_dense_replace": 1,
        "gated_mla": True,
        "gating_type": "elementwise",
        "hc_eps": 1e-06,
        "hc_magnitude": 2.0,
        "hc_mult": 4,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 2048,
        "indexer_types": indexer_types,
        "initializer_range": 0.006,
        "intermediate_size": 18432,
        "kv_lora_rank": 512,
        "layer_types": ["deepseek_sparse_attention"] * num_layers,
        "learnable_sink": True,
        "learnable_sink_init": 0.0,
        "max_position_embeddings": 1048576,
        "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
        "model_type": "hy_v4",
        "moe_intermediate_size": 2048,
        "n_group": 1,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 8,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": 0,
        "pad_token_id": 120002,
        "q_lora_rank": 2048,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 192,
        "qk_norm": True,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "routed_scaling_factor": 2.827,
        "swiglu_limit": 10.0,
        "tie_word_embeddings": False,
        "topk_group": 1,
        "use_cache": True,
        "v_head_dim": 256,
        "vocab_size": 120832,
    }
    outer = {
        "architectures": ["HYV4VLForConditionalGeneration"],
        "model_type": "hy_v4_vl",
        "dtype": "bfloat16",
        "image_start_token_id": 120118,
        "image_end_token_id": 120119,
        "image_token_id": 120120,
        "image_newline_token_id": 120121,
        "video_start_token_id": 120122,
        "video_end_token_id": 120123,
        "video_token_id": 120124,
        "text_config": text_config,
        "vision_config": {
            "model_type": "hy_v4_vl",
            "hidden_size": 1536,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "patch_size": 16,
        },
        "dfly_block_size": 7,
        "dfly_mask_token_id": 120009,
        "dfly_num_hidden_layers": 5,
    }
    if not nested_only:
        for key, value in text_config.items():
            if key not in ("model_type", "layer_types", "mlp_layer_types", "use_cache"):
                outer.setdefault(key, value)
    return outer


def _write_hy4_vl_dir(root: Path, *, nested_only: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(_hy4_vl_config_dict(nested_only=nested_only)),
        encoding="utf-8",
    )
    return root


def test_hy4_vl_tt_architecture_resolves_to_the_device_engine(monkeypatch):
    _register_on_a_copy(monkeypatch, None)

    assert _registered("TTHYV4VLForConditionalGeneration") == HY4_TARGET
    # The bare VL name resolves to vLLM's text-only HYV4 class so ModelConfig
    # stays text-only before TTPlatform prefixes the architecture.
    assert _registered("HYV4VLForConditionalGeneration") == UPSTREAM_HY4_TEXT_TARGET
    # Preview registration stays unchanged.
    assert _registered("TTHYV4ForCausalLM") == HY4_TARGET


def test_hy4_vl_operator_override_selects_custom_engine(monkeypatch):
    custom = "models.experimental.hy4_official.serve:OfficialBoardEngine"
    _register_on_a_copy(monkeypatch, f"TTHYV4VLForConditionalGeneration={custom}")

    assert _registered("TTHYV4VLForConditionalGeneration") == custom
    assert _registered("HYV4VLForConditionalGeneration") == UPSTREAM_HY4_TEXT_TARGET
    assert _registered("TTHYV4ForCausalLM") == HY4_TARGET


def test_hy4_vl_config_loads_and_exposes_text_config_values(monkeypatch, tmp_path):
    from transformers import AutoConfig
    from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config
    from vllm.transformers_utils.configs import HYV4Config

    _register_on_a_copy(monkeypatch, None)
    # Registering again must be idempotent across processes.
    tt_platform._register_hy4_vl_hf_config()
    monkeypatch.delenv("HY4_HF_MODEL", raising=False)

    assert _CONFIG_REGISTRY["hy_v4_vl"] is HYV4VLConfig

    for name, nested_only in (("official", False), ("nested_only", True)):
        model_dir = _write_hy4_vl_dir(tmp_path / name, nested_only=nested_only)

        auto_cfg = AutoConfig.from_pretrained(str(model_dir))
        vllm_cfg = get_config(str(model_dir), trust_remote_code=False)

        for cfg in (auto_cfg, vllm_cfg):
            assert isinstance(cfg, HYV4VLConfig)
            assert cfg.model_type == "hy_v4_vl"
            assert cfg.architectures == ["HYV4VLForConditionalGeneration"]
            assert isinstance(cfg.text_config, HYV4Config)
            assert cfg.get_text_config() is cfg.text_config
            assert cfg.text_config.model_type == "hy_v4"

            for target in (cfg, cfg.get_text_config()):
                assert target.vocab_size == 120832
                assert target.hidden_size == 6144
                assert target.max_position_embeddings == 1048576
                assert target.num_hidden_layers == 78
                assert target.num_attention_heads == 64
                assert target.num_key_value_heads == 8
                assert target.bos_token_id == 120000
                assert target.eos_token_id == 120025
                assert target.pad_token_id == 120002
                assert target.kv_lora_rank == 512
                assert target.q_lora_rank == 2048
                assert target.qk_nope_head_dim == 192
                assert target.qk_rope_head_dim == 64
                assert target.qk_head_dim == 256
                assert target.head_dim == 64
                assert target.v_head_dim == 256
                assert target.n_routed_experts == 256
                assert target.num_local_experts == 256
                assert target.num_experts_per_tok == 8
                assert target.head_dtype == "float32"
                assert target.dtype == torch.bfloat16
                assert len(target.layer_types) == 78
                assert len(target.mlp_layer_types) == 78
                assert target.use_cache is True

            assert cfg.dfly_block_size == 7
            assert eos_of(cfg) == 120025

        # Pickling and dict round-trips work across vLLM worker processes.
        restored = pickle.loads(pickle.dumps(vllm_cfg))
        assert isinstance(restored, HYV4VLConfig)
        assert restored.get_text_config().vocab_size == 120832
        assert restored.eos_token_id == 120025

        from_dict = HYV4VLConfig.from_dict(vllm_cfg.to_dict())
        assert isinstance(from_dict, HYV4VLConfig)
        assert from_dict.model_type == "hy_v4_vl"
        assert from_dict.vocab_size == 120832
        assert from_dict.get_text_config().eos_token_id == 120025


def test_hy4_vl_launch_resolves_text_only_and_is_served_by_the_loop(
    monkeypatch, tmp_path
):
    """A ``hy_v4_vl`` checkpoint resolves text-only into the serving loop."""
    _register_on_a_copy(monkeypatch, None)
    model_dir = _write_hy4_vl_dir(tmp_path / "hy4_vl", nested_only=True)

    model_config = ModelConfig(
        model=str(model_dir),
        max_model_len=8192,
        skip_tokenizer_init=True,
    )
    assert isinstance(model_config.hf_config, HYV4VLConfig)
    assert model_config._model_info.supports_multimodal is False
    assert model_config.multimodal_config is None
    assert model_config.supports_multimodal_inputs is False
    assert model_config.hf_image_processor_config == {}
    assert model_config.get_vocab_size() == 120832
    assert model_config.get_hidden_size() == 6144
    assert model_config.get_head_size() == 576
    assert model_config.dtype == torch.bfloat16
    assert model_config.head_dtype == torch.float32
    assert model_config.model_arch_config.derived_max_model_len_and_key == (
        1048576.0,
        "max_position_embeddings",
    )

    module_name, class_name = HY4_TARGET.split(":")
    steps = {name: lambda self, *args: None for name in TT_DEVICE_STEP_ENGINE_METHODS}
    stand_in = types.ModuleType(module_name)
    stand_in.HYV4BoardEngine = type(
        class_name, (), {"model_capabilities": {"device_step_engine": True}, **steps}
    )
    monkeypatch.setitem(sys.modules, module_name, stand_in)
    monkeypatch.setattr(tt_platform.TTPlatform, "_tt_vllm_config", None)
    monkeypatch.setattr(
        tt_platform,
        "_resolve_standard_dp_visible_device_groups",
        lambda *args, **kwargs: None,
    )

    config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            max_model_len=8192,
            enable_chunked_prefill=False,
            async_scheduling=False,
            is_encoder_decoder=model_config.is_encoder_decoder,
        ),
        cache_config=CacheConfig(block_size=128),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )

    assert config.model_config.hf_config.architectures == [
        "TTHYV4VLForConditionalGeneration"
    ]
    assert get_tt_schedules_device_steps(config) is True
    assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
    assert config.model_config.multimodal_config is None
    assert config.model_config.supports_multimodal_inputs is False
