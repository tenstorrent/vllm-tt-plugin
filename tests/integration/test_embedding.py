# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Converted TT embedders retain model construction and upstream pooling semantics."""

from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    PoolerConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.kv_transfer import KVTransferConfig
from vllm.model_executor.layers.pooler.activations import PoolerNormalize
from vllm.model_executor.layers.pooler.seqwise.heads import EmbeddingPoolerHead
from vllm.model_executor.layers.pooler.seqwise.methods import LastPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.models.adapters import as_embedding_model
from vllm.pooling_params import PoolingParams
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)

from tests.support.platform import LOCAL_MODEL_CONFIG, stub_model_resolution
from vllm_tt_plugin.exceptions import VTTValueError
from vllm_tt_plugin.loader import TTModelLoader
from vllm_tt_plugin.model_runner import TTModelRunner


class _Generator:
    """A TT factory whose constructor differs from upstream model constructors."""

    model_capabilities = {
        "supports_chunked_prefill": True,
        "supports_prefix_caching": True,
    }

    def __init__(self, mesh: object, max_batch_size: int) -> None:
        """Remember the borrowed mesh and engine capacity."""
        self.mesh = mesh
        self.max_batch_size = max_batch_size
        self.calls: list[dict[str, object]] = []

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config: object,
        mesh: object,
        max_batch_size: int,
        **kwargs: object,
    ) -> "_Generator":
        """Construct the class using the ordinary TT factory convention."""
        return cls(mesh, max_batch_size)

    def prefill_forward(self, tokens: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Return the last real token's hidden state, with no vocabulary logits."""
        self.calls.append(kwargs)
        last = float(tokens[0, -1])
        return torch.tensor([[last, 2.0, 3.0, 4.0]])


class _EmbeddingSetup(NamedTuple):
    """Keep the initialized TT adapter and its configuration in named fields."""

    model: _Generator
    config: SimpleNamespace


@pytest.fixture
def embedding(monkeypatch: pytest.MonkeyPatch) -> _EmbeddingSetup:
    """Load a converted TT model through vLLM resolution and the real TT loader."""
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            convert_type="embed",
            hf_config=SimpleNamespace(architectures=["TTExampleForCausalLM"]),
            max_model_len=256,
            pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
            registry=SimpleNamespace(
                resolve_model_cls=Mock(
                    return_value=(_Generator, "TTExampleForCausalLM")
                )
            ),
        ),
        device_config=SimpleNamespace(device=object()),
    )
    monkeypatch.setattr("vllm_tt_plugin.loader.get_tt_config", lambda _: {})
    monkeypatch.setattr("vllm_tt_plugin.loader.get_tt_data_parallel_size", lambda _: 1)
    monkeypatch.setattr("vllm_tt_plugin.loader.get_tt_max_batch_size", lambda _: 4)
    monkeypatch.setattr(
        "vllm_tt_plugin.loader.get_model_architecture",
        lambda _: (as_embedding_model(_Generator), "TTExampleForCausalLM"),
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.loader.pooler_for_embed",
        lambda _: SequencePooler(
            pooling=LastPool(),
            head=EmbeddingPoolerHead(activation=PoolerNormalize()),
        ),
    )
    model = TTModelLoader(LoadConfig()).load_model(config, config.model_config)
    return _EmbeddingSetup(model=model, config=config)


def test_conversion_preserves_the_tt_factory(
    embedding: _EmbeddingSetup,
) -> None:
    """Embedding conversion constructs the original TT class and supplies its pooler."""
    model, config = embedding.model, embedding.config
    assert type(model) is _Generator
    assert model.mesh is config.device_config.device
    assert model.max_batch_size == 4
    assert model.pooler.get_supported_tasks() == {"embed"}


@pytest.mark.parametrize("pooling_type", ["MEAN", "CLS", None])
def test_conversion_rejects_pooling_that_needs_other_tokens(
    embedding: _EmbeddingSetup,
    pooling_type: str | None,
) -> None:
    """Last-token readback cannot silently substitute for mean or CLS pooling."""
    config = embedding.config
    config.model_config.pooler_config.seq_pooling_type = pooling_type
    with pytest.raises(VTTValueError):
        TTModelLoader(LoadConfig()).load_model(config, config.model_config)


@pytest.mark.parametrize("pooling_type", ["LAST", "MEAN", "CLS"])
def test_explicit_conversion_preserves_a_native_pooler(
    embedding: _EmbeddingSetup,
    monkeypatch: pytest.MonkeyPatch,
    pooling_type: str,
) -> None:
    """A native pooling adapter keeps its own constructor and pooling operation."""
    original, config = embedding.model, embedding.config

    class Native(_Generator):
        """A native TT pooling adapter with its own factory and constructor."""

        is_pooling_model = True

        def __init__(self, mesh: object, max_batch_size: int) -> None:
            """Retain the model-owned pooler during factory construction."""
            super().__init__(mesh, max_batch_size)
            self.pooler = original.pooler

    config.model_config.pooler_config.seq_pooling_type = pooling_type
    config.model_config.registry.resolve_model_cls.return_value = (Native, "native")
    monkeypatch.setattr(
        "vllm_tt_plugin.loader.get_model_architecture",
        lambda _: (as_embedding_model(Native), "native"),
    )
    model = TTModelLoader(LoadConfig()).load_model(config, config.model_config)

    assert type(model) is Native
    assert model.pooler is original.pooler


def _pooling_launch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunked_prefill: bool = True,
    parallel_config: ParallelConfig | None = None,
    kv_transfer_config: KVTransferConfig | None = None,
    pooling_type: str | None = "LAST",
    model_class: type = _Generator,
) -> VllmConfig:
    """Run real pooling admission with a local checkpoint and TT adapter double."""
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        runner="pooling",
        convert="embed",
        dtype="float16",
        skip_tokenizer_init=True,
    )
    model_config.pooler_config.seq_pooling_type = pooling_type

    with stub_model_resolution(), monkeypatch.context() as resolution:
        resolution.setattr(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            lambda _: (as_embedding_model(model_class), "TTQwen2ForCausalLM"),
        )
        resolution.setattr(
            model_config.registry,
            "resolve_model_cls",
            lambda *args, **kwargs: (model_class, "TTQwen2ForCausalLM"),
        )
        return VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=False,
                enable_chunked_prefill=chunked_prefill,
                max_num_batched_tokens=model_config.max_model_len,
                max_num_scheduled_tokens=128,
                long_prefill_token_threshold=128,
            ),
            cache_config=CacheConfig(block_size=128, enable_prefix_caching=True),
            parallel_config=parallel_config or ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
            kv_transfer_config=kv_transfer_config,
        )


@pytest.mark.parametrize("chunked_prefill", [True, False], ids=["enabled", "disabled"])
def test_pooling_admission_requires_uncached_whole_prompts(
    monkeypatch: pytest.MonkeyPatch,
    chunked_prefill: bool,
) -> None:
    """Pooling admits a whole prompt even when chunking was initially disabled."""
    config = _pooling_launch(monkeypatch, chunked_prefill=chunked_prefill)

    assert config.cache_config.enable_prefix_caching is False
    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.long_prefill_token_threshold == 0
    assert (
        config.scheduler_config.max_num_batched_tokens
        >= config.model_config.max_model_len
    )
    assert (
        config.scheduler_config.max_num_scheduled_tokens
        >= config.model_config.max_model_len
    )


def test_pooling_admission_rejects_folded_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folding DP into lanes cannot bypass the pooling cache-routing restriction."""
    monkeypatch.setattr(
        _Generator,
        "model_capabilities",
        {**_Generator.model_capabilities, "folds_dp_into_lanes": True},
    )
    monkeypatch.setattr(
        "vllm.config.parallel.get_open_ports_list",
        lambda count: list(range(30000, 30000 + count)),
    )
    parallel = ParallelConfig(data_parallel_size=2, data_parallel_size_local=2)

    with pytest.raises(ValidationError) as error:
        _pooling_launch(monkeypatch, parallel_config=parallel)

    assert isinstance(error.value.errors()[0]["ctx"]["error"], VTTValueError)
    assert parallel.data_parallel_size == 1


def test_pooling_admission_rejects_kv_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pooling cannot admit connectors whose transfer lifecycle it never executes."""
    transfer = KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both")

    with pytest.raises(ValidationError) as error:
        _pooling_launch(monkeypatch, kv_transfer_config=transfer)

    assert isinstance(error.value.errors()[0]["ctx"]["error"], VTTValueError)


@pytest.mark.parametrize("pooling_type", ["MEAN", "CLS", None])
def test_conversion_requires_last_pooling_during_platform_admission(
    monkeypatch: pytest.MonkeyPatch, pooling_type: str | None
) -> None:
    """Invalid conversion fails during configuration, before workers open hardware."""
    with pytest.raises(ValidationError) as error:
        _pooling_launch(monkeypatch, pooling_type=pooling_type)

    assert isinstance(error.value.errors()[0]["ctx"]["error"], VTTValueError)


def test_native_pooling_keeps_its_pooling_method_during_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conversion's LAST restriction excludes native TT pooling adapters."""

    class Native(_Generator):
        """Represent an adapter supplying its own pooler."""

        is_pooling_model = True

    config = _pooling_launch(monkeypatch, pooling_type="MEAN", model_class=Native)

    assert config.model_config.pooler_config.seq_pooling_type == "MEAN"


def test_converted_embedding_rejects_multiple_kv_groups_before_allocation(
    embedding: _EmbeddingSetup,
) -> None:
    """Unsupported conversion layouts fail before input buffers or KV allocation."""
    spec = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=4, dtype=torch.float32
    )
    cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[f"model.layers.{i}.self_attn"], kv_cache_spec=spec
            )
            for i in range(2)
        ],
    )
    runner = TTModelRunner.__new__(TTModelRunner)
    runner.model_config = embedding.config.model_config
    runner.model = embedding.model
    runner._allocate_kv_caches = Mock()

    with pytest.raises(VTTValueError):
        runner.initialize_kv_cache(cache_config)

    runner._allocate_kv_caches.assert_not_called()


@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "raw"])
@pytest.mark.parametrize("truncate", [False, True], ids=["full", "mixed-dimensions"])
def test_embeddings_use_last_hidden_states_and_per_request_dimensions(
    embedding: _EmbeddingSetup,
    normalize: bool,
    truncate: bool,
) -> None:
    """Mixed prompt lengths and dimensions preserve row order and head semantics."""
    model, config = embedding.model, embedding.config
    prompts = [[7, 8, 9], [5]]
    reqs = []
    for i, prompt in enumerate(prompts):
        params = PoolingParams(
            task="embed",
            dimensions=2 if truncate and i == 0 else None,
            use_activation=normalize,
        )
        params.verify(
            SimpleNamespace(
                pooler_config=config.model_config.pooler_config,
                is_matryoshka=True,
                matryoshka_dimensions=None,
                served_model_name="example",
                embedding_size=4,
            )
        )
        reqs.append(
            SimpleNamespace(
                req_id=str(i),
                prompt_token_ids=prompt,
                pooling_params=params,
                num_computed_tokens=0,
                mm_features=[],
                block_ids=([17 + i],),
            )
        )

    step = SimpleNamespace(
        scheduled_new_reqs=reqs,
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={r.req_id: len(r.prompt_token_ids) for r in reqs},
    )
    cache = object()
    runner = SimpleNamespace(
        runs_pooling=True,
        model=model,
        model_config=config.model_config,
        kv_caches=cache,
        max_num_blocks_per_req=8,
    )
    out = TTModelRunner.execute_model(runner, step)

    assert out.req_ids == ["0", "1"]
    assert out.sampled_token_ids == [[], []]
    assert isinstance(out.pooler_output, list)

    expected_rows = [
        torch.tensor([9.0, 2.0, 3.0, 4.0]),
        torch.tensor([5.0, 2.0, 3.0, 4.0]),
    ]
    if truncate:
        expected_rows[0] = expected_rows[0][:2]
    for actual, expected in zip(out.pooler_output, expected_rows):
        if normalize:
            expected = torch.nn.functional.normalize(expected, dim=0)
        torch.testing.assert_close(actual, expected)

    assert len(model.calls) == 2
    for i, call in enumerate(model.calls):
        assert call["return_hidden_states"] is True
        assert call["kv_cache"] is cache
        assert call["page_table"][0, 0].item() == 17 + i
        assert call["prompt_lens"] == [len(prompts[i])]
