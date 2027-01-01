# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host tests for ``MambaSpec`` KV cache groups on TT.

The fake hybrid model has the per-device layout of Qwen3.6-27B at TP=4: 64
decoder layers, every fourth one full attention (16 layers, 1 KV head of 256,
bf16) and the rest gated delta network layers (48 layers, conv history
3 x 2560 bf16 and recurrent state 12 x 128 x 128 fp32). vLLM groups them into
three Mamba groups and one attention group of 16 layers each and overlays all
four groups on the same memory, so the i-th layer of every group shares one
layer slot.

The KV cache configs come from vLLM's own planner (``get_kv_cache_configs``),
so the tests also pin the vLLM behavior the TT runner relies on.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlockCopy,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin.config import store_tt_lane_count, store_tt_output_tokens_per_step
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.worker import (
    _available_kv_cache_memory_bytes_for_num_blocks,
    get_num_available_blocks_tt,
)

NUM_LAYERS = 64
NUM_SLOTS = 16
BLOCK_SIZE = 1024
MAX_MODEL_LEN = 20_000
MAX_BATCH = 32
GDN_SHAPES = ((3, 2560), (12, 128, 128))
GDN_DTYPES = (torch.bfloat16, torch.float32)


def _is_attention(layer: int) -> bool:
    return layer % 4 == 3


def _layer_specs(attention_block_size: int = BLOCK_SIZE, **mamba_kwargs) -> dict:
    attention = FullAttentionSpec(
        block_size=attention_block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
    )
    mamba_kwargs = {"mamba_cache_mode": "none", **mamba_kwargs}
    # Upstream resolves mamba_block_size to max_model_len in mode none.
    mamba_kwargs.setdefault(
        "block_size",
        MAX_MODEL_LEN if mamba_kwargs["mamba_cache_mode"] == "none" else BLOCK_SIZE,
    )
    gdn = MambaSpec(shapes=GDN_SHAPES, dtypes=GDN_DTYPES, **mamba_kwargs)
    return {
        (
            f"model.layers.{i}.self_attn"
            if _is_attention(i)
            else f"model.layers.{i}.linear_attn"
        ): (attention if _is_attention(i) else gdn)
        for i in range(NUM_LAYERS)
    }


class _CacheConfig(SimpleNamespace):
    enable_extensible_kv_cache: bool = False

    def get_resolved_kv_cache_layout(self):
        return KVCacheLayout[self.kv_cache_layout]


def _vllm_config(mamba_cache_mode: str = "none") -> SimpleNamespace:
    """The fields vLLM's KV planner, the TT sizing and the runner read."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model="hybrid-mamba-test",
            supports_kv_cache_grouping=False,
            max_model_len=MAX_MODEL_LEN,
            original_max_model_len=MAX_MODEL_LEN,
            get_sliding_window=lambda: None,
            is_encoder_decoder=False,
            is_multimodal_model=False,
            uses_mrope=False,
            hf_config=SimpleNamespace(model_type="hybrid-mamba-test"),
            get_vocab_size=lambda: 32,
            logits_processors=None,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=MAX_BATCH,
            max_num_batched_tokens=MAX_MODEL_LEN,
            disable_hybrid_kv_cache_manager=False,
            async_scheduling=False,
            enable_chunked_prefill=True,
        ),
        lora_config=None,
        load_config=None,
        observability_config=None,
        device_config=None,
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        cache_config=_CacheConfig(
            block_size=64,
            num_gpu_blocks_override=None,
            kv_cache_layout=KVCacheLayout.LBNHC.name,
            prefix_cache_retention_interval=0,
            mamba_cache_mode=mamba_cache_mode,
            # As vLLM resolves it for an architecture with Mamba layers.
            mamba_block_size=64 if mamba_cache_mode != "none" else MAX_MODEL_LEN,
            enable_prefix_caching=mamba_cache_mode != "none",
            prefix_match_unit=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        additional_config={},
        speculative_config=None,
        num_prefill_lookahead_tokens=0,
        kv_transfer_config=None,
        max_in_flight_tokens=MAX_MODEL_LEN,
    )


def _model_class(specs: dict, max_tokens_all_users: int):
    class HybridMambaModel:
        @staticmethod
        def get_max_tokens_all_users(**_kwargs):
            return max_tokens_all_users

        @staticmethod
        def get_kv_cache_spec(_config):
            return specs

    return HybridMambaModel


def _num_blocks(cfg, specs: dict, max_tokens_all_users: int) -> int:
    with patch(
        "vllm_tt_plugin.worker.get_model_architecture",
        return_value=(_model_class(specs, max_tokens_all_users), "hybrid-mamba-test"),
    ):
        return get_num_available_blocks_tt(cfg)


def _kv_cache_config(cfg, specs: dict, num_blocks: int):
    """vLLM's own plan for ``specs`` at exactly ``num_blocks`` blocks, with the
    prefix-cache granularity that ``EngineCore`` resolves before it hands the
    config to the workers."""
    cfg.cache_config.num_gpu_blocks_override = num_blocks
    available = _available_kv_cache_memory_bytes_for_num_blocks(cfg, specs, num_blocks)
    [kv_cache_config] = get_kv_cache_configs(
        cfg, [specs], [available], get_global_kv_cache_groups(cfg, [specs])
    )
    assert kv_cache_config.num_blocks == num_blocks
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, cfg
    )
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, cfg, scheduler_block_size, hash_block_size
    )
    return kv_cache_config


class _AllocatingModel:
    """A model with the allocation hook only."""

    def __init__(self):
        self.per_layer_specs = None
        self.calls: list[tuple[str, dict]] = []

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        self.per_layer_specs = per_layer_specs
        return ["kv"]

    def prefill_forward(self, **kwargs):
        self.calls.append(("prefill_forward", kwargs))

    def decode_forward(self, **kwargs):
        self.calls.append(("decode_forward", kwargs))


class _RecordingModel(_AllocatingModel):
    """A model with every hook a MambaSpec model needs, recording each call."""

    def zero_kv_cache_blocks(self, **kwargs):
        self.calls.append(("zero_kv_cache_blocks", kwargs))


def _runner(cfg, model=None) -> TTModelRunner:
    """A runner with only the state ``initialize_kv_cache`` reads."""
    runner = TTModelRunner.__new__(TTModelRunner)
    runner.vllm_config = cfg
    runner.model_config = cfg.model_config
    runner.parallel_config = cfg.parallel_config
    runner.scheduler_config = cfg.scheduler_config
    runner.cache_config = cfg.cache_config
    runner.tt_max_batch_size = MAX_BATCH
    runner.tt_per_lane_max_num_seqs = MAX_BATCH
    runner.tt_data_parallel_size = 1
    runner.num_devices = 1
    runner.vocab_size = 32
    runner._host_logitsprocs = None
    runner._is_block_output_model = False
    runner._output_tokens_per_step = 1
    runner._mamba_groups = None
    runner.model = model if model is not None else _RecordingModel()
    return runner


# region Pool sizing


@pytest.mark.parametrize(
    ("attention_block_size", "expected_blocks"),
    [
        # Unified page = the 1 MiB attention page; the GDN page is padded to
        # it. 131072 tokens * 1024 B / 1 MiB = 128 blocks, plus one output
        # block per request (32), one state block per request in each of
        # the three GDN groups (96) and the null block.
        (1024, 128 + 32 + 96 + 1),
        # A 64-token attention page (64 KiB) does not divide the 801,792 B GDN
        # page, so vLLM pads the attention page to it: each block costs
        # 801,792 B per layer slot. ceil(131072 * 1024 / 801792) = 168.
        (64, 168 + 32 + 96 + 1),
    ],
)
def test_mamba_pool_is_sized_from_bytes_per_layer_slot(
    attention_block_size, expected_blocks
):
    """The pool holds the model's attention budget in bytes, plus GDN state.

    The token formula for attention-only models, ``max_tokens_all_users /
    cache_config.block_size``, ignores both the page padding and the GDN
    state blocks; for the 64-token case it gives 2080 blocks.
    """
    cfg = _vllm_config()
    # Short enough that one request (128 64-token blocks) stays under the
    # budget, so the admission check passes.
    cfg.model_config.max_model_len = 8192
    specs = _layer_specs(attention_block_size, block_size=8192)

    blocks = _num_blocks(cfg, specs, 131_072)

    assert blocks == expected_blocks
    # vLLM's planner reconstructs that count from the reported byte budget.
    kv_cache_config = _kv_cache_config(cfg, specs, blocks)
    assert [type(g.kv_cache_spec) for g in kv_cache_config.kv_cache_groups] == [
        MambaSpec,
        MambaSpec,
        MambaSpec,
        FullAttentionSpec,
    ]
    assert all(len(g.layer_names) == NUM_SLOTS for g in kv_cache_config.kv_cache_groups)


def test_mamba_pool_below_one_full_length_request_fails_at_startup():
    """A model budget that cannot admit one max_model_len request is rejected.

    The budget gives 1 attention block, 1 output block, 3 state blocks and the
    null block. One request needs ceil(20000 / 1024) = 20 attention blocks,
    one state block in each GDN group and the null block, plus the output
    block: 25. The pool is not grown past the budget, as it is for
    sliding-window models.
    """
    cfg = _vllm_config()
    cfg.scheduler_config.max_num_seqs = 1
    specs = _layer_specs()

    with pytest.raises(ValueError, match="holds 6 blocks.*needs 25 blocks"):
        _num_blocks(cfg, specs, 1024)

    # A budget of exactly one request at max_model_len (20 blocks) admits it:
    # the pool adds the output, state and null blocks.
    assert _num_blocks(cfg, specs, 20 * BLOCK_SIZE) == 20 + 1 + 3 + 1
    # --max-model-len -1 keeps the budget; vLLM fits the length to the pool.
    cfg.model_config.original_max_model_len = -1
    assert _num_blocks(cfg, specs, 1024) == 6


@pytest.mark.parametrize(
    ("unsupported", "match"),
    [
        ("speculative_blocks", "num_speculative_blocks=0, but the launch verifies 3"),
        ("lane_dp", "lane-DP"),
        ("block_output", "Block-output models"),
        ("cache_mode_all", r"mamba_cache_mode='all' is not supported"),
        (
            "retention_interval",
            "prefix_cache_retention_interval=4096 is not supported",
        ),
        ("dense_retention", "prefix_cache_retention_interval=None is not supported"),
        ("no_chunked_prefill", "needs chunked prefill"),
        ("align_block_size", r"differs from the attention block sizes \[64\]"),
    ],
)
def test_unsupported_mamba_launches_fail_before_the_model_loads(unsupported, match):
    """The worker sizes the pool before it loads the model and rejects there.

    A verify needs one state block per draft (``num_speculative_blocks``);
    lane-DP and block-output
    execution have no MambaSpec path, and mode ``all`` keeps a state block per
    block of tokens. In mode ``align``: a nonzero retention
    interval keeps decode-reached block boundaries, which TT has not
    validated; vLLM ends prefill chunks on block boundaries, which a model
    without chunked prefill cannot take; and a Mamba block-table column must
    cover the tokens of an attention one.
    """
    mode = "none"
    specs = _layer_specs()
    cfg = _vllm_config(mode)
    if unsupported.startswith("speculative"):
        cfg.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    elif unsupported == "lane_dp":
        store_tt_lane_count(cfg, 2)
    elif unsupported == "block_output":
        store_tt_output_tokens_per_step(cfg, 4)
    elif unsupported == "cache_mode_all":
        cfg = _vllm_config("all")
        specs = _layer_specs(mamba_cache_mode="all", block_size=BLOCK_SIZE)
    else:
        cfg = _vllm_config("align")
        specs = _layer_specs(mamba_cache_mode="align")
        if unsupported == "retention_interval":
            cfg.cache_config.prefix_cache_retention_interval = 4096
        elif unsupported == "dense_retention":
            cfg.cache_config.prefix_cache_retention_interval = None
        elif unsupported == "no_chunked_prefill":
            cfg.scheduler_config.enable_chunked_prefill = False
        elif unsupported == "align_block_size":
            specs = _layer_specs(64, mamba_cache_mode="align")

    with pytest.raises(ValueError, match=match):
        _num_blocks(cfg, specs, 131_072)


@pytest.mark.parametrize("mode", ["none", "align"])
def test_asynchronous_speculation_over_mamba_spec_is_admitted(mode):
    """The runner drains every verify and commits it before it builds the
    request's next step, so the start block is known at the build under
    asynchronous scheduling too (``test_mamba_spec_async.py`` drives it)."""
    cfg = _vllm_config(mode)
    cfg.speculative_config = SimpleNamespace(
        num_speculative_tokens=3,
        use_eagle=lambda: False,
        use_eagle_block_drop=lambda: False,
    )
    cfg.scheduler_config.async_scheduling = True
    specs = _layer_specs(
        num_speculative_blocks=3,
        **({"mamba_cache_mode": "align"} if mode == "align" else {}),
    )
    assert _num_blocks(cfg, specs, 131_072) > 0


def test_align_pool_counts_two_state_blocks_per_request_and_group():
    """In mode ``align`` a request holds its running state block and, until
    vLLM retires it, the block of its previous column in every GDN group
    (``MambaSpec.max_memory_usage_bytes``). Both groups use 1024-token blocks.
    """
    cfg = _vllm_config("align")
    cfg.model_config.max_model_len = 8192

    blocks = _num_blocks(cfg, _layer_specs(mamba_cache_mode="align"), 131_072)

    # 128 attention blocks, one output block per request (32), two state
    # blocks per request in each of the three GDN groups (192) and the null
    # block.
    assert blocks == 128 + 32 + 192 + 1


# endregion

# region Allocation


def test_gdn_layers_share_the_layer_slot_of_their_group_position():
    """Layer ``4j + k`` of every group lands in layer slot ``j``."""
    cfg = _vllm_config()
    kv_cache_config = _kv_cache_config(cfg, _layer_specs(), 256)
    model = _RecordingModel()
    runner = _runner(cfg, model)

    TTModelRunner.initialize_kv_cache(runner, kv_cache_config)

    per_layer = model.per_layer_specs
    assert len(per_layer) == NUM_LAYERS
    for layer, (shape, dtype, tensor_idx) in enumerate(per_layer):
        assert tensor_idx == layer // 4
        if _is_attention(layer):
            assert shape == (256, 1, BLOCK_SIZE, 256)
            assert dtype == torch.bfloat16
        else:
            assert (shape, dtype) == (GDN_SHAPES, GDN_DTYPES)
    # Group order follows the spec dict: the three GDN groups, then attention.
    assert runner._layer_to_group_idx == [layer % 4 for layer in range(NUM_LAYERS)]
    assert runner._mamba_groups.group_indices == (0, 1, 2)
    groups = kv_cache_config.kv_cache_groups
    assert runner._mamba_groups.layer_names == tuple(
        tuple(groups[i].layer_names) for i in (0, 1, 2)
    )


def test_mamba_page_tables_are_sized_from_groups_and_padded_to_8_columns():
    """The page-table width comes from the group block sizes, rounded to 8.

    ``cache_config.block_size`` (64) is no group's block size here; it would
    give ceil(20000 / 64) = 313 columns. A one-row table is padded to the
    warmup shape once per kv_cache_group: the group's layers get one tensor.
    """
    cfg = _vllm_config()
    kv_cache_config = _kv_cache_config(cfg, _layer_specs(), 256)
    runner = _runner(cfg)

    TTModelRunner.initialize_kv_cache(runner, kv_cache_config)

    # ceil(20000 / 1024) = 20, padded to 24.
    assert runner.max_num_blocks_per_req == 24
    per_group = runner.input_batch.block_tables_for_rows(
        [0], runner.max_num_blocks_per_req
    )
    per_group = [torch.full_like(t, g + 1) for g, t in enumerate(per_group)]
    per_layer = TTModelRunner._block_tables_per_layer(runner, per_group)
    assert len(per_layer) == NUM_LAYERS
    assert {tuple(t.shape) for t in per_layer} == {(MAX_BATCH, 24)}
    groups = runner._layer_to_group_idx
    first = {g: per_layer[groups.index(g)] for g in set(groups)}
    assert all(t is first[g] for t, g in zip(per_layer, groups))
    assert len({id(t) for t in per_layer}) == len(first)
    for g, t in first.items():  # the group's own row, zero padding below it
        assert torch.equal(t[:1], per_group[g]) and not t[1:].any()


def test_attention_only_page_table_width_is_unchanged():
    """Without MambaSpec groups the width stays min(cdiv(len, bs), blocks)."""
    cfg = _vllm_config()
    common = dict(block_size=64, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
    specs = {
        f"model.layers.{i}.self_attn": (
            FullAttentionSpec(**common)
            if i % 2
            else SlidingWindowSpec(**common, sliding_window=512)
        )
        for i in range(4)
    }
    kv_cache_config = _kv_cache_config(cfg, specs, 1000)
    runner = _runner(cfg)
    runner.model_config.get_num_layers_by_block_type = lambda *_: 4

    TTModelRunner.initialize_kv_cache(runner, kv_cache_config)

    assert runner._mamba_groups is None
    # ceil(20000 / 64) = 313, not a multiple of 8, kept as before.
    assert runner.max_num_blocks_per_req == 313


@pytest.mark.parametrize(
    ("mamba_kwargs", "match"),
    [
        (
            dict(num_speculative_blocks=1),
            "num_speculative_blocks=1, but the launch verifies 0 speculative",
        ),
        (
            dict(num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=64),
            "prefill checkpoints need mode 'align'",
        ),
        # MambaManager would hold one state block per 1024 tokens.
        (dict(block_size=BLOCK_SIZE), "below max_model_len"),
        (dict(mamba_cache_mode="align"), "must use the resolved cache mode"),
    ],
)
def test_unsupported_mamba_specs_fail_at_kv_cache_init(mamba_kwargs, match):
    cfg = _vllm_config()
    kv_cache_config = _kv_cache_config(cfg, _layer_specs(**mamba_kwargs), 256)

    with pytest.raises(ValueError, match=match):
        TTModelRunner.initialize_kv_cache(_runner(cfg), kv_cache_config)


def test_lane_dp_rejects_mamba_groups_at_kv_cache_init():
    cfg = _vllm_config()
    kv_cache_config = _kv_cache_config(cfg, _layer_specs(), 256)
    store_tt_lane_count(cfg, 2)

    with pytest.raises(ValueError, match="lane-DP"):
        TTModelRunner.initialize_kv_cache(_runner(cfg), kv_cache_config)


def test_gdn_layer_without_an_attention_layer_in_its_slot_is_rejected():
    """A layer slot that holds GDN state but no attention layer is rejected.

    15 attention layers and 10 GDN layers: vLLM uses groups of 10 layers, so
    the attention layers split into groups of 8 and 7 and the GDN layers at
    group positions 8 and 9 have no attention layer in their slot to size its
    buffer.
    """
    cfg = _vllm_config()
    specs = _layer_specs()
    attention = specs["model.layers.3.self_attn"]
    gdn = specs["model.layers.0.linear_attn"]
    specs = {
        **{f"model.layers.{i}.self_attn": attention for i in range(15)},
        **{f"model.layers.{i}.linear_attn": gdn for i in range(15, 25)},
    }
    kv_cache_config = _kv_cache_config(cfg, specs, 256)
    assert [len(g.layer_names) for g in kv_cache_config.kv_cache_groups] == [8, 7, 10]

    with pytest.raises(ValueError, match="share no buffer with an attention layer"):
        TTModelRunner.initialize_kv_cache(_runner(cfg), kv_cache_config)


# endregion


def test_mamba_models_must_implement_zero_kv_cache_blocks():
    """vLLM asks to zero new attention blocks whenever Mamba layers exist."""
    cfg = _vllm_config()
    kv_cache_config = _kv_cache_config(cfg, _layer_specs(), 256)

    with pytest.raises(ValueError, match="zero_kv_cache_blocks"):
        TTModelRunner.initialize_kv_cache(
            _runner(cfg, _AllocatingModel()), kv_cache_config
        )


# region State blocks, page table and zeroing


def test_state_blocks_match_upstream_selection():
    """``step_state`` picks the block upstream ``mamba_get_block_table_tensor``
    hands the GDN kernel in mode none, and block 0 for padding rows."""
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    from vllm_tt_plugin.mamba_state import MambaCacheGroups

    spec = _layer_specs()["model.layers.0.linear_attn"]
    tables = [
        torch.arange(1, 4 * 24 + 1, dtype=torch.int32).reshape(4, 24) + 100 * g
        for g in range(2)
    ]
    groups = MambaCacheGroups(
        group_indices=(0, 1),
        layer_names=(("model.layers.0.linear_attn",), ("model.layers.1.linear_attn",)),
        attention_group_index=2,
        mamba_cache_mode="none",
        block_size=MAX_MODEL_LEN,
    )
    computed, scheduled = [0, 1000, 19_999], [1, 24, 1]

    state = groups.step_state(tables, ["a", "b", "c"], computed, scheduled, num_rows=6)

    seq_lens = torch.tensor([1, 1024, 20_000, 0])
    for g, group in enumerate(state.groups):
        upstream = mamba_get_block_table_tensor(tables[g], seq_lens, spec, "none")
        assert group.windows.dtype == torch.int32
        assert group.windows.shape == (6, 1)
        assert group.windows[:3, 0].tolist() == upstream[:3, 0].tolist()
        assert group.windows[3:, 0].tolist() == [0, 0, 0]
        # The request's one block holds its start state too; a row at
        # position 0 has none.
        assert group.start_blocks.shape == (6,)
        assert group.start_blocks.tolist() == [0, *upstream[1:3, 0].tolist(), 0, 0, 0]
    # A scheduled row without a state block is a bookkeeping fault.
    tables[1][2, 0] = 0
    with pytest.raises(RuntimeError, match="request c has no state block"):
        groups.step_state(tables, ["a", "b", "c"], computed, scheduled, num_rows=6)


def _align_groups(num_groups=1, alignment=None):
    from vllm_tt_plugin.mamba_state import MambaCacheGroups

    return MambaCacheGroups(
        group_indices=tuple(range(num_groups)),
        layer_names=tuple(
            (f"model.layers.{g}.linear_attn",) for g in range(num_groups)
        ),
        attention_group_index=num_groups,
        mamba_cache_mode="align",
        block_size=BLOCK_SIZE,
        prefill_checkpoint_alignment=alignment,
        # What EngineCore resolves when every group has one block size.
        hash_block_size=BLOCK_SIZE,
        cache_hit_alignment_tokens=BLOCK_SIZE,
    )


@pytest.mark.parametrize(
    ("computed", "scheduled", "row", "start", "dest"),
    [
        # A new request: no start state, the running state of 2500 tokens in
        # column 2. vLLM leaves block 0 in the columns the step passes.
        (0, 2500, [0, 0, 30], 0, 30),
        # A prefix hit on the state after 2048 tokens in column 1: read it,
        # write the state after 2500 tokens into column 2.
        (2048, 452, [0, 21, 30], 21, 30),
        # A hit on the state after 2048 tokens, with a chunk that passes the
        # 3072 boundary: column 2 stays the null block.
        (2048, 2048, [0, 21, 0, 40], 21, 40),
        # Decode inside column 2: the running block updated in place.
        (2600, 1, [0, 21, 30], 30, 30),
        # The decode that crosses into column 3 reads column 2's block.
        (3072, 1, [0, 0, 30, 40], 30, 40),
        # And the one after it reads the block it wrote.
        (3073, 1, [0, 0, 30, 40], 40, 40),
    ],
)
def test_align_mode_reads_the_previous_column_and_writes_the_running_one(
    computed, scheduled, row, start, dest
):
    """In mode ``align`` the start state is the running state of the
    request's previous step, in column ``(computed - 1) // block_size``, and
    the end state goes to column ``(computed + scheduled - 1) // block_size``.
    Upstream ``mamba_get_block_table_tensor`` selects the same destination;
    upstream ``preprocess_mamba`` copies the start state there first, the TT
    runner names both blocks instead."""
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    table = torch.zeros((1, 24), dtype=torch.int32)
    table[0, : len(row)] = torch.tensor(row, dtype=torch.int32)

    state = _align_groups().step_state(
        [table, table], ["a"], [computed], [scheduled], num_rows=2
    )

    [group] = state.groups
    assert group.windows[:, 0].tolist() == [dest, 0]
    assert group.start_blocks.tolist() == [start, 0]
    spec = _layer_specs(mamba_cache_mode="align")["model.layers.0.linear_attn"]
    upstream = mamba_get_block_table_tensor(
        table, torch.tensor([computed + scheduled]), spec, "align"
    )
    assert upstream[0, 0] == dest


@pytest.mark.parametrize(
    ("computed", "scheduled", "row", "match"),
    [
        (2048, 452, [0, 0, 30], "holds the null block 0 instead of its start"),
        (0, 2500, [0, 21, 30], "that the model does not write"),
        (2048, 2048, [0, 21, 0, 0], "request a has no state block"),
        (0, 30_000, [5], "need state block-table columns"),
    ],
)
def test_align_mode_rejects_rows_vllm_did_not_allocate_as_expected(
    computed, scheduled, row, match
):
    """A missing start block, a block in a column the step passes without
    writing it, a missing destination block and a column past the table all
    fail before the forward."""
    table = torch.zeros((1, 24), dtype=torch.int32)
    table[0, : len(row)] = torch.tensor(row, dtype=torch.int32)

    with pytest.raises(RuntimeError, match=match):
        _align_groups().step_state(
            [table, table], ["a"], [computed], [scheduled], num_rows=1
        )


def _table(row) -> torch.Tensor:
    table = torch.zeros((1, 24), dtype=torch.int32)
    table[0, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return table


@pytest.mark.parametrize(
    ("computed", "scheduled", "row", "checkpoint"),
    [
        # One unchunked prefill of 2500 tokens: vLLM reserves column 1 for the
        # state after 2048 tokens, the prompt's last block boundary.
        (0, 2500, [0, 21, 30], (2048, 21)),
        # After a prefix hit on 2048 tokens, a prompt of 4000: the state after
        # 3072 tokens in column 2.
        (2048, 1952, [0, 11, 21, 30], (3072, 21)),
        # vLLM declined the checkpoint (a chunk that does not reach the end of
        # the prefill): the column holds the null block, and the row writes
        # none.
        (0, 2500, [0, 0, 30], None),
        # The rule allows none: the chunk starts one block below its end.
        (2048, 452, [0, 11, 30], None),
    ],
)
def test_prefill_checkpoints_follow_vllms_rule_and_its_reservation(
    computed, scheduled, row, checkpoint
):
    """A row writes a checkpoint where vLLM's rule
    (``compute_mamba_prefill_checkpoints``) places one and vLLM reserved its
    block; the state inputs carry no checkpoint fields otherwise."""
    groups = _align_groups(2, alignment=64)
    tables = [_table(row), _table([b + 100 if b else 0 for b in row])]

    state = groups.step_state(tables, ["a"], [computed], [scheduled], num_rows=2)

    if checkpoint is None:
        assert state.checkpoint_positions is None
        assert [g.checkpoint_blocks for g in state.groups] == [None, None]
        return
    position, block = checkpoint
    assert state.checkpoint_positions.tolist() == [[position], [0]]
    assert [g.checkpoint_blocks.tolist() for g in state.groups] == [
        [[block], [0]],
        [[block + 100], [0]],
    ]


def test_prefill_checkpoint_blocks_vllm_reserved_unlike_the_rule_fail():
    """A reserved block the rule does not name would stay unwritten while
    vLLM caches it; groups that disagree cannot share one position."""
    with pytest.raises(RuntimeError, match=r"allocated blocks in columns \[1\]"):
        _align_groups(alignment=None).step_state(
            [_table([0, 21, 30])], ["a"], [0], [2500], num_rows=1
        )
    with pytest.raises(RuntimeError, match="checkpoint block in block-table column 1"):
        _align_groups(2, alignment=64).step_state(
            [_table([0, 21, 30]), _table([0, 0, 130])], ["a"], [0], [2500], num_rows=1
        )


def _live_runner(cfg, specs, model) -> TTModelRunner:
    """A runner built by ``TTModelRunner.__init__``, KV cache initialized."""
    runner = TTModelRunner(
        vllm_config=cfg,
        mesh_device=None,
        trace_mode="none",
        enable_model_warmup=False,
        num_devices=1,
    )
    runner.model = model
    runner.initialize_kv_cache(_kv_cache_config(cfg, specs, 256))
    return runner


def _new_request(
    req_id: str, prompt_len: int, block_ids, num_computed_tokens: int = 0
) -> NewRequestData:
    prompt = list(range(1, prompt_len + 1))
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prefill_token_ids=list(prompt),
    )


def _step(
    num_scheduled: dict[str, int],
    new=(),
    cached=(),
    zero=None,
    copies=None,
) -> SchedulerOutput:
    """``cached`` holds ``(req_id, num_computed_tokens, new_block_ids)``."""
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = list(new)
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=[req_id for req_id, _, _ in cached],
        new_token_ids=[[] for _ in cached],
        new_block_ids=[block_ids for _, _, block_ids in cached],
        num_computed_tokens=[computed for _, computed, _ in cached],
        num_output_tokens=[0 for _ in cached],
    )
    output.num_scheduled_tokens = dict(num_scheduled)
    output.total_num_scheduled_tokens = sum(num_scheduled.values())
    output.new_block_ids_to_zero = zero
    output.kv_cache_block_copies = copies
    return output


def _group_state(model_input, layer: int):
    """The ``MambaGroupState`` whose layers include GDN layer ``layer``."""
    name = f"model.layers.{layer}.linear_attn"
    [group] = [g for g in model_input.mamba_state.groups if name in g.layer_names]
    return group


def _state_ids(model_input, layer: int) -> list[int]:
    return _group_state(model_input, layer).windows[:, 0].tolist()


def _zeroed(model) -> list[list[int]]:
    return [
        kwargs["block_ids"]
        for name, kwargs in model.calls
        if name == "zero_kv_cache_blocks"
    ]


def test_prefill_and_decode_get_each_rows_state_block_per_group():
    """Requests A and B prefill, then decode.

    Every GDN layer's group gets the block of that group for each row, and the
    padding rows get the null block 0. vLLM lists the new attention blocks in
    ``new_block_ids_to_zero``, and the runner hands the model the whole list
    before the step.
    """
    cfg = _vllm_config()
    model = _RecordingModel()
    runner = _live_runner(cfg, _layer_specs(), model)
    # Group order: GDN groups 0, 1, 2, then attention group 3.
    blocks_a = ([10], [11], [12], [20, 21])
    blocks_b = ([30], [31], [32], [40])

    prefill = runner.build_model_input(
        _step(
            {"a": 1500, "b": 700},
            new=[_new_request("a", 1500, blocks_a), _new_request("b", 700, blocks_b)],
            zero=[20, 21, 40],
        ),
    )

    assert model.calls == [
        ("zero_kv_cache_blocks", {"kv_cache": ["kv"], "block_ids": [20, 21, 40]})
    ]
    groups = runner.kv_cache_config.kv_cache_groups
    assert [g.layer_names for g in prefill.mamba_state.groups] == [
        tuple(groups[i].layer_names) for i in (0, 1, 2)
    ]
    for layer in range(NUM_LAYERS):
        if _is_attention(layer):
            continue
        group = layer % 4
        assert _group_state(prefill, layer).windows.shape == (MAX_BATCH, 1)
        ids = _state_ids(prefill, layer)
        assert ids[:2] == [blocks_a[group][0], blocks_b[group][0]]
        assert set(ids[2:]) == {0}

    # Both prompts end in this step.
    assert prefill.mamba_state.intermediate_prefill_mask.tolist() == [
        False,
        False,
    ] + [True] * (MAX_BATCH - 2)
    runner.submit_prefill(prefill, [2])
    name, kwargs = model.calls[-1]
    assert name == "prefill_forward"
    assert kwargs["mamba_state"] is prefill.mamba_state

    decode = runner.build_model_input(
        _step({"a": 1, "b": 1}, cached=[("a", 1500, None), ("b", 700, None)]),
    )
    assert decode.prompt_lens is None
    assert decode.mamba_state.intermediate_prefill_mask is None
    assert _state_ids(decode, 0)[:2] == [10, 30]
    assert _state_ids(decode, 6)[:2] == [12, 32]
    runner.async_decode.submit_decode(decode, read_from_device=True)
    name, kwargs = model.calls[-1]
    assert name == "decode_forward"
    assert kwargs["mamba_state"] is decode.mamba_state
    assert _zeroed(model) == [[20, 21, 40]]


def _two_group_attention_specs() -> dict:
    """Full and sliding-window attention layers, which vLLM puts in two groups."""
    common = dict(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
    )
    return {
        f"model.layers.{i}.self_attn": (
            FullAttentionSpec(**common)
            if i % 2
            else SlidingWindowSpec(**common, sliding_window=2 * BLOCK_SIZE)
        )
        for i in range(4)
    }


@pytest.mark.parametrize(
    "specs",
    [
        pytest.param(_two_group_attention_specs(), id="hybrid-attention"),
        pytest.param(_layer_specs(), id="mamba"),
    ],
)
@pytest.mark.parametrize(
    ("buckets", "num_live", "expected_rows"),
    [
        pytest.param((1, MAX_BATCH), 1, 1, id="smallest-bucket"),
        pytest.param((1, 8, MAX_BATCH), 3, 8, id="padded-to-middle-bucket"),
        pytest.param((1, MAX_BATCH), 2, MAX_BATCH, id="full-batch-bucket"),
        pytest.param(None, 1, MAX_BATCH, id="no-buckets"),
    ],
)
def test_decode_per_layer_inputs_have_the_bucket_row_count(
    specs: dict, buckets: tuple[int, ...] | None, num_live: int, expected_rows: int
) -> None:
    """Every per-row input of one decode call has the bucket's row count.

    A model that captures one decode trace per bucket gets the shapes of that
    bucket, for hybrid attention and for ``MambaSpec`` groups. Prefill tables
    keep the full-batch row capacity.
    """
    cfg = _vllm_config()
    cfg.model_config.get_num_layers_by_block_type = lambda *_: len(specs)
    model = _RecordingModel()
    if buckets is not None:
        model.tt_supported_decode_batch_sizes = buckets
    runner = _live_runner(cfg, specs, model)
    num_groups = len(runner.kv_cache_config.kv_cache_groups)
    blocks = {
        f"r{row}": tuple([10 * (row + 1) + g] for g in range(num_groups))
        for row in range(num_live)
    }

    prefill = runner.build_model_input(
        _step(
            dict.fromkeys(blocks, 100),
            new=[_new_request(r, 100, ids) for r, ids in blocks.items()],
        )
    )
    assert {len(t) for t in prefill.block_tables_per_layer} == {MAX_BATCH}
    runner.submit_prefill(prefill, [num_live])

    decode = runner.build_model_input(
        _step(dict.fromkeys(blocks, 1), cached=[(r, 100, None) for r in blocks])
    )
    runner.async_decode.submit_decode(decode, read_from_device=True)

    name, kwargs = model.calls[-1]
    assert name == "decode_forward"
    per_layer = kwargs["page_tables_per_layer"]
    row_counts = {
        "tokens": len(kwargs["tokens"]),
        "start_pos": len(kwargs["start_pos"]),
        "page_table": len(kwargs["page_table"]),
        **{f"layer {i}": len(table) for i, table in enumerate(per_layer)},
    }
    if "mamba_state" in kwargs:
        row_counts["mamba_state"] = len(kwargs["mamba_state"].groups[0].windows)
    assert set(row_counts.values()) == {expected_rows}, row_counts
    for table, group in zip(per_layer, runner._layer_to_group_idx, strict=True):
        assert table[:num_live, 0].tolist() == [b[group][0] for b in blocks.values()]
        assert not table[num_live:].any()


def test_page_table_is_the_attention_groups_table():
    """``page_table`` is an attention table although group 0 is a GDN group.

    vLLM orders the groups by spec, so the GDN groups come first here. A model
    that reads ``page_table`` for attention must get the attention group's
    rows in prefill and in decode.
    """
    cfg = _vllm_config()
    model = _RecordingModel()
    runner = _live_runner(cfg, _layer_specs(), model)
    assert isinstance(
        runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec, MambaSpec
    )
    attention_group = 3
    blocks_a = ([10], [11], [12], [20, 21])
    blocks_b = ([30], [31], [32], [40])

    prefill = runner.build_model_input(
        _step(
            {"a": 1500, "b": 700},
            new=[_new_request("a", 1500, blocks_a), _new_request("b", 700, blocks_b)],
        ),
    )
    runner.submit_prefill(prefill, [2])
    decode = runner.build_model_input(
        _step({"a": 1, "b": 1}, cached=[("a", 1500, None), ("b", 700, None)]),
    )
    runner.async_decode.submit_decode(decode, read_from_device=True)

    forwards = [kwargs for name, kwargs in model.calls if name.endswith("_forward")]
    assert len(forwards) == 2
    for model_input, kwargs in zip((prefill, decode), forwards):
        page_table = kwargs["page_table"]
        assert torch.equal(
            page_table, model_input.block_tables_per_group[attention_group]
        )
        assert page_table[0, :2].tolist() == [20, 21]
        assert page_table[1, :1].tolist() == [40]


@pytest.mark.parametrize("mode", ["none", "align"])
def test_mamba_model_refuses_block_copies(mode):
    """vLLM queues block copies only for prefix-cache hits that end inside a
    block: mode none has no prefix caching, and in mode align TT rejects the
    ``prefix_match_unit`` such a hit needs. A copy that arrives anyway fails,
    printing the copies, before any block operation, instead of being
    dropped."""
    cfg = _vllm_config(mode)
    model = _RecordingModel()
    runner = _live_runner(cfg, _layer_specs(mamba_cache_mode=mode), model)

    with pytest.raises(RuntimeError, match=r"block copies \(src, dst\) \[\(5, 6\)\]"):
        runner.build_model_input(
            _step(
                {"a": 100},
                new=[_new_request("a", 100, ([10], [11], [12], [20]))],
                zero=[20],
                copies=[KVCacheBlockCopy(src_block_id=5, dst_block_id=6)],
            ),
        )
    assert model.calls == []


def test_align_prefix_hit_reads_the_cached_block_and_writes_the_next_column():
    """A prefix hit on the state after 2048 tokens, then decode across 3072.

    Request A hits the cached state block of column 1 in each GDN group and
    prefills tokens 2048 to 2500: it reads column 1's block and writes column
    2's, with no copy. The runner zeroes the listed blocks before it builds
    the step. Decoding on, the row reads and writes column 2's block until the
    decode at position 3072, which reads column 2's block and writes column
    3's.
    """
    cfg = _vllm_config("align")
    model = _RecordingModel()
    runner = _live_runner(cfg, _layer_specs(mamba_cache_mode="align"), model)
    # Group order: GDN groups 0, 1, 2, then attention group 3.
    blocks_a = ([0, 10, 11], [0, 20, 21], [0, 30, 31], [40, 41, 42])

    prefill = runner.build_model_input(
        _step(
            {"a": 452},
            new=[_new_request("a", 2500, blocks_a, num_computed_tokens=2048)],
            zero=[42],
        ),
    )

    assert model.calls == [
        ("zero_kv_cache_blocks", {"kv_cache": ["kv"], "block_ids": [42]}),
    ]
    assert [g.start_blocks[0].item() for g in prefill.mamba_state.groups] == [
        10,
        20,
        30,
    ]
    assert [g.windows[0, 0].item() for g in prefill.mamba_state.groups] == [11, 21, 31]

    def decode(computed, new_block_ids=None):
        return runner.build_model_input(
            _step({"a": 1}, cached=[("a", computed, new_block_ids)])
        )

    steady = decode(2500)
    assert [g.start_blocks[0].item() for g in steady.mamba_state.groups] == [11, 21, 31]
    assert [g.windows[0, 0].item() for g in steady.mamba_state.groups] == [11, 21, 31]
    crossing = decode(3072, ([12], [22], [32], [43]))
    assert [g.start_blocks[0].item() for g in crossing.mamba_state.groups] == [
        11,
        21,
        31,
    ]
    assert [g.windows[0, 0].item() for g in crossing.mamba_state.groups] == [
        12,
        22,
        32,
    ]
    after = decode(3073)
    assert [g.start_blocks[0].item() for g in after.mamba_state.groups] == [12, 22, 32]


def test_attention_only_model_without_hooks_is_unchanged():
    """A model with no MambaSpec groups gets no zeroing and no ``mamba_state``."""
    cfg = _vllm_config()
    spec = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
    )
    specs = {f"model.layers.{i}.self_attn": spec for i in range(4)}
    cfg.model_config.get_num_layers_by_block_type = lambda *_: 4
    model = _AllocatingModel()
    runner = _live_runner(cfg, specs, model)

    model_input = runner.build_model_input(
        _step({"a": 100}, new=[_new_request("a", 100, ([5],))], zero=[5])
    )
    runner.submit_prefill(model_input, [1])

    assert model_input.mamba_state is None
    [(name, kwargs)] = model.calls
    assert name == "prefill_forward"
    assert "mamba_state" not in kwargs


# endregion

# region Speculative windows


def _spec_groups(mode: str, num_spec: int, alignment=None, num_groups=1):
    from vllm_tt_plugin.mamba_state import MambaCacheGroups

    return MambaCacheGroups(
        group_indices=tuple(range(num_groups)),
        layer_names=tuple(
            (f"model.layers.{g}.linear_attn",) for g in range(num_groups)
        ),
        attention_group_index=num_groups,
        mamba_cache_mode=mode,
        block_size=MAX_MODEL_LEN if mode == "none" else BLOCK_SIZE,
        prefill_checkpoint_alignment=alignment,
        hash_block_size=BLOCK_SIZE,
        cache_hit_alignment_tokens=BLOCK_SIZE,
        num_speculative_blocks=num_spec,
    )


@pytest.mark.parametrize("mode", ["none", "align"])
@pytest.mark.parametrize("num_spec", [1, 3])
def test_speculative_windows_hold_one_block_per_query_token(mode, num_spec):
    """``windows`` has ``1 + K`` columns, the blocks upstream
    ``mamba_get_block_table_tensor`` hands the GDN kernel: window column
    ``t`` takes the state after query token ``t``. A prefill, a verify inside
    a column and a verify that crosses into the next column; padding rows
    hold block 0."""
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    spec = _layer_specs(mamba_cache_mode=mode, num_speculative_blocks=num_spec)[
        "model.layers.0.linear_attn"
    ]
    table = torch.arange(1, 3 * 24 + 1, dtype=torch.int32).reshape(3, 24)
    if mode == "align":
        # vLLM leaves the column a prefill from position 0 passes empty.
        table[0, 0] = 0
    computed, scheduled = [0, 1500, 1022], [1500, 1 + num_spec, 1 + num_spec]

    state = _spec_groups(mode, num_spec).step_state(
        [table], ["a", "b", "c"], computed, scheduled, num_rows=5
    )

    [group] = state.groups
    upstream = mamba_get_block_table_tensor(
        table,
        torch.tensor([c + s for c, s in zip(computed, scheduled)]),
        spec,
        mode,
    )[:, : 1 + num_spec]
    assert group.windows.dtype == torch.int32
    assert group.windows.shape == (5, 1 + num_spec)
    assert group.windows[:3].tolist() == upstream.tolist()
    assert group.windows[3:].tolist() == [[0] * (1 + num_spec)] * 2


@pytest.mark.parametrize("mode", ["none", "align"])
@pytest.mark.parametrize(
    ("num_spec", "count", "next_scheduled"),
    [(1, a, s) for a in (1, 2) for s in (1, 2)]
    + [(3, a, s) for a in (1, 2, 3, 4) for s in (1, 4)],
)
def test_each_accepted_count_reads_its_window_column(
    mode, num_spec, count, next_scheduled
):
    """After a verify that committed ``count`` tokens the request's state is
    in that verify's window column ``count - 1``, and the next step reads it
    there, whatever that step computes.

    The verify computes positions 1022 to ``1022 + K`` with 1024-token blocks,
    so in mode ``align`` its window begins in column 1 when K = 3, past the
    boundary its tokens cross, and in column 0 when K = 1. The next step is
    an ordinary decode or another verify. Its window begins in column 0 again
    when it computes no position past 1023, and its start block can be one of
    its own window blocks. The start block
    is the one upstream ``preprocess_mamba`` reads: the source of its copy, or
    window column ``count - 1`` without a copy.
    """
    from tests.test_mamba_state_lifecycle import UpstreamAlignRunner

    row = [10, 11, 12, 13, 14, 15][: 1 + num_spec + (mode == "align")]
    table = _table(row)
    groups = _spec_groups(mode, num_spec)
    spec = _layer_specs(mamba_cache_mode=mode, num_speculative_blocks=num_spec)[
        "model.layers.0.linear_attn"
    ]
    upstream = UpstreamAlignRunner(
        SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=[])]
        ),
        [0],
    )

    def step(computed, scheduled, counts):
        state = groups.step_state(
            [table], ["a"], [computed], [scheduled], num_rows=2, accepted_counts=counts
        )
        columns = None
        if mode == "align":
            columns = upstream.columns(
                _step({"a": scheduled}, cached=[("a", computed, None)]),
                ["a"],
                {"a": SimpleNamespace(num_computed_tokens=computed, block_ids=[row])},
                {"a": counts[0]},
            )["a"]
        return state.groups[0], columns

    verify, _ = step(1022, 1 + num_spec, [1])
    after, columns = step(1022 + count, next_scheduled, [count])

    assert after.start_blocks.tolist() == [int(verify.windows[0, count - 1]), 0]
    if mode == "none":
        assert verify.windows[0].tolist() == after.windows[0].tolist() == row
        return
    source, window = columns
    assert int(after.start_blocks[0]) == row[source]
    assert int(after.windows[0, 0]) == row[window]
    assert int(verify.windows[0, 0]) == row[(1022 + num_spec) // BLOCK_SIZE]


def test_speculative_blocks_vllm_left_behind_are_not_written():
    """Between prefill chunks ``MambaManager`` moves the speculative blocks a
    chunk passes to the end of the request's row; the runner's row, which
    only grows, still lists them at their old columns too. Such a block is
    neither a prefill checkpoint nor a block the chunk passes unwritten. A
    speculative block vLLM keeps in place as a checkpoint block is one.

    K = 1, 1024-token blocks, prefill checkpoints every 64 tokens. The first
    chunk, 0 to 2048, has window columns 1 and 2. A second chunk 2048 to
    4096 that does not end the prompt: vLLM declines the checkpoint at 3072
    in column 2 and moves column 2's block 22 to column 3. A second chunk
    2048 to 3500 that ends the prompt: vLLM keeps block 22 in column 2 as the
    checkpoint block for 3072.
    """
    first = [0, 21, 22]

    def second_chunk(row, end):
        groups = _spec_groups("align", 1, alignment=64)
        groups.step_state([_table(first)], ["a"], [0], [2048], num_rows=1)
        return groups.step_state([_table(row)], ["a"], [2048], [end - 2048], num_rows=1)

    moved = second_chunk([0, 21, 22, 22, 24], 4096)
    assert moved.checkpoint_positions is None
    assert moved.groups[0].start_blocks.tolist() == [21]
    assert moved.groups[0].windows.tolist() == [[22, 24]]

    kept = second_chunk([0, 21, 22, 23, 24], 3500)
    assert kept.checkpoint_positions.tolist() == [[3072]]
    assert kept.groups[0].checkpoint_blocks.tolist() == [[22]]
    assert kept.groups[0].windows.tolist() == [[23, 24]]

    # A block past the first chunk's window in a column the chunk passes is
    # still one vLLM would cache unwritten.
    with pytest.raises(RuntimeError, match=r"allocated blocks in columns \[3\]"):
        second_chunk([0, 21, 22, 30, 31, 32, 33], 6000)
    # A window block that the row lists again later is one vLLM moved away.
    with pytest.raises(RuntimeError, match="whose block 23 vLLM moved"):
        second_chunk([0, 21, 22, 23, 24, 23], 3500)


def test_speculative_windows_are_recorded_per_request_and_forgotten():
    """The runner records each request's window and drops it for finished and
    preempted requests, whose next step starts from vLLM's placement. A
    streaming-input continuation arriving in ``scheduled_new_reqs`` without
    preemption keeps its recorded window so the next step reads its start state
    from that window and tolerates its held blocks. A count above 1 without a
    recorded window, a count outside ``[1, 1 + K]``, and a recorded request at
    position 0 fail."""
    groups = _spec_groups("align", 3)
    table = _table([10, 11, 12, 13, 14])
    groups.step_state([table], ["a"], [1022], [4], num_rows=1)
    assert groups.windows["a"] == (1, 4)

    # A streaming-input continuation reappears in scheduled_new_reqs while
    # holding its blocks (not finished, not preempted); forget must keep its
    # window so step_state reads from column 1 (block 11), not column 0.
    continuation = _step({})
    continuation.scheduled_new_reqs = [SimpleNamespace(req_id="a")]
    groups.forget(continuation)
    assert groups.windows["a"] == (1, 4)
    continued = groups.step_state([table], ["a"], [1023], [1], num_rows=1)
    assert continued.groups[0].start_blocks.tolist() == [11]

    # Preemption (even when the request resumes in scheduled_new_reqs in the
    # same step) drops the window.
    output = _step({})
    output.preempted_req_ids = {"a"}
    output.scheduled_new_reqs = [SimpleNamespace(req_id="a")]
    groups.forget(output)
    assert groups.windows == {}
    with pytest.raises(RuntimeError, match="has no earlier window"):
        groups.step_state([table], ["a"], [1024], [1], num_rows=1, accepted_counts=[2])

    groups.step_state([table], ["a"], [1022], [4], num_rows=1)
    with pytest.raises(RuntimeError, match=r"committed 5 tokens, outside \[1, 4\]"):
        groups.step_state([table], ["a"], [1027], [1], num_rows=1, accepted_counts=[5])
    with pytest.raises(RuntimeError, match="starts at position 0"):
        groups.step_state([table], ["a"], [0], [100], num_rows=1)


def test_prefill_rows_say_whether_they_end_the_prefill():
    """``intermediate_prefill_mask`` reaches the model in ``mamba_state`` on
    a prefill, with padding rows True: a model initializes its drafter only
    for a row whose chunk ends the request's prefill. Decode carries none."""
    groups = _spec_groups("none", 1)
    table = torch.arange(1, 2 * 4 + 1, dtype=torch.int32).reshape(2, 4)

    prefill = groups.step_state(
        [table],
        ["a", "b"],
        [0, 0],
        [500, 900],
        num_rows=4,
        intermediate_prefill_mask=[True, False],
    )
    decode = groups.step_state([table], ["a"], [500], [1], num_rows=4)

    assert prefill.intermediate_prefill_mask.tolist() == [True, False, True, True]
    assert decode.intermediate_prefill_mask is None


@pytest.mark.parametrize(
    ("mode", "mamba_columns", "width"),
    [
        # One block per window column: 1 + 5 = 6. vLLM pads a row of
        # 20000-token blocks to a multiple of 4 columns, so without the
        # speculative blocks the row would hold 4.
        ("none", 6, 24),
        # Position-indexed columns plus K: ceil(20000 / 1024) + 5 = 25.
        ("align", 25, 32),
    ],
)
def test_speculative_block_table_rows_hold_the_window(mode, mamba_columns, width):
    """A MambaSpec group's block-table row holds the K speculative blocks
    vLLM allocates past the running one, as upstream
    ``MambaSpec.max_num_blocks_per_req`` sizes it."""
    from vllm_tt_plugin.block_table import get_block_table_width

    cfg = _vllm_config(mode)
    cfg.speculative_config = SimpleNamespace(
        num_speculative_tokens=5,
        use_eagle=lambda: False,
        use_eagle_block_drop=lambda: False,
    )
    specs = _layer_specs(mamba_cache_mode=mode, num_speculative_blocks=5)
    runner = _runner(cfg)

    TTModelRunner.initialize_kv_cache(runner, _kv_cache_config(cfg, specs, 256))

    tables = runner.input_batch.block_table.block_tables
    mamba_block_size = MAX_MODEL_LEN if mode == "none" else BLOCK_SIZE
    assert [t.max_num_blocks_per_req for t in tables] == [
        get_block_table_width(mamba_columns, mamba_block_size)
    ] * 3 + [20]
    assert runner._mamba_groups.num_speculative_blocks == 5
    assert runner.max_num_blocks_per_req == width


# endregion
