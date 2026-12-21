# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Partial prefill chunks end on the configured alignment grid.

A request admitted on a step's leftover budget would otherwise start every
later chunk on an odd offset, which the model realigns and pads up to the next
power of two. The scheduler rounds the chunk end instead, through vLLM's own
block-aligned-split hook, before any block is allocated.
"""

from types import SimpleNamespace

import pytest
import vllm  # noqa: F401  (resolve the platform plugin before importing ours)

from vllm_tt_plugin.config import (
    get_tt_prefill_chunk_alignment,
    get_tt_supports_prefill_resume_inside_kv_block,
    validate_and_store_tt_supports_prefill_resume_inside_kv_block,
)
from vllm_tt_plugin.scheduler import (
    TTScheduler,
    _effective_prefill_step_limit,
    _validate_prefill_chunk_alignment,
)


def _scheduler(alignment=128, *, base_mamba=False, block_size=64):
    scheduler = TTScheduler.__new__(TTScheduler)
    scheduler._prefill_chunk_alignment = alignment
    scheduler.block_size = block_size
    scheduler.need_mamba_block_aligned_split = base_mamba
    return scheduler


def _request(prompt_tokens, computed=0, mm=False):
    return SimpleNamespace(
        num_prompt_tokens=prompt_tokens,
        num_tokens=prompt_tokens,
        num_computed_tokens=computed,
        mm_features=[object()] if mm else [],
        has_encoder_inputs=mm,
    )


def test_leftover_budget_first_chunk_is_rounded_down_to_the_grid():
    s = _scheduler()
    assert s._mamba_block_aligned_split(_request(32612), 157) == 128
    assert s._mamba_block_aligned_split(_request(32612), 4096) == 4096


def test_a_new_request_that_cannot_reach_the_grid_waits_a_step():
    s = _scheduler()
    assert s._mamba_block_aligned_split(_request(32612), 100) == 0


def test_a_running_request_short_of_the_grid_waits_for_a_step_that_reaches_it():
    """A chunk that ends short of the grid makes the next chunk start off it,
    which a model aligning its prefill state to the grid cannot resume (a
    96-token leftover-budget chunk after a 128-token prefix-cache hit under a
    256 alignment ends at 224). A running request offered less than a full
    step therefore waits, like a new one; a full step always reaches the grid
    (the cap is validated to be at least the alignment)."""
    s = _scheduler(alignment=256)
    # a prefix-cache hit at 128 (off the grid) reaches it with a full chunk ...
    assert s._mamba_block_aligned_split(_request(65536, computed=128), 16384) == 16256
    # ... but a leftover-budget chunk ending at 224 waits, never ending on a block
    assert s._mamba_block_aligned_split(_request(65536, computed=128), 96) == 0
    assert s._mamba_block_aligned_split(_request(32612, computed=192), 50) == 0
    assert s._mamba_block_aligned_split(_request(32612, computed=192), 64) == 64


def test_the_chunk_that_finishes_the_prompt_is_left_alone():
    s = _scheduler()
    assert s._mamba_block_aligned_split(_request(32612, computed=28672), 3940) == 3940
    assert s._mamba_block_aligned_split(_request(300), 300) == 300


def test_a_resumed_replay_past_the_prompt_stays_on_the_grid():
    """A preempted request replays prompt and output tokens; a replay chunk that
    passes the prompt's end but not the sequence's still resumes later."""
    s = _scheduler()
    resumed = SimpleNamespace(
        num_prompt_tokens=128, num_tokens=300, num_computed_tokens=128, mm_features=[]
    )
    assert s._mamba_block_aligned_split(resumed, 100) == 0  # 228: short of the grid
    assert s._mamba_block_aligned_split(resumed, 128) == 128  # ends on the grid
    assert s._mamba_block_aligned_split(resumed, 172) == 172  # the sequence's end


def test_decode_and_multimodal_requests_are_untouched():
    s = _scheduler()
    decode = SimpleNamespace(
        num_prompt_tokens=300, num_tokens=310, num_computed_tokens=309, mm_features=[]
    )
    assert s._mamba_block_aligned_split(decode, 1) == 1
    assert s._mamba_block_aligned_split(_request(32612, mm=True), 157) == 157


def test_zero_disables_and_the_hook_is_only_armed_when_needed():
    off = _scheduler(alignment=0)
    assert off.need_mamba_block_aligned_split is False
    assert off._mamba_block_aligned_split(_request(32612), 157) == 157
    on = _scheduler()
    assert on.need_mamba_block_aligned_split is True
    # The base scheduler's own flag still shows through.
    mamba = _scheduler(alignment=0, base_mamba=True)
    assert mamba.need_mamba_block_aligned_split is True


def test_config_accessor_defaults_and_validates():
    cfg = SimpleNamespace(additional_config={"tt": {}})
    assert get_tt_prefill_chunk_alignment(cfg) == 128
    cfg = SimpleNamespace(additional_config={"tt": {"prefill_chunk_alignment": 0}})
    assert get_tt_prefill_chunk_alignment(cfg) == 0
    cfg = SimpleNamespace(additional_config={"tt": {"prefill_chunk_alignment": -8}})
    with pytest.raises(ValueError):
        get_tt_prefill_chunk_alignment(cfg)


class _Model:
    pass


@pytest.mark.parametrize(
    ("declared", "stored"), [({}, True), (None, True), (True, True), (False, False)]
)
def test_supports_prefill_resume_inside_kv_block_is_stored(declared, stored):
    """The platform stores the declaration, True when absent."""
    cfg = SimpleNamespace(additional_config={})
    capabilities = (
        declared
        if not isinstance(declared, bool)
        else {"supports_prefill_resume_inside_kv_block": declared}
    )
    validate_and_store_tt_supports_prefill_resume_inside_kv_block(
        cfg, capabilities, _Model
    )
    assert get_tt_supports_prefill_resume_inside_kv_block(cfg) is stored
    assert get_tt_supports_prefill_resume_inside_kv_block(SimpleNamespace()) is True


def test_a_non_boolean_prefill_resume_declaration_is_rejected():
    with pytest.raises(
        ValueError,
        match=r"supports_prefill_resume_inside_kv_block'\] as a boolean, got 0",
    ):
        validate_and_store_tt_supports_prefill_resume_inside_kv_block(
            SimpleNamespace(additional_config={}),
            {"supports_prefill_resume_inside_kv_block": 0},
            _Model,
        )


def test_the_declaration_alone_aligns_chunks_to_the_kv_block():
    """A model without MambaSpec groups that declares
    supports_prefill_resume_inside_kv_block False gets the attention block size,
    cache_config.block_size, as its alignment; a MambaSpec block size passed
    by the scheduler counts only with that declaration."""
    cfg = SimpleNamespace(
        additional_config={"tt": {}}, cache_config=SimpleNamespace(block_size=256)
    )
    assert get_tt_prefill_chunk_alignment(cfg, 1024) == 128
    validate_and_store_tt_supports_prefill_resume_inside_kv_block(
        cfg, {"supports_prefill_resume_inside_kv_block": False}, _Model
    )
    assert get_tt_prefill_chunk_alignment(cfg) == 256
    assert get_tt_prefill_chunk_alignment(cfg, 1024) == 1024
    cfg.additional_config["tt"] = {"prefill_chunk_alignment": 128}
    with pytest.raises(ValueError, match="not a positive multiple of the KV block"):
        get_tt_prefill_chunk_alignment(cfg)


def test_a_full_step_that_misses_the_grid_is_refused():
    # __init__ refuses a per-step cap below the alignment, so a full step always
    # reaches the grid. Past that validation (this stub skips __init__), a full
    # 64-token step under a 128 alignment cannot, and is refused rather than
    # cut off the grid, for a new request and a running one alike ...
    s = _scheduler()
    s.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=4096, long_prefill_token_threshold=64
    )
    with pytest.raises(RuntimeError, match="misses the 128-token alignment grid"):
        s._mamba_block_aligned_split(_request(1024), 64)
    with pytest.raises(RuntimeError, match="from position 157"):
        s._mamba_block_aligned_split(_request(1024, computed=157), 64)
    # ... while a chunk cut short by this step's leftover budget still waits.
    s.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=4096, long_prefill_token_threshold=0
    )
    assert s._mamba_block_aligned_split(_request(1024), 100) == 0


def test_init_rejects_caps_below_the_alignment():
    ok = SimpleNamespace(max_num_batched_tokens=4096, long_prefill_token_threshold=4096)
    _validate_prefill_chunk_alignment(128, ok)
    _validate_prefill_chunk_alignment(
        128,
        SimpleNamespace(max_num_batched_tokens=4096, long_prefill_token_threshold=0),
    )
    with pytest.raises(ValueError, match="long_prefill_token_threshold=64"):
        _validate_prefill_chunk_alignment(
            128,
            SimpleNamespace(
                max_num_batched_tokens=4096, long_prefill_token_threshold=64
            ),
        )
    with pytest.raises(ValueError, match="max_num_batched_tokens=64"):
        _validate_prefill_chunk_alignment(
            128,
            SimpleNamespace(max_num_batched_tokens=64, long_prefill_token_threshold=0),
        )


def test_max_num_scheduled_tokens_is_the_step_limit_when_set():
    # vLLM schedules with max_num_scheduled_tokens when it is configured; the
    # alignment cap and its validation must see the same limit (review on #169).
    cfg = SimpleNamespace(
        max_num_batched_tokens=4096,
        max_num_scheduled_tokens=256,
        long_prefill_token_threshold=0,
    )
    assert _effective_prefill_step_limit(cfg) == (256, "max_num_scheduled_tokens")
    s = _scheduler()
    s.scheduler_config = cfg
    assert s._full_step_prefill_cap() == 256
    # unset -> max_num_batched_tokens, as before
    cfg.max_num_scheduled_tokens = None
    assert _effective_prefill_step_limit(cfg) == (4096, "max_num_batched_tokens")
    # a positive long_prefill_token_threshold caps the resolved limit
    cfg.max_num_scheduled_tokens = 256
    cfg.long_prefill_token_threshold = 100
    assert _effective_prefill_step_limit(cfg) == (100, "long_prefill_token_threshold")
    assert s._full_step_prefill_cap() == 100
    # a max_num_scheduled_tokens above max_num_batched_tokens does not lift
    # vLLM's per-request input budget, so the batched cap binds, and an
    # alignment between the two is refused rather than waited for forever
    cfg.max_num_scheduled_tokens = 8192
    cfg.long_prefill_token_threshold = 0
    assert _effective_prefill_step_limit(cfg) == (4096, "max_num_batched_tokens")
    assert s._full_step_prefill_cap() == 4096
    with pytest.raises(ValueError, match="max_num_batched_tokens=4096"):
        _validate_prefill_chunk_alignment(8192, cfg)


def test_init_rejects_a_scheduled_token_limit_below_the_alignment():
    # The reviewer's trigger: batched 4096, scheduled 64, threshold 0, alignment
    # 128, an uncached 1,024-token prompt. Every step starts with a 64-token
    # budget, the aligned split returns 0 forever and the waiting queue stalls.
    with pytest.raises(ValueError, match="max_num_scheduled_tokens=64"):
        _validate_prefill_chunk_alignment(
            128,
            SimpleNamespace(
                max_num_batched_tokens=4096,
                max_num_scheduled_tokens=64,
                long_prefill_token_threshold=0,
            ),
        )
    # and the scheduler's own cap agrees, so a 64-token proposal is a full step,
    # which it refuses rather than end off the grid
    s = _scheduler()
    s.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=4096,
        max_num_scheduled_tokens=64,
        long_prefill_token_threshold=0,
    )
    assert s._full_step_prefill_cap() == 64
    with pytest.raises(RuntimeError, match="per-step cap 64"):
        s._mamba_block_aligned_split(_request(1024), 64)


def test_init_allows_cap_below_alignment_when_cap_covers_max_model_len():
    """Short-context launches where cap >= max_model_len have no partial chunk."""
    cfg = SimpleNamespace(max_num_batched_tokens=2048, long_prefill_token_threshold=0)
    _validate_prefill_chunk_alignment(4096, cfg, max_model_len=2048)
    _validate_prefill_chunk_alignment(4096, cfg, max_model_len=1024)
    with pytest.raises(ValueError, match="max_num_batched_tokens=2048"):
        _validate_prefill_chunk_alignment(4096, cfg, max_model_len=4096)
