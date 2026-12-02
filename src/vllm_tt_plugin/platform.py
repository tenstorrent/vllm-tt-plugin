# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import gc
import json
import multiprocessing
import os
import sys
import weakref
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

import torch
from vllm.platforms.interface import Platform, PlatformEnum
from vllm.utils import length_from_prompt_token_ids_or_embeds

from vllm_tt_plugin.config import (
    NIXL_CONNECTORS,
    TT_WORKER_CLS,
    get_tt_config,
    get_tt_data_parallel_size,
    get_tt_decode_interleave_config,
    get_tt_max_batch_size,
    get_tt_output_tokens_per_step,
    get_tt_seeded_sampling_policy,
    get_tt_spec_plan,
    is_tt_adaptive_block_output_model,
    is_tt_block_output_model,
    require_tt_output_tokens_per_step,
    resolve_tt_scheduler_cls,
    resolve_tt_supports_stage_outputs,
    store_tt_adaptive_block_max_prompt_tokens,
    store_tt_adaptive_block_output,
    store_tt_block_kv_extent_tokens,
    store_tt_lane_count,
    store_tt_output_tokens_per_step,
    store_tt_spec_plan,
    store_tt_supports_device_grammar,
    tt_requests_cannot_resume,
    uses_tt_lane_coordinator,
    validate_and_store_tt_supports_prefill_next_token_ids,
    validate_and_store_tt_supports_stage_inputs,
    validate_tt_kv_transfer_config,
    validate_tt_lane_config,
    validate_tt_prefix_hit_confirmation,
    validate_tt_scheduler_config,
)
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.spec_admission import (
    MODEL_OWNED_DRAFT_METHOD,
    resolve_speculative_plan,
)
from vllm_tt_plugin.spec_decode import ACCEPT_MODE_FUSED_SAMPLE, ACCEPT_MODE_LOGITS
from vllm_tt_plugin.utils.dp_discovery import (
    StandardDPAssignmentT,
    run_standard_dp_visible_device_group_discovery,
    split_standard_dp_discovery_result,
)

# These stay behind TYPE_CHECKING deliberately. ``vllm.config`` imports
# ``HAS_TRITON``, whose module resolves ``current_platform`` at import time, which
# loads this plugin: a module-level ``vllm.config`` import here is a cycle.
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    FlexibleArgumentParser = object

logger = init_tt_logger(__name__)

_tt_request_vllm_config: ContextVar["VllmConfig | None"] = ContextVar(
    "tt_request_vllm_config", default=None
)

_STANDARD_DP_DISCOVERY_RECV_TIMEOUT_S = 60.0
_STANDARD_DP_DISCOVERY_JOIN_TIMEOUT_S = 5.0
_STANDARD_DP_MESH_GRIDS_KEY = "_tt_standard_dp_mesh_grids"
_STANDARD_DP_VISIBLE_GROUPS_KEY = "_tt_standard_dp_visible_groups"

# tt-metal's fixed Tensix tile height, matching ``ttnn.TILE_SIZE``. Keep this a
# literal so importing admission logic cannot hard-crash hosts where tt-metal is
# absent; tests/tt enforces the agreement with the real module. The DiffusionGemma
# vLLM adapter performs the same tile alignment with ttnn.TILE_SIZE in
# models/experimental/diffusion_gemma/tt/generator_vllm.py
# (_aligned_prefill_len and _round_down_to_tile), so admission and the adapter
# must agree on this hardware-fixed value.
_TT_TOKEN_TILE_SIZE = 32
# The comparison ``_install_tt_async_spec_method_patch`` acts through, and how
# many times ``VllmConfig.__post_init__`` makes it: once, in the V1 model
# runner check whose result both an explicitly requested asynchronous
# scheduling and the automatic selection read.
_ASYNC_SPEC_GATE_COMPARISON = "not in get_args(EagleModelTypes)"
_ASYNC_SPEC_GATE_COMPARISONS = 1
_DIFFUSION_GEMMA_TT_ARCHITECTURES = {
    "DiffusionGemmaForBlockDiffusion": "TTDiffusionGemmaForBlockDiffusion",
    "DiffusionGemmaForCausalLM": "TTDiffusionGemmaForCausalLM",
}


def _aligned_block_output_remaining(
    prompt_len: int, max_model_len: int
) -> tuple[int, int, int]:
    """Tile-align the prompt and context; return those lengths and the remainder."""
    aligned_prompt_len = (
        (prompt_len + _TT_TOKEN_TILE_SIZE - 1)
        // _TT_TOKEN_TILE_SIZE
        * _TT_TOKEN_TILE_SIZE
    )
    aligned_max_model_len = max_model_len // _TT_TOKEN_TILE_SIZE * _TT_TOKEN_TILE_SIZE
    return (
        aligned_prompt_len,
        aligned_max_model_len,
        aligned_max_model_len - aligned_prompt_len,
    )


def _physical_block_output_tokens(max_tokens: int, output_size: int) -> int:
    return max(output_size, (max_tokens + output_size - 1) // output_size * output_size)


def _fit_block_output_max_tokens(
    prompt_len: int,
    requested_max_tokens: int | None,
    output_size: int,
    max_model_len: int,
) -> int:
    """Logical max_tokens whose physical canvases fit, never above the request.

    Unlike ``TTPlatform._resolve_block_output_max_tokens``, this never raises: a
    prebuilt EngineCoreRequest that skipped frontend validation must not kill
    the engine on the last canvas. Oversized limits are clamped down to the
    largest whole-canvas budget that still fits.
    """
    _, _, remaining = _aligned_block_output_remaining(prompt_len, max_model_len)
    max_fit = max(0, remaining // output_size * output_size)
    if requested_max_tokens is None:
        return max_fit
    if _physical_block_output_tokens(requested_max_tokens, output_size) <= remaining:
        return requested_max_tokens
    return max_fit


def _min_block_output_max_model_len(output_tokens_per_step: int) -> int:
    """Smallest ``max_model_len`` that can serve one block-output request.

    ``_resolve_block_output_max_tokens`` rounds the prompt up to a token tile
    and floors ``max_model_len`` to one, so even a single-token prompt spends a
    whole tile before the first canvas has to fit. A length that covers only
    the canvas therefore passes every startup check and then rejects every
    request.
    """
    required = _TT_TOKEN_TILE_SIZE + output_tokens_per_step
    return (
        (required + _TT_TOKEN_TILE_SIZE - 1)
        // _TT_TOKEN_TILE_SIZE
        * _TT_TOKEN_TILE_SIZE
    )


# vLLM reads this on every access until ``enable_envs_cache()``, so writing it
# from the platform hooks still reaches the engine core and every worker.
_V2_MODEL_RUNNER_ENV = "VLLM_USE_V2_MODEL_RUNNER"

# TT model versions backed by the single-execute Galaxy generator
# (models.demos.llama3_70b_galaxy.tt.generator:Generator). For these,
# --data_parallel_size folds into single-process TT lanes. Maps the selecting
# env var to the version value that routes through that generator.
_GALAXY_GENERATOR_VERSIONS = {
    "TT_LLAMA_TEXT_VER": "llama3_70b_galaxy",
    "TT_QWEN3_TEXT_VER": "qwen3_32b_galaxy",
}


def _disable_chunked_prefill(vllm_config: "VllmConfig", reason: str) -> None:
    """Disable split prefills and restore a full-prompt scheduler budget."""
    scheduler_config = vllm_config.scheduler_config
    model_config = vllm_config.model_config

    if scheduler_config.enable_chunked_prefill:
        logger.info(
            "Chunked prefill is not supported for %s; disabling it.",
            reason,
        )
        scheduler_config.enable_chunked_prefill = False

        # vLLM does this bump silently earlier if chunked prefill is already
        # disabled and max_num_batched_tokens is not explicitly set. We can't
        # know if it was specified or the default, hence the warning.
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        max_model_len = model_config.max_model_len
        if max_num_batched_tokens < max_model_len:
            logger.warning(
                "max_num_batched_tokens=%d < max_model_len=%d with chunked "
                "prefill disabled, bumping max_num_batched_tokens to match.",
                max_num_batched_tokens,
                max_model_len,
            )
            scheduler_config.max_num_batched_tokens = max_model_len

        # Unsplit prefill needs a full prompt to fit in one step under every
        # per-step budget the scheduler applies.
        max_num_scheduled_tokens = scheduler_config.max_num_scheduled_tokens
        if (
            max_num_scheduled_tokens is not None
            and max_num_scheduled_tokens < max_model_len
        ):
            logger.warning(
                "max_num_scheduled_tokens=%d < max_model_len=%d with chunked "
                "prefill disabled, bumping max_num_scheduled_tokens to match.",
                max_num_scheduled_tokens,
                max_model_len,
            )
            scheduler_config.max_num_scheduled_tokens = max_model_len

    # The base scheduler caps a prefill at this threshold before it consults
    # ``enable_chunked_prefill``, so leaving it nonzero still splits prefills
    # for a model that cannot resume one.
    scheduler_config.long_prefill_token_threshold = 0

    # When the encoder compute budget or encoder cache runs out, the base
    # scheduler schedules only the tokens before a multimodal item, whatever
    # ``enable_chunked_prefill`` says. A TT model runs its encoder inside
    # ``prefill_forward`` and the runner keeps no encoder cache, so both only
    # gate scheduling; sized to every token that can be in flight, they never do.
    in_flight = scheduler_config.max_num_seqs * model_config.max_model_len
    scheduler_config.max_num_encoder_input_tokens = max(
        scheduler_config.max_num_encoder_input_tokens, in_flight
    )
    scheduler_config.encoder_cache_size = max(
        scheduler_config.encoder_cache_size, in_flight
    )


def _validate_and_log_decode_interleave_policy(vllm_config: "VllmConfig") -> None:
    """Fail here rather than at the first scheduler step in a worker subprocess."""
    enabled, prefill_steps, decode_steps = get_tt_decode_interleave_config(vllm_config)
    if not enabled:
        logger.info(
            "Decode interleave disabled: a run of prefill steps stalls every "
            "running decode for its whole duration."
        )
        return
    logger.info(
        "Decode interleave enabled: at most %d consecutive prefill step(s) "
        "before %d decode-only step(s).",
        prefill_steps,
        decode_steps,
    )


def _apply_chunked_prefill_policy(
    vllm_config: "VllmConfig",
    model_capabilities: dict | None,
    model_class: type,
) -> None:
    """Restrict token-chunked prefill to the models that declare support for it."""
    scheduler_config = vllm_config.scheduler_config
    model_desc = f"TT model {model_class.__name__} ({model_class.__module__})"

    supports_chunked_prefill = (
        model_capabilities.get("supports_chunked_prefill", False)
        if model_capabilities
        else False
    )
    output_tokens_per_step = (
        model_capabilities.get("output_tokens_per_step", 1) if model_capabilities else 1
    )
    if (
        not supports_chunked_prefill
        or not scheduler_config.enable_chunked_prefill
        or output_tokens_per_step > 1
    ):
        reason = model_desc
        if supports_chunked_prefill and output_tokens_per_step > 1:
            reason = f"{model_desc} (block-output)"
        _disable_chunked_prefill(vllm_config, reason)
        return

    # A chunk boundary inside a multimodal item would split its embeddings from
    # their positions. Only meaningful while prefill can be split, and vLLM
    # rejects the flag outright when one item exceeds the token budget, so it
    # stays off for every model that does not reach here.
    scheduler_config.disable_chunked_mm_input = True

    # The only signal from outside the process that chunked prefill is active and
    # at what budget: the scheduler config is absent from /metrics and an
    # intermediate chunk emits no token, so it raises no iteration stats either.
    # CI gates its device tests on this line, so it is logged unconditionally.
    logger.info(
        "Chunked prefill enabled for %s: max_num_batched_tokens=%d, "
        "long_prefill_token_threshold=%d.",
        model_desc,
        scheduler_config.max_num_batched_tokens,
        scheduler_config.long_prefill_token_threshold,
    )


def _renormalize_mamba_cache_config(vllm_config: "VllmConfig") -> None:
    """Re-apply core's no-prefix-caching Mamba sizing after we turn it off.

    ``MambaModelConfig.verify_and_update_config`` runs as the first statement of
    ``VllmConfig.__post_init__``, far ahead of this platform hook, and sizes
    ``mamba_block_size`` and ``mamba_cache_mode`` against prefix caching being
    enabled. Disabling the flag afterwards leaves a pair that
    ``VllmConfig.validate_mamba_block_size`` rejects outright, so mirror the
    branch core takes when prefix caching is off: that validator reads
    ``mamba_block_size == max_model_len`` as "unset".

    ``block_size`` is deliberately left alone. TT reads it when it builds the KV
    spec, and it already holds the value core's disabled branch computes.
    """
    cache_config = vllm_config.cache_config
    if getattr(cache_config, "mamba_block_size", None) is None:
        return

    cache_config.mamba_cache_mode = "none"
    cache_config.mamba_block_size = vllm_config.model_config.max_model_len
    logger.info(
        "Prefix caching is disabled, so mamba_block_size is reset to "
        "max_model_len=%d and mamba_cache_mode to 'none'.",
        cache_config.mamba_block_size,
    )


def _galaxy_generator_version() -> str | None:
    """Return the active Galaxy-generator model version, or None.

    Both ``llama3_70b_galaxy`` (Llama3 70B) and ``qwen3_32b_galaxy`` (Qwen3-32B)
    are served by ``models.demos.llama3_70b_galaxy.tt.generator:Generator``.
    """
    for env_var, version in _GALAXY_GENERATOR_VERSIONS.items():
        if os.getenv(env_var) == version:
            return version
    return None


def _uses_explicit_tt_mpi_launch(vllm_config: "VllmConfig") -> bool:
    """Returns whether TT must use explicit MPI-based placement."""
    tt_config = get_tt_config(vllm_config)
    parallel_config = vllm_config.parallel_config
    return bool(
        tt_config.get("rank_binding")
        or tt_config.get("mpi_args")
        or getattr(parallel_config, "nnodes", 1) > 1
        or getattr(parallel_config, "node_rank", 0) > 0
    )


def _store_standard_dp_mesh_grids(
    vllm_config: "VllmConfig",
    mesh_grids: dict[str, tuple[int, int]],
) -> None:
    """Store discovered mesh-grid hints on the vLLM config."""
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        additional_config = {}
        vllm_config.additional_config = additional_config
    additional_config[_STANDARD_DP_MESH_GRIDS_KEY] = {
        visible_devices: [mesh_grid[0], mesh_grid[1]]
        for visible_devices, mesh_grid in mesh_grids.items()
    }


def _store_standard_dp_visible_groups(
    vllm_config: "VllmConfig",
    visible_groups: list[str],
) -> None:
    """Store the per-rank visible-device group list on the vLLM config.

    Indexed by DP rank, and kept on ``additional_config`` because that is a
    declared config field and so survives pickling into the worker subprocess.
    """
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        additional_config = {}
        vllm_config.additional_config = additional_config
    additional_config[_STANDARD_DP_VISIBLE_GROUPS_KEY] = list(visible_groups)


def _load_standard_dp_visible_groups(
    vllm_config: "VllmConfig",
) -> list[str] | None:
    """Load the per-rank visible-device group list from the vLLM config.

    ``None`` means nothing was stored. An empty list means discovery stored
    nothing usable, which callers must not treat as "keep the inherited value".
    """
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return None

    groups = additional_config.get(_STANDARD_DP_VISIBLE_GROUPS_KEY)
    if not isinstance(groups, list):
        return None

    return [str(g) for g in groups]


def _load_standard_dp_mesh_grids(
    vllm_config: "VllmConfig",
) -> dict[str, tuple[int, int]]:
    """Load stored mesh-grid hints from the vLLM config."""
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return {}

    raw_mesh_grids = additional_config.get(_STANDARD_DP_MESH_GRIDS_KEY, {})
    if not isinstance(raw_mesh_grids, dict):
        return {}

    mesh_grids: dict[str, tuple[int, int]] = {}
    for visible_devices, mesh_grid in raw_mesh_grids.items():
        if not isinstance(visible_devices, str):
            continue
        if not isinstance(mesh_grid, (list, tuple)) or len(mesh_grid) != 2:
            continue
        try:
            mesh_grids[visible_devices] = (int(mesh_grid[0]), int(mesh_grid[1]))
        except (TypeError, ValueError):
            continue

    return mesh_grids


def _terminate_discovery_process(proc: multiprocessing.Process) -> None:
    """Terminates a lingering discovery subprocess."""
    proc.terminate()
    proc.join(timeout=_STANDARD_DP_DISCOVERY_JOIN_TIMEOUT_S)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=_STANDARD_DP_DISCOVERY_JOIN_TIMEOUT_S)


def _join_discovery_process_or_raise(
    proc: multiprocessing.Process,
    message: str,
) -> None:
    """Joins a discovery subprocess or raises if it stays alive."""
    proc.join(timeout=_STANDARD_DP_DISCOVERY_JOIN_TIMEOUT_S)
    if proc.is_alive():
        _terminate_discovery_process(proc)
        raise RuntimeError(message)


def _resolve_standard_dp_visible_device_groups(
    vllm_config: "VllmConfig",
) -> list[StandardDPAssignmentT] | None:
    """Resolves single-host TT device groups for standard DP.

    Notes
    -----
    The discovery work runs in a spawned helper so the parent avoids holding TT
    chip locks before worker startup.

    Examples
    --------
    >>> _resolve_standard_dp_visible_device_groups(vllm_config)
    [("0,1,2,3", (1, 4)), ...]
    """
    parallel_config = vllm_config.parallel_config
    if parallel_config.data_parallel_size <= 1 or _uses_explicit_tt_mpi_launch(
        vllm_config
    ):
        return None

    mp_ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = mp_ctx.Pipe(duplex=False)
    proc = mp_ctx.Process(
        target=run_standard_dp_visible_device_group_discovery,
        args=(
            child_conn,
            os.environ.get("MESH_DEVICE"),
            parallel_config.data_parallel_size,
        ),
        name="TTVisibleDevicesDiscovery",
    )
    proc.start()
    child_conn.close()

    try:
        if not parent_conn.poll(_STANDARD_DP_DISCOVERY_RECV_TIMEOUT_S):
            _terminate_discovery_process(proc)
            raise RuntimeError(
                "TT standard-DP device discovery subprocess timed out after "
                f"{_STANDARD_DP_DISCOVERY_RECV_TIMEOUT_S:.1f}s waiting for "
                "device groups"
            )
        status, payload = parent_conn.recv()

    except EOFError as exc:
        _join_discovery_process_or_raise(
            proc,
            "TT standard-DP device discovery subprocess did not exit cleanly "
            "after closing its result pipe",
        )
        raise RuntimeError(
            "TT standard-DP device discovery subprocess exited before returning "
            "device groups"
        ) from exc

    finally:
        parent_conn.close()

    _join_discovery_process_or_raise(
        proc,
        "TT standard-DP device discovery subprocess did not exit after "
        "returning device groups",
    )
    if proc.exitcode not in (0, None):
        raise RuntimeError(
            "TT standard-DP device discovery subprocess failed with exit code "
            f"{proc.exitcode}"
        )
    if status != "ok":
        raise RuntimeError(f"TT standard-DP device discovery failed: {payload}")

    return payload


# GPT-OSS is served by the tt_transformers generator, which drives data
# parallelism inside a single process -- either user-row sharding on multi-row
# meshes or one Generator over per-DP submeshes. Multi-process DP is therefore
# unnecessary: --data_parallel_size folds into in-process TT lanes, the same as
# the Galaxy generators.
_GPT_OSS_ARCH = "GptOssForCausalLM"


def _model_folds_dp_into_lanes(model_class) -> bool:
    """Whether the model's ``--data_parallel_size`` folds into in-process lanes.

    True for the Galaxy generators and for GPT-OSS, both of which drive data
    parallelism within a single process. Other models keep standard
    multi-process DP.
    """
    if _galaxy_generator_version() is not None:
        return True
    # A model class declares the fold itself through
    # ``model_capabilities["folds_dp_into_lanes"]`` (e.g. gemma4's Galaxy
    # one-instance lanes), so an env-gated rail opts in without a plugin
    # change per model.
    if _model_capability_flag(model_class, "folds_dp_into_lanes"):
        return True
    return getattr(model_class, "__name__", None) == _GPT_OSS_ARCH


def _model_capability_flag(model_class, key: str) -> bool:
    """A Boolean ``model_capabilities`` entry, or a zero-argument callable one.

    The lane declarations may depend on the serving environment (an env-gated
    rail), so a model may declare them as callables that the platform evaluates
    at config time. A declaration that raises fails the launch: silently falling
    back to standard DP would run the model in the wrong execution mode.
    """
    capabilities = getattr(model_class, "model_capabilities", None) or {}
    value = capabilities.get(key, False)
    if callable(value):
        try:
            value = value()
        except Exception as exc:
            raise RuntimeError(
                f"{getattr(model_class, '__name__', model_class)}."
                f"model_capabilities[{key!r}] raised while resolving the lane "
                f"declaration: {exc}"
            ) from exc
    return bool(value)


def _collapse_parallel_config_to_single_process(parallel_config) -> None:
    """Reset DP-derived ParallelConfig fields to single-process values.

    ``ParallelConfig.__post_init__`` has already derived multi-process DP state
    (rank, local size, master port, LB mode) from ``data_parallel_size`` by the
    time the platform hook runs. When we fold DP into single-process TT lanes we
    must undo that so vLLM does not stand up multi-process DP coordination.
    ``world_size`` stays 1 because the TT backend requires
    ``tensor_parallel_size == pipeline_parallel_size == 1`` and DP does not
    multiply it (no external launcher), so ``world_size_across_dp`` collapses to
    1 automatically once ``data_parallel_size`` is reset.

    ``data_parallel_rank_local`` must be ``0`` here because a single-process
    lane run owns one device mesh. Standard DP ownership is handled separately:
    upstream rewrites each dense DP subprocess to a local DP=1 view while
    preserving its shard identity, and the TT worker uses that preserved shard
    index to decide that every standard-DP rank owns its own mesh/model/KV.
    ``0`` is also the value a genuine single-process run resolves to
    (``ParallelConfig.__post_init__`` defaults ``data_parallel_rank_local``
    from ``VLLM_DP_RANK_LOCAL`` / ``VLLM_DP_RANK``, both ``0``).
    """
    parallel_config.data_parallel_size = 1
    parallel_config.data_parallel_size_local = 1
    parallel_config.data_parallel_rank = 0
    parallel_config.data_parallel_rank_local = 0
    parallel_config.data_parallel_index = 0
    parallel_config.data_parallel_external_lb = False
    parallel_config.data_parallel_hybrid_lb = False

    # A single-process lane run owns one in-process worker, so pin the uniproc
    # executor. Newer vLLM derives it from ``world_size_across_dp`` and latches
    # "mp" from the user's --data_parallel_size before this hook runs; pinning
    # "uni" keeps lane-DP single-process there too, so the worker's runtime
    # ``num_gpu_blocks_override`` still reaches the engine's KV-cache sizing.
    parallel_config.distributed_executor_backend = "uni"


def _convert_dp_to_lanes(vllm_config: "VllmConfig", model_class=None) -> None:
    """Transparently convert multi-process DP into in-process TT lanes.

    Models that run as a single shared device execute on one mesh -- the Galaxy
    generators (``llama3_70b_galaxy``, ``qwen3_32b_galaxy``) and GPT-OSS under
    user-row sharding -- do not need multi-process DP. Rather than asking users
    to migrate flags, we run ``--data_parallel_size N`` as ``N`` in-process
    lanes: record the resolved lane count and reset ``data_parallel_size`` to 1.

    ``max_num_seqs`` is per-DP-rank under multi-process DP but global under lane
    mode, so it is scaled by the lane count on the way in. Lane mode then
    partitions that global capacity evenly across lanes, keeping the per-lane
    capacity at the value the user asked for (e.g. ``--data_parallel_size 4
    --max_num_seqs 8`` becomes 4 lanes, each with max 8 seqs, global max 32).

    No-op unless ``data_parallel_size > 1`` and the model folds DP into lanes
    (``_model_folds_dp_into_lanes``). Idempotent: after conversion
    ``data_parallel_size == 1``, so re-entry short-circuits.
    """
    parallel_config = vllm_config.parallel_config
    data_parallel_size = parallel_config.data_parallel_size
    if data_parallel_size <= 1:
        return
    if not _model_folds_dp_into_lanes(model_class):
        return

    lanes = data_parallel_size
    scheduler_config = vllm_config.scheduler_config
    per_lane_max_num_seqs = int(scheduler_config.max_num_seqs)
    global_max_num_seqs = per_lane_max_num_seqs * lanes

    store_tt_lane_count(vllm_config, lanes)
    scheduler_config.max_num_seqs = global_max_num_seqs
    _collapse_parallel_config_to_single_process(parallel_config)

    logger.info(
        "Model requested DP (--data_parallel_size=%d) but runs as a "
        "single device execute; running single-process TT lane-DP instead "
        "(%d lanes, per-lane max_num_seqs=%d, global max_num_seqs=%d).",
        data_parallel_size,
        lanes,
        per_lane_max_num_seqs,
        global_max_num_seqs,
    )


def _register_kolibri1_hf_config() -> None:
    """Make ``model_type: kolibri1`` loadable by ``AutoConfig``.

    Aleph-Alpha/Kolibri-1 ships only a vLLM plugin upstream; Transformers has
    no config class for it. A plain ``PretrainedConfig`` is enough: every
    field the TT adapter reads (layer_types, sliding_window, head counts,
    max_position_embeddings) comes verbatim from the checkpoint's config.json.
    """
    from transformers import AutoConfig, PretrainedConfig

    class Kolibri1Config(PretrainedConfig):
        model_type = "kolibri1"

    AutoConfig.register("kolibri1", Kolibri1Config, exist_ok=True)


def _register_model_if_missing(ModelRegistry, model_arch: str, model_path: str) -> None:
    """Register `model_arch` only if not already registered.

    This keeps TT model registration idempotent across multiple call sites
    (e.g. APIServer pre-register, TT worker import, and platform config hook).
    """
    if model_arch not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(model_arch, model_path)


def _register_model_over_upstream(
    ModelRegistry, model_arch: str, model_path: str
) -> None:
    """Register `model_arch` in place of vLLM's own entry for it.

    An entry from ``TT_MODEL_CLASS_OVERRIDES`` or ``EXTRA_MODELS_DIR`` is
    registered earlier and stays, as `_register_model_if_missing` keeps it.
    """
    entry = ModelRegistry.models.get(model_arch)
    if entry is None or getattr(entry, "module_name", "").startswith("vllm."):
        ModelRegistry.register_model(model_arch, model_path)


def _tt_model_class_overrides() -> dict[str, str]:
    """Parse ``TT_MODEL_CLASS_OVERRIDES`` into an {architecture: target} map.

    Format: comma-separated ``Arch=module.path:Class`` entries, e.g.::

        TT_MODEL_CLASS_OVERRIDES = \
            "TTGemma4ForCausalLM=models.demos.gemma4.tt:Gemma4MTPForCausalLM"

    Generic serving-class selection for ANY architecture. Architecture names are
    normalised to the ``TT``-prefixed form, which is the name vLLM actually
    resolves: ``check_and_update_config`` rewrites every checkpoint architecture
    in place with a ``TT`` prefix before registry lookup, so an override keyed on
    the bare name would never be consulted. Either form may be written here.

    Two caveats an operator needs. The override must name the architecture the
    CHECKPOINT resolves to: several aliases can share one target (the built-in
    map registers six names for Gemma4 alone), and overriding one alias leaves
    the others on the default class. And the override is registered
    UNCONDITIONALLY, ahead of bundles and built-ins, so it is authoritative for
    the process -- registering it if-missing silently discarded every override
    naming an architecture upstream vLLM already ships, which is most of them
    (vllm-tt-plugin#118.3).

    Model-specific selection envs are deliberately not added per model type --
    behaviour keyed on model identity is against this repo's gating contract.
    """
    raw = os.getenv("TT_MODEL_CLASS_OVERRIDES", "").strip()
    if not raw:
        return {}
    overrides: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        arch, sep, target = entry.partition("=")
        arch = arch.strip()
        target = target.strip()
        if not sep or not arch or ":" not in target:
            raise ValueError(
                f"TT_MODEL_CLASS_OVERRIDES entry {entry!r} is not of the form "
                "'Architecture=module.path:ClassName'"
            )
        overrides[arch] = target
    return overrides


def _install_api_lifespan_gc_patch() -> None:
    """Collect the frozen API startup graph after upstream lifespan cleanup."""
    from vllm.entrypoints.launchers.utils import server_utils

    original = server_utils.lifespan
    if getattr(original, "_tt_lifespan_gc_patch", False):
        return

    @asynccontextmanager
    @wraps(original)
    async def lifespan(app):
        try:
            async with original(app):
                yield
        finally:
            gc.unfreeze()
            gc.collect()

    lifespan._tt_lifespan_gc_patch = True
    server_utils.lifespan = lifespan
    # launchers.app imports ``lifespan`` by name, possibly before this hook runs.
    app_module = sys.modules.get("vllm.entrypoints.launchers.app")
    if app_module is not None and getattr(app_module, "lifespan", None) is original:
        app_module.lifespan = lifespan


def _install_torch_accelerator_cleanup_patch() -> None:
    """Make process-wide cache release safe with TT's CPU-only Torch runtime.

    Upstream distributed teardown treats TT as a non-CPU platform and calls
    this Torch API before host-cache cleanup. With no Torch accelerator that
    call raises. Preserve available-accelerator behavior and leave upstream's
    host/distributed cleanup untouched. TT hooks and general-plugin loading
    install this only when TT is the active platform.
    """
    from vllm.platforms import current_platform

    if not isinstance(current_platform, TTPlatform):
        return

    original = torch.accelerator.empty_cache
    if getattr(original, "_tt_availability_guard", False):
        return

    @wraps(original)
    def empty_cache():
        if torch.accelerator.is_available():
            return original()
        return None

    empty_cache._tt_availability_guard = True
    torch.accelerator.empty_cache = empty_cache


def _install_tt_kv_engine_id_sync_patch() -> None:
    """Skip the KV connector's engine-ID broadcast when there is one rank.

    The broadcast goes to the other tensor-parallel ranks through a
    ``torch.distributed`` group that TT never creates.
    """
    from vllm.distributed.kv_transfer import kv_transfer_state

    original = getattr(kv_transfer_state, "_sync_engine_id_across_tp", None)
    if original is None:
        raise RuntimeError(
            "vLLM no longer defines kv_transfer_state._sync_engine_id_across_tp; "
            "update or remove _install_tt_kv_engine_id_sync_patch."
        )

    @wraps(original)
    def patched_sync_engine_id(vllm_config):
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        return original(vllm_config) if tp_size != 1 or pp_size != 1 else None

    kv_transfer_state._sync_engine_id_across_tp = patched_sync_engine_id


def _install_tt_nixl_single_rank_patch() -> None:
    """Tell the NIXL connector worker that it is rank 0 of 1.

    The worker reads its tensor-parallel rank and world size through
    ``get_tp_group()``, which TT never creates (see
    ``_install_tt_kv_engine_id_sync_patch``). TT pins tensor parallelism to 1,
    so the answers are fixed.

    Raises
    ------
    RuntimeError
        When vLLM's NIXL ``base_worker`` no longer imports the two functions.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    for name in (
        "get_tensor_model_parallel_rank",
        "get_tensor_model_parallel_world_size",
    ):
        if not hasattr(base_worker, name):
            raise RuntimeError(
                f"vLLM's NIXL base_worker no longer imports {name}; update "
                "_install_tt_nixl_single_rank_patch for this vLLM version."
            )
    base_worker.get_tensor_model_parallel_rank = lambda: 0
    base_worker.get_tensor_model_parallel_world_size = lambda: 1


def _install_tt_nixl_dmabuf_backend_patch() -> None:
    """Create the NIXL connector worker's UCX backend for dma-buf memory.

    The worker registers TT KV through dma-bufs of the card's DRAM banks (see
    ``_install_tt_nixl_dram_registration_patch``). Only a network card can read
    and write that memory, not the CPU, and NIXL's UCX backend lets UCX copy
    with the CPU unless it is created with ``dmabuf_memory=true``.

    The worker leaves the backend to its NIXL agent, whose config carries a
    thread count and no other backend parameter. The patched ``NixlWrapper``
    takes UCX out of that config and creates the backend on the new agent, as
    the worker itself does for vLLM's sleep mode.

    Raises
    ------
    RuntimeError
        When vLLM's NIXL ``base_worker`` no longer has ``NixlWrapper``.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    if not hasattr(base_worker, "NixlWrapper"):
        raise RuntimeError(
            "vLLM's NIXL base_worker no longer has NixlWrapper; update "
            "_install_tt_nixl_dmabuf_backend_patch for this vLLM version."
        )
    upstream = base_worker.NixlWrapper
    # None without NIXL installed, which the worker reports.
    if upstream is None or hasattr(upstream, "upstream"):
        return

    def nixl_wrapper(name: str, config):
        """A NIXL agent whose UCX backend takes dma-buf memory.

        ``config`` is the worker's ``nixl_agent_config``. Without UCX in its
        backends, as in sleep mode, the agent is upstream's.
        """
        if "UCX" not in config.backends:
            return upstream(name, config)
        config.backends = [b for b in config.backends if b != "UCX"]
        agent = upstream(name, config)
        agent.create_backend(
            "UCX",
            {"num_threads": str(config.num_threads), "dmabuf_memory": "true"},
        )
        return agent

    nixl_wrapper.upstream = upstream
    base_worker.NixlWrapper = nixl_wrapper


def _install_tt_nixl_chunked_push_patch() -> None:
    """Make ``NixlPushConnector`` send KV after each prefill chunk.

    Upstream's push connector writes a request's KV to the decode server in
    one transfer when the prefill ends. The classes in
    ``vllm_tt_plugin.kv_push`` extend its scheduler and its worker to send the
    blocks each engine step fills, so the transfer overlaps the prefill.
    ``NixlPushConnector`` builds its scheduler and worker from two names in its
    module, which this points at those classes.

    Raises
    ------
    RuntimeError
        When vLLM's NIXL ``connector`` module no longer has the two names.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

    from vllm_tt_plugin.kv_push import ChunkedPushScheduler, ChunkedPushWorker

    for name in ("NixlPushConnectorScheduler", "NixlPushConnectorWorker"):
        if not hasattr(connector, name):
            raise RuntimeError(
                f"vLLM's NIXL connector module no longer has {name}; update "
                "_install_tt_nixl_chunked_push_patch for this vLLM version."
            )
    connector.NixlPushConnectorScheduler = ChunkedPushScheduler
    connector.NixlPushConnectorWorker = ChunkedPushWorker


def _install_tt_nixl_dram_registration_patch() -> None:
    """Let the NIXL connector worker register KV that is in card DRAM.

    The worker's ``register_kv_caches`` reads each layer's address, size and
    block stride from a torch tensor and makes it one NIXL region. TT's KV is
    in ttnn tensors, and a layer is several DRAM regions (see
    ``vllm_tt_plugin.kv_dram.kv_dram_layout``). Given a ``KVDramLayout``
    instead of tensors, the patched method records its regions the way the
    upstream method records a tensor's, and registers its DRAM banks.
    Everything after registration, the handshake and the transfers, is
    upstream's and works from those records.

    NIXL names memory by an address in the process, and card DRAM has none. For
    each bank, ``ttnn.experimental.export_dram_bank_dmabuf`` gives a dma-buf, a file
    descriptor a network card can register, and an address that names byte 0
    of the bank. The address range is reserved and cannot be accessed: it only
    names the bank. The patched method registers each bank with NIXL at that
    address, with a note that carries the dma-buf, and records each region at
    its offset past its bank's address. The worker owns the dma-bufs in
    ``tt_dram_banks``; the patched ``shutdown`` closes them and gives the
    address ranges back after upstream has deregistered the memory.

    The patched ``add_remote_agent`` refuses a peer whose block size differs
    before upstream builds any descriptor for it. Upstream pairs a larger
    block with smaller ones by cutting it into contiguous byte ranges; a TT
    block is tiles dealt over the DRAM banks, heads first, so those ranges do
    not hold whole token blocks.

    Raises
    ------
    RuntimeError
        When vLLM's NIXL ``base_worker`` no longer has a name the patched
        methods use.
    """
    import msgspec
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    from vllm_tt_plugin.kv_dram import KVDramLayout, card_by_device

    worker_cls = base_worker.NixlBaseConnectorWorker
    upstream = worker_cls.register_kv_caches
    if hasattr(upstream, "upstream"):
        return
    for name in (
        "TransferTopology",
        "compute_nixl_compatibility_hash",
        "NixlAgentMetadata",
        "NixlHandshakePayload",
        "_region_sort_key",
    ):
        if not hasattr(base_worker, name):
            raise RuntimeError(
                f"vLLM's NIXL base_worker no longer has {name}; update "
                "_install_tt_nixl_dram_registration_patch for this vLLM version."
            )
    for name in ("add_remote_agent", "shutdown"):
        if not hasattr(worker_cls, name):
            raise RuntimeError(
                f"vLLM's NIXL connector worker no longer has {name}; update "
                "_install_tt_nixl_dram_registration_patch for this vLLM version."
            )

    def register_kv_caches(self, kv_caches) -> None:
        """Register a ``KVDramLayout``; hand anything else to upstream.

        Raises
        ------
        NotImplementedError
            For a worker with a CPU buffer, MLA, Mamba state, pipeline
            parallelism, kernel blocks smaller than vLLM's, or regions tracked
            by layer name.
        """
        if not isinstance(kv_caches, KVDramLayout):
            return upstream(self, kv_caches)
        layout = kv_caches
        if (
            self.use_host_buffer
            or self.use_mla
            or self._has_mamba
            or self.pp_size != 1
            or self._physical_blocks_per_logical_kv_block != 1
            or self._tracks_region_layers()
        ):
            raise NotImplementedError(
                "KV in TT card DRAM is transferred directly only with "
                '"kv_buffer_device": "tt", for attention layers, without '
                "pipeline parallelism."
            )
        import ttnn

        # By (card, bank ID): the fd, address and size of the bank's dma-buf.
        devices = {card: device for device, card in card_by_device().items()}
        self.tt_dram_banks = {
            (card, addr >> 32): ttnn.experimental.export_dram_bank_dmabuf(
                devices[card], addr >> 32
            )
            for addr, _, card in layout.banks
        }
        num_blocks = self.kv_cache_config.num_blocks
        self.transfer_topo = base_worker.TransferTopology(
            tp_rank=self.transfer_tp_rank,
            tp_size=self.transfer_tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=False,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            dcp_size=self.dcp_size,
            tensor_shape=None,
            is_mamba=False,
        )
        self.compat_hash = base_worker.compute_nixl_compatibility_hash(
            self.vllm_config, self.backend_name, transfer_mode=self._TRANSFER_MODE
        )

        # One record per region, in the order both servers list them.
        base_addresses: list[int] = []
        self._ssm_region_indices = []
        self._scratch_region_indices = []
        self._ple_block_len = None
        self._ple_region_index = None
        group_by_layer = self.kv_cache_config.transfer_group_index_by_layer
        for name in sorted(layout.regions, key=base_worker._region_sort_key):
            for region in layout.regions[name]:
                bank = self.tt_dram_banks[region.card, region.addr >> 32]
                base_addresses.append(bank["address"] + (region.addr & 0xFFFFFFFF))
                self.block_len_per_layer.append(region.block_bytes)
                self.block_stride_per_layer.append(region.block_stride)
                self.region_group_ids.append(group_by_layer[name])
                self.region_names.append(name)
                self.region_num_blocks.append(num_blocks)
                self._region_is_mla.append(False)
        # Each address names its card's bank, so one device ID serves all.
        self.device_id = 0
        self._head_sharded_draft_regions = self._get_head_sharded_draft_regions()
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = base_addresses
        self.num_regions = len(base_addresses)
        self.region_mem_types = [self.nixl_memory_type] * self.num_regions
        self._uses_region_group_mapping = len(set(self.region_group_ids)) > 1
        self._mixed_mem_types = False
        self._set_region_layers([])
        self._packed_member_layouts = {}
        self.num_descs = sum(self.region_num_blocks)
        self._skip_dram_xfer = False

        # A bank is registered once, whole: a card has one dma-buf per bank.
        descs = self.nixl_wrapper.get_reg_descs(
            [
                (
                    bank["address"],
                    bank["size"],
                    self.device_id,
                    f"dmabuf_fd={bank['fd']},offset=0",
                )
                for bank in self.tt_dram_banks.values()
            ],
            self.nixl_memory_type,
        )
        self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        self._registered_descs.append(descs)

        self.device_kv_caches = {}
        self.dst_num_blocks[self.engine_id] = self.num_blocks
        self.dst_region_num_blocks[self.engine_id] = self.region_num_blocks
        self.dst_region_group_ids[self.engine_id] = self.region_group_ids
        self.dst_uses_region_group_mapping[self.engine_id] = (
            self._uses_region_group_mapping
        )
        self.dst_region_mem_types[self.engine_id] = self.region_mem_types

        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )
        agent_metadata = base_worker.NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.nixl_wrapper.get_agent_metadata(),
            device_id=self.device_id,
            kv_caches_base_addr=base_addresses,
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            block_strides=self.block_stride_per_layer,
            kv_cache_layout=self.kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            ple_block_len=None,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=1,
            region_num_blocks=self.region_num_blocks,
            region_group_ids=self.region_group_ids,
            region_names=self.region_names,
            region_mem_types=self.region_mem_types,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            region_members=self.region_members,
            packed_member_layouts={},
        )
        self.xfer_handshake_metadata = base_worker.NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=msgspec.msgpack.Encoder().encode(agent_metadata),
        )

    register_kv_caches.upstream = upstream
    worker_cls.register_kv_caches = register_kv_caches

    upstream_add = worker_cls.add_remote_agent

    def add_remote_agent(self, nixl_agent_meta, *args, **kwargs):
        if (
            hasattr(self, "tt_dram_banks")
            and nixl_agent_meta.block_size != self.block_size
        ):
            raise NotImplementedError(
                "KV in TT card DRAM needs the same block size on both servers: "
                f"local block size {self.block_size}, block size "
                f"{nixl_agent_meta.block_size} on engine {nixl_agent_meta.engine_id}."
            )
        return upstream_add(self, nixl_agent_meta, *args, **kwargs)

    add_remote_agent.upstream = upstream_add
    worker_cls.add_remote_agent = add_remote_agent

    upstream_shutdown = worker_cls.shutdown

    def shutdown(self) -> None:
        """Shut down as upstream does, then release the banks' dma-bufs."""
        upstream_shutdown(self)
        if not hasattr(self, "tt_dram_banks"):
            return
        import ttnn

        for bank in self.tt_dram_banks.values():
            os.close(bank["fd"])
            ttnn.experimental.release_dram_bank_address_range(
                bank["address"], bank["size"]
            )
        del self.tt_dram_banks

    shutdown.upstream = upstream_shutdown
    worker_cls.shutdown = shutdown


def _install_diffusion_gemma_architecture_patch() -> None:
    """Resolve DiffusionGemma through its TT architecture before config hooks.

    ``ModelConfig`` resolves its architecture and immediately dispatches through
    vLLM's ``MODELS_CONFIG_MAP``. The upstream bare architecture has a diffusion
    hook that configures CUDA attention, speculative canvas accounting, and
    generation defaults before ``TTPlatform.check_and_update_config`` can run.
    Rewrite the two checkpoint architecture names as the HF config is loaded so
    registry inspection selects the TT alias and that upstream hook never runs.
    """
    from vllm.config import model as model_config_module

    original_get_config = model_config_module.get_config
    if getattr(original_get_config, "_tt_diffusion_gemma_architecture_patch", False):
        return

    def get_config_with_tt_diffusion_gemma(*args, **kwargs):
        hf_config = original_get_config(*args, **kwargs)
        architectures = getattr(hf_config, "architectures", None)
        if architectures:
            hf_config.architectures = [
                _DIFFUSION_GEMMA_TT_ARCHITECTURES.get(arch, arch)
                for arch in architectures
            ]
        return hf_config

    get_config_with_tt_diffusion_gemma._tt_diffusion_gemma_architecture_patch = True
    model_config_module.get_config = get_config_with_tt_diffusion_gemma


def _should_pre_register_tt_test_models_from_cli() -> bool:
    """Return True iff CLI TT config enables TT test models.

    `TTPlatform.pre_register_and_update()` runs before `VllmConfig` is
    constructed, but ModelConfig may inspect architectures early.
    """
    argv = list(sys.argv[1:])

    def _parse_namespaced_config(raw: str) -> dict | None:
        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    cfg = None
    for i, arg in enumerate(argv):
        if "=" in arg:
            flag, value = arg.split("=", 1)
            if flag.replace("_", "-") == "--additional-config":
                cfg = _parse_namespaced_config(value) or cfg
        elif arg.replace("_", "-") == "--additional-config" and i + 1 < len(argv):
            cfg = _parse_namespaced_config(argv[i + 1]) or cfg

    tt_config = cfg.get("tt", {}) if cfg else {}
    return bool(
        isinstance(tt_config, dict) and tt_config.get("register_test_models") is True
    )


def _install_tt_harmony_truncation_patch() -> None:
    """Use right truncation for TT GPT-OSS tokenizers.

    GPT-OSS harmony prompts carry template/control tokens at the beginning, which
    upstream's ``truncation_side="left"`` default for generate models drops when
    prompt truncation is requested. TT keeps the prefix and truncates from the
    right instead.

    ``cached_tokenizer_from_config`` is the hook because it is the call that
    builds the engine's tokenizer. ``tokenizer_args_from_config`` looks like the
    natural target but is not: its only caller keeps the renderer mode and
    discards the tokenizer kwargs. Injecting into the incoming kwargs also keeps
    the downstream ``lru_cache`` keyed on ``truncation_side`` rather than
    mutating a cached result.

    ``vllm.renderers.registry`` binds the name at import time, so patch the
    module too when it is already loaded; if it loads later it picks up the
    replacement from ``vllm.tokenizers.registry``.

    TODO: remove this once fixed in vLLM core.
    """
    import vllm.tokenizers.registry as tokenizer_registry

    if hasattr(tokenizer_registry, "_tt_original_cached_tokenizer_from_config"):
        return

    original = tokenizer_registry.cached_tokenizer_from_config
    tokenizer_registry._tt_original_cached_tokenizer_from_config = original

    def cached_tokenizer_from_config_tt(model_config, **kwargs):
        tokenizer_name = str(getattr(model_config, "tokenizer", "") or "").lower()
        if (
            "truncation_side" not in kwargs
            and model_config.runner_type in ("generate", "draft")
            and "gpt-oss" in tokenizer_name
        ):
            kwargs["truncation_side"] = "right"
        return original(model_config, **kwargs)

    tokenizer_registry.cached_tokenizer_from_config = cached_tokenizer_from_config_tt

    renderer_registry = sys.modules.get("vllm.renderers.registry")
    if renderer_registry is not None:
        renderer_registry.cached_tokenizer_from_config = cached_tokenizer_from_config_tt


# What upstream's xgrammar backend passes for ``disable_any_whitespace``, and
# what TT passes instead.
_XGRAMMAR_COMPACT_JSON_SEPARATORS = (",", ":")
_XGRAMMAR_SPACED_JSON_SEPARATORS = (", ", ": ")


class _TTSpacedJsonSeparatorsCompiler:
    """Forward to an ``xgrammar.GrammarCompiler``, with spaced JSON separators."""

    def __init__(self, compiler: Any) -> None:
        self._compiler = compiler

    def compile_json_schema(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("separators") == _XGRAMMAR_COMPACT_JSON_SEPARATORS:
            kwargs["separators"] = _XGRAMMAR_SPACED_JSON_SEPARATORS
        return self._compiler.compile_json_schema(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._compiler, name)


def _install_tt_xgrammar_json_separators_patch() -> None:
    """Allow one space after ``,`` and ``:`` in TT's whitespace-free JSON.

    TT sets ``disable_any_whitespace`` (``_apply_check_and_update_config``).
    The xgrammar backend turns it into ``separators=(",", ":")``, a grammar that
    forbids the ``": "`` and ``", "`` that models emit between JSON fields.
    Under that grammar Llama-3.1-8B and Qwen2.5-VL on TT fill string fields
    with filler such as ``", "``. ``(", ", ": ")`` is xgrammar's own default for
    ``any_whitespace=False``: still no free whitespace, so the whitespace loop
    that flag prevents stays impossible.

    EngineCore builds the backend on its first structured request. With vLLM's
    default ``fork`` start method, EngineCore inherits this patch from the
    process that ran the config hook. ``__post_init__`` is the hook because it
    creates the compiler that every JSON request of the backend compiles through.
    """
    from vllm.v1.structured_output import backend_xgrammar

    if hasattr(backend_xgrammar, "_tt_original_xgrammar_post_init"):
        return

    original = backend_xgrammar.XgrammarBackend.__post_init__
    backend_xgrammar._tt_original_xgrammar_post_init = original

    def xgrammar_post_init_tt(self) -> None:
        original(self)
        if self.disable_any_whitespace:
            self.compiler = _TTSpacedJsonSeparatorsCompiler(self.compiler)

    backend_xgrammar.XgrammarBackend.__post_init__ = xgrammar_post_init_tt


def _install_tt_async_spec_method_patch() -> None:
    """Let the TT model-owned drafter through upstream's async-scheduling gate.

    ``VllmConfig.__post_init__`` decides asynchronous scheduling against the
    speculative method name, and it decides before ``check_and_update_config``
    runs: under the V1 model runner, an explicit ``--async-scheduling`` raises
    for any method outside EAGLE/MTP/draft_model/NGram GPU/DSpark/DFlash, and
    the default path rewrites the setting to False for the same set. TT uses
    the ``custom_class`` extension category for its model-owned drafter. The
    ordinary platform validation hook runs too late to admit that category
    through the upstream check.

    That check reads one module-level name, ``EagleModelTypes``, which
    ``vllm.config.vllm`` imports and uses nowhere else. Rebinding that name to
    a widened ``Literal`` changes exactly that condition, in that module,
    and leaves every other consumer of the type alone: each imports it into its
    own namespace. Everything else upstream checks stays in force, including
    the executor's support, ``disable_padded_drafter_batch``, and the
    configuration that follows from the resolved setting, and
    ``--no-async-scheduling`` still disables.

    Installed only in a process that can serve TT models: from the TT platform
    hooks, and from the general-plugin entry point once ttnn imports. Whether a
    given model may serve the pairing is still the plugin's own admission
    decision.

    TODO: remove this once vLLM admits a proposer-owning platform through a
    hook of its own.
    """
    import vllm.config.vllm as vllm_config_module

    if hasattr(vllm_config_module, "_tt_original_eagle_model_types"):
        return
    if hasattr(vllm_config_module, "_tt_async_spec_gate_problem"):
        return

    problem = _async_spec_gate_shape_problem(vllm_config_module)
    if problem is not None:
        # This runs in every TT process, including launches that never
        # speculate, so an unrecognized gate must not fail them. Unpatched,
        # upstream refuses an explicit --async-scheduling for the model-owned
        # drafter and otherwise serves it synchronously;
        # _warn_unpatched_async_spec_gate tells that launch why.
        vllm_config_module._tt_async_spec_gate_problem = problem
        return
    original = vllm_config_module.EagleModelTypes
    vllm_config_module._tt_original_eagle_model_types = original
    vllm_config_module.EagleModelTypes = Literal[
        tuple(get_args(original)) + (MODEL_OWNED_DRAFT_METHOD,)
    ]


def _async_spec_gate_shape_problem(vllm_config_module: Any) -> str | None:
    """Why the gate no longer looks like the one documented, or None.

    The rebind has no effect when upstream inlines the method list, renames it,
    or routes the decision through a helper: the name still exists and still
    holds ``custom_class`` while asynchronous scheduling stays disabled for the
    model-owned drafter. The source is checked for the comparison the patch
    acts through, so that case is reported instead of passing as patched.
    """
    import inspect

    try:
        source = inspect.getsource(vllm_config_module.VllmConfig.__post_init__)
    except (OSError, TypeError) as error:  # pragma: no cover - source ships
        return (
            "TT cannot verify vLLM's asynchronous-scheduling gate because "
            f"VllmConfig.__post_init__ has no readable source: {error}. The TT "
            "patch admitting the model-owned drafter is not applied, so it "
            "serves without asynchronous scheduling"
        )
    comparisons = source.count(_ASYNC_SPEC_GATE_COMPARISON)
    if comparisons != _ASYNC_SPEC_GATE_COMPARISONS:
        return (
            "TT expects vLLM's asynchronous-scheduling gate to test the "
            "speculative method with "
            f"{_ASYNC_SPEC_GATE_COMPARISON!r} exactly "
            f"{_ASYNC_SPEC_GATE_COMPARISONS} times in "
            f"VllmConfig.__post_init__, and found {comparisons}. This vLLM has "
            "restructured that decision, so the TT patch admitting the "
            "model-owned drafter is not applied and it serves without "
            "asynchronous scheduling. Pin the supported vLLM version, or "
            "update _install_tt_async_spec_method_patch to the new structure"
        )
    return None


def _warn_unpatched_async_spec_gate(vllm_config: Any) -> None:
    """Tell a model-owned drafter launch why it runs without async scheduling."""
    import vllm.config.vllm as vllm_config_module

    problem = getattr(vllm_config_module, "_tt_async_spec_gate_problem", None)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    method = getattr(speculative_config, "method", None)
    if problem is not None and method == MODEL_OWNED_DRAFT_METHOD:
        logger.warning_once(problem)


def _uninstall_tt_async_spec_method_patch() -> None:
    """Restore the upstream gate, for tests that assert the unpatched one."""
    import vllm.config.vllm as vllm_config_module

    if hasattr(vllm_config_module, "_tt_async_spec_gate_problem"):
        del vllm_config_module._tt_async_spec_gate_problem
    original = getattr(vllm_config_module, "_tt_original_eagle_model_types", None)
    if original is None:
        return
    vllm_config_module.EagleModelTypes = original
    del vllm_config_module._tt_original_eagle_model_types


def _pin_v1_model_runner() -> None:
    """Keep the engine on vLLM's V1 model runner.

    ``VllmConfig.use_v2_model_runner`` defaults on for every architecture when
    Triton is present and no requested feature is refused under V2.
    The TT runner reads the V2 scheduler output, where a request resumed after
    preemption arrives in ``scheduled_new_reqs`` with its history in
    ``NewRequestData.prefill_token_ids``. Known V2 differences the TT backend
    does not handle yet:

    - ``InputProcessor`` loads custom logits processors with the V2 loader
      (``vllm.v1.worker.gpu.sample.logits_processor``), which rejects a class
      without the V2 interface, while ``TTModelRunner`` builds its processors
      with the V1 ``build_logitsprocs``.
    - ``VllmConfig`` refuses the ``ngram`` speculative method under V2, and TT
      n-gram drafting uses the V1 ``NgramProposer``.

    Upstream only spares TT today because ``HAS_TRITON`` is false on a TT host,
    which flips when an NVIDIA driver is present or ``CUDA_VISIBLE_DEVICES`` is
    set to the empty string. Pin the variable rather than rely on that. Two
    options select V2 whatever the variable says: ``--watermark-config``, and
    ``attention_config.hisparse_config``, which raises when the variable is 0.

    Refuse an explicit opt-in instead of honoring it: the TT backend has not
    been validated on the V2 path, so a clear failure is more useful than an
    unvalidated run.
    """
    requested = os.environ.get(_V2_MODEL_RUNNER_ENV)
    if requested is not None and requested != "0":
        raise ValueError(
            f"{_V2_MODEL_RUNNER_ENV}={requested!r} selects vLLM's V2 model "
            "runner. The TT backend does not implement all of the V2 "
            "model-runner contract yet: custom logits processors are loaded "
            "for V2 but run as V1, and n-gram drafting needs V1. Unset "
            f"{_V2_MODEL_RUNNER_ENV} or set it to 0."
        )
    os.environ[_V2_MODEL_RUNNER_ENV] = "0"


def _neutralize_model_owned_sampling(params) -> list[str]:
    """Reset HTTP sampling controls on the cloned per-request SamplingParams.

    The model owns its Gumbel sampler and temperature schedule, but common
    OpenAI clients still send transport sampling controls, so they are
    accepted and ignored. Returns the neutralized fields for logging.
    """
    ignored = []
    if params.temperature != 1.0:
        ignored.append(f"temperature={params.temperature!r}")
        params.temperature = 1.0
    if params.top_p != 1.0:
        ignored.append(f"top_p={params.top_p!r}")
        params.top_p = 1.0
    if params.top_k not in (0, -1):
        ignored.append(f"top_k={params.top_k!r}")
        params.top_k = 0
    if params.min_p != 0.0:
        ignored.append(f"min_p={params.min_p!r}")
        params.min_p = 0.0
    if params.seed is not None:
        ignored.append(f"seed={params.seed!r}")
        params.seed = None
    if params.presence_penalty != 0.0:
        ignored.append(f"presence_penalty={params.presence_penalty!r}")
        params.presence_penalty = 0.0
    if params.frequency_penalty != 0.0:
        ignored.append(f"frequency_penalty={params.frequency_penalty!r}")
        params.frequency_penalty = 0.0
    if params.repetition_penalty != 1.0:
        ignored.append(f"repetition_penalty={params.repetition_penalty!r}")
        params.repetition_penalty = 1.0
    return ignored


def _install_tt_input_processor_patch() -> None:
    """Scope request admission to its engine and own block-output defaults.

    Platform.validate_request receives no VllmConfig. Bind the requesting
    InputProcessor's VllmConfig for that call so another live engine cannot
    replace its speculative admission policy. ContextVar keeps concurrent
    calls separate and restores the outer engine after a nested request.

    vLLM 0.25.1 validates caller-owned SamplingParams before cloning them, then
    resolves max_tokens=None on the clone. Patch that narrow boundary so TT can
    reject resumable streaming-input chunks before EngineCore admits any, and
    neutralize model-owned sampling controls and round the whole-canvas default
    on the clone, without mutating the shared caller-owned input. The separate
    AsyncLLM entry-point guard rejects streaming-input sessions before their
    synthetic final request can be created; this remains a chunk-level backstop.

    TODO: remove once vLLM exposes a platform hook for per-request defaults.
    """
    import vllm.v1.engine.input_processor as input_processor
    from vllm.sampling_params import SamplingParams

    if hasattr(input_processor, "_tt_original_process_inputs"):
        return

    original = input_processor.InputProcessor.process_inputs
    input_processor._tt_original_process_inputs = original

    def process_inputs_tt(self, request_id, prompt, params, *args, **kwargs):
        output_size = get_tt_output_tokens_per_step(self.vllm_config)
        is_block_output_model = is_tt_block_output_model(self.vllm_config)
        if is_block_output_model and kwargs.get("resumable", False):
            raise ValueError(
                "TT block-output models do not support resumable "
                "streaming-input requests"
            )

        unresolved_max_tokens = (
            isinstance(params, SamplingParams) and params.max_tokens is None
        )
        token = _tt_request_vllm_config.set(self.vllm_config)
        try:
            request = original(self, request_id, prompt, params, *args, **kwargs)
        finally:
            _tt_request_vllm_config.reset(token)

        cloned_params = request.sampling_params
        if not is_block_output_model or cloned_params is None:
            return request

        ignored = _neutralize_model_owned_sampling(cloned_params)
        if ignored:
            logger.warning_once(
                "This block-output model uses its model-owned sampler; HTTP "
                "sampling controls are accepted but ignored."
            )
            logger.debug(
                "Ignoring unsupported sampling controls for block-output model: %s",
                "; ".join(ignored),
            )

        if unresolved_max_tokens:
            prompt_len = length_from_prompt_token_ids_or_embeds(
                request.prompt_token_ids, request.prompt_embeds
            )
            cloned_params.max_tokens = TTPlatform._resolve_block_output_max_tokens(
                prompt_len=prompt_len,
                requested_max_tokens=None,
                output_size=output_size,
                max_model_len=self.model_config.max_model_len,
            )
        return request

    input_processor.InputProcessor.process_inputs = process_inputs_tt


def _install_tt_dp_prefix_cache_routing_patch() -> None:
    """Route a standard-DP request to the engine holding its cached prefix.

    vLLM's DP load balancer, ``DPLBAsyncMPClient.get_core_engine_for_request``,
    picks the least-loaded engine and honors a ``data_parallel_rank`` the
    request already carries. It runs in the API server, which reads no
    engine's prefix cache, so ``vllm_tt_plugin.prefix_routing`` keeps a record
    of which engine each prompt block was sent to and pins the request through
    that field. A prefix-cache reset clears the record. Only the load-balancing
    client is patched: the other clients serve one engine and route nothing.
    The record is per client, so a launch with several API servers routes on
    each server's own dispatches.

    TODO: remove once vLLM exposes a routing hook for DP engines.
    """
    import vllm.v1.engine.core_client as core_client

    from vllm_tt_plugin.prefix_routing import forget_dp_prefix_mirror, route_dp_request

    if hasattr(core_client, "_tt_original_get_core_engine_for_request"):
        return

    client_cls = core_client.DPLBAsyncMPClient
    original = client_cls.get_core_engine_for_request
    core_client._tt_original_get_core_engine_for_request = original
    original_reset = client_cls.reset_prefix_cache_async
    core_client._tt_original_dp_reset_prefix_cache_async = original_reset

    def get_core_engine_for_request_tt(self, request):
        return route_dp_request(self, request, original)

    async def reset_prefix_cache_async_tt(self, *args, **kwargs):
        forget_dp_prefix_mirror(self)
        return await original_reset(self, *args, **kwargs)

    client_cls.get_core_engine_for_request = get_core_engine_for_request_tt
    client_cls.reset_prefix_cache_async = reset_prefix_cache_async_tt


def _install_block_output_streaming_input_patch() -> None:
    """Reject streaming-input sessions before vLLM creates a final request."""
    import vllm.v1.engine.async_llm as async_llm

    if hasattr(async_llm, "_tt_original_add_streaming_input_request"):
        return

    original = async_llm.AsyncLLM._add_streaming_input_request
    async_llm._tt_original_add_streaming_input_request = original

    async def add_streaming_input_request_tt(self, *args, **kwargs):
        if is_tt_block_output_model(self.vllm_config):
            raise ValueError(
                "TT block-output models do not support resumable "
                "streaming-input requests"
            )
        return await original(self, *args, **kwargs)

    async_llm.AsyncLLM._add_streaming_input_request = add_streaming_input_request_tt


def _install_block_output_reset_abort_patch() -> None:
    """Abort running block requests so a requested cache reset succeeds.

    vLLM's ``reset_prefix_cache(reset_running_requests=True)`` preempts running
    requests and later resumes them by replaying their committed tokens; a
    half-generated canvas cannot resume, so ``TTScheduler`` refuses the reset
    while block requests run. The engine layer owns client notification
    (``_send_abort_outputs``), so abort the running requests here before the
    scheduler delegates upstream -- but ONLY when that notifier exists: a bare
    in-process ``EngineCore`` has no output path, and silently removing a
    running request would leave its caller waiting forever, so those engines
    fall through to the scheduler guard's raise instead.
    ``pause_generation(mode="keep")`` reaches the same method from its deferred
    idle callback while intentionally retaining live requests; that path is
    left to the scheduler guard, which refuses the reset by returning False.
    """
    import vllm.v1.engine.core as engine_core
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    if hasattr(engine_core, "_tt_original_reset_prefix_cache"):
        return

    original = engine_core.EngineCore.reset_prefix_cache
    engine_core._tt_original_reset_prefix_cache = original

    def reset_prefix_cache_tt(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        scheduler = self.scheduler
        require_tt_output_tokens_per_step(scheduler.vllm_config)
        cannot_resume = tt_requests_cannot_resume(scheduler.vllm_config)
        # Aborting is only legal when the engine can tell the owning clients
        # (EngineCoreProc._send_abort_outputs finishes their streams).
        # ``finish_requests`` emits no output itself -- upstream assumes the
        # client initiated the abort -- so without a notifier the request
        # would vanish and its caller would wait forever.
        send_abort_outputs = getattr(self, "_send_abort_outputs", None)
        if (
            reset_running_requests
            and send_abort_outputs is not None
            and cannot_resume
            and scheduler.running
            and scheduler.pause_state != PauseState.PAUSED_ALL
        ):
            aborted = scheduler.finish_requests(
                [request.request_id for request in scheduler.running],
                RequestStatus.FINISHED_ABORTED,
            )
            logger.warning(
                "Prefix-cache reset aborted %d running request(s) that cannot "
                "resume (block output or stage outputs).",
                len(aborted),
            )
            send_abort_outputs(aborted)
        return original(self, reset_running_requests, reset_connector)

    engine_core.EngineCore.reset_prefix_cache = reset_prefix_cache_tt


def _install_block_output_pause_guard_patch() -> None:
    """Refuse ``pause_generation(mode="keep", clear_cache=True)`` with live
    block requests.

    The keep-mode cache reset runs from the engine's deferred idle callback,
    after the scheduler is already paused. ``EngineCore._reset_caches`` turns
    the scheduler's ``False`` into a generic "Failed to reset the KV connector
    cache" error on the pause Future, which does not name the live request
    that blocked the reset. Refusing here, before any pause state changes,
    surfaces the conflict synchronously and names it: the raise is caught by
    ``_invoke_utility_method`` and returned to the client as a failed call.
    ``EngineCoreProc`` overrides ``pause_scheduler``, so both classes are
    wrapped.
    """
    import vllm.v1.engine.core as engine_core

    if hasattr(engine_core, "_tt_original_pause_scheduler"):
        return

    originals = {
        cls: cls.pause_scheduler
        for cls in (engine_core.EngineCore, engine_core.EngineCoreProc)
    }
    engine_core._tt_original_pause_scheduler = originals[engine_core.EngineCore]

    def _wrap(original):
        def pause_scheduler_tt(self, mode="abort", clear_cache=True):
            scheduler = self.scheduler
            require_tt_output_tokens_per_step(scheduler.vllm_config)
            if (
                mode == "keep"
                and clear_cache
                and tt_requests_cannot_resume(scheduler.vllm_config)
                and scheduler.running
            ):
                raise ValueError(
                    "pause_generation(mode='keep', clear_cache=True) cannot "
                    "clear the cache of a live request that cannot be preempted "
                    "and resumed (block output or stage outputs). Retry with "
                    "clear_cache=False or mode='abort'."
                )
            return original(self, mode, clear_cache)

        return pause_scheduler_tt

    for cls, original in originals.items():
        cls.pause_scheduler = _wrap(original)


def _iter_extra_model_bundles():
    """Yield ``(folder, arch, main_class)`` for each bundle under ``EXTRA_MODELS_DIR``.

    ``EXTRA_MODELS_DIR`` is a directory of self-contained per-model bundle
    folders. Each folder holds a ``vllm_metadata.json`` (``arch`` = HF
    architecture name, ``main_class`` = ``"module:Class"`` implementing the vLLM
    generator adapter) plus the adapter class and its dependencies. Any
    distribution tool (e.g. tt-kernel) can drop a bundle folder here and have it
    registered with no source edit to this plugin. Malformed / incomplete folders
    are skipped with a warning.
    """
    base = os.getenv("EXTRA_MODELS_DIR")
    if not base:
        return

    if not os.path.isdir(base):
        logger.warning("EXTRA_MODELS_DIR=%s is not a directory; ignoring.", base)
        return

    for name in sorted(os.listdir(base)):
        folder = os.path.join(base, name)
        if not os.path.isdir(folder):
            continue

        meta_path = os.path.join(folder, "vllm_metadata.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path) as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            logger.warning(
                "Skipping %s: cannot read vllm_metadata.json (%s)", folder, exc
            )
            continue

        arch = data.get("arch")
        main_class = data.get("main_class")
        if not arch or not main_class:
            logger.warning(
                "Skipping %s: vllm_metadata.json needs 'arch' and 'main_class'.",
                folder,
            )
            continue

        yield folder, arch, main_class


def _register_models_from_extra_dir(ModelRegistry) -> int:
    """Register every model found under ``EXTRA_MODELS_DIR``; return the count.

    Registration is lazy (a ``"module:Class"`` string resolved by vLLM later), so
    a bundle folder that carries its own adapter module must stay importable when
    that resolution happens. We ``append`` the folder to ``sys.path`` (never
    ``insert(0)``, so an installed package of the same name always wins and
    nothing is shadowed); built-in adapters given as a full dotted path resolve
    normally and need no path entry. The arch is registered under the plugin's
    ``TT``-prefixed convention (mirroring ``check_and_update_config``).
    """
    count = 0

    for folder, arch, main_class in _iter_extra_model_bundles():
        if folder not in sys.path:
            sys.path.append(folder)

        tt_arch = arch if arch.startswith("TT") else "TT" + arch
        _register_model_if_missing(ModelRegistry, tt_arch, main_class)

        logger.info(
            "Registered TT model %s -> %s (from EXTRA_MODELS_DIR/%s)",
            tt_arch,
            main_class,
            os.path.basename(folder),
        )

        count += 1

    return count


def _builtin_models_enabled() -> bool:
    """Whether to register the built-in (hard-coded) TT model map.

    Defaults to enabled for backward compatibility. Set
    ``TT_VLLM_BUILTIN_MODELS=0`` to rely solely on ``EXTRA_MODELS_DIR`` (the
    intended end-state once all models ship as bundles). Any of 0/false/no/off
    disables it.
    """
    val = os.getenv("TT_VLLM_BUILTIN_MODELS")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def register_tt_models(register_test_models=False) -> None:
    from vllm.model_executor.models.registry import ModelRegistry

    # Operator overrides register FIRST: an explicit per-launch
    # TT_MODEL_CLASS_OVERRIDES entry is the most specific intent and wins over
    # bundles and built-ins via the if-missing precedence below.
    for _arch, _target in _tt_model_class_overrides().items():
        # UNCONDITIONAL: ModelRegistry already holds every architecture upstream
        # vLLM ships (362 in vLLM 0.26.0), so if-missing would discard the
        # override with no diagnostic. Upstream permits re-registration. The
        # TT-prefixed form is the one vLLM resolves (see the parser docstring);
        # register the bare form too so nothing depends on which one ran first.
        _tt_arch = _arch if _arch.startswith("TT") else "TT" + _arch
        for _name in dict.fromkeys((_tt_arch, _arch)):
            ModelRegistry.register_model(_name, _target)
        logger.info("Applied TT_MODEL_CLASS_OVERRIDES: %s -> %s", _tt_arch, _target)

    # Dynamic hook: register any bundles dropped under EXTRA_MODELS_DIR. Runs
    # before the built-ins so a distributed bundle can supply a model without
    # touching this file.
    _register_models_from_extra_dir(ModelRegistry)

    # DiffusionGemma aliases register regardless of the builtin-map switch:
    # they are the counterpart of the always-installed checkpoint-architecture
    # rewrite, and skipping them would turn a bundles-only launch into an
    # unactionable "TTDiffusionGemmaForBlockDiffusion is not supported" error
    # naming an architecture the operator never configured. if-missing keeps
    # an EXTRA_MODELS_DIR bundle registered above authoritative.
    _diffusion_gemma_target = (
        "models.experimental.diffusion_gemma.tt.generator_vllm:"
        "DiffusionGemmaForCausalLM"
    )
    for arch in (
        "DiffusionGemmaForCausalLM",
        *_DIFFUSION_GEMMA_TT_ARCHITECTURES.values(),
    ):
        _register_model_if_missing(ModelRegistry, arch, _diffusion_gemma_target)

    # Built-in map. Kept for compatibility; disable with TT_VLLM_BUILTIN_MODELS=0.
    if not _builtin_models_enabled():
        if register_test_models:
            register_tt_test_models()
        return

    llama_text_version = os.getenv("TT_LLAMA_TEXT_VER", "tt_transformers")
    if llama_text_version == "tt_transformers":
        path_llama_text = "models.tt_transformers.tt.generator_vllm:LlamaForCausalLM"
    elif llama_text_version == "llama3_70b_galaxy":
        path_llama_text = (
            "models.demos.llama3_70b_galaxy.tt.generator_vllm:LlamaForCausalLM"
        )
    elif llama_text_version == "llama2_70b":
        path_llama_text = (
            "models.demos.t3000.llama2_70b.tt.generator_vllm:TtLlamaForCausalLM"
        )
    elif llama_text_version == "llama31_8b_qb2":
        path_llama_text = (
            "models.demos.llama31_8b_qb2.tt.generator_vllm:LlamaForCausalLM"
        )
    else:
        raise ValueError(
            f"Unsupported TT Llama version: {llama_text_version}, "
            "pick one of [tt_transformers, llama3_70b_galaxy, "
            "llama2_70b, llama31_8b_qb2]"
        )

    # Llama3.1/3.2 - Text
    _register_model_if_missing(ModelRegistry, "TTLlamaForCausalLM", path_llama_text)

    # Llama3.2 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTMllamaForConditionalGeneration",
        "models.tt_transformers.tt.generator_vllm:MllamaForConditionalGeneration",
    )

    # Qwen2.5 - Text
    path_qwen_text = "models.tt_transformers.tt.generator_vllm:QwenForCausalLM"
    _register_model_if_missing(ModelRegistry, "TTQwen2ForCausalLM", path_qwen_text)

    # Qwen3 - Text
    qwen3_text_version = os.getenv("TT_QWEN3_TEXT_VER", "tt_transformers")
    if qwen3_text_version == "tt_transformers":
        path_qwen3_text = "models.tt_transformers.tt.generator_vllm:QwenForCausalLM"
    elif qwen3_text_version == "qwen3_32b_galaxy":
        path_qwen3_text = (
            "models.demos.llama3_70b_galaxy.tt.generator_vllm:QwenForCausalLM"
        )
    else:
        raise ValueError(
            f"Unsupported TT Qwen3 version: {qwen3_text_version}, "
            "pick one of [tt_transformers, qwen3_32b_galaxy]"
        )

    _register_model_if_missing(ModelRegistry, "TTQwen3ForCausalLM", path_qwen3_text)

    # Qwen3.5 - Text
    qwen35_text_version = os.getenv("TT_QWEN35_TEXT_VER", "qwen36_blackhole")
    if qwen35_text_version == "qwen36_blackhole":
        path_qwen35_text = (
            "models.demos.blackhole.qwen36.tt.qwen36_vllm:Qwen36ForCausalLM"
        )
    else:
        raise ValueError(
            f"Unsupported TT Qwen3.5 version: {qwen35_text_version}, "
            "pick one of [qwen36_blackhole]"
        )

    _register_model_if_missing(
        ModelRegistry, "TTQwen3_5ForConditionalGeneration", path_qwen35_text
    )

    # Qwen2.5 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen2_5_VLForConditionalGeneration",
        "models.demos.qwen25_vl.tt.generator_vllm:Qwen2_5_VLForConditionalGeneration",
    )

    # Qwen3 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen3VLForConditionalGeneration",
        "models.demos.qwen3_vl.tt.generator_vllm:Qwen3VLForConditionalGeneration",
    )

    # Qwen3-ForcedAligner - word timestamps (pooling, token_classify)
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen3ASRForcedAlignerForTokenClassification",
        "models.demos.audio.qwen3_asr.tt.generator_vllm:"
        "Qwen3ASRForcedAlignerForTokenClassification",
    )

    # Mistral - Text only
    _register_model_if_missing(
        ModelRegistry,
        "TTMistralForCausalLM",
        "models.tt_transformers.tt.generator_vllm:MistralForCausalLM",
    )

    # Mistral 3 - Multimodal (Vision + Text)
    _register_model_if_missing(
        ModelRegistry,
        "TTMistral3ForConditionalGeneration",
        "models.tt_transformers.tt.generator_vllm:Mistral3ForConditionalGeneration",
    )

    # Gemma3
    _register_model_if_missing(
        ModelRegistry,
        "TTGemma3ForConditionalGeneration",
        "models.tt_transformers.tt.generator_vllm:Gemma3ForConditionalGeneration",
    )

    # Gemma4 — text-only TT bridge.
    #
    # Gemma4 isn't in vLLM's upstream registry, so without an entry here
    # the upstream architecture resolver falls back to
    # ``TransformersMultiModalForCausalLM`` (because ``hf_config !=
    # hf_text_config`` for Gemma4's nested config — see
    # ``ModelConfig._get_transformers_backend_cls``) and crashes on the
    # ``_processor_factory`` assertion in the multimodal registry. The
    # plugin's later ``TT``-prefix logic runs after that resolution, so
    # it can't help.
    #
    # We register the plain HF arch names directly so upstream resolution
    # finds our class. Since ``Gemma4ForCausalLM`` (the TT class) does not
    # use ``SupportsMultiModal``, vLLM's ``_model_info.supports_multimodal``
    # is False, ``multimodal_config`` is not populated, and the request
    # path stays text-only — which matches what the TT model implements.
    # The ``TT``-prefixed aliases satisfy the plugin's later validation
    # in ``check_and_update_config`` so no override is needed.
    #
    # The 12B checkpoint is the "unified" multimodal variant: its config
    # declares ``architectures: ['Gemma4UnifiedForConditionalGeneration']``
    # with ``model_type: gemma4_unified`` and nested text/vision/audio
    # configs. Without the unified arch registered, the same nested-config
    # fallback resolves it to ``TransformersMultiModalForCausalLM``. We map
    # the unified arch (and its ``TT`` alias) to the same text-only TT class
    # so text-only inference runs on the unified checkpoint.
    _gemma4_target = "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
    for arch in (
        "Gemma4ForCausalLM",
        "Gemma4ForConditionalGeneration",
        "Gemma4UnifiedForConditionalGeneration",
        "TTGemma4ForCausalLM",
        "TTGemma4ForConditionalGeneration",
        "TTGemma4UnifiedForConditionalGeneration",
    ):
        _register_model_if_missing(ModelRegistry, arch, _gemma4_target)

    # Kolibri-1 (Aleph Alpha) model-local autoport, TP4 on Blackhole QB2.
    # The checkpoint's ``model_type: kolibri1`` has no Transformers config
    # class and no auto_map, so vLLM's config load fails before any
    # architecture lookup unless the type is registered in every process
    # (general plugins run in all of them). Upstream resolves the HF name
    # before the TT platform prefixes it, so both spellings are registered.
    # vLLM maps the bare name to its Transformers backend.
    _register_kolibri1_hf_config()
    _kolibri1_target = (
        "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm:"
        "KolibriForCausalLM"
    )
    _register_model_over_upstream(
        ModelRegistry, "Kolibri1ForCausalLM", _kolibri1_target
    )
    _register_model_if_missing(ModelRegistry, "TTKolibri1ForCausalLM", _kolibri1_target)

    # GLM-5.3-Flash (tt-metal models/demos/glm53_flash): the persistent-stack
    # adapter over the 32 chips of a Blackhole Galaxy. The checkpoint's
    # architecture is Glm5NextForConditionalGeneration (transformers >= 5.16,
    # model_type glm5_next). vLLM registers the bare Glm5Next names itself and
    # resolves the checkpoint's before the platform prefixes it, so the
    # TT-prefixed names are the ones that select the tt-metal adapter.
    _glm53_target = (
        "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM"
    )
    for arch in ("TTGlm5NextForConditionalGeneration", "TTGlm5NextForCausalLM"):
        _register_model_if_missing(ModelRegistry, arch, _glm53_target)

    # DiffusionGemma registers above the builtin-map switch: one complete
    # 256-token canvas per model step. Upstream owns the bare
    # DiffusionGemmaForBlockDiffusion registration; the plugin registers the
    # TT aliases plus the bare DiffusionGemmaForCausalLM name (which exists
    # nowhere upstream), and the early HF-config patch maps both supported
    # checkpoint names to the TT aliases before ModelConfig inspects the
    # registry.

    # DeepseekV3
    _register_model_if_missing(
        ModelRegistry,
        "TTDeepseekV3ForCausalLM",
        "models.demos.deepseek_v3.tt.generator_vllm:DeepseekV3ForCausalLM",
    )

    # GPT-OSS
    _register_model_if_missing(
        ModelRegistry,
        "TTGptOssForCausalLM",
        "models.tt_transformers.tt.generator_vllm:GptOssForCausalLM",
    )

    # Optionally register test models if explicitly enabled
    if register_test_models:
        register_tt_test_models()


def register_tt_test_models():
    """Register non-production TT models which are only used for testing."""
    from vllm.model_executor.models.registry import ModelRegistry

    # Fake model for testing multi-process inference on T3000
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyT3000MultiProcessModel",
        "models.vllm_test_utils.t3000_multiproc_test.test_model:DummyT3000MultiProcessModel",
    )

    # Fake model which does nothing, for measuring vLLM host overheads
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyNoOpModel",
        "models.vllm_test_utils.no_op_test.test_model:DummyNoOpModel",
    )

    # The same, implementing the speculative-decoding contract: the only way to
    # exercise the plugin's speculative path against a real engine, scheduler
    # and worker, and the instrument for measuring what a speculative step
    # costs on the host with no device work under it.
    _register_model_if_missing(
        ModelRegistry,
        "TTDummySpecDecodeModel",
        "models.vllm_test_utils.spec_test.test_model:DummySpecDecodeModel",
    )

    # Fake model for testing multi-host inference on dual Galaxy
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyDualGlxModel",
        "models.vllm_test_utils.dual_glx_ccl_test.test_model:DummyDualGlxModel",
    )


class TTPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "tt"
    device_type: str = "tt"
    device_control_env_var: str = "TT_VISIBLE_DEVICES"
    _standard_dp_visible_device_groups: ClassVar[list[str] | None] = None
    _standard_dp_mesh_grids: ClassVar[dict[str, tuple[int, int]]] = {}
    sample_on_device_mode: ClassVar[Literal["all", "decode_only"] | None] = None
    # Stored as a weakref in production so a torn-down engine's config stops
    # tripping the one-engine-per-process guard once nothing else holds it;
    # tests may seed a direct config object.
    _tt_vllm_config: ClassVar["weakref.ref[VllmConfig] | VllmConfig | None"] = None

    @staticmethod
    def _deref_admission_handle(handle) -> "VllmConfig | None":
        if isinstance(handle, weakref.ref):
            return handle()
        return handle

    @classmethod
    def _resolve_tt_admission_handle(cls) -> "VllmConfig | None":
        return cls._deref_admission_handle(cls._tt_vllm_config)

    # Disable torch.compile on TT platform - the triton version in tt-metal
    # is incompatible with torch's inductor backend.
    simple_compile_backend: str = "eager"

    @classmethod
    def device_id_to_physical_device_id(cls, device_id: int) -> str | int:
        """Map a DP rank to its whole comma-joined TT device group.

        Deviates from upstream, where ``device_id`` is a logical device index and
        the return is one physical id. Sound only because TT pins ``world_size``
        to 1, so upstream asks for exactly one id per DP rank and keeps it as a
        one-element list: ``assigned_physical_gpu_ids`` carries a group string,
        not the ``list[int]`` it declares. Anything reading that list as
        per-device, its length as a device count or its entries as ints, is
        wrong for TT.
        """
        groups = cls._standard_dp_visible_device_groups
        if groups is not None:
            return groups[device_id]
        return super().device_id_to_physical_device_id(device_id)

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        # Hybrid models (Gemma3/4, GPT-OSS) opt in to upstream's HMA via
        # ``HybridAttentionForCausalLM.get_kv_cache_spec`` so layers from
        # different attention groups can share DRAM tensors. Without this
        # override the base ``Platform`` returns ``False`` and HMA collapses
        # every ``SlidingWindowSpec`` back to ``FullAttentionSpec`` in
        # ``unify_hybrid_kv_cache_specs`` — defeating the entire point.
        return True

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum | None",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        """Name ``TTAttentionBackend``, whatever backend vLLM selected.

        TT runs no vLLM attention, but code outside the forward pass, such as
        ``NixlConnector``, still asks for a backend class.
        """
        return "vllm_tt_plugin.attention_backend.TTAttentionBackend"

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        """Let NIXL run on TT only with ``"kv_buffer_device": "tt"``.

        NIXL's Tenstorrent build transfers the KV in card DRAM directly; no KV
        is staged through a CPU buffer.
        """
        return {"tt": ("tt",)}

    @classmethod
    def get_nixl_memory_type(cls) -> str:
        """What NIXL's Tenstorrent build calls card memory: ``"VRAM"``."""
        return "VRAM"

    @classmethod
    def pre_register_and_update(
        cls, parser: FlexibleArgumentParser | None = None
    ) -> None:
        # Called during CLI/parser setup (APIServer). ModelConfig may
        # validate/inspect architectures before VllmConfig is constructed in
        # this process, so TT models must be registered before that (including
        # test models when the CLI override requests them).
        super().pre_register_and_update(parser)
        _pin_v1_model_runner()
        _install_api_lifespan_gc_patch()
        _install_torch_accelerator_cleanup_patch()
        _install_tt_harmony_truncation_patch()
        # Before ``EngineArgs.create_engine_config`` builds the VllmConfig,
        # which is where upstream decides asynchronous scheduling against the
        # speculative method name. This hook is that call's first statement.
        _install_tt_async_spec_method_patch()
        register_tt_models(
            register_test_models=_should_pre_register_tt_test_models_from_cli()
        )
        # Usually a no-op: the general-plugins entry point installs this in
        # every process. But VLLM_PLUGINS filters entry points independently
        # by name, so `VLLM_PLUGINS=tt` keeps the platform while dropping
        # `tt_model_registry` — without this idempotent reinstall the bare
        # DiffusionGemma architecture would reach upstream's config hook and
        # startup would abort blaming a --diffusion-config nobody passed.
        _install_diffusion_gemma_architecture_patch()

    @classmethod
    def import_kernels(cls) -> None:
        # Do not import vllm._C or vllm._moe_C
        pass

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return True

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def set_device(cls, device) -> None:
        # NixlConnector passes its NIXL device ID before a handshake, for
        # platforms whose threads each need a device context. TT has none.
        if device is None or isinstance(device, int):
            return

        import ttnn

        get_default_device = getattr(ttnn, "GetDefaultDevice", None)
        current_device = get_default_device() if callable(get_default_device) else None
        if current_device is not device:
            ttnn.SetDefaultDevice(device)

    @classmethod
    def _resolve_output_tokens_per_step(cls, model_class: type) -> int:
        """Validate and return a model's committed output-width capability."""
        model_capabilities: dict | None = getattr(
            model_class, "model_capabilities", None
        )
        output_tokens_per_step = (
            model_capabilities.get("output_tokens_per_step", 1)
            if model_capabilities
            else 1
        )
        if (
            isinstance(output_tokens_per_step, bool)
            or not isinstance(output_tokens_per_step, int)
            or output_tokens_per_step < 1
        ):
            raise ValueError(
                f"Invalid output_tokens_per_step={output_tokens_per_step!r} for "
                f"{model_class.__module__}.{model_class.__name__}; "
                "expected an integer >= 1"
            )
        return output_tokens_per_step

    @classmethod
    def _get_block_output_contract(cls) -> tuple[int, int] | None:
        """Read the live block width and frontend max-model-length limit."""
        vllm_config = cls._resolve_tt_admission_handle()
        if vllm_config is None or not is_tt_block_output_model(vllm_config):
            return None
        return (
            get_tt_output_tokens_per_step(vllm_config),
            int(vllm_config.model_config.max_model_len),
        )

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        # Before any read of ``vllm_config.use_v2_model_runner``, which
        # ``VllmConfig.__post_init__`` performs immediately after this hook.
        _pin_v1_model_runner()
        _install_api_lifespan_gc_patch()
        _install_torch_accelerator_cleanup_patch()
        _install_tt_harmony_truncation_patch()
        # Too late to change this config's asynchronous setting, which upstream
        # resolved before calling this hook. Installed anyway, for a process
        # that reaches configuration without the CLI path: a second engine, or
        # a direct VllmConfig construction, then finds the gate patched.
        _install_tt_async_spec_method_patch()
        _warn_unpatched_async_spec_gate(vllm_config)
        # A config without a model starts no engine (vLLM builds one as a default
        # and in tests), so there is nothing to resolve, and it must not take the
        # process's admission state from an engine that has a model.
        if vllm_config.model_config is None:
            return
        # The class carries process-level admission state, so a live
        # block-output engine cannot share the process with a second engine:
        # the reset below (and every class write after it) would corrupt the
        # contract the first engine validates against. Raise before touching
        # anything. Re-running the hook on the same config (EngineCore re-runs
        # __post_init__ in-process) is fine.
        previous_handle = cls._tt_vllm_config
        previous_tt_vllm_config = cls._resolve_tt_admission_handle()
        if (
            previous_tt_vllm_config is not None
            and previous_tt_vllm_config is not vllm_config
            and is_tt_block_output_model(previous_tt_vllm_config)
        ):
            # A dead engine's config may be alive only through an exception
            # traceback (a failed startup in a REPL survives via
            # sys.last_traceback); collect once before concluding that a live
            # engine occupies the process.
            previous_tt_vllm_config = None
            gc.collect()
            previous_tt_vllm_config = cls._resolve_tt_admission_handle()
        if (
            previous_tt_vllm_config is not None
            and previous_tt_vllm_config is not vllm_config
            and is_tt_block_output_model(previous_tt_vllm_config)
        ):
            # Unbind the frame locals before raising: this traceback must not
            # become the reference that keeps the stale config alive and
            # makes every retry fail the same way. (Rebound to None rather
            # than `del` so the names stay defined for later code paths.)
            previous_tt_vllm_config = None
            previous_handle = None
            raise ValueError(
                "One TT engine per process when a block-output model is "
                "involved: TTPlatform keeps process-level admission state "
                "that a second engine configuration would overwrite"
            )
        cls._standard_dp_visible_device_groups = None
        cls._standard_dp_mesh_grids = {}
        # Clear the admission handle for this attempt so a half-updated config
        # is not used for validate_request / get_max_output_tokens. Any raise
        # after this must restore the snapshot: otherwise a failed in-process
        # re-entry (EngineCore / worker init_device) drops a live block
        # engine's canvas contract.
        cls._tt_vllm_config = None
        try:
            cls._apply_check_and_update_config(vllm_config)
        except Exception:
            cls._tt_vllm_config = previous_handle
            # Keep the stale config out of this traceback's frame locals.
            previous_handle = None
            previous_tt_vllm_config = None
            raise

        # This process may already hold another engine's admission handle (an
        # AR engine shares a process freely, so the entry guard let it
        # through). A block-output engine must not START alongside it: block
        # models read the process-level contract from the handle. Applied
        # after _apply so the successor's blockness is known; the config
        # mutations above match the pre-existing ordering, where this check
        # also ran last.
        previous_tt_vllm_config = cls._deref_admission_handle(previous_handle)
        if previous_tt_vllm_config is vllm_config:
            previous_tt_vllm_config = None
        if previous_tt_vllm_config is not None and is_tt_block_output_model(
            vllm_config
        ):
            # Same remedy as the entry guard: a dead engine's config may be
            # alive only through cycles or a held traceback.
            previous_tt_vllm_config = None
            gc.collect()
            previous_tt_vllm_config = cls._deref_admission_handle(previous_handle)
            if previous_tt_vllm_config is vllm_config:
                previous_tt_vllm_config = None
            if previous_tt_vllm_config is not None:
                # The live predecessor keeps owning the process.
                cls._tt_vllm_config = previous_handle
                # Keep the stale config out of this traceback's frame locals.
                previous_tt_vllm_config = None
                previous_handle = None
                raise ValueError(
                    "One TT engine per process when a block-output model is "
                    "involved: TTPlatform keeps process-level admission state "
                    "that a second engine configuration would overwrite"
                )
        # Weakly: when the engine (and its config) is garbage-collected, the
        # guard stops treating this process as occupied.
        try:
            cls._tt_vllm_config = weakref.ref(vllm_config)
        except TypeError:
            # Test doubles without weakref support are held directly.
            cls._tt_vllm_config = vllm_config

    @classmethod
    def _apply_check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        assert (
            vllm_config.parallel_config.tensor_parallel_size == 1
            and vllm_config.parallel_config.pipeline_parallel_size == 1
        ), "TT backend does not support distributed execution"
        assert not vllm_config.lora_config, "LoRA is not supported for TT backend"

        # Device computes top-32 logprobs but the OpenAI API limits to 20
        MAX_TOP_K = 20

        model_config = vllm_config.model_config
        if model_config.max_logprobs > MAX_TOP_K:
            logger.warning(
                "max_logprobs=%d exceeds TT device limit of %d, clamping to %d",
                model_config.max_logprobs,
                MAX_TOP_K,
                MAX_TOP_K,
            )
            model_config.max_logprobs = MAX_TOP_K

        # vLLM resolved this from the upstream class; TT vision towers take
        # rescaled, normalized pixels, so keep that step in the CPU processor.
        mm_config = model_config.multimodal_config
        if mm_config is not None and mm_config.mm_device_do_normalize:
            mm_config.mm_device_do_normalize = False

        # Force the grammar backends to emit compact JSON. xgrammar and guidance
        # allow arbitrary inter-field whitespace by default; under greedy decoding
        # the model can pick a whitespace token as the argmax indefinitely,
        # exhausting the token budget before it emits a property name and
        # returning truncated, unparseable JSON. Masking whitespace out of the
        # grammar makes that loop structurally impossible for any decoding
        # strategy. Backend stays "auto" so schemas xgrammar cannot compile still
        # fall back to guidance (which also honors this flag); outlines and
        # lm-format-enforcer ignore it.
        vllm_config.structured_outputs_config.disable_any_whitespace = True
        _install_tt_xgrammar_json_separators_patch()

        # Import and register models from tt-metal.
        #
        # NOTE: We also register TT models early in `vllm_tt_plugin.worker`
        # (at module import time). That registration is required to handle
        # engine/worker subprocess startup ordering where model architectures
        # may be inspected (e.g. multimodal processor cache init) before this
        # `check_and_update_config()` hook is reached in that process.
        tt_config = get_tt_config(vllm_config)
        seeded_sampling_policy = get_tt_seeded_sampling_policy(vllm_config)
        if (
            seeded_sampling_policy == "host"
            and vllm_config.speculative_config is not None
        ):
            # A speculative verify commits through the model-owned accept walk,
            # bypassing the host sampler even when the model's base width is 1.
            raise ValueError(
                "seeded_sampling_policy='host' requires single-token sampling "
                "and cannot be combined with speculative decoding."
            )
        register_test_models = False
        if tt_config and "register_test_models" in tt_config:
            register_test_models = tt_config["register_test_models"]
            assert register_test_models in [True, False], (
                f"Invalid option register_test_models: {register_test_models}"
            )
        register_tt_models(register_test_models)

        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = TT_WORKER_CLS

        # For TT models, prepend "TT" to the architecture name,
        # e.g. "TTLlamaForCausalLM"
        arch_names = vllm_config.model_config.hf_config.architectures
        is_diffusion_gemma = any(
            arch.removeprefix("TT")
            in ("DiffusionGemmaForBlockDiffusion", "DiffusionGemmaForCausalLM")
            for arch in arch_names
        )
        for i in range(len(arch_names)):
            if not arch_names[i].startswith("TT"):
                arch_names[i] = "TT" + arch_names[i]
        # ModelConfig caches whether the model takes multimodal input, and
        # ModelConfig.__post_init__ fills that cache while the architecture
        # still names the upstream class. Drop it so the next read resolves the
        # TT class: a text-only TT class behind a multimodal upstream
        # architecture (Gemma4) otherwise keeps the upstream True, and the
        # renderer builds a multimodal processor the TT class does not have.
        vars(model_config).pop("_supports_multimodal_inputs_cache", None)

        # Verify that the TT architecture is registered in the model registry
        from vllm.model_executor.models.registry import ModelRegistry

        supported_archs = ModelRegistry.get_supported_archs()
        if not any(arch_name in supported_archs for arch_name in arch_names):
            tt_archs = sorted(
                [arch for arch in supported_archs if arch.startswith("TT")]
            )
            raise ValueError(
                f"No TT model architecture is registered for "
                f"model: '{vllm_config.model_config.model}'. "
                f"Available TT architectures: {tt_archs}"
            )

        # Setting attributes on the class level is kind of hacky, but
        # it's the only way to make validate_request depend on vllm_config
        # This is needed to catch incompatible requests early enough
        # to return an error instead of crashing.
        # TODO move this to tt_model_runner when request validation
        # stops depending on vllm_config

        if tt_config is not None and "sample_on_device_mode" in tt_config:
            sample_on_device_mode = tt_config["sample_on_device_mode"]
            assert sample_on_device_mode in [
                "all",
                "decode_only",
            ], f"Invalid sample_on_device_mode: {sample_on_device_mode}"
        else:
            sample_on_device_mode = None
        cls.sample_on_device_mode = sample_on_device_mode  # type: ignore[attr-defined]

        # Compat sampling uses the full vLLM sampling pipeline,
        # with logit processors and sampler, instead of our custom sampling.
        # It is enabled only if any of the requests in the batch requires it,
        # or if always_compat_sampling is enabled.

        always_compat_sampling = False
        if tt_config is not None and "always_compat_sampling" in tt_config:
            always_compat_sampling = tt_config["always_compat_sampling"]
            assert always_compat_sampling in [True, False], (
                "always_compat_sampling must be a boolean"
            )
            if always_compat_sampling:
                raise ValueError(
                    "always_compat_sampling is not yet supported for V1 TT backend."
                )
        cls.always_compat_sampling = always_compat_sampling  # type: ignore[attr-defined]

        # must perform local import to get around circular import
        from vllm.model_executor.model_loader.utils import get_model_architecture

        model_class, _ = get_model_architecture(vllm_config.model_config)

        # Get model capabilities from the class
        model_capabilities: dict | None = getattr(
            model_class, "model_capabilities", None
        )

        # Rewrites scheduler_config; nothing between here and the closing
        # ``verify_max_model_len`` reads the fields it touches.
        _apply_chunked_prefill_policy(vllm_config, model_capabilities, model_class)
        _validate_and_log_decode_interleave_policy(vllm_config)
        output_tokens_per_step = cls._resolve_output_tokens_per_step(model_class)
        if output_tokens_per_step > 1 and seeded_sampling_policy == "host":
            raise ValueError(
                "seeded_sampling_policy='host' requires single-token model "
                "output; block-output models own their sampling."
            )
        if (
            output_tokens_per_step > 1
            and model_capabilities is not None
            and model_capabilities.get("max_device_top_k") is not None
        ):
            raise ValueError(
                "max_device_top_k requires host sampling fallback and cannot be "
                "used by block-output models (output_tokens_per_step > 1)."
            )
        store_tt_output_tokens_per_step(vllm_config, output_tokens_per_step)
        # Adaptive block-output: the model emits its block ONLY when it decodes
        # alone (batch==1) and falls back to plain batched baseline otherwise,
        # so the max_num_seqs=1 and data-parallel gates below are relaxed for
        # it -- the scheduler reserves the block placeholder only on solo
        # decode steps.
        adaptive_block_output = bool(
            (model_capabilities or {}).get("tt_adaptive_block_output", False)
        )
        if adaptive_block_output and output_tokens_per_step <= 1:
            raise ValueError(
                "tt_adaptive_block_output requires output_tokens_per_step > 1"
            )
        store_tt_adaptive_block_output(vllm_config, adaptive_block_output)
        # Optional prompt-length frontier for the adaptive block path: prompts
        # above it are served as plain baseline by the model, so the scheduler
        # must reserve width-1 for them (see TTScheduler). 0 = no limit.
        adaptive_block_max_prompt = int(
            (model_capabilities or {}).get("tt_adaptive_block_max_prompt_tokens", 0)
        )
        if adaptive_block_max_prompt < 0:
            raise ValueError(
                "tt_adaptive_block_max_prompt_tokens must be >= 0; got "
                f"{adaptive_block_max_prompt}"
            )
        if adaptive_block_max_prompt and not adaptive_block_output:
            raise ValueError(
                "tt_adaptive_block_max_prompt_tokens requires tt_adaptive_block_output"
            )
        store_tt_adaptive_block_max_prompt_tokens(
            vllm_config, adaptive_block_max_prompt
        )
        # Total KV positions ONE block-output step may touch. The emitted width
        # does not bound this: a step's verification rows and carried tokens run
        # past the tokens it commits, and a model may be configured with a
        # verification width LARGER than its output block (dFlash at
        # SERVE_BLOCK=2, VERIFY=7 emits 2 and writes 8 rows), in which case a
        # multiple of the output width under-allocates and the step writes
        # positions with no request block (vllm-tt-plugin#118 review, finding 2).
        block_kv_extent = int(
            (model_capabilities or {}).get("tt_block_kv_extent_tokens", 0)
        )
        if block_kv_extent < 0:
            raise ValueError(
                f"tt_block_kv_extent_tokens must be >= 0; got {block_kv_extent}"
            )
        if block_kv_extent and block_kv_extent < output_tokens_per_step:
            # It must cover the committed block itself, or the declaration is
            # describing something other than the step's whole KV extent.
            raise ValueError(
                "tt_block_kv_extent_tokens must cover the emitted block: "
                f"{block_kv_extent} < output_tokens_per_step "
                f"{output_tokens_per_step}"
            )
        store_tt_block_kv_extent_tokens(vllm_config, block_kv_extent)
        is_block_output_model = is_tt_block_output_model(vllm_config)
        supports_device_grammar = (
            model_capabilities.get("supports_device_grammar", False)
            if model_capabilities
            else False
        )
        if not isinstance(supports_device_grammar, bool):
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "must declare model_capabilities['supports_device_grammar'] "
                f"as a boolean, got {supports_device_grammar!r}"
            )
        supports_sample_on_device = (
            model_capabilities.get("supports_sample_on_device", False)
            if model_capabilities
            else False
        )
        if supports_device_grammar and not supports_sample_on_device:
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "declares model_capabilities['supports_device_grammar']=True "
                "without model_capabilities['supports_sample_on_device']=True"
            )
        # ``spec_ids_are_sampled`` answers only device-sampled steps, so a
        # declaration without device sampling could never take effect.
        spec_ids_are_sampled = (
            model_capabilities.get("spec_ids_are_sampled", False)
            if model_capabilities
            else False
        )
        if not isinstance(spec_ids_are_sampled, bool):
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "must declare model_capabilities['spec_ids_are_sampled'] "
                f"as a boolean, got {spec_ids_are_sampled!r}"
            )
        if spec_ids_are_sampled and not supports_sample_on_device:
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "declares model_capabilities['spec_ids_are_sampled']=True "
                "without model_capabilities['supports_sample_on_device']=True"
            )
        if is_block_output_model and supports_device_grammar:
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "declares model_capabilities['supports_device_grammar']=True, "
                "but block-output models own a multi-token sampler and do not "
                "support vLLM grammar masks"
            )
        store_tt_supports_device_grammar(
            vllm_config,
            supports_device_grammar,
        )
        validate_and_store_tt_supports_prefill_next_token_ids(
            vllm_config, model_capabilities, model_class
        )
        if is_diffusion_gemma and not is_block_output_model:
            raise ValueError(
                "DiffusionGemma must declare output_tokens_per_step > 1 "
                "in model_capabilities"
            )

        # Prefix caching is capability-gated per model: unless the model class
        # declares supports_prefix_caching, the platform switches vLLM
        # automatic prefix caching off instead of requiring an operator flag.
        supports_prefix_caching = (
            model_capabilities.get("supports_prefix_caching", False)
            if model_capabilities
            else False
        )
        if is_block_output_model and vllm_config.speculative_config:
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "declares model_capabilities['output_tokens_per_step'] > 1, "
                "which selects the block-output rail, and a speculative "
                "config was also requested. Both define the committed output "
                "width per step, and the block-output rail neutralizes the "
                "HTTP sampling controls and disables the logprobs that "
                "speculation honours. The model capability cannot be changed "
                "from the command line, so drop the speculative flags"
            )
        if is_block_output_model and supports_prefix_caching:
            raise ValueError(
                f"Model {model_class.__module__}.{model_class.__name__} "
                "declares model_capabilities['supports_prefix_caching']=True, "
                "but block-output models (output_tokens_per_step > 1) bypass "
                "the vLLM prefix cache; fix the model's capability declaration"
            )
        if (
            vllm_config.cache_config.enable_prefix_caching
            and not supports_prefix_caching
        ):
            vllm_config.cache_config.enable_prefix_caching = False
            logger.warning(
                "Prefix caching is not supported in TT backend for %s, disabling it",
                model_class.__module__,
            )
            _renormalize_mamba_cache_config(vllm_config)
        logger.info(
            "Automatic prefix caching is %s",
            "enabled" if vllm_config.cache_config.enable_prefix_caching else "disabled",
        )

        if is_block_output_model:
            required_lifecycle_hooks = (
                "release_request",
                "release_persistent_capture",
            )
            # The runner permutes per-slot state between decode steps and then
            # releases a request by its CURRENT slot. A model that keys per-slot
            # state (a B=1 session, a per-row session dict) on the slot it was
            # handed at prefill must therefore be told about the move, or a
            # release stops matching its own request and tears down a live one
            # (vllm-tt-plugin#118 review, finding 1).
            #
            # Only required where a gather can actually happen: a plain
            # block-output model is pinned to max_num_seqs=1 below, so its
            # permutation is always the identity and the current slot never
            # diverges from the prefill slot. The ADAPTIVE variant is the one
            # that admits several live requests, so it is the one that must
            # track moves.
            if adaptive_block_output and (
                int(getattr(vllm_config.scheduler_config, "max_num_seqs", 1) or 1) > 1
            ):
                required_lifecycle_hooks += ("note_state_slots_moved",)
            missing_hooks = [
                hook
                for hook in required_lifecycle_hooks
                if not callable(getattr(model_class, hook, None))
            ]
            if missing_hooks:
                raise ValueError(
                    f"Block-output model {model_class.__module__}."
                    f"{model_class.__name__} must implement lifecycle hooks: "
                    + ", ".join(missing_hooks)
                )

            # Block-output models cannot resume a split prompt. The policy
            # already disables this from output_tokens_per_step; keep the
            # same guard after the width is stored on the config.
            _disable_chunked_prefill(vllm_config, "block-output models")

            # Independently of the MODELS_CONFIG_MAP hook prevented during
            # pre-registration, upstream 0.25.1 detects diffusion directly from
            # ``hf_config.canvas_length``. TT block models own their canvas
            # lifecycle, so remove that marker and invalidate the cached property
            # before vLLM selects a model runner or constructs the scheduler. This
            # keeps every downstream view of ModelConfig.is_diffusion false.
            hf_config = model_config.hf_config
            declared_canvas_length = hf_config.__dict__.pop("canvas_length", None)
            if (
                declared_canvas_length is not None
                and declared_canvas_length != output_tokens_per_step
            ):
                raise ValueError(
                    "Diffusion canvas_length must match the TT block-output "
                    "capability: "
                    f"{declared_canvas_length} != {output_tokens_per_step}"
                )
            model_config.__dict__.pop("is_diffusion", None)
            assert not model_config.is_diffusion, (
                "Block-output setup failed to clear upstream diffusion detection"
            )

            # The general-plugins architecture rewrite keeps upstream's
            # MODELS_CONFIG_MAP hook from ever auto-creating this config, so a
            # non-None value is an explicit operator setting on a model that
            # owns its canvas scheduling.
            if vllm_config.diffusion_config is not None:
                raise ValueError(
                    "Block-output models own canvas scheduling and do not "
                    "support --diffusion-config; remove the explicit "
                    "diffusion configuration"
                )
            min_max_model_len = _min_block_output_max_model_len(output_tokens_per_step)
            if model_config.max_model_len < min_max_model_len:
                raise ValueError(
                    f"max_model_len={model_config.max_model_len} cannot serve "
                    "any request: block output is committed in physical "
                    f"{output_tokens_per_step}-token canvases and the shortest "
                    f"prompt still occupies one {_TT_TOKEN_TILE_SIZE}-token "
                    "tile, so max_model_len must be at least "
                    f"{min_max_model_len}"
                )
            adaptive_block_output = is_tt_adaptive_block_output_model(vllm_config)
            if (
                not adaptive_block_output
                and vllm_config.scheduler_config.max_num_seqs != 1
            ):
                raise ValueError(
                    "Block-output models currently own one model-side request "
                    "state and require --max-num-seqs 1 (or declare "
                    "tt_adaptive_block_output to batch >1 as plain baseline)"
                )
            if not adaptive_block_output and (
                parallel_config.data_parallel_size != 1
                or get_tt_data_parallel_size(vllm_config) != 1
            ):
                # Adaptive block-output IS data-parallel-safe: each DP engine owns
                # its own scheduler + model state and runs the solo-decode block
                # gate independently, so N engines each serve solo requests at
                # block width and batched requests as plain baseline. A plain
                # (non-adaptive) block-output model owns one shared state -> DP 1.
                raise ValueError(
                    "Block-output models do not yet support data parallelism; "
                    "use --data-parallel-size 1 (or declare "
                    "tt_adaptive_block_output for per-engine adaptive DP)"
                )
            # After the DP check: upstream auto-selects "mp" whenever
            # --data-parallel-size > 1, and the DP message is the actionable
            # one for that launch.
            distributed_executor_backend = getattr(
                parallel_config, "distributed_executor_backend", None
            )
            allowed_backends = (None, "uni")
            if adaptive_block_output:
                # Adaptive DP runs one engine process per DP rank (the mp
                # executor upstream auto-selects for data_parallel_size > 1),
                # each with its own single-rank scheduler and model state.
                allowed_backends = (None, "uni", "mp")
            if distributed_executor_backend not in allowed_backends:
                raise ValueError(
                    "Block-output models require the uniproc executor; "
                    f"got distributed_executor_backend="
                    f"{distributed_executor_backend!r}"
                )
            # The Rust frontend handles HTTP outside Python, so nothing runs
            # TTPlatform.validate_request or the InputProcessor patch: block
            # contract violations (structured output, logit bias, oversized
            # prompts) would reach the engine unchecked and kill it mid-step.
            if bool(int(os.environ.get("VLLM_USE_RUST_FRONTEND", "0"))):
                raise ValueError(
                    "Block-output models require the Python frontend: the "
                    "Rust frontend bypasses the TT request validation; unset "
                    "VLLM_USE_RUST_FRONTEND"
                )
            if model_config.logits_processors:
                raise ValueError(
                    "Block-output models do not support --logits-processors "
                    "because output is sampled inside the model"
                )
            if (
                vllm_config.scheduler_config.async_scheduling
                and not adaptive_block_output
            ):
                # A PLAIN block-output model reserves its whole canvas on every
                # step and cannot survive the async schedule/commit lag (the
                # next step's schedule overwrites the Request state before the
                # prior output commits). An ADAPTIVE block-output model may
                # serve async: TTScheduler carries each step's block decision on
                # its SchedulerOutput (which the engine pairs with that step's
                # output), so a solo block commit and a batched width-1 commit
                # each reconcile against their own step regardless of the lag.
                # The batched baseline fallback wants the async decode overlap;
                # the solo block step has no read to overlap and stays correct.
                raise ValueError(
                    "Block-output models currently support synchronous serving "
                    "only; launch with --no-async-scheduling (adaptive "
                    "block-output models may serve async)"
                )
            # Worker knobs the launch gates cannot hard-require: eager serving
            # without upfront capture is legitimate. But a capture-based model
            # (e.g. DiffusionGemma's default DG_UPFRONT_CAPTURE mode) defers
            # the failure to its first request, so surface the mismatch now.
            tt_trace_mode = (tt_config or {}).get("trace_mode", "all")
            tt_enable_warmup = (tt_config or {}).get("enable_model_warmup", True)
            if tt_trace_mode != "all" or tt_enable_warmup is not True:
                logger.warning(
                    "Block-output serving is validated with trace_mode='all' "
                    "and enable_model_warmup=true; got trace_mode=%r, "
                    "enable_model_warmup=%r. A model that requires upfront "
                    "capture will fail on its first request instead of at "
                    "startup.",
                    tt_trace_mode,
                    tt_enable_warmup,
                )
            if model_config.generation_config == "auto":
                logger.info(
                    "Block-output model owns generation defaults; normalizing "
                    "--generation-config auto to vllm."
                )
                model_config.generation_config = "vllm"

        _install_tt_input_processor_patch()
        _install_tt_dp_prefix_cache_routing_patch()
        if vllm_config.kv_transfer_config is not None:
            _install_tt_kv_engine_id_sync_patch()
            if vllm_config.kv_transfer_config.kv_connector in NIXL_CONNECTORS:
                _install_tt_nixl_single_rank_patch()
                _install_tt_nixl_dmabuf_backend_patch()
                _install_tt_nixl_dram_registration_patch()
            if vllm_config.kv_transfer_config.kv_connector == "NixlPushConnector":
                _install_tt_nixl_chunked_push_patch()
        if is_block_output_model:
            _install_block_output_streaming_input_patch()

        # A model either supports the full on-device sampling pipeline or it
        # doesn't — there is no greedy-only mode. Models opt in by setting
        # `supports_sample_on_device` in their `model_capabilities` dict.
        if sample_on_device_mode is not None and not supports_sample_on_device:
            raise ValueError(
                f"sample_on_device_mode={sample_on_device_mode!r} was requested, "
                f"but model {model_class.__name__} "
                f"({model_class.__module__}) does not support on-device sampling. "
                "Unset sample_on_device_mode or use a model that supports it."
            )
        if is_block_output_model:
            # An adaptive block model's prefill and batched-decode steps are
            # plain one-token steps, so its prefill anchor may be host-sampled:
            # decode_only is valid for it. Blocks themselves always come from
            # the model-owned sampler on solo decode steps.
            allowed_sampling = (
                ("all", "decode_only")
                if is_tt_adaptive_block_output_model(vllm_config)
                else ("all",)
            )
            if sample_on_device_mode not in allowed_sampling:
                raise ValueError(
                    "Block-output models emit complete multi-token outputs from "
                    "their model-owned sampler and require sample_on_device_mode "
                    f"in {allowed_sampling}; got {sample_on_device_mode!r}"
                )

        # Model-gated async scheduling. Async overlap requires generators that
        # support split decode submission via `decode_forward(...,
        # read_from_device=False)` followed by `read_decode_output(...,
        # async_read=True)`.
        supports_async_decode = (
            model_capabilities.get("supports_async_decode", False)
            if model_capabilities
            else False
        )
        if vllm_config.scheduler_config.async_scheduling and not supports_async_decode:
            logger.warning(
                "Async scheduling was requested, but TT model %s (%s) does not "
                "declare support (`model_capabilities['supports_async_decode']`). "
                "Disabling async scheduling.",
                model_class.__name__,
                model_class.__module__,
            )
            vllm_config.scheduler_config.async_scheduling = False

        # Single-execute models (Galaxy generators, GPT-OSS under user-row
        # sharding) run one shared device execute on the full mesh, so
        # multi-process DP is folded transparently into single-process TT lanes
        # -- users keep passing --data_parallel_size with no other flag changes.
        # Must run before the validation/routing below so the lane path is
        # selected. model_class carries the single-execute decision for GPT-OSS.
        _convert_dp_to_lanes(vllm_config, model_class)

        if (
            vllm_config.speculative_config
            and vllm_config.scheduler_config.async_scheduling
        ):
            # The runner has a deferred speculative path: acceptance is walked
            # where the readback completes, and the commit and the next
            # proposal wait for the engine thread. That path places two demands
            # on a model that supports_async_decode does not cover, because the
            # decode reload contract was written for a decode committing one
            # token per forward: read_decode_output is handed a verify's return
            # in its mode, [B, 1+K] ids or [B, 1+K, V] logits, whose committed
            # length the host decides after the forward, and
            # the verify's hidden handle must stay valid across the readback
            # and until the next step's propose call. Declared separately
            # rather than derived, so a model already declaring async decode
            # does not silently acquire obligations it was never written to.
            supports_async_spec_decode = bool(
                (model_capabilities or {}).get("supports_async_spec_decode", False)
            )
            if not supports_async_spec_decode:
                raise ValueError(
                    "TT asynchronous scheduling and speculative decoding "
                    f"cannot be combined for {model_class.__name__}, which "
                    "does not declare "
                    "model_capabilities['supports_async_spec_decode']. The "
                    "deferred speculative path hands read_decode_output a "
                    "verify's [B, 1+K] ids or [B, 1+K, V] logits, whose "
                    "committed length is decided after the forward, and holds "
                    "the verify's hidden handle across "
                    "the readback until the next step's propose call; "
                    "supports_async_decode covers neither. Launch with "
                    "--no-async-scheduling, or drop the speculative flags"
                )
            # The TT bootstrap patch admits custom_class through upstream's
            # method check. These capability checks determine whether the
            # selected model can serve the combined async speculative path.

        # After the lane fold: _convert_dp_to_lanes rewrites
        # scheduler_config.max_num_seqs and stores the lane count, and a plan is
        # dimensioned against the concurrency it was resolved for. Admitting
        # earlier would resolve a plan for the per-lane batch and then have the
        # engine-core re-run resolve it for the global one. The folded total is
        # the right concurrency for a lane launch: one device launch verifies
        # every lane's rows together, so that is the batch the verify cost and
        # SpecPlan.k_by_rows are dimensioned against.
        spec_plan = resolve_speculative_plan(
            vllm_config,
            model_class,
            model_capabilities,
            get_tt_max_batch_size(vllm_config),
        )
        if spec_plan is not None:
            # The Rust frontend handles HTTP outside Python, so nothing runs
            # TTPlatform.validate_request: a sampled request on a launch whose
            # every decode step verifies would commit the target argmax, and
            # logprobs, grammars and token filters would go unapplied.
            if bool(int(os.environ.get("VLLM_USE_RUST_FRONTEND", "0"))):
                raise ValueError(
                    "Speculative decoding requires the Python frontend: the "
                    "Rust frontend bypasses the TT request validation; unset "
                    "VLLM_USE_RUST_FRONTEND or drop the speculative flags"
                )
            # The runner asks for fused_sample whenever a plan offers it, and
            # such a verify may commit more tokens than the drafts it was sent.
            # Asynchronous scheduling schedules the next step from this step's
            # scheduled positions before the commit is known, so that queued
            # step would start behind the request and the runner would read
            # the gap as prompt to prefill. Until the queued positions are
            # reconciled, fused_sample is served synchronously only.
            if (
                vllm_config.scheduler_config.async_scheduling
                and ACCEPT_MODE_FUSED_SAMPLE in spec_plan.accept_modes
            ):
                raise ValueError(
                    f"{model_class.__name__}.spec_plan offers the "
                    f"{ACCEPT_MODE_FUSED_SAMPLE!r} accept mode, which TT serves "
                    "with synchronous scheduling only: a fused_sample verify "
                    "may commit past the drafts it was sent, and asynchronous "
                    "scheduling has already scheduled the next step from the "
                    "positions before that commit. Launch with "
                    "--no-async-scheduling, or leave fused_sample out of "
                    "accept_modes when "
                    "vllm_config.scheduler_config.async_scheduling is set"
                )
            requested_k = vllm_config.speculative_config.num_speculative_tokens
            if spec_plan.effective_k != requested_k:
                # Published back, because vLLM's own scheduler budgets its
                # lookahead slots off num_speculative_tokens. Leaving the
                # request there would have the scheduler reserve for a draft
                # length the model will not verify.
                logger.info(
                    "TT speculative decoding: %s reduced the draft length from "
                    "%d to %d",
                    model_class.__name__,
                    requested_k,
                    spec_plan.effective_k,
                )
                vllm_config.speculative_config.num_speculative_tokens = (
                    spec_plan.effective_k
                )
        store_tt_spec_plan(vllm_config, spec_plan)

        validate_tt_kv_transfer_config(
            vllm_config, supports_prefix_caching=supports_prefix_caching
        )
        is_lane_mode = uses_tt_lane_coordinator(vllm_config)
        if (
            getattr(model_config, "is_moe", False)
            and parallel_config.data_parallel_size > 1
            and not is_lane_mode
        ):
            raise ValueError(
                "TT standard DP does not support MoE models yet. "
                "Use data_parallel_size=1."
            )

        vllm_config.scheduler_config.scheduler_cls = resolve_tt_scheduler_cls(
            vllm_config.scheduler_config.scheduler_cls,
            parallel_config.worker_cls,
            is_lane_mode,
        )
        # Here rather than with the other capability reads: it needs is_lane_mode.
        validate_and_store_tt_supports_stage_inputs(
            vllm_config, model_capabilities, model_class, is_lane_mode
        )
        resolve_tt_supports_stage_outputs(
            vllm_config, model_capabilities, model_class, is_lane_mode
        )
        # After lane conversion, which pins the executor backend it checks.
        validate_tt_prefix_hit_confirmation(
            vllm_config, model_capabilities, model_class
        )
        validate_tt_scheduler_config(vllm_config)
        if tt_requests_cannot_resume(vllm_config):
            _install_block_output_reset_abort_patch()
            _install_block_output_pause_guard_patch()
        if is_lane_mode:
            # Fail fast on misconfiguration: lane mode requires max_num_seqs to
            # split evenly across the internal TT lanes.
            validate_tt_lane_config(vllm_config)
            logger.info(
                "Using TTLaneCoordinator with %d in-process TT lanes",
                get_tt_data_parallel_size(vllm_config),
            )

        if not is_lane_mode:
            cls._standard_dp_mesh_grids = _load_standard_dp_mesh_grids(vllm_config)
            cls._standard_dp_visible_device_groups = _load_standard_dp_visible_groups(
                vllm_config
            )
            # Discovery opens the parent mesh, so only a process that still sees
            # the whole machine may run it. This hook also re-runs in the worker,
            # after `TT_VISIBLE_DEVICES` is narrowed to one group; there it must
            # consume what `VllmConfig` carries, or it would rediscover against
            # the narrowed cluster and overwrite the real submesh shapes.
            if cls._standard_dp_visible_device_groups is None:
                discovery_result = _resolve_standard_dp_visible_device_groups(
                    vllm_config
                )
                (
                    cls._standard_dp_visible_device_groups,
                    resolved_mesh_grids,
                ) = split_standard_dp_discovery_result(discovery_result)
                if resolved_mesh_grids:
                    cls._standard_dp_mesh_grids = resolved_mesh_grids
                    _store_standard_dp_mesh_grids(vllm_config, resolved_mesh_grids)
                if cls._standard_dp_visible_device_groups is not None:
                    _store_standard_dp_visible_groups(
                        vllm_config, cls._standard_dp_visible_device_groups
                    )

        if _uses_explicit_tt_mpi_launch(vllm_config):
            # ``ParallelConfig`` permits arbitrary attribute writes, so setting a
            # launcher hook a vLLM build does not define is silently ignored and
            # the run quietly single-hosts itself. Fail instead.
            if not hasattr(parallel_config, "engine_core_launcher_cls"):
                raise NotImplementedError(
                    "TT MPI multi-host launch (tt.rank_binding, tt.mpi_args, "
                    "nnodes > 1) needs an engine-core launcher hook "
                    "(ParallelConfig.engine_core_launcher_cls and "
                    "vllm.v1.engine.utils.CoreEngineLauncher) that this vLLM "
                    "build does not provide."
                )
            parallel_config.engine_core_launcher_cls = (
                "vllm_tt_plugin.launcher.TTCoreEngineLauncher"
            )

        # Check that all invariants are satisfied after all rewriting
        vllm_config.scheduler_config.verify_max_model_len(
            vllm_config.model_config.max_model_len
        )
        # vLLM 0.25.1 syncs an auto-fitted max_model_len back into this same
        # frontend config through EngineCoreReadyResponse; the caller retains
        # one config handle (weakly) rather than snapshotting the width or the
        # length. Admission guards live in check_and_update_config: the entry
        # check protects a live block engine, and the post-apply check refuses
        # to START a block engine in a process another engine already
        # configured (AR engines may share a process freely: neither reads the
        # block contract from the handle).

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        # The regular v0 vLLM sampling code tries
        # to use pinned memory in case we're using GPUs.
        return False

    @classmethod
    def uses_host_device_handling(cls) -> bool:
        return True

    @classmethod
    def _resolve_block_output_max_tokens(
        cls,
        prompt_len: int,
        requested_max_tokens: int | None,
        output_size: int,
        max_model_len: int,
    ) -> int:
        """Resolve one logical limit and enforce its aligned physical capacity."""
        aligned_prompt_len, aligned_max_model_len, remaining = (
            _aligned_block_output_remaining(prompt_len, max_model_len)
        )
        max_tokens = requested_max_tokens
        if max_tokens is None:
            max_tokens = max(0, remaining // output_size * output_size)

        physical_output_tokens = _physical_block_output_tokens(max_tokens, output_size)
        if physical_output_tokens > remaining:
            request_limit = (
                "the default max_tokens"
                if requested_max_tokens is None
                else f"max_tokens={requested_max_tokens}"
            )
            raise ValueError(
                "Block output is committed in physical "
                f"{output_size}-token canvases: prompt length {prompt_len} "
                f"(aligned to {aligned_prompt_len}) plus "
                f"{request_limit} requires {physical_output_tokens} physical "
                "output tokens, exceeding aligned "
                f"max_model_len={aligned_max_model_len} "
                f"(configured {max_model_len}). "
                "Reduce max_tokens or use a shorter prompt."
            )
        return max_tokens

    def get_max_output_tokens(self, prompt_len: int) -> int:
        """Clamp the platform default to complete physical output canvases."""
        block_contract = type(self)._get_block_output_contract()
        if block_contract is None:
            return super().get_max_output_tokens(prompt_len)
        output_size, max_model_len = block_contract
        return self._resolve_block_output_max_tokens(
            prompt_len, None, output_size, max_model_len
        )

    @classmethod
    def _reject_unsupported_speculative_request(cls, params) -> None:
        """Refuse a request this launch cannot serve faithfully at all.

        A model serving ``logits`` speculates for every request admission lets
        through: the runner rejection-samples each verify row on the host under
        the row's temperature, top-k, top-p, penalties, logprobs, grammar,
        allowed_token_ids, bad_words and min_tokens. On a model serving only
        ``argmax_ids``, which certifies greedy decoding only:

        - logprobs, structured output, allowed_token_ids, bad_words and
          min_tokens are refused, because the greedy walk cannot apply them and
          a verify would answer the request without them, silently;
        - a sampled or penalized request decodes without speculation when the
          model declares ``supports_narrow_decode``
          (``TTModelRunner._publish_draft`` offers it no drafts, and
          ``_step_verifies`` runs the step as the ordinary decode), and is
          refused when it does not, because then every decode step is a verify
          that commits the target argmax. On a model declaring
          ``spec_ids_are_sampled`` a non-zero temperature alone no longer rules
          a request out on a device-sampled step (SPEC_DECODE_CONTRACT.md,
          section 4d rule 2); a penalty still does.

        vLLM itself refuses logit_bias, and a min_p above 1e-5, on a
        speculating launch before this runs. Refused per request rather than at
        config time because a launch may mix requests that speculate with
        requests that cannot.
        """
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingType

        vllm_config = _tt_request_vllm_config.get()
        if vllm_config is None:
            # Direct platform callers have no InputProcessor request context.
            vllm_config = cls._resolve_tt_admission_handle()
        spec_plan = None if vllm_config is None else get_tt_spec_plan(vllm_config)
        if spec_plan is None:
            return
        serves_logits = ACCEPT_MODE_LOGITS in spec_plan.accept_modes

        unsupported = []
        if params.logit_bias:
            unsupported.append("logit_bias")
        # temperature and the penalties are absent: those requests speculate
        # in logits mode, or decode without speculation. ``sampled`` below
        # covers a launch that has neither.
        if not serves_logits:
            if params.logprobs is not None:
                unsupported.append(f"logprobs={params.logprobs!r}")
            if getattr(params, "structured_outputs", None) is not None:
                unsupported.append("structured_outputs")
            if params.bad_words:
                unsupported.append("bad_words")
            if params.allowed_token_ids:
                unsupported.append("allowed_token_ids")
            if params.min_tokens:
                unsupported.append(f"min_tokens={params.min_tokens!r}")

        # The same four conditions under which vLLM's InputBatch.add_request
        # files the request into random_reqs or a penalty set, which is what
        # TTModelRunner._request_is_speculable reads. min_p, top_p and top_k
        # are absent because they do not move a greedy request's argmax.
        sampled = []
        if not spec_plan.supports_narrow_decode and not serves_logits:
            if params.sampling_type != SamplingType.GREEDY:
                sampled.append(f"temperature={params.temperature!r}")
            for name, neutral in (
                ("presence_penalty", 0.0),
                ("frequency_penalty", 0.0),
                ("repetition_penalty", 1.0),
            ):
                if getattr(params, name) != neutral:
                    sampled.append(f"{name}={getattr(params, name)!r}")

        if not unsupported and not sampled:
            return
        reasons = []
        if unsupported:
            reasons.append(
                f"No path on this launch applies {unsupported}, so answering "
                "without them would change what was asked for without saying "
                "so."
            )
        if unsupported and not serves_logits:
            reasons.append(
                "Logprobs, grammars and token filters need a model that "
                "serves the logits accept mode."
            )
        if sampled:
            reasons.append(
                "This launch's model sends every decode step as a verify (its "
                "SpecPlan does not keep supports_narrow_decode) and does not "
                "serve logits, so a verify commits the target argmax on every "
                f"row, and {sampled} would not be applied. Send temperature 0 "
                "without penalties."
            )
        elif serves_logits:
            reasons.append(
                "Sampled requests (temperature, top-k, top-p, the penalties) "
                "ARE served here -- they speculate in logits mode."
            )
        elif spec_plan.supports_narrow_decode:
            reasons.append(
                "Sampled requests (temperature, the penalties) ARE served "
                "here -- they simply decode without speculation."
            )
        raise VLLMValidationError(
            f"Speculative decoding on {cls.device_name} cannot serve this "
            f"request's {unsupported + sampled}. {' '.join(reasons)} Drop the "
            "controls above, or drop the speculative flags from the server"
        )

    @classmethod
    def validate_request(
        cls,
        processed_inputs: "EngineInput",
        params: "SamplingParams | PoolingParams",
    ) -> None:
        """Raises if this request is unsupported on this platform"""
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        dev = cls.device_name

        if processed_inputs.get("prompt_embeds") is not None:
            raise VLLMValidationError(f"prompt_embeds are not supported on {dev}")

        if isinstance(params, SamplingParams) and params.prompt_logprobs is not None:
            raise VLLMValidationError(f"Not yet supporting prompt_logprobs on {dev}")

        if isinstance(params, SamplingParams):
            cls._reject_unsupported_speculative_request(params)

        block_contract = cls._get_block_output_contract()
        if not isinstance(params, SamplingParams) or block_contract is None:
            return

        output_size, max_model_len = block_contract
        prompt_len = length_from_prompt_token_ids_or_embeds(
            processed_inputs.get("prompt_token_ids"),
            processed_inputs.get("prompt_embeds"),
        )
        cls._resolve_block_output_max_tokens(
            prompt_len,
            params.max_tokens,
            output_size,
            max_model_len,
        )

        # Reject unsupported response-contract controls. Model-owned sampling
        # controls (temperature etc.) are instead accepted and neutralized on
        # the per-request clone in _install_tt_input_processor_patch.
        unsupported = []
        if params.n != 1:
            unsupported.append(f"n={params.n!r} (accepted: 1)")
        if params.logprobs is not None:
            unsupported.append(f"logprobs={params.logprobs!r} (accepted: None)")
        if params.logprob_token_ids is not None:
            unsupported.append("logprob_token_ids (accepted: omitted/None)")
        if params.flat_logprobs:
            unsupported.append("flat_logprobs=True (accepted: False)")
        if params.bad_words:
            unsupported.append("bad_words (accepted: omitted/empty)")
        if params.structured_outputs is not None:
            unsupported.append("structured_outputs (accepted: omitted/None)")
        if params.logit_bias is not None:
            unsupported.append("logit_bias (accepted: omitted/None)")
        if params.allowed_token_ids is not None:
            unsupported.append("allowed_token_ids (accepted: omitted/None)")
        if params.min_tokens != 0:
            unsupported.append(f"min_tokens={params.min_tokens!r} (accepted: 0)")
        if params.thinking_token_budget is not None:
            unsupported.append("thinking_token_budget (accepted: omitted/None)")
        if params.repetition_detection is not None:
            unsupported.append("repetition_detection (accepted: omitted/None)")
        if params.extra_args:
            unsupported.append("extra_args (accepted: omitted/empty)")

        if unsupported:
            raise ValueError(
                "This block-output model owns its Gumbel sampling and does not "
                "support these request parameters: " + "; ".join(unsupported)
            )
