# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import copy
import fcntl
import math
import os
import tempfile
import time
import warnings
from contextlib import contextmanager, suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import ttnn
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.model_executor.model_loader import get_model_architecture
from vllm.tasks import SupportedTask
from vllm.utils.torch_utils import (
    OMP_NUM_THREADS_SET_BY_VLLM,
    STR_DTYPE_TO_TORCH_DTYPE,
    set_torch_threads_for_runtime,
)
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_groups,
    get_uniform_page_size,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_tt_plugin.config import (
    TT_SCHEDULER_CLS,
    get_tt_config,
    get_tt_data_parallel_size,
    get_tt_output_tokens_per_step,
    get_tt_per_lane_max_num_seqs,
    is_tt_block_output_model,
)
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.mamba_state import check_mamba_launch
from vllm_tt_plugin.model_registry import (
    cli_requests_test_models,
    register_tt_models,
)
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.platform import (
    _STANDARD_DP_VISIBLE_GROUPS_KEY,
    _TT_TOKEN_TILE_SIZE,
    TTPlatform,
    _load_standard_dp_visible_groups,
    _min_block_output_max_model_len,
)
from vllm_tt_plugin.scheduler import (
    AdmissionGateMethods,
    PrefixHitConfirmer,
    publish_admission_gate,
    publish_prefix_hit_confirmer,
)
from vllm_tt_plugin.utils.dp_discovery import (
    format_tt_visible_devices,
    parse_mesh_grid,
)
from vllm_tt_plugin.utils.dp_lane_metal_env import compute_dp_lane_metal_env

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import DraftTokenIds

logger = init_tt_logger(__name__)

# Ensure TT model architectures are registered in this process as early as
# possible. `WorkerWrapperBase.init_worker` imports the worker class module
# before initializing multimodal caches; without this, early architecture
# inspection may fail for TT-prefixed architectures.
register_tt_models(register_test_models=cli_requests_test_models())


def _bind_visible_devices_env(vllm_config: VllmConfig) -> None:
    """Bind ``TT_VISIBLE_DEVICES`` to this rank's device group.

    The engine-core launcher writes ``parallel_config.assigned_physical_gpu_ids``
    rather than exporting a per-rank env var. tt-metal reads only the env var, so
    the worker materializes it here; otherwise every rank keeps the launcher's
    value and they share chips.

    Standard-DP discovery owns the rank-to-submesh topology. A nonempty
    assignment must agree with the discovered group for the local rank. MPI
    launches populate neither and keep the inherited value.

    Raises:
        RuntimeError: discovery holds no group for this rank or an assignment
            conflicts with its discovered group.
    """
    parallel_config = vllm_config.parallel_config
    # Absent on the fork vLLM that the explicit MPI launcher targets.
    assigned_physical_gpu_ids = getattr(
        parallel_config, "assigned_physical_gpu_ids", None
    )
    groups = _load_standard_dp_visible_groups(vllm_config)

    if groups is not None:
        local_dp_rank = parallel_config.data_parallel_rank_local
        if local_dp_rank is None or not 0 <= local_dp_rank < len(groups):
            raise RuntimeError(
                f"No TT device group for local DP rank {local_dp_rank}: "
                f"discovery stored {len(groups)} group(s) under "
                f"additional_config[{_STANDARD_DP_VISIBLE_GROUPS_KEY!r}]"
            )

        visible_devices = groups[local_dp_rank]
        if assigned_physical_gpu_ids:
            assigned_visible_devices = format_tt_visible_devices(
                assigned_physical_gpu_ids
            )
            if assigned_visible_devices != visible_devices:
                raise RuntimeError(
                    "TT standard-DP assignment conflicts with discovery: "
                    f"local DP rank {local_dp_rank} was assigned "
                    f"{assigned_visible_devices!r}, but discovery requires "
                    f"{visible_devices!r}."
                )
    elif assigned_physical_gpu_ids:
        visible_devices = format_tt_visible_devices(assigned_physical_gpu_ids)
    else:
        return

    evar = TTPlatform.device_control_env_var
    inherited = os.environ.get(evar)
    os.environ[evar] = visible_devices

    logger.info(
        "Bound %s=%s for local DP rank %s (inherited %r)",
        evar,
        visible_devices,
        parallel_config.data_parallel_rank_local,
        inherited,
    )


def _bind_dp_lane_metal_env(vllm_config: VllmConfig) -> None:
    """Give this standard-DP lane its own tt-metal Inspector address and logs.

    Every lane is a separate tt-metal process on one host, so without this
    they all bind the Inspector RPC default ``localhost:50051`` and share one
    Inspector log directory, and the auto-triage run on a dispatch timeout
    reads a neighbouring lane (tt-metal #63345). The overrides come from
    ``compute_dp_lane_metal_env`` and must land before the first device open,
    which is when tt-metal reads its runtime options. Launches without
    discovered groups (MPI) keep the inherited values: tt-metal offsets by MPI
    rank itself.
    """
    groups = _load_standard_dp_visible_groups(vllm_config)
    if not groups:
        return
    overrides = compute_dp_lane_metal_env(
        vllm_config.parallel_config.data_parallel_rank_local,
        len(groups),
        os.environ,
    )
    for key, value in overrides.items():
        os.environ[key] = value
    if overrides:
        logger.info(
            "Bound per-lane tt-metal diagnostics env for local DP rank %s: %s",
            vllm_config.parallel_config.data_parallel_rank_local,
            ", ".join(f"{k}={v}" for k, v in overrides.items()),
        )


def _resolve_mesh_grid(
    mesh_device_env: str | None,
    num_devices_available: int,
    visible_devices_env: str | None,
) -> tuple[int, int]:
    mesh_grid = parse_mesh_grid(
        mesh_device_env,
        num_devices_available,
        tg_mesh_grid=(8, 4),
    )

    if visible_devices_env:
        stored_mesh_grid = TTPlatform._standard_dp_mesh_grids.get(visible_devices_env)
        if stored_mesh_grid is not None:
            return stored_mesh_grid

        visible_count = len([d for d in visible_devices_env.split(",") if d.strip()])
        if visible_count > 0 and mesh_grid[0] * mesh_grid[1] != visible_count:
            mesh_grid = (1, visible_count)
        elif (
            visible_count == 0 and mesh_grid[0] * mesh_grid[1] != num_devices_available
        ):
            mesh_grid = (1, num_devices_available)

    return mesh_grid


def _available_kv_cache_memory_bytes_for_num_blocks(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
    num_blocks: int,
) -> int:
    """Returns a byte budget that reconstructs ``num_blocks`` upstream.

    Standard-DP now uses vLLM's upstream multiprocess executor, so mutating
    ``cache_config.num_gpu_blocks_override`` inside the worker subprocess is not
    sufficient on its own: the engine-side KV planner lives in a different
    process. Instead, return the exact amount of "available memory" that makes
    upstream's grouping logic resolve the desired TT block count.
    """
    kv_cache_groups = get_kv_cache_groups(vllm_config, dict(kv_cache_spec))
    if not kv_cache_groups:
        return 0

    if len(kv_cache_groups) == 1 and isinstance(
        kv_cache_groups[0].kv_cache_spec, UniformTypeKVCacheSpecs
    ):
        return kv_cache_groups[0].kv_cache_spec.page_size_bytes * num_blocks

    group_size = max(len(group.layer_names) for group in kv_cache_groups)
    page_size = get_uniform_page_size(
        [group.kv_cache_spec for group in kv_cache_groups]
    )
    return page_size * num_blocks * group_size


class TTWorker(WorkerBase):
    # Built by _create_model_runner; a subclass swaps the runner without
    # copying the device and KV-pool steps of init_device.
    model_runner_cls: type[TTModelRunner] = TTModelRunner

    # The scheduler this worker runs with; resolve_tt_scheduler_cls pairs a
    # requested scheduler against it. A stage worker names its own.
    tt_scheduler_cls: str | type = TT_SCHEDULER_CLS

    # False for a stage with no token KV cache, such as an audio decoder. Its
    # empty KV spec makes vLLM treat the stage as attention-free: the engine
    # skips determine_available_memory and hands initialize_from_config a
    # config with no KV groups, which TTModelRunner refuses. Such a worker
    # therefore names a runner that accepts it.
    uses_token_kv_cache: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = True,
    ):
        super().__init__(
            vllm_config, local_rank, rank, distributed_init_method, is_driver_worker
        )

        # Initialized by init_device
        self.mesh_device = None
        self._num_tt_blocks: int | None = None

        # Whether to use ttnn tracing for model execution
        tt_config = get_tt_config(self.vllm_config)
        trace_key = "trace_mode"
        self.trace_mode = "all"
        if tt_config and trace_key in tt_config:
            assert tt_config[trace_key] in ["decode_only", "all", "none"], (
                f"Invalid {trace_key}: {tt_config[trace_key]}"
            )
            self.trace_mode = tt_config[trace_key]

        enable_model_warmup_key = "enable_model_warmup"
        self.enable_model_warmup = True
        if tt_config and enable_model_warmup_key in tt_config:
            assert tt_config[enable_model_warmup_key] in [True, False], (
                f"Invalid {enable_model_warmup_key}: \
                {tt_config[enable_model_warmup_key]}"
            )

            self.enable_model_warmup = tt_config[enable_model_warmup_key]

    def init_device(self) -> None:
        self._init_tt_device()
        self._init_kv_pool()
        self.model_runner: TTModelRunner = self._create_model_runner()

    def _init_tt_device(self) -> None:
        # tt-metal latches the visible set at first cluster construction and never
        # re-reads the env var, so bind before `check_and_update_config` ->
        # `get_model_architecture` imports the tt-metal model module.
        _bind_visible_devices_env(self.vllm_config)
        _bind_dp_lane_metal_env(self.vllm_config)

        # Validate/apply TT config in this worker process (multiprocessing
        # means platform class attrs + config mutations must be applied per
        # subprocess) before runner init.
        TTPlatform.check_and_update_config(self.vllm_config)

        local_dp_rank = self.parallel_config.data_parallel_rank_local
        logger.info(
            "TT worker standard-DP binding: data_parallel_index=%s "
            "data_parallel_rank_local=%s %s=%s MESH_DEVICE=%s",
            self.parallel_config.data_parallel_index,
            local_dp_rank,
            TTPlatform.device_control_env_var,
            os.environ.get(TTPlatform.device_control_env_var),
            os.environ.get("MESH_DEVICE"),
        )
        model_class, _ = get_model_architecture(self.model_config)
        model_capabilities = getattr(model_class, "model_capabilities", None) or {}
        self.mesh_device = open_mesh_device(
            get_tt_config(self.vllm_config),
            self.trace_mode,
            local_dp_rank,
            model_fabric_config=model_capabilities.get("fabric_config"),
        )
        self.device = self.mesh_device
        self.device_config.device = self.mesh_device
        assert self.mesh_device is not None
        self.num_devices = self.mesh_device.get_num_devices()

    def _init_kv_pool(self) -> None:
        if not self.uses_token_kv_cache:
            return
        # Size the KV pool and settle --max-model-len here, not in
        # determine_available_memory: upstream runs the whole executor init
        # (init_device, then load_model) before it asks for available memory
        # (EngineCore.__init__ -> _initialize_kv_caches), so a model that sizes
        # its own KV state at load time would otherwise see the unfitted
        # length -- for --max-model-len -1 that is the full HF context.
        # The count is cached rather than recomputed later because
        # get_max_tokens_all_users derives the budget from max_model_len,
        # which the fit below may have shrunk.
        self._num_tt_blocks = get_num_available_blocks_tt(
            self.vllm_config, self.num_devices
        )
        _fit_block_output_max_model_len(self.vllm_config, self._num_tt_blocks)

    def _create_model_runner(self) -> TTModelRunner:
        # Needs the mesh that _init_tt_device opened.
        return self.model_runner_cls(
            vllm_config=self.vllm_config,
            mesh_device=self.mesh_device,
            trace_mode=self.trace_mode,
            enable_model_warmup=self.enable_model_warmup,
            num_devices=self.num_devices,
        )

    def load_model(self):
        self.model_runner.load_model()
        # The scheduler of this process is constructed after the model loads
        # (EngineCore.__init__: executor, KV caches, then the scheduler) and
        # takes the confirmer from here; None for a model without one.
        publish_prefix_hit_confirmer(self._prefix_hit_confirmer())
        publish_admission_gate(self._admission_gate())

    def take_draft_token_ids(self) -> "DraftTokenIds | None":
        """Hand the runner's proposed drafts to the engine.

        ``EngineCore`` calls this on every step of a speculative run and there
        is no base implementation, so without it a launch that passes
        admission raises ``AttributeError`` on its first step.
        """
        return self.model_runner.take_draft_token_ids()

    def _prefix_hit_confirmer(self) -> PrefixHitConfirmer | None:
        """The loaded model's ``confirm_prefix_cache_hit(token_ids, mm_items,
        num_computed_tokens) -> int`` when it declares
        ``model_capabilities["confirms_prefix_cache_hits"]`` (the platform
        checked the method is there), else None.

        Raises
        ------
        ValueError
            If the loaded model's declaration is not a boolean.
        """
        model = self.model_runner.model
        capabilities = getattr(model, "model_capabilities", None) or {}
        confirms = capabilities.get("confirms_prefix_cache_hits", False)
        if not isinstance(confirms, bool):
            raise ValueError(
                f"Model {type(model).__module__}.{type(model).__name__} must "
                "declare model_capabilities['confirms_prefix_cache_hits'] as a "
                f"boolean, got {confirms!r}"
            )
        if not confirms:
            return None
        return model.confirm_prefix_cache_hit

    def _admission_gate(self) -> AdmissionGateMethods | None:
        """The loaded model's ``(admit_request, release_admission, begin_pass)``
        bound methods when it declares ``model_capabilities["gates_admission"]``
        (the platform checked the methods are there), else None.

        Raises
        ------
        ValueError
            If the loaded model's declaration is not a boolean.
        """
        model = self.model_runner.model
        capabilities = getattr(model, "model_capabilities", None) or {}
        gates = capabilities.get("gates_admission", False)
        if not isinstance(gates, bool):
            raise ValueError(
                f"Model {type(model).__module__}.{type(model).__name__} must "
                "declare model_capabilities['gates_admission'] as a "
                f"boolean, got {gates!r}"
            )
        if not gates:
            return None
        return (model.admit_request, model.release_admission, model.begin_pass)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    def get_supported_kv_cache_layouts(self) -> list[str]:
        # TT cache setup handles only LBNHC's per-group packing; it is also
        # block-compact, so models with mixed KV shapes still resolve to it.
        return [KVCacheLayout.LBNHC.name]

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        For the GPU/TPU backends, this method generates the KVCacheSpec by
        parsing the kv cache format from each Attention module in the static
        forward context (compilation_config.static_forward_context).
        core/kv_cache_planning.py uses the KVCacheSpec along with available
        memory info from a profiling run to determine num blocks.

        For the TT backend, the static forward context is not populated since
        the modelling code is independent. Two paths are supported:

        1. Hybrid models (mixed sliding-window + full-attention layers, e.g.
           Gemma3/4 / GPT-OSS) opt in by defining a ``get_kv_cache_spec``
           classmethod on the registered TT model class:

               @classmethod
               def get_kv_cache_spec(
                   cls, vllm_config
               ) -> dict[str, KVCacheSpec] | None:
                   ...

           The returned dict maps a layer name to its per-layer spec. This
           lets upstream's hybrid kv cache manager pack each attention type
           into its own group with its own per-request block budget.

        2. Models without the hook (and models that return ``None``) fall
           back to a single homogeneous spec under the dummy ``"foo"`` layer
           name, the same behaviour the TT backend has always had. As before
           we don't run profiling for available memory and instead override
           num blocks via ``self.cache_config.num_gpu_blocks_override``.
        """
        if not self.uses_token_kv_cache:
            return {}
        spec_from_hook = self._try_get_spec_from_model_hook()
        if spec_from_hook is not None:
            return spec_from_hook

        return self._build_default_kv_cache_spec()

    def _try_get_spec_from_model_hook(self) -> dict[str, KVCacheSpec] | None:
        """If the resolved TT model class implements ``get_kv_cache_spec``,
        invoke it and return the result. Returns ``None`` when the hook is
        absent or explicitly returns ``None`` (signalling fallback to the
        single-spec default).
        """
        from vllm.model_executor.models.registry import ModelRegistry

        # ``ModelConfig.architecture`` (singular) is computed in
        # ``ModelConfig.__post_init__`` from ``hf_config.architectures``
        # *before* :meth:`TTPlatform.check_and_update_config` prepends ``"TT"``
        # to the architectures list. As a result the cached property still
        # holds the upstream (e.g. CUDA) name, and resolving it would find
        # upstream's vLLM model class — which doesn't have our
        # ``get_kv_cache_spec`` hook. Prefer the prefixed entry from the
        # ``architectures`` list (which the platform modifies in-place) and
        # fall back to prepending ``"TT"`` when neither is available.
        arch = next(
            (a for a in self.model_config.architectures if a.startswith("TT")),
            None,
        )
        if arch is None:
            arch = self.model_config.architecture
            if not arch.startswith("TT"):
                arch = "TT" + arch
        model_cls, _ = ModelRegistry.resolve_model_cls(
            arch, model_config=self.model_config
        )
        return kv_cache_spec_from_model_class(model_cls, self.vllm_config)

    def _build_default_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Single-layer spec used by the legacy non-hybrid path. Downstream
        sizing is overridden via ``cache_config.num_gpu_blocks_override``.

        With a KV connector the same spec is listed once per attention layer,
        because a connector transfers and names each layer's KV separately.
        Equal specs still form one KV cache group with one block table.
        """
        model_config = self.model_config
        parallel_config = self.parallel_config
        cache_config = self.cache_config

        # Excludes TP factor since that is handled on the model side for TT.
        total_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        head_size = model_config.get_head_size()
        dtype = (
            model_config.dtype
            if cache_config.cache_dtype == "auto"
            else STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        )

        use_mla = model_config.use_mla
        sliding_window = model_config.get_sliding_window()
        attn_spec: KVCacheSpec
        if use_mla:
            assert not sliding_window, "MLA not supported for sliding window"
            attn_spec = MLAAttentionSpec(
                block_size=cache_config.block_size,
                num_kv_heads=total_num_kv_heads,
                head_size=head_size,
                dtype=dtype,
            )
        else:
            attn_spec = FullAttentionSpec(
                block_size=cache_config.block_size,
                num_kv_heads=total_num_kv_heads,
                head_size=head_size,
                dtype=dtype,
                sliding_window=sliding_window,
            )
        if self.vllm_config.kv_transfer_config is None:
            return {"foo": attn_spec}
        num_layers = model_config.get_num_layers_by_block_type(
            parallel_config, "attention"
        )
        return {f"model.layers.{i}.self_attn": attn_spec for i in range(num_layers)}

    def determine_available_memory(self) -> int:
        """
        For the GPU/TPU backends, this method runs profiling to determine
        available memory for the KV cache. The available memory is then used
        in conjunction with the output of get_kv_cache_spec to determine
        the number of kv cache blocks (total memory / page_size / num layers).

        NOTE: TT does not profile device memory yet. ``init_device`` computed the
              target TT KV block count before the model loaded; this returns a
              synthetic byte budget that makes the upstream KV planner
              reconstruct that same block count in the engine process.
        """
        if not self.uses_token_kv_cache:
            return 0
        if self._num_tt_blocks is None:
            raise RuntimeError(
                "The TT KV pool has not been sized; determine_available_memory "
                "ran before init_device"
            )
        num_tt_blocks = self._num_tt_blocks
        kv_cache_spec = self.get_kv_cache_spec()
        self.cache_config.num_gpu_blocks_override = num_tt_blocks
        return _available_kv_cache_memory_bytes_for_num_blocks(
            self.vllm_config,
            kv_cache_spec,
            num_tt_blocks,
        )

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Hand the engine's KV cache config to the runner.

        The runner allocates the TT KV cache and the persistent input batch.
        Every standard-DP rank owns its own TT mesh/KV cache, while
        single-process lane mode has only one rank. Without a token KV cache
        the config has no KV groups.

        The worker-side KV connector is created first, when one is configured,
        so it exists by the time the runner allocates the KV cache.
        """
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        self.model_runner.initialize_kv_cache(kv_cache_config)

    def get_kv_connector_handshake_metadata(self) -> dict[tuple[int, int], Any] | None:
        """This worker's connector handshake metadata, keyed ``(pp_rank, tp_rank)``.

        ``EngineCore`` calls this whenever a connector is configured and hands
        the result to the scheduler-side connector. TT runs one worker, so the
        key is always ``(0, 0)``.
        """
        # No KV connector is configured.
        if not has_kv_transfer_group():
            return None
        metadata = get_kv_transfer_group().get_handshake_metadata()
        return {(0, 0): metadata} if metadata else None

    def update_max_model_len(self, max_model_len: int) -> None:
        # The engine calls this via collective_rpc when --max-model-len -1
        # auto-fit reduces max_model_len to the KV cache capacity.
        # WorkerBase has no such hook (only the GPU worker defines one), so
        # TTWorker must provide it or the RPC raises AttributeError.
        # TTModelRunner reads self.model_config.max_model_len directly when it
        # builds the persistent input batch in initialize_kv_cache -- which the
        # engine calls after this RPC -- so updating the shared model config is
        # sufficient; it keeps no separate cached copy.
        self.model_config.max_model_len = max_model_len

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # The executor reduces per-worker timings returned here into
        # compilation_config.compilation_time. TT does device warmup rather than
        # graph compilation, so report the warmup wall time as the language-model
        # figure and zero for the (absent) encoder phase.
        if not self.enable_model_warmup:
            logger.warning("Skipping model warmup")
            elapsed = 0.0
        else:
            start = time.perf_counter()
            self.model_runner.warmup_model()
            elapsed = time.perf_counter() - start

        # vLLM sizes multiproc workers' torch threads for startup only.
        if os.environ.get(OMP_NUM_THREADS_SET_BY_VLLM) == "1":
            set_torch_threads_for_runtime()

        return CompilationTimes(language_model=elapsed, encoder=0.0)

    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> ModelRunnerOutput | None:
        """Run this rank's front-packed or lane-DP device forward.

        Returns ``None``: the forward leaves a pending sampler that the engine
        finalizes via ``sample_tokens``. The runner dispatches plain
        single-process vs lane-DP internally on the scheduler's step plan, so
        the worker does not need to know which is active.
        """
        assert self.is_driver_worker, "There should only be one Worker for TT"
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(
        self,
        grammar_output: "GrammarOutput | None",
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        """Sample the forward deferred by ``execute_model``.

        Called by the engine exactly once after ``execute_model`` returns
        ``None``, matching the vLLM V1 forward-then-sample flow. The grammar
        bitmask is reordered and applied here, at sample time. Returns an async
        wrapper for overlapped decode, otherwise a completed output.
        """
        assert self.is_driver_worker, "There should only be one Worker for TT"
        return self.model_runner.sample_tokens(grammar_output)

    def check_health(self) -> None:
        # Worker will always be healthy as long as it's running.
        return

    def shutdown(self) -> None:
        """Release model-owned captures and close the mesh before exit.

        This is the hook upstream guarantees on every orderly shutdown path:
        EngineCore's SIGTERM/SIGINT handler ends run_busy_loop and the
        surrounding ``finally`` reaches ``executor.shutdown()`` even on fatal
        errors. ``__del__`` alone is not guaranteed at interpreter exit, and a
        mesh left open wedges the board's ethernet cores for the *next*
        process ("Timed out while waiting for active ethernet core ... Try
        resetting the board").

        Order matters: the model owns tensors, traces and captures allocated
        *on* the mesh, so it must go before the mesh closes.
        ``TTModelRunner.shutdown`` does that explicitly, because a plain ``del``
        cannot establish the order -- the runner sits in reference cycles and is
        reclaimed whenever the cyclic collector runs. ``__del__`` stays a
        best-effort backstop and deliberately does not call it; see the note
        there.
        """
        try:
            # The connector may hold the model's KV tensors, so it lets go
            # before the model and the mesh do.
            ensure_kv_transfer_shutdown()
        except Exception:
            logger.exception("KV connector shutdown failed; closing the mesh anyway")
        # The published prefix-hit confirmer is a bound method of the model:
        # left in place it would keep the model alive past the mesh close
        # below. The scheduler holds it weakly.
        publish_prefix_hit_confirmer(None)
        publish_admission_gate(None)
        if getattr(self, "model_runner", None) is not None:
            try:
                self.model_runner.shutdown()
            except Exception:
                # The close below must not be skipped: a mesh left open wedges
                # the board for the next process.
                logger.exception(
                    "Model runner shutdown failed; closing the mesh anyway"
                )
            del self.model_runner
        # init_device sets these alongside mesh_device, so clearing only
        # mesh_device would leave two live references to a closed device.
        self.device = None
        device_config = getattr(self, "device_config", None)
        if device_config is not None:
            device_config.device = None
        mesh_device = getattr(self, "mesh_device", None)
        if mesh_device is not None:
            close_mesh_device(mesh_device, get_tt_config(self.vllm_config))
            # Idempotence: __del__ (and a second shutdown call) must not
            # close the mesh again.
            self.mesh_device = None
        # Release the process-level admission handle when it points at this
        # engine's config, so an in-process successor engine is admitted
        # without waiting for garbage collection to clear the weakref.
        vllm_config = getattr(self, "vllm_config", None)
        if (
            vllm_config is not None
            and TTPlatform._resolve_tt_admission_handle() is vllm_config
        ):
            TTPlatform._tt_vllm_config = None

    # ---- Destructor (used to close devices) ----

    def __del__(self):
        # Delete model runner first in case there are model artifacts.
        # Deliberately does NOT call ``TTModelRunner.shutdown``: from a
        # destructor that risks raising something this ``suppress`` misses,
        # which would skip the mesh close below.
        #
        # Separate suppress blocks: init_device raises between opening the
        # mesh and assigning model_runner (sizing validation), and a missing
        # model_runner must not short-circuit closing the open mesh.
        with suppress(AttributeError):
            # attributes may be already torn down when destructor is called
            del self.model_runner

        with suppress(AttributeError):
            if self.mesh_device:
                close_mesh_device(self.mesh_device, get_tt_config(self.vllm_config))
                del self.mesh_device

        if hasattr(super(), "__del__"):
            super().__del__()  # type: ignore


def kv_cache_spec_from_model_class(
    model_cls: type, vllm_config: VllmConfig
) -> dict[str, KVCacheSpec] | None:
    """The model class's ``get_kv_cache_spec`` result, validated.

    ``None`` when the class has no hook or the hook returns ``None`` (the
    single-spec default applies). The worker's spec resolution and the
    hybrid pool floor both go through here, so they cannot disagree.
    """
    hook = getattr(model_cls, "get_kv_cache_spec", None)
    if hook is None:
        return None
    spec = hook(vllm_config)
    if spec is None:
        return None
    if not isinstance(spec, dict) or not all(
        isinstance(k, str) and isinstance(v, KVCacheSpec) for k, v in spec.items()
    ):
        raise TypeError(
            f"{model_cls.__name__}.get_kv_cache_spec() must return "
            f"dict[str, KVCacheSpec] or None, got {type(spec).__name__}"
        )
    return spec


def _kv_cache_groups_for_sizing(vllm_config: VllmConfig, kv_cache_specs: dict):
    """Group ``kv_cache_specs`` the way the engine will, for pool sizing.

    vLLM 0.29+ packs heterogeneous groups by the KV cache layout, which the
    engine core resolves only after ``init_device`` (``resolve_kv_cache_layout``),
    so the real ``cache_config`` still has no layout here. TT advertises LBNHC
    alone (``TTWorker.get_supported_kv_cache_layouts``), so that is what the
    engine resolves; size against it on a shallow copy, leaving the shared
    config for the engine to resolve itself.
    """
    cache_config = vllm_config.cache_config
    if getattr(cache_config, "kv_cache_layout", None) is not None or not hasattr(
        cache_config, "get_resolved_kv_cache_layout"
    ):
        return vllm_config, get_kv_cache_groups(vllm_config, kv_cache_specs)
    sizing_config = copy.copy(vllm_config)
    sizing_config.cache_config = copy.copy(cache_config)
    sizing_config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    return sizing_config, get_kv_cache_groups(sizing_config, kv_cache_specs)


def _upstream_admission_blocks(
    vllm_config: VllmConfig, kv_cache_specs: dict[str, KVCacheSpec]
) -> int:
    """Smallest pool, in blocks, that upstream ``get_kv_cache_configs`` admits.

    Mirrors its steps for one worker: tag sliding-window specs with
    ``extra_retained_tokens`` (nonzero for multi-module MTP), group the specs, take
    the memory one request at ``max_model_len`` needs, and add BlockPool's
    null block, which the admission check subtracts from the pool before
    comparing. The private helpers are imported here, not at module scope,
    so a vLLM rename breaks only this path.
    """
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from vllm.v1.core.kv_cache_planning import (
        _max_memory_usage_bytes_from_groups,
        _pool_bytes_per_block_from_builder,
    )

    extra_retained_tokens = max(0, vllm_config.num_prefill_lookahead_tokens - 1)
    if extra_retained_tokens:
        kv_cache_specs = {
            name: (
                replace(spec, extra_retained_tokens=extra_retained_tokens)
                if isinstance(spec, SlidingWindowSpec)
                else spec
            )
            for name, spec in kv_cache_specs.items()
        }
    sizing_config, groups = _kv_cache_groups_for_sizing(
        vllm_config, dict(kv_cache_specs)
    )
    if not groups:
        return 0
    builder = get_kv_cache_config_builder(sizing_config)
    bytes_per_block = _pool_bytes_per_block_from_builder(builder, sizing_config, groups)
    one_request_bytes = _max_memory_usage_bytes_from_groups(
        builder, sizing_config, groups
    )
    null_block = 1
    return -(-one_request_bytes // bytes_per_block) + null_block


def _mamba_hybrid_num_blocks(
    vllm_config: VllmConfig,
    kv_cache_specs: dict[str, KVCacheSpec],
    max_tokens_all_users: int,
    max_batch: int,
) -> int:
    """Pool size, in blocks, for a model with ``MambaSpec`` layers.

    vLLM overlays every KV cache group on the same memory, so one block costs
    one page in every layer slot, whichever group owns it. The page is the
    unified page size of all groups: vLLM pads the smaller pages, which can be
    the attention page. ``max_tokens_all_users`` counts attention tokens, so
    this converts it to bytes per layer slot with the attention layers' bytes
    per token and divides by the page. A token count divided by the block size
    would ignore that padding.

    On top of that come one block per running request in every attention
    group, for the output reservation, the blocks every running request
    holds in each Mamba group, which the token budget does not count, and
    vLLM's null block 0, which BlockPool keeps out of every request.

    The pool stays within that budget. When it cannot admit one request at
    ``max_model_len``, this raises; the sliding-window path instead grows its
    pool to upstream's admission floor. ``--max-model-len -1`` keeps the
    budget and lets vLLM fit the length to it.
    """
    model_config = vllm_config.model_config
    check_mamba_launch(
        vllm_config,
        [spec for spec in kv_cache_specs.values() if isinstance(spec, MambaSpec)],
        [
            spec.block_size
            for spec in kv_cache_specs.values()
            if not isinstance(spec, MambaSpec)
        ],
    )
    _, groups = _kv_cache_groups_for_sizing(vllm_config, dict(kv_cache_specs))
    page_size = get_uniform_page_size(group.kv_cache_spec for group in groups)
    attention_specs = [
        g.kv_cache_spec for g in groups if isinstance(g.kv_cache_spec, AttentionSpec)
    ]
    bytes_per_token = {
        spec.real_page_size_bytes // spec.block_size for spec in attention_specs
    }
    if len(bytes_per_token) != 1:
        raise ValueError(
            "Sizing the TT KV pool of a MambaSpec model needs one attention "
            "byte count per token and layer, got "
            f"{sorted(bytes_per_token)} from attention specs {attention_specs}"
        )
    attention_blocks = -(-max_tokens_all_users * bytes_per_token.pop() // page_size)
    output_reservation_blocks = max_batch * len(attention_specs)
    mamba_blocks = max_batch * sum(
        -(-g.kv_cache_spec.max_memory_usage_bytes(vllm_config) // page_size)
        for g in groups
        if isinstance(g.kv_cache_spec, MambaSpec)
    )
    null_block = 1
    num_tt_blocks = (
        attention_blocks + output_reservation_blocks + mamba_blocks + null_block
    )
    if getattr(model_config, "original_max_model_len", None) == -1:
        return num_tt_blocks
    admission_floor = (
        _upstream_admission_blocks(vllm_config, kv_cache_specs)
        + output_reservation_blocks
    )
    if admission_floor > num_tt_blocks:
        raise ValueError(
            f"The TT KV pool of this MambaSpec model holds {num_tt_blocks} "
            f"blocks (max_tokens_all_users={max_tokens_all_users}, "
            f"max_num_seqs={max_batch}), but one request at max_model_len="
            f"{model_config.max_model_len} needs {admission_floor} blocks "
            f"(including the null block and {output_reservation_blocks} "
            "output-reservation blocks). Lower --max-model-len, launch with "
            "--max-model-len -1 to fit it to the pool, or raise the model's "
            "get_max_tokens_all_users budget."
        )
    return num_tt_blocks


def get_num_available_blocks_tt(vllm_config: VllmConfig, num_devices: int = 1) -> int:
    """
    Used to set the number of available blocks for the TT KV cache as we
    currently do not run profiling to determine available memory.

    Pure sizing query: validates the budget (raising when a block-output pool
    cannot hold an explicitly configured ``max_model_len`` plus one canvas) but
    never mutates the config; the ``--max-model-len -1`` fit, and the
    servability check on the length it writes, live in
    ``_fit_block_output_max_model_len``.

    ``num_devices`` is the runtime-discovered physical device count.
    """

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config

    # region Get default or model- and device-specific `max_tokens_all_users`
    model_class = None
    try:
        tt_data_parallel = get_tt_data_parallel_size(vllm_config)
        model_class, _ = get_model_architecture(model_config)
        # Pass the per-submesh batch (the requests one submesh actually serves),
        # not the global engine capacity, so a model that derives a per-user
        # token budget from ``max_num_seqs`` computes the same value whether
        # parallelism is expressed as multi-process DP (each rank its own
        # engine) or single-process lane mode. This matches the padding term
        # below, which also uses ``get_tt_per_lane_max_num_seqs``, and keeps the
        # KV shape identical across both modes.
        max_tokens_all_users = model_class.get_max_tokens_all_users(
            model_name=model_config.model,
            num_devices=num_devices,
            tt_data_parallel=tt_data_parallel,
            max_model_len=model_config.max_model_len,
            max_num_seqs=get_tt_per_lane_max_num_seqs(vllm_config),
        )

        logger.info(
            "Getting max_tokens_all_users=%d for number of blocks in KV cache "
            "from generator '%s'.",
            max_tokens_all_users,
            model_class,
        )
    except AttributeError:
        max_tokens_all_users = 131_072

        logger.warning(
            "Setting max_tokens_all_users=%d for number of blocks in KV cache "
            "using rules in `get_num_available_blocks_tt`.",
            max_tokens_all_users,
        )
    # endregion

    # To fit a max batch with (max_tokens_all_users / max batch) per user,
    # allocate one worst-case output reservation per user. AR models need one
    # extra cache block; block-output models commit their entire output canvas
    # atomically and therefore need at least one full canvas of headroom.
    #
    # ``num_blocks`` is applied to each submesh KV cache un-divided, so the
    # padding must use the *per-lane/per-rank* batch -- the number of requests
    # a single submesh actually serves -- not the global engine capacity. In
    # multi-process DP this is ``max_num_seqs`` (each rank is its own engine);
    # in single-process lane mode it is ``max_num_seqs // lane count``.
    # Both reduce to the same per-submesh value, keeping the KV shape identical
    # regardless of how parallelism is expressed.
    max_batch = get_tt_per_lane_max_num_seqs(vllm_config)
    output_tokens_per_step = get_tt_output_tokens_per_step(vllm_config)
    auto_fit = getattr(model_config, "original_max_model_len", None) == -1
    # A model with MambaSpec layers is sized from bytes, not tokens. vLLM
    # resolves mamba_block_size only for an architecture with Mamba layers,
    # the same field _declares_mamba_spec reads at config time; no other
    # class's hook runs here unless the hybrid floor below needs it.
    model_specs = (
        kv_cache_spec_from_model_class(model_class, vllm_config)
        if getattr(cache_config, "mamba_block_size", None) is not None
        else None
    )
    if model_specs is not None and any(
        isinstance(spec, MambaSpec) for spec in model_specs.values()
    ):
        return _mamba_hybrid_num_blocks(
            vllm_config, model_specs, max_tokens_all_users, max_batch
        )
    per_user_output_reservation = max(cache_config.block_size, output_tokens_per_step)
    max_tokens_all_users += per_user_output_reservation * max_batch

    # Hybrid attention models (Gemma3/4, GPT-OSS, ...) normally split layers
    # into multiple kv_cache_groups: a full-attention group plus several
    # sliding-window groups. Upstream's hybrid manager packs these into
    # ``group_size = min(layer_counts_per_type)`` buffers and indexes them via
    # per-group block tables, so each request consumes
    # ``full_blocks_per_request + Σ sliding_blocks_per_request`` block IDs.
    #
    # Whether a given model actually emits SlidingWindowSpec (and therefore
    # needs this sliding-window headroom) is decided per model class via
    # ``_HYBRID_KV_CACHE_GROUPS_ENABLED``. Gemma4 re-enables it (it ships the
    # bounded sliding-window decode fix); Gemma3 / GPT-OSS keep it ``False`` and
    # emit FullAttentionSpec for every layer, so adding headroom for them would
    # over-allocate full-size KV blocks and can OOM Gemma3-27B on T3K. Read the
    # resolved model class's flag rather than a single global so re-enabling for
    # one model doesn't regress the others; default to ``False`` when the class
    # can't be resolved.
    hybrid_kv_cache_groups_enabled = getattr(
        model_class, "_HYBRID_KV_CACHE_GROUPS_ENABLED", False
    )
    sliding_window = model_config.get_sliding_window()
    if hybrid_kv_cache_groups_enabled and sliding_window is not None:
        # Heuristic padding: ``sliding_window * max_batch`` tokens for up to
        # eight sliding groups (Gemma3 5:1 / GPT-OSS 1:1 patterns). It ignores
        # ``max_in_flight_tokens``, upstream's extra block per sliding group
        # and the null block, so it under-counts at small ``max_batch``; for
        # models with a ``get_kv_cache_spec`` hook the upstream admission
        # floor below corrects that from the real groups.
        _MAX_SLIDING_GROUPS_HEURISTIC = 8
        max_tokens_all_users += (
            sliding_window * max_batch * _MAX_SLIDING_GROUPS_HEURISTIC
        )

    num_tt_blocks = math.ceil(max_tokens_all_users / cache_config.block_size)
    # Hybrid models: the budget above can be smaller than what upstream needs
    # to admit one request at max_model_len (sliding groups retain blocks for
    # in-flight prefill), and startup then fails in get_kv_cache_configs.
    # Raise the pool to upstream's admission requirement plus the output
    # reservation. Auto-fit (-1) keeps the model budget: vLLM fits the length
    # to it instead.
    specs = (
        kv_cache_spec_from_model_class(model_class, vllm_config)
        if hybrid_kv_cache_groups_enabled and not auto_fit
        else None
    )
    if specs:
        output_reservation_blocks = (
            math.ceil(per_user_output_reservation / cache_config.block_size) * max_batch
        )
        admission_floor = (
            _upstream_admission_blocks(vllm_config, specs) + output_reservation_blocks
        )
        if admission_floor > num_tt_blocks:
            # TT does not profile device memory, so nothing here checks that
            # the larger pool fits; if it does not, KV allocation on the
            # device fails at startup.
            logger.warning(
                "Raising the TT KV pool from %d to %d blocks: one request at "
                "max_model_len=%d (max_in_flight_tokens=%d) needs %d blocks "
                "upstream (including the null block) plus %d "
                "output-reservation blocks, more than max_tokens_all_users "
                "provides. Device memory for the larger pool is not checked.",
                num_tt_blocks,
                admission_floor,
                model_config.max_model_len,
                vllm_config.max_in_flight_tokens,
                admission_floor - output_reservation_blocks,
                output_reservation_blocks,
            )
            num_tt_blocks = admission_floor
    if is_tt_block_output_model(vllm_config):
        resolved_kv_tokens = num_tt_blocks * cache_config.block_size
        required_kv_tokens = model_config.max_model_len + output_tokens_per_step
        # ``--max-model-len -1`` asked for whatever the pool allows, so a pool
        # this length does not fit is not an error yet: the fit that follows
        # shrinks the length and validates what it writes.
        if (
            resolved_kv_tokens < required_kv_tokens
            and getattr(model_config, "original_max_model_len", None) != -1
        ):
            raise ValueError(
                "Block-output KV budget is too small: resolved "
                f"{resolved_kv_tokens} tokens, but max_model_len="
                f"{model_config.max_model_len} plus output_tokens_per_step="
                f"{output_tokens_per_step} requires at least "
                f"{required_kv_tokens}. Fix the model's "
                "get_max_tokens_all_users budget."
            )

    return num_tt_blocks


def _fit_block_output_max_model_len(
    vllm_config: VllmConfig, num_tt_blocks: int
) -> None:
    """Fit ``--max-model-len -1`` to the block-output KV pool.

    Deliberately pre-empts vLLM's ``_auto_fit_max_model_len``
    (vllm/v1/core/kv_cache_planning.py): the TT pool is a fixed budget
    rather than profiled memory, and the upstream fit would hand the whole
    pool to ``max_model_len``, while a block-output request also needs one
    full output canvas of headroom. The engine snapshots ``max_model_len``
    only after ``determine_available_memory`` returns
    (``EngineCore._initialize_kv_caches``), so upstream's fit sees the
    fitted value as its baseline and, since it only ever shrinks, keeps it.

    Also owns the servability check for the fitted length: the sizing query
    deliberately lets an oversized ``-1`` request through, so this is where a
    pool too small to hold a prompt tile plus a canvas is rejected.
    """
    model_config = vllm_config.model_config
    output_tokens_per_step = get_tt_output_tokens_per_step(vllm_config)
    auto_fit_requested = getattr(model_config, "original_max_model_len", None) == -1
    if not auto_fit_requested or not is_tt_block_output_model(vllm_config):
        return
    resolved_kv_tokens = num_tt_blocks * vllm_config.cache_config.block_size
    fitted_max_model_len = resolved_kv_tokens - output_tokens_per_step
    if fitted_max_model_len >= model_config.max_model_len:
        return
    min_max_model_len = _min_block_output_max_model_len(output_tokens_per_step)
    if fitted_max_model_len < min_max_model_len:
        raise ValueError(
            "Block-output KV budget is too small to auto-fit --max-model-len: "
            f"the pool holds {resolved_kv_tokens} tokens, leaving "
            f"max_model_len={fitted_max_model_len} after reserving one "
            f"{output_tokens_per_step}-token output canvas, but serving a "
            f"request also needs a {_TT_TOKEN_TILE_SIZE}-token prompt tile, so "
            f"max_model_len must be at least {min_max_model_len}. Raise the "
            "model's get_max_tokens_all_users budget."
        )
    logger.info(
        "Auto-fitting block-output max_model_len from %d to %d so "
        "the KV budget covers one full output canvas.",
        model_config.max_model_len,
        fitted_max_model_len,
    )
    model_config.max_model_len = fitted_max_model_len


# TT-NN utilities


def get_dispatch_core_config(tt_config):
    dispatch_core_axis: ttnn.DispatchCoreAxis = None
    if tt_config is not None and "dispatch_core_axis" in tt_config:
        assert tt_config["dispatch_core_axis"] in ["row", "col"], (
            "Invalid dispatch_core_axis:"
            f"{tt_config['dispatch_core_axis']}. "
            "Expected: row, col."
        )
        dispatch_core_axis = (
            ttnn.DispatchCoreAxis.COL
            if tt_config["dispatch_core_axis"] == "col"
            else ttnn.DispatchCoreAxis.ROW
        )

    return ttnn.DispatchCoreConfig(axis=dispatch_core_axis)


def get_fabric_config(tt_config, num_devices):
    if num_devices == 1:
        # Ignore any explicit fabric request for single-device meshes.
        return None

    # Wormhole Galaxy (6U) uses a 1D ring. Blackhole Galaxy needs a 2D torus:
    # column-axis collectives have no wraparound path on 1D fabrics.
    cluster_type = ttnn.cluster.get_cluster_type()
    if cluster_type == ttnn.cluster.ClusterType.BLACKHOLE_GALAXY:
        fabric_config = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    elif cluster_type == ttnn.cluster.ClusterType.GALAXY:
        fabric_config = ttnn.FabricConfig.FABRIC_1D_RING
    else:
        fabric_config = ttnn.FabricConfig.FABRIC_1D

    # Override fabric_config if specified in TT plugin config. Resolve the name
    # from ttnn.FabricConfig so newly added fabrics (e.g. FABRIC_2D_TORUS_XY)
    # work without a plugin allow-list update.
    if tt_config is not None and "fabric_config" in tt_config:
        fabric_config_str = tt_config["fabric_config"]
        fabric_config = ttnn.FabricConfig.__members__.get(fabric_config_str)
        assert fabric_config is not None, (
            f"Invalid fabric_config: {fabric_config_str}. "
            f"Expected one of {list(ttnn.FabricConfig.__members__)}."
        )
    return fabric_config


def get_reliability_mode(tt_config):
    # Default to strict init and override if specified in TT plugin config.
    reliability_mode = ttnn.FabricReliabilityMode.STRICT_INIT
    if tt_config is not None and "fabric_reliability_mode" in tt_config:
        reliability_mode_str = tt_config["fabric_reliability_mode"]
        reliability_mode_map = {
            "STRICT_INIT": ttnn.FabricReliabilityMode.STRICT_INIT,
            "RELAXED_INIT": ttnn.FabricReliabilityMode.RELAXED_INIT,
        }
        reliability_mode = reliability_mode_map.get(reliability_mode_str)
        assert reliability_mode is not None, (
            f"Invalid fabric_reliability_mode: {reliability_mode_str}. "
            f"Expected one of {list(reliability_mode_map.keys())}."
        )
    return reliability_mode


def set_fabric(tt_config, num_devices, model_fabric_config=None):
    """Apply hardware defaults, model defaults, then explicit launch overrides."""
    if num_devices == 1:
        return

    fabric_kwargs = {
        "config": get_fabric_config(None, num_devices),
        "reliability_mode": get_reliability_mode(None),
    }
    if model_fabric_config is not None:
        fabric_kwargs = {**fabric_kwargs, **model_fabric_config}
    if tt_config and "fabric_config" in tt_config:
        fabric_kwargs["config"] = get_fabric_config(tt_config, num_devices)
    if tt_config and "fabric_reliability_mode" in tt_config:
        fabric_kwargs["reliability_mode"] = get_reliability_mode(tt_config)

    logger.info("Setting fabric config: %s", fabric_kwargs)
    ttnn.set_fabric_config(**fabric_kwargs)


# From tt-metal/conftest.py:
# Reset fabric config to DISABLED if not None, and do nothing otherwise
# Temporarily require previous state to be passed
# in as even setting it to DISABLED might be unstable
# This is to ensure that we don't propagate
# the instability to the rest of CI
def reset_fabric(tt_config, num_devices):
    fabric_config = get_fabric_config(tt_config, num_devices)
    if fabric_config:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def device_params_from_tt_config(tt_config, trace_mode):
    device_params = {}

    if trace_mode in ["all", "decode_only"]:
        # Set the most common value as default, override later
        device_params["trace_region_size"] = 50000000
        if tt_config and "trace_region_size" in tt_config:
            device_params["trace_region_size"] = tt_config["trace_region_size"]

    if tt_config and "worker_l1_size" in tt_config:
        device_params["worker_l1_size"] = tt_config["worker_l1_size"]

    if tt_config and "l1_small_size" in tt_config:
        device_params["l1_small_size"] = tt_config["l1_small_size"]

    return device_params


def get_mesh_grid(*args: Any, **kwargs: Any):
    if args or kwargs.get("local_dp_rank") is not None:
        warnings.warn(
            "get_mesh_grid() ignores deprecated local_dp_rank; mesh selection "
            "now derives from MESH_DEVICE and TT_VISIBLE_DEVICES",
            UserWarning,
            stacklevel=2,
        )

    num_devices_available = ttnn.get_num_devices()
    mesh_grid = _resolve_mesh_grid(
        os.environ.get("MESH_DEVICE"),
        num_devices_available,
        os.environ.get(TTPlatform.device_control_env_var),
    )

    assert ttnn.using_distributed_env() or (
        mesh_grid[0] * mesh_grid[1] <= num_devices_available
    ), (
        f"Requested mesh grid shape {mesh_grid} is larger than "
        f"number of available devices {num_devices_available}"
    )

    return mesh_grid


def _device_open_lock_path() -> str:
    return os.path.join(
        tempfile.gettempdir(), f"vllm_tt_open_mesh_device.{os.getuid()}.lock"
    )


@contextmanager
def _device_open_lock():
    """Serialize device bring-up between TT worker processes on one host.

    Standard-DP ranks open their cards at the same moment. On a T3K, concurrent
    firmware and fabric bring-up made ranks time out on the ethernet remote-IO
    flush to their remote chip, so ranks open one at a time; once open, they
    load and serve in parallel.
    """
    with open(_device_open_lock_path(), "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def open_mesh_device(
    tt_config, trace_mode, local_dp_rank=0, *, model_fabric_config=None
):
    mesh_grid = get_mesh_grid()
    logger.info("Attempting to open mesh device with grid shape %s", mesh_grid)

    device_params = device_params_from_tt_config(tt_config, trace_mode)

    num_devices_requested = mesh_grid[0] * mesh_grid[1]
    with _device_open_lock():
        # Set fabric before opening the device
        set_fabric(tt_config, num_devices_requested, model_fabric_config)

        mesh_device = ttnn.open_mesh_device(
            ttnn.MeshShape(*mesh_grid),
            dispatch_core_config=get_dispatch_core_config(tt_config),
            **device_params,
        )
    logger.info(
        "multidevice with %d devices and grid %s is created",
        mesh_device.get_num_devices(),
        mesh_grid,
    )
    return mesh_device


def close_mesh_device(mesh_device, tt_config):
    # Read device profiler (no-op if not profiling with tracy)
    ttnn.ReadDeviceProfiler(mesh_device)

    # Close devices
    num_devices = mesh_device.get_num_devices()
    for submesh in mesh_device.get_submeshes():
        ttnn.close_mesh_device(submesh)
    ttnn.close_mesh_device(mesh_device)

    # Reset fabric
    reset_fabric(tt_config, num_devices)
