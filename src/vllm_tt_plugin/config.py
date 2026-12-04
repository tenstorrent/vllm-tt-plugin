# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from typing import TYPE_CHECKING, Any, Literal

from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_tt_plugin.spec_decode import SpecPlan

logger = init_tt_logger(__name__)

TT_WORKER_CLS = "vllm_tt_plugin.worker.TTWorker"
TT_SCHEDULER_CLS = "vllm_tt_plugin.scheduler.TTScheduler"
TT_LANE_SCHEDULER_CLS = "vllm_tt_plugin.lane_scheduler.TTLaneCoordinator"


def _extract_tt_config(
    config: dict[str, Any], config_name: str
) -> tuple[dict[str, Any], bool]:
    if not isinstance(config, dict):
        raise ValueError(f"{config_name} must be a JSON object")
    if "tt" not in config:
        return {}, False
    tt_config = config["tt"]
    if not isinstance(tt_config, dict):
        raise ValueError(f"{config_name}['tt'] must be a JSON object")
    return tt_config, True


def get_tt_config(vllm_config: "VllmConfig") -> dict[str, Any]:
    """Return TT config from vLLM's generic additional config namespace."""
    additional_config, _ = _extract_tt_config(
        getattr(vllm_config, "additional_config", {}) or {}, "additional_config"
    )
    return dict(additional_config)


def get_tt_seeded_sampling_policy(
    vllm_config: "VllmConfig",
) -> Literal["auto", "host"]:
    """Resolve the operator's sampling policy for explicitly seeded requests."""
    policy = get_tt_config(vllm_config).get("seeded_sampling_policy", "auto")
    if policy not in ("auto", "host"):
        raise ValueError(
            f"seeded_sampling_policy must be 'auto' or 'host', got {policy!r}"
        )
    return policy


# Internal keys recording resolved platform state. Stored at the top level of
# additional_config -- deliberately outside the user "tt" namespace -- so they
# never collide with user config and read as platform-derived state rather than
# user input. Every value here stays JSON-encodable, because
# VllmConfig.compute_hash calls json.dumps over the whole dictionary.
# Written by store_tt_lane_count, store_tt_output_tokens_per_step and
# store_tt_spec_plan; read by get_tt_data_parallel_size,
# get_tt_output_tokens_per_step and get_tt_spec_plan.
_RESOLVED_LANE_COUNT_KEY = "_tt_resolved_lane_count"
_OUTPUT_TOKENS_PER_STEP_KEY = "_tt_output_tokens_per_step"
_SUPPORTS_DEVICE_GRAMMAR_KEY = "_tt_supports_device_grammar"
_SPEC_PLAN_KEY = "_tt_spec_plan"
_SUPPORTS_STAGE_INPUTS_KEY = "_tt_supports_stage_inputs"
_SUPPORTS_STAGE_OUTPUTS_KEY = "_tt_supports_stage_outputs"


def get_tt_data_parallel_size(vllm_config: "VllmConfig") -> int:
    """Effective TT lane count for batching, KV sizing, and merged execution.

    Standard multi-process DP runs one independent TT mesh per rank, so the TT
    model itself sees no internal DP and the effective TT lane count remains 1.
    With a single engine (``data_parallel_size == 1``) the value is the lane
    count resolved by the Galaxy DP-to-lanes conversion (see ``platform.py``)
    and recorded via ``store_tt_lane_count``; absent that, the count is 1.
    Not user-facing.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    return int(additional.get(_RESOLVED_LANE_COUNT_KEY, 1))


def store_tt_lane_count(vllm_config: "VllmConfig", lanes: int) -> None:
    """Record the resolved in-process TT lane count on the config.

    Writes an internal, top-level key into ``additional_config`` (kept out of
    the user "tt" namespace) so ``get_tt_data_parallel_size`` observes it both
    here and in the worker subprocess -- ``additional_config`` is a declared
    config field, so it survives the copy/pickle to that process. Internal
    handoff from the Galaxy DP-to-lanes conversion; not user-facing.
    """
    if lanes < 1:
        raise ValueError(f"resolved TT lane count must be >= 1, got {lanes}")
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_RESOLVED_LANE_COUNT_KEY] = lanes


def get_tt_output_tokens_per_step(vllm_config: "VllmConfig") -> int:
    """Return the normalized model output width, defaulting to AR behavior.

    ``TTPlatform.check_and_update_config`` resolves the model capability once
    and stores it on the serializable vLLM config. Scheduler and worker
    construction therefore do not need to import model-loader code.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    return int(additional.get(_OUTPUT_TOKENS_PER_STEP_KEY, 1))


def require_tt_output_tokens_per_step(vllm_config: "VllmConfig") -> int:
    """Return the resolved output width, failing if setup did not store it."""
    additional = getattr(vllm_config, "additional_config", None)
    if (
        not isinstance(additional, dict)
        or _OUTPUT_TOKENS_PER_STEP_KEY not in additional
    ):
        raise RuntimeError(
            "TT output_tokens_per_step was not initialized on VllmConfig"
        )
    return int(additional[_OUTPUT_TOKENS_PER_STEP_KEY])


def is_tt_block_output_model(vllm_config: "VllmConfig") -> bool:
    """Whether this config describes a model that commits multi-token blocks."""
    return get_tt_output_tokens_per_step(vllm_config) > 1


# Platform-derived, like _RESOLVED_LANE_COUNT_KEY above: written from the
# MODEL's declared capability, never read from operator input. The leading
# underscore keeps an operator-passed --additional-config entry of the same
# name from reading as configuration this code honours.
_ADAPTIVE_BLOCK_OUTPUT_KEY = "_tt_adaptive_block_output"


def is_tt_adaptive_block_output_model(vllm_config: "VllmConfig") -> bool:
    """Whether the model commits a block ONLY when it decodes alone (batch==1).

    A plain block-output model owns a single request state and requires
    ``max_num_seqs 1`` / no data-parallelism. An ADAPTIVE block-output model
    emits its multi-token block only on steps that schedule exactly one decode
    request, and falls back to plain 1-token baseline decode whenever two or
    more requests batch together. That lifts the ``max_num_seqs 1`` and
    data-parallel restrictions: at low concurrency each request gets the block
    speedup, at higher concurrency the server is a plain batched baseline
    (never worse). ``TTScheduler._update_after_schedule`` owns the reservation
    predicate and reserves the K-token placeholder block only when the step is
    solo, is a decode, and the request owns the model's speculative session --
    which is where ``tt_adaptive_block_max_prompt_tokens`` was already applied,
    at the prefill that armed that session.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_ADAPTIVE_BLOCK_OUTPUT_KEY, False))


def store_tt_adaptive_block_output(vllm_config: "VllmConfig", flag: bool) -> None:
    """Record the model's adaptive block-output capability on the config.

    Internal platform-to-runtime handoff, not user-facing: the value comes from
    the model's ``tt_adaptive_block_output`` capability, which
    ``TTPlatform.check_and_update_config`` has already validated against
    ``output_tokens_per_step > 1``.
    """
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_ADAPTIVE_BLOCK_OUTPUT_KEY] = bool(flag)


# Platform-derived; see _ADAPTIVE_BLOCK_OUTPUT_KEY.
_ADAPTIVE_BLOCK_MAX_PROMPT_KEY = "_tt_adaptive_block_max_prompt_tokens"


def get_tt_adaptive_block_max_prompt_tokens(vllm_config: "VllmConfig") -> int:
    """Prompt-length frontier for the adaptive block path (0 = no limit).

    An adaptive block model whose fused capture cannot fit beyond some prompt
    length serves longer prompts as plain baseline (width-1 steps) for their
    whole lifetime. The scheduler must reserve width-1 for those requests even
    on solo decode steps, so the model declares the SAME frontier it gates on.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    return int(additional.get(_ADAPTIVE_BLOCK_MAX_PROMPT_KEY, 0))


def store_tt_adaptive_block_max_prompt_tokens(
    vllm_config: "VllmConfig", limit: int
) -> None:
    """Record the adaptive block path's prompt-length frontier on the config.

    Internal platform-to-runtime handoff, not user-facing: the value comes from
    the model's ``tt_adaptive_block_max_prompt_tokens`` capability. Validated
    here, next to its sibling ``store_tt_output_tokens_per_step``, rather than
    in the platform -- the pairing rule that a non-zero frontier requires the
    adaptive capability stays in the platform, because only the platform sees
    both capabilities.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(
            "resolved TT adaptive_block_max_prompt_tokens must be an integer "
            f">= 0, got {limit!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_ADAPTIVE_BLOCK_MAX_PROMPT_KEY] = int(limit)


# Platform-derived; see _ADAPTIVE_BLOCK_OUTPUT_KEY.
_BLOCK_KV_EXTENT_KEY = "_tt_block_kv_extent_tokens"


def get_tt_block_kv_extent_tokens(vllm_config: "VllmConfig") -> int:
    """Total KV positions ONE block-output decode step may touch (0 = undeclared).

    A block-output step runs internal verify iterations against vLLM-owned KV, so
    the positions it writes run past the tokens it commits. The emitted width does
    not bound that: the physical extent is the committed block PLUS the last
    iteration's verification rows plus any accepted tokens carried beyond the
    emitted width, and a model may be configured with a verification width LARGER
    than its output block (dFlash at ``SERVE_BLOCK=2``, ``VERIFY=7`` emits 2 and
    writes 8 verification rows). Reserving a multiple of the output width then
    under-allocates and the step writes positions with no request block
    (vllm-tt-plugin#118 review, finding 2).

    So the model declares the extent it actually touches and the scheduler
    reserves at least that much lookahead. 0 means the model did not declare one,
    and the scheduler falls back to its output-width multiple.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    return int(additional.get(_BLOCK_KV_EXTENT_KEY, 0))


def store_tt_block_kv_extent_tokens(vllm_config: "VllmConfig", extent: int) -> None:
    """Record the block-output step's physical KV extent on the config.

    Internal platform-to-runtime handoff: the value comes from the model's
    ``tt_block_kv_extent_tokens`` capability. Validated here alongside its
    siblings; the rule that it must cover the output width lives in the platform,
    which is the only place that sees both.
    """
    if isinstance(extent, bool) or not isinstance(extent, int) or extent < 0:
        raise ValueError(
            "resolved TT block_kv_extent_tokens must be an integer >= 0, got "
            f"{extent!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_BLOCK_KV_EXTENT_KEY] = int(extent)


def store_tt_output_tokens_per_step(
    vllm_config: "VllmConfig", output_tokens_per_step: int
) -> None:
    """Store the validated per-request output width on the vLLM config."""
    if (
        isinstance(output_tokens_per_step, bool)
        or not isinstance(output_tokens_per_step, int)
        or output_tokens_per_step < 1
    ):
        raise ValueError(
            "resolved TT output_tokens_per_step must be an integer >= 1, got "
            f"{output_tokens_per_step!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_OUTPUT_TOKENS_PER_STEP_KEY] = output_tokens_per_step


def get_tt_supports_device_grammar(vllm_config: "VllmConfig") -> bool:
    """Return the resolved model-side device grammar capability."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_DEVICE_GRAMMAR_KEY, False))


_PREFILL_FIRST_STEP_KEY = "_tt_prefill_first_step_tokens"


def get_tt_prefill_first_step_tokens(vllm_config: "VllmConfig") -> int:
    """Token cap of the FIRST prefill step of an idle engine (0 = no cap).

    ``TT_PREFILL_FIRST_STEP_TOKENS`` (environment of the server) wins over the model capability ``prefill_first_step_tokens``. See ``TTScheduler._schedule_prefill_only``."""
    import os

    env = os.environ.get("TT_PREFILL_FIRST_STEP_TOKENS")
    if env is not None and env.strip() != "":
        return max(int(env), 0)
    additional = getattr(vllm_config, "additional_config", None) or {}
    return max(int(additional.get(_PREFILL_FIRST_STEP_KEY, 0) or 0), 0)


def store_tt_prefill_first_step_tokens(vllm_config: "VllmConfig", tokens: int) -> None:
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"model_capabilities['prefill_first_step_tokens'] must be an integer >= 0, got {tokens!r}")
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_FIRST_STEP_KEY] = int(tokens)


def is_tt_device_grammar_preload_eligible(
    vllm_config: "VllmConfig",
    *,
    trace_mode: str,
    enable_model_warmup: bool,
) -> bool:
    """Whether config-time state permits loading device grammar support.

    Grammar-on sampling traces must be compiled before traced execution starts.
    The loaded runner separately checks sampler/API and mesh-layout support.
    """
    return get_tt_supports_device_grammar(vllm_config) and (
        trace_mode == "none" or enable_model_warmup
    )


def store_tt_supports_device_grammar(
    vllm_config: "VllmConfig", supported: bool
) -> None:
    """Store device grammar support on the serializable vLLM config."""
    if not isinstance(supported, bool):
        raise ValueError(
            f"resolved TT supports_device_grammar must be a boolean, got {supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_DEVICE_GRAMMAR_KEY] = supported


def get_tt_supports_stage_inputs(vllm_config: "VllmConfig") -> bool:
    """Return whether prefill passes each row's stage inputs to the model."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_STAGE_INPUTS_KEY, False))


def validate_and_store_tt_supports_stage_inputs(
    vllm_config: "VllmConfig",
    model_capabilities: dict | None,
    model_class: type,
    is_lane_mode: bool,
) -> None:
    """Validate ``supports_stage_inputs`` and store it on the vLLM config.

    Raises:
        ValueError: the declaration is not a boolean, or it is declared in
            lane mode, whose prefill does not carry per-row stage inputs.
    """
    supported = (model_capabilities or {}).get("supports_stage_inputs", False)
    name = f"{model_class.__module__}.{model_class.__name__}"
    if not isinstance(supported, bool):
        raise ValueError(
            f"Model {name} must declare model_capabilities['supports_stage_inputs'] "
            f"as a boolean, got {supported!r}"
        )
    if supported and is_lane_mode:
        raise ValueError(
            f"Model {name} declares model_capabilities['supports_stage_inputs']"
            "=True, but TT lane mode does not pass stage inputs to prefill; "
            f"got {get_tt_data_parallel_size(vllm_config)} lanes."
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_STAGE_INPUTS_KEY] = supported


def get_tt_supports_stage_outputs(vllm_config: "VllmConfig") -> bool:
    """Return whether the runner collects stage outputs after every decode."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_STAGE_OUTPUTS_KEY, False))


def tt_requests_cannot_resume(vllm_config: "VllmConfig") -> bool:
    """Whether a running request's state is lost if it is preempted.

    A resume re-prefills from the token history, which holds neither a block-output
    model's half-generated canvas nor the stage frames a stage model already emitted.
    """
    return is_tt_block_output_model(vllm_config) or get_tt_supports_stage_outputs(
        vllm_config
    )


def resolve_tt_supports_stage_outputs(
    vllm_config: "VllmConfig",
    model_capabilities: dict | None,
    model_class: type,
    is_lane_mode: bool,
) -> None:
    """Validate ``supports_stage_outputs`` and store it on the vLLM config.

    A stage output is one stage frame per request per one-token decode step,
    tagged through the front-packed build's row request IDs and decode positions.

    Raises:
        ValueError: the declaration is not a boolean, or it is declared with lane
            mode, block output, speculative decoding, async decode (whose overlapped
            steps build from host positions one step behind) or more than one
            sequence (a stage model's request cannot be preempted and resumed).
    """
    supported = (model_capabilities or {}).get("supports_stage_outputs", False)
    name = f"{model_class.__module__}.{model_class.__name__}"
    if not isinstance(supported, bool):
        raise ValueError(
            f"Model {name} must declare model_capabilities['supports_stage_outputs'] "
            f"as a boolean, got {supported!r}"
        )
    if supported:
        conflicts = []
        if is_lane_mode:
            conflicts.append(
                f"lane mode ({get_tt_data_parallel_size(vllm_config)} lanes)"
            )
        output_tokens_per_step = get_tt_output_tokens_per_step(vllm_config)
        if output_tokens_per_step > 1:
            conflicts.append(f"output_tokens_per_step={output_tokens_per_step}")
        if getattr(vllm_config, "speculative_config", None) is not None:
            conflicts.append("speculative decoding")
        if (model_capabilities or {}).get("supports_async_decode", False):
            conflicts.append("supports_async_decode")
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        if max_num_seqs != 1:
            conflicts.append(f"max_num_seqs={max_num_seqs}")
        if conflicts:
            raise ValueError(
                f"Model {name} declares model_capabilities['supports_stage_outputs']"
                "=True, which needs one-token front-packed decode steps of one "
                "sequence at a time; got " + ", ".join(conflicts)
            )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_STAGE_OUTPUTS_KEY] = supported


def get_tt_spec_plan(vllm_config: "VllmConfig") -> "SpecPlan | None":
    """Return the admitted speculative plan, or ``None``.

    ``None`` covers two cases that a caller needing to tell them apart should
    resolve with ``require_tt_spec_plan``: no speculation was requested, and
    admission has not run in this process.

    ``TTModelRunner.__init__`` reads it to learn the draft length and whether
    the model serves a narrow decode, and ``TTPlatform.validate_request`` reads
    it to decide whether a request's sampling parameters can be served.
    Admission runs once per process, not once per launch:
    ``TTWorker.init_device`` re-runs ``TTPlatform.check_and_update_config``, so
    each process rebuilds its own plan from the same declarations.
    """
    additional = getattr(vllm_config, "additional_config", None) or {}
    stored = additional.get(_SPEC_PLAN_KEY)
    if stored is None:
        return None
    from vllm_tt_plugin.spec_decode import SpecPlan

    # Rebuilt rather than returned, so SpecPlan.__post_init__ validates on the
    # way out and additional_config stays JSON-encodable for vLLM's config
    # hashing.
    return SpecPlan(**stored)


def require_tt_spec_plan(vllm_config: "VllmConfig") -> "SpecPlan | None":
    """Return the admitted plan, failing if admission did not run."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict) or _SPEC_PLAN_KEY not in additional:
        raise RuntimeError("TT speculative admission did not run on VllmConfig")
    return get_tt_spec_plan(vllm_config)


def store_tt_spec_plan(vllm_config: "VllmConfig", plan: "SpecPlan | None") -> None:
    """Store the admitted speculative plan, or ``None`` for no speculation.

    Stored as a plain dictionary because every other key in
    ``additional_config`` is JSON-encodable and ``VllmConfig.compute_hash``
    calls ``json.dumps`` over the whole dictionary.
    """
    from dataclasses import asdict

    from vllm_tt_plugin.spec_decode import SpecPlan

    if plan is not None and not isinstance(plan, SpecPlan):
        raise ValueError(
            f"TT speculative plan must be a SpecPlan or None, got {plan!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SPEC_PLAN_KEY] = None if plan is None else asdict(plan)


def get_tt_max_batch_size(vllm_config: "VllmConfig") -> int:
    """Return the global TT batch capacity for model/KV sizing.

    Standard DP is per-rank and single-process lane mode already stores the
    global engine capacity in ``max_num_seqs`` after the Galaxy conversion, so
    the TT model should always size itself to the visible engine-local batch.
    """
    return int(vllm_config.scheduler_config.max_num_seqs)


def get_tt_per_lane_max_num_seqs(vllm_config: "VllmConfig") -> int:
    """Return the per-lane/per-rank scheduling and wire-format capacity.

    Outside lane mode the global ``max_num_seqs`` is already the per-rank
    capacity. In single-process lane mode it is the validated per-lane split
    (see ``validate_tt_lane_config``).
    """
    if not uses_tt_lane_coordinator(vllm_config):
        return int(vllm_config.scheduler_config.max_num_seqs)
    return validate_tt_lane_config(vllm_config)


def validate_tt_lane_config(vllm_config: "VllmConfig") -> int:
    """Validate single-process lane-mode batch sizing; return per-lane capacity.

    Lane mode partitions the global ``max_num_seqs`` evenly across the lanes
    (one in-process DP replica each), so the global value must be a positive
    multiple of the lane count; raises ``ValueError`` otherwise. Assumes lane
    mode is active (callers gate on ``uses_tt_lane_coordinator``).

    Exposed as a named helper so ``platform.check_and_update_config`` can run
    this check at config time -- calling it for its raising side effect so a
    misconfiguration fails fast with a clear message -- rather than calling the
    per-lane getter and discarding its result.
    """
    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    lanes = get_tt_data_parallel_size(vllm_config)
    if max_num_seqs % lanes != 0:
        raise ValueError(
            "max_num_seqs must be divisible by the TT lane count in "
            f"single-process lane mode; got max_num_seqs={max_num_seqs}, "
            f"lanes={lanes}."
        )
    per_lane = max_num_seqs // lanes
    if per_lane < 1:
        raise ValueError(
            "max_num_seqs must provide at least one request per TT lane; got "
            f"max_num_seqs={max_num_seqs}, lanes={lanes}."
        )
    return per_lane


def uses_tt_lane_coordinator(vllm_config: "VllmConfig") -> bool:
    return (
        vllm_config.parallel_config.data_parallel_size == 1
        and get_tt_data_parallel_size(vllm_config) > 1
    )


def resolve_tt_scheduler_cls(
    requested: "str | type | None",
    worker_cls: "str | type",
    is_lane_mode: bool,
) -> "str | type":
    """Pair the scheduler with the TT worker that runs it.

    A TT worker names the scheduler it needs in ``tt_scheduler_cls``. A
    requested scheduler that derives from that class is kept. A requested
    scheduler that the worker's class derives from is replaced by it: vLLM's
    default scheduler arrives this way, and so do the stage schedulers that
    vLLM-Omni writes into every stage's engine args. The parent and the
    worker's re-apply see the same pair, so both resolve the same class.

    Lane mode checks the declaration, not the worker class: a TTWorker
    subclass that inherits ``TTScheduler`` runs under ``TTLaneCoordinator``.

    Raises:
        ValueError: the requested scheduler and the worker's TT scheduler are
            unrelated, the worker declares no TT scheduler, or lane mode is
            asked to run a scheduler other than the defaults, or a worker that
            declares a TT scheduler other than ``TTScheduler``.
    """
    if requested is None and worker_cls == TT_WORKER_CLS:
        return TT_LANE_SCHEDULER_CLS if is_lane_mode else TT_SCHEDULER_CLS

    from vllm.utils.import_utils import resolve_obj_by_qualname

    def as_cls(obj: "str | type") -> type:
        return resolve_obj_by_qualname(obj) if isinstance(obj, str) else obj

    # TTWorker's own declaration, read without importing the worker module
    # into the API-server process.
    if worker_cls == TT_WORKER_CLS:
        tt_scheduler_cls: str | type = TT_SCHEDULER_CLS
    else:
        tt_scheduler_cls = getattr(as_cls(worker_cls), "tt_scheduler_cls", None)
        if tt_scheduler_cls is None:
            raise ValueError(
                f"TT worker {worker_cls!r} declares no tt_scheduler_cls, so no "
                f"scheduler can be paired with it (requested: {requested!r})."
            )
    tt_scheduler = as_cls(tt_scheduler_cls)
    requested_cls = None if requested is None else as_cls(requested)

    if is_lane_mode:
        if tt_scheduler is as_cls(TT_SCHEDULER_CLS) and (
            requested_cls is None
            or requested_cls is as_cls(TT_LANE_SCHEDULER_CLS)
            or issubclass(tt_scheduler, requested_cls)
        ):
            return TT_LANE_SCHEDULER_CLS
        raise ValueError(
            "TT lane mode runs TTLaneCoordinator, which needs a worker that "
            f"declares {TT_SCHEDULER_CLS!r}; got scheduler {requested!r} with "
            f"worker {worker_cls!r} declaring {tt_scheduler_cls!r}."
        )

    if requested_cls is None:
        return tt_scheduler_cls
    if issubclass(requested_cls, tt_scheduler):
        return requested
    if issubclass(tt_scheduler, requested_cls):
        return tt_scheduler_cls
    raise ValueError(
        f"Scheduler {requested!r} cannot run on TT worker {worker_cls!r}: the "
        f"worker needs a subclass of {tt_scheduler_cls!r}, and that class does "
        "not derive from the requested scheduler."
    )


def validate_tt_scheduler_config(vllm_config: "VllmConfig") -> None:
    """Let the paired scheduler refuse a resolved TT config it cannot run.

    A scheduler class may define a ``validate_tt_config(vllm_config)`` classmethod.
    It runs here, after pairing and capability resolution, so a refusal comes
    before any device opens; vLLM builds the scheduler only after the model loads.
    TT's own schedulers define none and are not imported here.
    """
    scheduler_cls = vllm_config.scheduler_config.scheduler_cls
    if scheduler_cls in (TT_SCHEDULER_CLS, TT_LANE_SCHEDULER_CLS):
        return
    if isinstance(scheduler_cls, str):
        from vllm.utils.import_utils import resolve_obj_by_qualname

        scheduler_cls = resolve_obj_by_qualname(scheduler_cls)
    validate = getattr(scheduler_cls, "validate_tt_config", None)
    if validate is not None:
        validate(vllm_config)


# Decode-interleave policy. TT executes a step as all-prefill or all-decode, so
# a run of prefill steps stalls every running decode for its whole duration.
# These bound that run. Read by the scheduler and by the lane coordinator.
_DECODE_INTERLEAVE_ENABLED_KEY = "decode_interleave_enabled"
_DECODE_INTERLEAVE_PREFILL_STEPS_KEY = "decode_interleave_prefill_steps"
_DECODE_INTERLEAVE_DECODE_STEPS_KEY = "decode_interleave_decode_steps"

_DECODE_INTERLEAVE_ENABLED_DEFAULT = True
_DECODE_INTERLEAVE_PREFILL_STEPS_DEFAULT = 2
_DECODE_INTERLEAVE_DECODE_STEPS_DEFAULT = 1


def _read_tt_bool(tt_config: dict[str, Any], key: str, default: bool) -> bool:
    value = tt_config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(
            f"additional_config['tt']['{key}'] must be a boolean, got {value!r}"
        )
    return value


def _read_tt_positive_int(tt_config: dict[str, Any], key: str, default: int) -> int:
    value = tt_config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"additional_config['tt']['{key}'] must be an integer >= 1, got {value!r}"
        )
    return value


def get_tt_prefill_row_aware(vllm_config: "VllmConfig") -> bool:
    """Admit a waiting prompt into prefill only while the model reports a mesh row for it (``prefill_rows``). Default off; ``TT_PREFILL_ROW_AWARE=1`` or
    ``additional_config['tt']['prefill_row_aware']`` turns it on (an explicit config value wins over the environment)."""
    import os

    tt_config = get_tt_config(vllm_config)
    if "prefill_row_aware" in tt_config:
        return _read_tt_bool(tt_config, "prefill_row_aware", False)
    return os.environ.get("TT_PREFILL_ROW_AWARE", "0") == "1"


_PREFILL_CHUNK_ALIGNMENT_KEY = "prefill_chunk_alignment"
# TT chunked prefill walks a prompt in SDPA chunks of 128 query rows; a chunk
# that starts off that grid is realigned down by the model and the whole
# chunk is then padded up to the next power of two (4096 + delta -> 8192).
_PREFILL_CHUNK_ALIGNMENT_DEFAULT = 128


def get_tt_prefill_chunk_alignment(vllm_config: "VllmConfig") -> int:
    """Token alignment every partial prefill chunk must end on (0 disables).

    A request admitted on leftover budget would otherwise start every later
    chunk on an odd offset; aligning chunk ends keeps the model's chunk walk on
    its native grid for every model served through this plugin.
    """
    tt_config = get_tt_config(vllm_config)
    value = tt_config.get(
        _PREFILL_CHUNK_ALIGNMENT_KEY, _PREFILL_CHUNK_ALIGNMENT_DEFAULT
    )
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"additional_config['tt']['{_PREFILL_CHUNK_ALIGNMENT_KEY}'] must be an "
            f"integer >= 0 (0 disables), got {value!r}"
        )
    return value


_MAX_PARTIAL_PREFILLS_KEY = "_tt_max_partial_prefills"


def get_tt_max_partial_prefills(vllm_config: "VllmConfig") -> int:
    """Most prompts the model can hold part-way through their prefill (0 = no cap)."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return int(additional.get(_MAX_PARTIAL_PREFILLS_KEY, 0))


def store_tt_prefill_chunking(
    vllm_config: "VllmConfig", alignment: int, max_partial_prefills: int
) -> None:
    """Record the model's prefill-piece alignment and partial-prefill cap.

    Platform-to-scheduler handoff from the model capabilities
    ``prefill_chunk_alignment`` and ``max_partial_prefills`` (integers >= 0,
    0 = not declared / unlimited). A declared alignment becomes the default of
    ``additional_config['tt']['prefill_chunk_alignment']`` (the operator's own
    value wins); the cap is stored under an internal key.
    """
    for name, value in (
        ("prefill_chunk_alignment", alignment),
        ("max_partial_prefills", max_partial_prefills),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"model_capabilities['{name}'] must be an integer >= 0, got {value!r}"
            )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_MAX_PARTIAL_PREFILLS_KEY] = int(max_partial_prefills)
    if alignment:
        tt = additional.get("tt")
        if not isinstance(tt, dict):
            tt = {}
            additional["tt"] = tt
        tt.setdefault(_PREFILL_CHUNK_ALIGNMENT_KEY, int(alignment))


_PREFILL_LOOKAHEAD_KEY = "_tt_prefill_lookahead"


def get_tt_prefill_lookahead(vllm_config: "VllmConfig") -> bool:
    """True when the model declared ``prefill_lookahead`` (model capability): a prefill step then passes the tokens of every request up to the end of its WHOLE sequence, not only up to the end of
    the piece scheduled in this step (``prompt_lens`` still marks the end of the piece). The model uses the tokens after the piece to prepare the next piece of the request while the device works,
    and knows that a piece is the last one when its end equals the sequence length. ``TT_PREFILL_LOOKAHEAD=0|1`` (environment of the server) wins."""
    import os

    env = os.environ.get("TT_PREFILL_LOOKAHEAD")
    if env is not None and env.strip() != "":
        return env.strip() not in ("0", "false", "False")
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_PREFILL_LOOKAHEAD_KEY, False))


def store_tt_prefill_lookahead(vllm_config: "VllmConfig", enabled: bool) -> None:
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_LOOKAHEAD_KEY] = bool(enabled)


_PREFILL_STEP_TOKENS_KEY = "_tt_prefill_step_tokens"
_PREFILL_STEP_REQUESTS_KEY = "_tt_prefill_step_requests"
_PREFILL_REQUEST_IDS_KEY = "_tt_prefill_request_ids"
PREFILL_STEP_PICKS = ("rr", "fifo", "srpt")  # (srpt: vllm_tt_plugin.prefill_policy)


def get_tt_prefill_step_unit(vllm_config: "VllmConfig") -> tuple[int, int, str]:
    """``(tokens, requests, pick)`` of the prefill step unit (``tokens`` 0 = off, the default).

    A model whose prefill runs in fixed units (model capability ``prefill_step_tokens``: DeepSeek-V4.1's P-only prefill, one P chunk) gets one unit per prefill step: the step's token
    budget is capped at ``tokens`` and at most ``requests`` (capability ``prefill_step_requests``, default 1) requests are scheduled in it. The decode interleave then counts units, so the
    2 prefill : 1 decode cadence bounds a decode stall to two units. ``pick`` chooses which pending prefill gets the step when several wait: ``rr`` (default) the one served least
    recently (a new request counts from the step it was first seen), ``fifo`` the in-progress prompts first. ``TT_PREFILL_STEP_TOKENS`` / ``TT_PREFILL_STEP_REQUESTS`` /
    ``TT_PREFILL_STEP_PICK`` (environment of the server) win over the capabilities. See ``TTScheduler._pick_step_unit``."""
    import os

    additional = getattr(vllm_config, "additional_config", None) or {}
    tokens = int(additional.get(_PREFILL_STEP_TOKENS_KEY, 0) or 0)
    requests = int(additional.get(_PREFILL_STEP_REQUESTS_KEY, 1) or 1)
    env = os.environ.get("TT_PREFILL_STEP_TOKENS")
    if env is not None and env.strip() != "":
        tokens = int(env)
    env = os.environ.get("TT_PREFILL_STEP_REQUESTS")
    if env is not None and env.strip() != "":
        requests = int(env)
    pick = os.environ.get("TT_PREFILL_STEP_PICK", "rr").strip() or "rr"
    if tokens < 0 or requests < 1 or pick not in PREFILL_STEP_PICKS:
        raise ValueError(
            f"prefill step unit: tokens {tokens} must be >= 0, requests {requests} >= 1, pick {pick!r} one of {PREFILL_STEP_PICKS}"
        )
    return tokens, requests, pick


_PREFILL_STEP_QUANTUM_KEY = "_tt_prefill_step_quantum"


def get_tt_prefill_step_quantum(vllm_config: "VllmConfig") -> int:
    """Units a partial prefill keeps the step for before the ``rr`` pick may hand it to another request (capability ``prefill_step_quantum``, default 1 = plain
    ``rr``). DeepSeek-V4.1's P-only prefill holds ONE request's state on P: every change of request between prefill steps is a switch (carry out, views
    rebuilt at the switch back), so the pick switches at most every ``quantum`` units (pone decision D1: q = 16). ``TT_PREFILL_STEP_QUANTUM`` overrides."""
    import os

    additional = getattr(vllm_config, "additional_config", None) or {}
    q = int(additional.get(_PREFILL_STEP_QUANTUM_KEY, 1) or 1)
    env = os.environ.get("TT_PREFILL_RR_QUANTUM") or os.environ.get("TT_PREFILL_STEP_QUANTUM")  # (TT_PREFILL_RR_QUANTUM: the prefill_policy alias)
    if env is not None and env.strip() != "":
        q = int(env)
    if q < 1:
        raise ValueError(f"prefill step quantum {q} must be >= 1")
    return q


def store_tt_prefill_step_quantum(vllm_config: "VllmConfig", quantum) -> None:
    if isinstance(quantum, bool) or not isinstance(quantum, int) or quantum < 1:
        raise ValueError(f"model_capabilities['prefill_step_quantum'] must be an integer >= 1, got {quantum!r}")
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_STEP_QUANTUM_KEY] = int(quantum)


def store_tt_prefill_step_unit(vllm_config: "VllmConfig", tokens: int, requests: int) -> None:
    for name, value, low in (("prefill_step_tokens", tokens, 0), ("prefill_step_requests", requests, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"model_capabilities['{name}'] must be an integer >= {low}, got {value!r}")
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_STEP_TOKENS_KEY] = int(tokens)
    additional[_PREFILL_STEP_REQUESTS_KEY] = int(requests)


_PREFILL_ZONE_CUT_KEY = "_tt_prefill_zone_cut"


def get_tt_prefill_zone_cut(vllm_config: "VllmConfig") -> tuple[int, int, int] | None:
    """``(rows, unit, grid)`` of the model's zone cut (capability ``prefill_zone_cut``), or None (off, the default).

    DeepSeek-V4.1's P-only prefill runs the last ``rows`` tokens of a sequence (its tail zone) through more layers than the rest. That zone
    costs one model unit instead of two when the piece before it ends at ``cut = floor(max(0, total - rows) / grid) * grid``. With the
    capability, a partial prefill piece that starts before the cut and would end after it ends at the cut, whenever the rest of the sequence
    does not fit one ``unit`` and ``[cut, total)`` does (``scheduler.zone_cut_piece_end``). The number of pieces is unchanged.
    ``TT_PREFILL_ZONE_CUT=0`` (environment of the server) turns it off."""
    import os

    if os.environ.get("TT_PREFILL_ZONE_CUT", "").strip() == "0":
        return None
    additional = getattr(vllm_config, "additional_config", None) or {}
    got = additional.get(_PREFILL_ZONE_CUT_KEY)
    return None if not got else tuple(int(x) for x in got)


def store_tt_prefill_zone_cut(vllm_config: "VllmConfig", cut) -> None:
    """``cut``: the capability's value, ``{"rows": R, "unit": U, "grid": G}`` (positive integers) with an optional ``"align": 0 | 1``
    (``get_tt_prefill_zone_align``), or None / {} (off)."""
    value, align = None, False
    if cut:
        if not isinstance(cut, dict) or set(cut) - {"align"} != {"rows", "unit", "grid"}:
            raise ValueError(f"model_capabilities['prefill_zone_cut'] must be a dict with keys rows, unit, grid (and optional align); got {cut!r}")
        for name in ("rows", "unit", "grid"):
            v = cut[name]
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"model_capabilities['prefill_zone_cut']['{name}'] must be a positive integer, got {v!r}")
        value = (int(cut["rows"]), int(cut["unit"]), int(cut["grid"]))
        a = cut.get("align", 0)
        if isinstance(a, bool) or a not in (0, 1):
            raise ValueError(f"model_capabilities['prefill_zone_cut']['align'] must be 0 or 1, got {a!r}")
        align = a == 1
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_ZONE_CUT_KEY] = value
    additional[_PREFILL_ZONE_ALIGN_KEY] = align


_PREFILL_ZONE_ALIGN_KEY = "_tt_prefill_zone_align"


def get_tt_prefill_zone_align(vllm_config: "VllmConfig") -> bool:
    """True when the model's zone cut carries ``"align": 1``: a piece that starts off the ``unit`` grid (a prefix hit at h, h mod unit != 0)
    and needs no zone cut ends at the next unit boundary when the model then replays more units than the pieces this adds
    (``scheduler.unit_align_end``; DeepSeek-V4.1 P replays unit-aligned chunks only). ``TT_PREFILL_ZONE_ALIGN=0`` turns it off."""
    import os

    if os.environ.get("TT_PREFILL_ZONE_ALIGN", "").strip() == "0":
        return False
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_PREFILL_ZONE_ALIGN_KEY, False))


def get_tt_prefill_request_ids(vllm_config: "VllmConfig") -> bool:
    """True when the model declared ``prefill_request_ids``: every prefill call carries ``request_ids`` (one per row), not only under ``prefix_cache_hit_policy = "model"``."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_PREFILL_REQUEST_IDS_KEY, False))


def store_tt_prefill_request_ids(vllm_config: "VllmConfig", enabled: bool) -> None:
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_REQUEST_IDS_KEY] = bool(enabled)


_PREFIX_HIT_POLICY_KEY = "_tt_prefix_hit_policy"


def get_tt_prefix_hit_policy(vllm_config: "VllmConfig") -> str:
    """Grid of prefix-cache hit lengths the model can honor ("" = any: no rounding). ``pow2``: multiples of the prefill alignment whose count is a power of two; ``all``: multiples of the
    alignment; an integer N: at most N alignments; ``model``: the model owns the prefix cache and the scheduler asks it (``prefix_hooks``). See ``round_tt_prefix_hit``."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return str(additional.get(_PREFIX_HIT_POLICY_KEY, ""))


def store_tt_prefix_hit_policy(vllm_config: "VllmConfig", policy: str) -> None:
    if not isinstance(policy, str) or not (policy in ("", "pow2", "all", "model") or policy.isdigit()):
        raise ValueError(f"model_capabilities['prefix_cache_hit_policy'] must be '', 'pow2', 'all', 'model' or an integer string, got {policy!r}")
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFIX_HIT_POLICY_KEY] = policy


def round_tt_prefix_hit(hit_tokens: int, num_tokens: int, alignment: int, policy: str, margin: int = 128) -> int:
    """Round a vLLM prefix-cache hit DOWN to what a model with host prefix snapshots can resume from: a multiple of ``alignment`` on the policy's grid, at least ``margin`` tokens
    before the prompt end (the model replays the last ``margin`` positions). 0 = no usable hit (the request starts from 0)."""
    if not policy or alignment <= 0 or policy == "model":  # (model: the hook answers, see prefix_hooks.plan_model_hit)
        return hit_tokens
    k = min(hit_tokens, max(num_tokens - margin, 0)) // alignment
    if policy == "pow2":
        k = 1 << (k.bit_length() - 1) if k > 0 else 0
    elif policy.isdigit():
        k = min(k, int(policy))
    return k * alignment


def get_tt_decode_interleave_config(
    vllm_config: "VllmConfig",
) -> tuple[bool, int, int]:
    """Return ``(enabled, prefill_steps, decode_steps)`` for decode interleave.

    ``prefill_steps`` is the number of consecutive prefill steps allowed before
    a decode-only step is inserted; ``decode_steps`` is how many decode-only
    steps that insertion runs before prefill is required again. Both are step
    counts rather than token counts because the interleave granularity on TT is
    a whole step: the device cannot mix prefill and decode rows in one batch.
    """
    tt_config = get_tt_config(vllm_config)
    return (
        _read_tt_bool(
            tt_config,
            _DECODE_INTERLEAVE_ENABLED_KEY,
            _DECODE_INTERLEAVE_ENABLED_DEFAULT,
        ),
        _read_tt_positive_int(
            tt_config,
            _DECODE_INTERLEAVE_PREFILL_STEPS_KEY,
            _DECODE_INTERLEAVE_PREFILL_STEPS_DEFAULT,
        ),
        _read_tt_positive_int(
            tt_config,
            _DECODE_INTERLEAVE_DECODE_STEPS_KEY,
            _DECODE_INTERLEAVE_DECODE_STEPS_DEFAULT,
        ),
    )
