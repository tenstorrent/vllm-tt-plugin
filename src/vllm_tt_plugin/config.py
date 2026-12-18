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

NIXL_CONNECTORS = ("NixlConnector", "NixlPushConnector")
"""``kv_connector`` names of vLLM's NIXL connectors that run on TT.

``NixlConnector`` pulls: the decode server reads the prefill server's cards.
``NixlPushConnector`` pushes: the prefill server writes the decode server's.
"""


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
# VllmConfig.compile_factors hashes the whole dictionary via json.dumps.
# Written by store_tt_lane_count, store_tt_output_tokens_per_step and
# store_tt_spec_plan; read by get_tt_data_parallel_size,
# get_tt_output_tokens_per_step and get_tt_spec_plan.
_RESOLVED_LANE_COUNT_KEY = "_tt_resolved_lane_count"
_OUTPUT_TOKENS_PER_STEP_KEY = "_tt_output_tokens_per_step"
_SUPPORTS_DEVICE_GRAMMAR_KEY = "_tt_supports_device_grammar"
_SPEC_PLAN_KEY = "_tt_spec_plan"
_SUPPORTS_STAGE_INPUTS_KEY = "_tt_supports_stage_inputs"
_SUPPORTS_STAGE_OUTPUTS_KEY = "_tt_supports_stage_outputs"
_SUPPORTS_MULTIMODAL_PREFILL_RESUME_KEY = "_tt_supports_multimodal_prefill_resume"
# Platform-derived from the model's ``supports_prefill_over_pending_spec``,
# for ``TTScheduler``, which has no model to ask.
_PREFILL_OVER_PENDING_SPEC_KEY = "_tt_prefill_over_pending_spec"
# Platform-derived from the model's ``supports_spec_device_mask``, for
# ``TTPlatform.validate_request``, which has no model to ask.
_SPEC_DEVICE_MASK_KEY = "_tt_spec_device_mask"
_SUPPORTS_PREFILL_NEXT_TOKEN_IDS_KEY = "_tt_supports_prefill_next_token_ids"
_MODEL_PREFILL_CHUNK_ALIGNMENT_KEY = "_tt_model_prefill_chunk_alignment"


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


def get_tt_prefill_over_pending_spec(vllm_config: "VllmConfig") -> bool:
    """Return the model's validated ``supports_prefill_over_pending_spec``."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return additional.get(_PREFILL_OVER_PENDING_SPEC_KEY, False) is True


def store_tt_prefill_over_pending_spec(
    vllm_config: "VllmConfig", supported: bool
) -> None:
    """Store the model's validated ``supports_prefill_over_pending_spec``."""
    if not isinstance(supported, bool):
        raise ValueError(
            "resolved TT supports_prefill_over_pending_spec must be a boolean, "
            f"got {supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_PREFILL_OVER_PENDING_SPEC_KEY] = supported


def get_tt_spec_device_mask(vllm_config: "VllmConfig") -> bool:
    """Return the model's validated ``supports_spec_device_mask``."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return additional.get(_SPEC_DEVICE_MASK_KEY, False) is True


def store_tt_spec_device_mask(vllm_config: "VllmConfig", supported: bool) -> None:
    """Store the model's validated ``supports_spec_device_mask``."""
    if not isinstance(supported, bool):
        raise ValueError(
            "resolved TT supports_spec_device_mask must be a boolean, "
            f"got {supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SPEC_DEVICE_MASK_KEY] = supported


def get_tt_supports_multimodal_prefill_resume(vllm_config: "VllmConfig") -> bool:
    """Return the model's validated ``supports_multimodal_prefill_resume``, or
    ``True``, the capability's default, when the platform stored none."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_MULTIMODAL_PREFILL_RESUME_KEY, True))


def validate_and_store_tt_supports_multimodal_prefill_resume(
    vllm_config: "VllmConfig", model_capabilities: dict | None, model_class: type
) -> None:
    """Validate ``supports_multimodal_prefill_resume`` and store it, for
    ``TTScheduler`` and the frontend's request validation, which have no model
    class to ask.

    Raises:
        ValueError: the declaration is not a boolean.
    """
    supported = (model_capabilities or {}).get(
        "supports_multimodal_prefill_resume", True
    )
    if not isinstance(supported, bool):
        raise ValueError(
            f"Model {model_class.__module__}.{model_class.__name__} must declare "
            "model_capabilities['supports_multimodal_prefill_resume'] as a "
            f"boolean, got {supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_MULTIMODAL_PREFILL_RESUME_KEY] = supported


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


def get_tt_supports_prefill_next_token_ids(vllm_config: "VllmConfig") -> bool:
    """Return whether prefill passes each row's next prompt token to the model."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_PREFILL_NEXT_TOKEN_IDS_KEY, False))


def validate_and_store_tt_supports_prefill_next_token_ids(
    vllm_config: "VllmConfig",
    model_capabilities: dict | None,
    model_class: type,
) -> None:
    """Validate ``prefill_next_token_ids`` and store it on the vLLM config.

    Raises
    ------
    ValueError
        If the declaration is not a boolean.
    """
    supported = (model_capabilities or {}).get("prefill_next_token_ids", False)
    if not isinstance(supported, bool):
        raise ValueError(
            f"Model {model_class.__module__}.{model_class.__name__} must declare "
            "model_capabilities['prefill_next_token_ids'] as a boolean, got "
            f"{supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_PREFILL_NEXT_TOKEN_IDS_KEY] = supported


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

    The scheduler checks the remaining condition once it knows the KV pool: a
    stage model's request cannot be preempted and resumed, so the pool must hold
    every sequence at its peak.

    Raises:
        ValueError: the declaration is not a boolean, or it is declared with lane
            mode, block output, speculative decoding or async decode (whose
            overlapped steps build from host positions one step behind).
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
        if conflicts:
            raise ValueError(
                f"Model {name} declares model_capabilities['supports_stage_outputs']"
                "=True, which needs one-token front-packed decode steps; got "
                + ", ".join(conflicts)
            )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_STAGE_OUTPUTS_KEY] = supported


def validate_tt_prefix_hit_confirmation(
    vllm_config: "VllmConfig",
    model_capabilities: dict | None,
    model_class: type,
) -> None:
    """Validate ``confirms_prefix_cache_hits``.

    ``TTWorker.load_model`` publishes the loaded model's
    ``confirm_prefix_cache_hit`` for the scheduler of its process, which trims
    vLLM's prefix-cache hit to the answer.

    Raises
    ------
    ValueError
        If the declaration is not a boolean, or it comes without
        ``supports_prefix_caching`` or without the method, or the executor
        runs the worker outside the scheduler's process (anything but the
        uniproc executor), where the published method would never reach the
        scheduler, or the launch runs single-process lane-DP, whose lanes
        would share one lane-blind confirmer, or a KV connector is configured
        (``--kv-transfer-config``), whose external tokens would extend the hit
        past the confirmed one.
    """
    capabilities = model_capabilities or {}
    name = f"{model_class.__module__}.{model_class.__name__}"
    confirms = capabilities.get("confirms_prefix_cache_hits", False)
    if not isinstance(confirms, bool):
        raise ValueError(
            f"Model {name} must declare "
            "model_capabilities['confirms_prefix_cache_hits'] as a boolean, got "
            f"{confirms!r}"
        )
    if not confirms:
        return
    if not capabilities.get("supports_prefix_caching", False):
        raise ValueError(
            f"Model {name} declares model_capabilities['confirms_prefix_cache_hits']"
            "=True without supports_prefix_caching=True"
        )
    if not callable(getattr(model_class, "confirm_prefix_cache_hit", None)):
        raise ValueError(
            f"Model {name} declares model_capabilities['confirms_prefix_cache_hits']"
            "=True without a confirm_prefix_cache_hit(token_ids, mm_items, "
            "num_computed_tokens) method"
        )
    backend = vllm_config.parallel_config.distributed_executor_backend
    if backend not in (None, "uni"):
        raise ValueError(
            f"Model {name} confirms prefix-cache hits from the worker that loaded "
            "it, which must share the scheduler's process (the uniproc executor); "
            f"got distributed_executor_backend={backend!r}"
        )
    if vllm_config.kv_transfer_config is not None:
        raise ValueError(
            f"Model {name} confirms prefix-cache hits, and a KV connector "
            "(--kv-transfer-config) adds its external tokens on top of the "
            "confirmed local hit, so the request would start past what the "
            "model confirmed. Serve this model without a KV connector."
        )
    if uses_tt_lane_coordinator(vllm_config):
        raise ValueError(
            f"Model {name} confirms prefix-cache hits through one confirmer per "
            "process, and single-process lane-DP runs "
            f"{get_tt_data_parallel_size(vllm_config)} TT lanes, each a "
            "scheduler over its own KV cache: every lane would ask the same "
            "confirmer, which cannot tell one lane's requests from another's. "
            "Serve this model without TT lanes (data_parallel_size=1)."
        )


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
    ``additional_config`` is JSON-encodable and ``VllmConfig.compile_factors``
    hashes the whole dictionary via ``json.dumps``.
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


def validate_tt_kv_transfer_config(
    vllm_config: "VllmConfig", *, supports_prefix_caching: bool
) -> None:
    """Check that the launch can run ``--kv-transfer-config``.

    Parameters
    ----------
    vllm_config
        The launch configuration; nothing is checked without a
        ``kv_transfer_config``.
    supports_prefix_caching
        The model's ``model_capabilities['supports_prefix_caching']``. A
        request that loads KV from a connector resumes its prefill after that
        KV, as after a prefix-cache hit, so the model must support that resume.

    Raises
    ------
    ValueError
        With data parallelism (standard DP, or lanes, which run with
        ``data_parallel_size == 1``), for a model without prefix caching,
        for a NIXL connector with a ``kv_buffer_device`` other than ``"tt"``,
        or when ``kv_connector_extra_config["tt_kv_parts"]`` is present and not
        a positive integer.
    """
    if vllm_config.kv_transfer_config is None:
        return
    data_parallel_size = vllm_config.parallel_config.data_parallel_size
    lanes = get_tt_data_parallel_size(vllm_config)
    if data_parallel_size != 1 or lanes != 1:
        raise ValueError(
            "--kv-transfer-config is supported only without data parallelism on "
            f"TT; got data_parallel_size={data_parallel_size}, TT lanes={lanes}."
        )
    if not supports_prefix_caching:
        raise ValueError(
            "--kv-transfer-config needs a model that declares "
            "model_capabilities['supports_prefix_caching']=True: a request that "
            "loads KV from a connector resumes its prefill after that KV, as "
            "after a prefix-cache hit."
        )
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        kv_transfer_config.kv_connector in NIXL_CONNECTORS
        and kv_transfer_config.kv_buffer_device != "tt"
    ):
        raise ValueError(
            f"{kv_transfer_config.kv_connector} on TT transfers the KV in card "
            'DRAM directly and needs "kv_buffer_device": "tt" in '
            "--kv-transfer-config; got "
            f"kv_buffer_device={kv_transfer_config.kv_buffer_device!r}."
        )
    parts = (kv_transfer_config.kv_connector_extra_config or {}).get("tt_kv_parts")
    if parts is not None and (
        isinstance(parts, bool) or not isinstance(parts, int) or parts < 1
    ):
        raise ValueError(
            '"tt_kv_parts" in kv_connector_extra_config must be a positive '
            f"integer, the other server's chip count; got {parts!r}."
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


_LANE_PREFIX_CACHE_ROUTING_KEY = "lane_prefix_cache_routing"
_LANE_PREFIX_CACHE_ROUTING_DEFAULT = True


def get_tt_lane_prefix_cache_routing(vllm_config: "VllmConfig") -> bool:
    """Whether lane mode routes a request to the lane holding its cached prefix.

    Lanes keep separate prefix caches, so a prompt only hits the cache if it
    lands on the lane that computed its prefix; ``False`` keeps plain
    least-loaded routing (see ``TTLaneCoordinator._pick_lane``).
    """
    return _read_tt_bool(
        get_tt_config(vllm_config),
        _LANE_PREFIX_CACHE_ROUTING_KEY,
        _LANE_PREFIX_CACHE_ROUTING_DEFAULT,
    )


_DP_PREFIX_CACHE_ROUTING_KEY = "dp_prefix_cache_routing"
_DP_PREFIX_CACHE_ROUTING_DEFAULT = True


def get_tt_dp_prefix_cache_routing(vllm_config: "VllmConfig") -> bool:
    """Whether standard DP routes a request to the engine holding its prefix.

    The lane rule applied to vLLM's DP load balancer: each engine keeps its
    own prefix cache, so a prompt only hits the cache on the engine that was
    sent its prefix; ``False`` leaves every request to vLLM's least-loaded
    routing (see ``vllm_tt_plugin.prefix_routing.route_dp_request``).
    """
    return _read_tt_bool(
        get_tt_config(vllm_config),
        _DP_PREFIX_CACHE_ROUTING_KEY,
        _DP_PREFIX_CACHE_ROUTING_DEFAULT,
    )


_PREFILL_CHUNK_ALIGNMENT_KEY = "prefill_chunk_alignment"
# TT chunked prefill walks a prompt in SDPA chunks of 128 query rows; a chunk
# that starts off that grid is realigned down by the model and the whole
# chunk is then padded up to the next power of two (4096 + delta -> 8192).
_PREFILL_CHUNK_ALIGNMENT_DEFAULT = 128
# Platform-derived from the model's ``supports_prefill_resume_inside_kv_block``,
# for ``TTScheduler``, which has no model class to ask; see the internal keys
# at the top of this module.
_SUPPORTS_PREFILL_RESUME_INSIDE_KV_BLOCK_KEY = (
    "_tt_supports_prefill_resume_inside_kv_block"
)


def get_tt_supports_prefill_resume_inside_kv_block(vllm_config: "VllmConfig") -> bool:
    """Return the model's validated ``supports_prefill_resume_inside_kv_block``,
    or ``True``, the capability's default, when the platform stored none."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return bool(additional.get(_SUPPORTS_PREFILL_RESUME_INSIDE_KV_BLOCK_KEY, True))


def validate_and_store_tt_supports_prefill_resume_inside_kv_block(
    vllm_config: "VllmConfig", model_capabilities: dict | None, model_class: type
) -> None:
    """Validate ``supports_prefill_resume_inside_kv_block`` and store it for
    ``get_tt_prefill_chunk_alignment``.

    Raises:
        ValueError: the declaration is not a boolean.
    """
    supported = (model_capabilities or {}).get(
        "supports_prefill_resume_inside_kv_block", True
    )
    if not isinstance(supported, bool):
        raise ValueError(
            f"Model {model_class.__module__}.{model_class.__name__} must declare "
            "model_capabilities['supports_prefill_resume_inside_kv_block'] as a "
            f"boolean, got {supported!r}"
        )
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_SUPPORTS_PREFILL_RESUME_INSIDE_KV_BLOCK_KEY] = supported


def store_tt_model_prefill_chunk_alignment(
    vllm_config: "VllmConfig", alignment: int
) -> None:
    """Record a model's required prefill grid outside the user ``tt`` namespace."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        additional = {}
        vllm_config.additional_config = additional
    additional[_MODEL_PREFILL_CHUNK_ALIGNMENT_KEY] = int(alignment)


def get_tt_model_prefill_chunk_alignment(vllm_config: "VllmConfig") -> int | None:
    """Return the model-declared prefill grid, or ``None`` if undeclared."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return None
    value = additional.get(_MODEL_PREFILL_CHUNK_ALIGNMENT_KEY)
    return None if value is None else int(value)


def get_tt_prefill_chunk_alignment(
    vllm_config: "VllmConfig", kv_block_size: int | None = None
) -> int:
    """Token alignment every partial prefill chunk must end on (0 disables).

    A request admitted on leftover budget would otherwise start every later
    chunk on an odd offset; aligning chunk ends keeps the model's chunk walk on
    its native grid for every model served through this plugin.

    The default and required divisor come from two model-side sources:

    - A model that declares ``supports_prefill_resume_inside_kv_block`` False
      resumes a prefill only at the start of an attention KV block, which can
      be larger than the default grid (Qwen3.8 uses 512 or 1024 tokens).
      ``kv_block_size`` is that size for a model with ``MambaSpec`` KV cache
      groups (``mamba_attention_block_size``), or ``None`` to use
      ``cache_config.block_size``.
    - A model class that defines ``get_prefill_chunk_alignment(vllm_config)``
      records its required grid via ``store_tt_model_prefill_chunk_alignment``
      (for example Hy4's 4,096-token prefill grid).

    When either applies, the alignment defaults to the required grid (or the
    LCM of both if both apply) and an operator value must be a positive
    multiple of it (skipping the model-grid check when chunked prefill is
    disabled so ``0`` still disables alignment there).
    """
    import math

    if get_tt_supports_prefill_resume_inside_kv_block(vllm_config):
        kv_block_size = None
    elif kv_block_size is None:
        kv_block_size = int(vllm_config.cache_config.block_size)

    model_grid = get_tt_model_prefill_chunk_alignment(vllm_config)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    chunked_enabled = (
        True
        if scheduler_config is None
        else bool(getattr(scheduler_config, "enable_chunked_prefill", True))
    )
    active_model_grid = model_grid if chunked_enabled else None

    if kv_block_size is not None and active_model_grid is not None:
        required_grid: int | None = math.lcm(kv_block_size, active_model_grid)
    elif kv_block_size is not None:
        required_grid = kv_block_size
    else:
        required_grid = active_model_grid

    default_grid = (
        required_grid
        if required_grid is not None
        else (model_grid or _PREFILL_CHUNK_ALIGNMENT_DEFAULT)
    )
    tt_config = get_tt_config(vllm_config)
    value = tt_config.get(_PREFILL_CHUNK_ALIGNMENT_KEY, default_grid)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"additional_config['tt']['{_PREFILL_CHUNK_ALIGNMENT_KEY}'] must be an "
            f"integer >= 0 (0 disables), got {value!r}"
        )
    if required_grid is not None and (value == 0 or value % required_grid):
        if kv_block_size is not None and (value == 0 or value % kv_block_size):
            raise ValueError(
                f"additional_config['tt']['{_PREFILL_CHUNK_ALIGNMENT_KEY}']={value} is "
                f"not a positive multiple of the KV block size {kv_block_size}. This "
                "model declares model_capabilities"
                "['supports_prefill_resume_inside_kv_block']=False and resumes a "
                "chunked prefill only at the start of a KV block; set a multiple of "
                f"{kv_block_size} or leave the key unset ({kv_block_size})."
            )
        raise ValueError(
            f"additional_config['tt']['{_PREFILL_CHUNK_ALIGNMENT_KEY}']={value} is "
            f"not a positive multiple of the model's required prefill grid "
            f"{required_grid}; set a multiple of {required_grid} or leave the key "
            f"unset ({required_grid})."
        )
    return value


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


# Long-prompt scheduling, read by TTScheduler. A TT prefill step stalls every
# running decode for its whole duration, so these bound how much prefill work
# one step carries. Both are off when absent.
_MAX_CONCURRENT_PARTIAL_PREFILLS_KEY = "max_concurrent_partial_prefills"
_PREFILL_CHUNK_CAP_TABLE_KEY = "prefill_chunk_cap_table"


def get_tt_max_concurrent_partial_prefills(vllm_config: "VllmConfig") -> int:
    """Return how many multi-chunk prefills one prefill step advances.

    A request is multi-chunk when its uncached remainder needs more than one
    prefill chunk; ``TTScheduler`` advances at most this many of them per
    prefill step, oldest first. 0, the default, sets no limit.

    Raises
    ------
    ValueError
        The value is not an integer of at least 0.
    """
    value = get_tt_config(vllm_config).get(_MAX_CONCURRENT_PARTIAL_PREFILLS_KEY, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"additional_config['tt']['{_MAX_CONCURRENT_PARTIAL_PREFILLS_KEY}'] "
            f"must be an integer >= 0 (0 sets no limit), got {value!r}"
        )
    return value


def get_tt_prefill_chunk_cap_table(
    vllm_config: "VllmConfig",
) -> tuple[tuple[int, int], ...]:
    """Return the prefill chunk caps by depth, sorted by start depth.

    The key holds ``[start_tokens, max_chunk_tokens]`` pairs. A text prefill
    chunk that starts at depth ``s`` holds at most the ``max_chunk_tokens`` of
    the pair with the largest ``start_tokens <= s``; a chunk that starts before
    every pair is not capped. Empty, the default, caps nothing. This reader
    checks the pairs only; ``TTScheduler`` checks each cap against the chunk
    alignment, which it alone knows for a model with ``MambaSpec`` groups.

    Returns
    -------
    tuple[tuple[int, int], ...]
        ``(start_tokens, max_chunk_tokens)`` pairs in increasing
        ``start_tokens`` order.

    Raises
    ------
    ValueError
        The value is not a list of integer pairs, a ``start_tokens`` is
        negative or repeated, or a ``max_chunk_tokens`` is below 1.
    """
    name = f"additional_config['tt']['{_PREFILL_CHUNK_CAP_TABLE_KEY}']"
    raw = get_tt_config(vllm_config).get(_PREFILL_CHUNK_CAP_TABLE_KEY, [])
    if not isinstance(raw, list | tuple):
        raise ValueError(
            f"{name} must be a list of [start_tokens, max_chunk_tokens] pairs, "
            f"got {raw!r}"
        )
    caps: dict[int, int] = {}
    for pair in raw:
        if (
            not isinstance(pair, list | tuple)
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
        ):
            raise ValueError(
                f"{name} entries must be [start_tokens, max_chunk_tokens] integer "
                f"pairs, got {pair!r}"
            )
        start, cap = pair
        if start < 0 or cap < 1:
            raise ValueError(
                f"{name} entry {list(pair)} needs start_tokens >= 0 and "
                "max_chunk_tokens >= 1"
            )
        if start in caps:
            raise ValueError(f"{name} has two entries for start_tokens={start}")
        caps[start] = cap
    return tuple(sorted(caps.items()))
