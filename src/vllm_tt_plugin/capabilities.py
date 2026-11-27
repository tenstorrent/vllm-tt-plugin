# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Capabilities a TT model class declares in ``model_capabilities``.

The plugin enables a feature for a model only when the model class declares it,
so a new model opts in by declaration rather than by an edit here. The full list
of capabilities is in ``docs/MODEL_CAPABILITIES.md``.

Chunked prefill, lane DP and top-K logprobs used to be keyed on model names.
Until every tt-metal class declares them, a class that leaves one of them out
falls back to the old name rule, with a deprecation warning whenever that rule
enables the feature. Remove the ``_LEGACY_*`` tables once tt-metal declares the
capabilities on Gemma4, GPT-OSS and the Galaxy generators.
"""

import os

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

SUPPORTS_CHUNKED_PREFILL = "supports_chunked_prefill"
SUPPORTS_TT_LANE_DP = "supports_tt_lane_dp"
SUPPORTS_TOPK_LOGPROBS = "supports_topk_logprobs"
SUPPORTS_MODEL_OWNED_ROPE_DELTAS = "supports_model_owned_rope_deltas"
ACCEPTS_PREFILL_OCCUPIED_SLOTS = "accepts_prefill_occupied_slots"
# After each ``prefill_forward`` the model's ``row_split_prefilled`` says
# whether that prefill ran one request on every lane row, overwriting every
# row's KV (see ``TTLaneCoordinator._forget_overwritten_rows``).
EXPOSES_ROW_SPLIT_DECISION = "exposes_row_split_decision"
# The model keeps each lane row's KV in a cache of its own rather than in the
# lane's paged pool, so a prefix-cache hit is real only on the row that holds
# those tokens (see ``TTLaneCoordinator._prefix_hit_limit``).
HAS_ROW_LOCAL_KV_CACHE = "has_row_local_kv_cache"

# HF ``model_type`` values whose tt-metal generator accepts a ``chunk_start_idx``
# prefill, i.e. the ones token-chunked prefill has been validated against.
_LEGACY_CHUNKED_PREFILL_MODEL_TYPES = {"gemma4", "gemma4_unified"}

# TT model versions backed by the single-execute Galaxy generator
# (models.demos.llama3_70b_galaxy.tt.generator:Generator). For these,
# --data_parallel_size folds into single-process TT lanes. Maps the selecting
# env var to the version value that routes through that generator.
_LEGACY_GALAXY_GENERATOR_VERSIONS = {
    "TT_LLAMA_TEXT_VER": "llama3_70b_galaxy",
    "TT_QWEN3_TEXT_VER": "qwen3_32b_galaxy",
}

# GPT-OSS is served by the tt_transformers generator, which drives data
# parallelism inside a single process -- either user-row sharding on multi-row
# meshes or one Generator over per-DP submeshes.
_LEGACY_LANE_DP_CLASS_NAMES = {"GptOssForCausalLM"}

# HF ``model_type`` values whose generator returns top-32 logprobs from device.
# https://github.com/tenstorrent/tt-metal/issues/40810
_LEGACY_TOPK_LOGPROBS_MODEL_TYPES = {"gpt_oss"}

# (class name, capability) pairs already warned about, so a config hook that
# runs several times per process warns once.
_warned_legacy: set[tuple[str, str]] = set()


def declared_capability(model_class, name: str) -> bool | None:
    """Return the model class's declared value for ``name``, or None if absent."""
    model_capabilities = getattr(model_class, "model_capabilities", None) or {}
    if name not in model_capabilities:
        return None
    return bool(model_capabilities[name])


def _resolve(model_class, name: str, legacy_value: bool, legacy_rule: str) -> bool:
    """Prefer the declared capability; otherwise apply the legacy name rule."""
    declared = declared_capability(model_class, name)
    if declared is not None:
        return declared

    class_name = getattr(model_class, "__name__", str(model_class))
    if legacy_value and (class_name, name) not in _warned_legacy:
        _warned_legacy.add((class_name, name))
        logger.warning(
            "TT model %s does not declare `model_capabilities[%r]`; enabling it "
            "from the legacy %s. This fallback will be removed: declare the "
            "capability on the model class.",
            class_name,
            name,
            legacy_rule,
        )
    return legacy_value


def _galaxy_generator_version() -> str | None:
    """Return the active Galaxy-generator model version, or None.

    Both ``llama3_70b_galaxy`` (Llama3 70B) and ``qwen3_32b_galaxy`` (Qwen3-32B)
    are served by ``models.demos.llama3_70b_galaxy.tt.generator:Generator``.
    """
    for env_var, version in _LEGACY_GALAXY_GENERATOR_VERSIONS.items():
        if os.getenv(env_var) == version:
            return version
    return None


def supports_chunked_prefill(model_class, model_type: str | None) -> bool:
    """Whether the model's prefill can resume from ``chunk_start_idx``."""
    return _resolve(
        model_class,
        SUPPORTS_CHUNKED_PREFILL,
        model_type in _LEGACY_CHUNKED_PREFILL_MODEL_TYPES,
        f"model_type allowlist (model_type={model_type!r})",
    )


def supports_tt_lane_dp(model_class) -> bool:
    """Whether ``--data_parallel_size`` folds into single-process TT lanes.

    True for models that drive data parallelism within one process on one
    shared device execute. Other models keep standard multi-process DP.
    """
    galaxy_version = _galaxy_generator_version()
    if galaxy_version is not None:
        legacy_value, legacy_rule = True, f"Galaxy generator env ({galaxy_version})"
    else:
        legacy_value = (
            getattr(model_class, "__name__", None) in _LEGACY_LANE_DP_CLASS_NAMES
        )
        legacy_rule = "GPT-OSS class-name check"
    return _resolve(model_class, SUPPORTS_TT_LANE_DP, legacy_value, legacy_rule)


def supports_topk_logprobs(model_class, model_type: str | None) -> bool:
    """Whether the model returns top-K logprobs from device."""
    return _resolve(
        model_class,
        SUPPORTS_TOPK_LOGPROBS,
        model_type in _LEGACY_TOPK_LOGPROBS_MODEL_TYPES,
        f"model_type check (model_type={model_type!r})",
    )


def needs_request_rope_deltas(model_class, uses_mrope: bool) -> bool:
    """Whether the plugin must track each request's M-RoPE position delta.

    An M-RoPE model needs it unless it declares that it applies the delta
    itself; its ``prefill_forward`` then returns logits only, and
    ``decode_forward`` gets no ``rope_deltas_all_users``. Lane DP cannot track
    the deltas yet, so this is how an M-RoPE model runs in lane DP. A text-only
    model qualifies trivially: its deltas are always 0.
    """
    return bool(uses_mrope) and not declared_capability(
        model_class, SUPPORTS_MODEL_OWNED_ROPE_DELTAS
    )


def accepts_prefill_occupied_slots(model_class) -> bool:
    """Whether ``prefill_forward`` takes ``occupied_slots``: the state slots that
    other live requests hold during a lane-DP prefill. A model can then use the
    whole device for a prefill while nothing else is in flight. Declared only:
    no legacy rule."""
    return bool(declared_capability(model_class, ACCEPTS_PREFILL_OCCUPIED_SLOTS))


def exposes_row_split_decision(model_class) -> bool:
    """Whether the model reports, after each ``prefill_forward``, if it took
    the row split (``row_split_prefilled``): one request prefilled on every
    lane row, which overwrites every row's KV. Declared only: no legacy rule."""
    return bool(declared_capability(model_class, EXPOSES_ROW_SPLIT_DECISION))
