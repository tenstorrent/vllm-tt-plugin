# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Config-time admission policy for speculative decoding.

Separate from ``spec_decode``, which is the value contract a tt-metal model
class imports to build a ``SpecPlan``. Policy lives here so that contract module
stays a leaf with no vLLM dependency: only this module reads
``model_capabilities`` keys, resolves a vLLM speculative method name, and
decides whether a launch may proceed.

Every refusal raises. Speculation is never disabled silently, because a server
that quietly serves without it reports speedups it did not achieve.

The model-side contract this admits against, which a tt-metal model class must
implement, is documented in ``docs/SPEC_DECODE_CONTRACT.md``.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, get_args

from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_LOGITS,
    DRAFTER_STATE_PAGED,
    HIDDEN_HANDOFF_ROUNDTRIP,
    HIDDEN_HANDOFFS,
    SPEC_REQUIREMENT_DEVICE_PROPOSE,
    SPEC_REQUIREMENT_HIDDEN_FEED,
    SPEC_REQUIREMENT_PAGED_DRAFTER_CACHE,
    SPEC_REQUIREMENTS,
    SpecPlan,
    SpecReject,
    normalize_declared_values,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm.sampling_params import SamplingParams

    from vllm_tt_plugin.model_runner import TTModelRunner

logger = init_tt_logger(__name__)

# The TT runner routes this custom speculative method to the loaded model's
# ``propose_draft_tokens`` instead of constructing an upstream proposer. The
# method is registered with vLLM's custom-speculator registry via
# ``register_tt_speculative_methods`` so ``SpeculativeConfig`` accepts it
# without requiring a separate draft checkpoint. The model value stays pinned
# to a fixed TT dispatch marker rather than an executable class path or weights
# location.
MODEL_OWNED_DRAFT_METHOD = "custom_class"
MODEL_OWNED_DRAFT_SENTINEL = "vllm_tt_plugin.model_owned_drafter"

# Cached SpeculatorConfig subclass registered for MODEL_OWNED_DRAFT_METHOD so
# repeated registration calls pass the identical class object.
_MODEL_OWNED_SPECULATOR_CONFIG: type | None = None


def register_tt_speculative_methods() -> None:
    """Register TT's custom speculative methods with vLLM's speculator registry.

    Idempotent across repeated calls in the same process. Called from the
    general plugin entry point (so every vLLM process sees the method before
    constructing ``SpeculativeConfig``) and from
    ``TTPlatform.pre_register_and_update`` (for launches where ``VLLM_PLUGINS``
    filters out the general entry point).
    """
    global _MODEL_OWNED_SPECULATOR_CONFIG
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        SpeculatorConfig,
        register_speculative_method,
    )

    if _MODEL_OWNED_SPECULATOR_CONFIG is None:

        class _TTModelOwnedSpeculatorConfig(SpeculatorConfig):
            """Speculator config for TT model-owned drafting (``custom_class``).

            ``TTModelRunner`` drives drafting through the target model's
            ``propose_draft_tokens`` hook and never instantiates
            ``speculator_class``; the sentinel satisfies vLLM's non-None
            custom-speculator check.
            """

            speculator_class = MODEL_OWNED_DRAFT_SENTINEL

        _MODEL_OWNED_SPECULATOR_CONFIG = _TTModelOwnedSpeculatorConfig

    register_speculative_method(
        MODEL_OWNED_DRAFT_METHOD, _MODEL_OWNED_SPECULATOR_CONFIG
    )


def resolve_speculative_method(
    speculative_config: "SpeculativeConfig | None",
) -> str | None:
    """Return the active speculative method name from a vLLM ``SpeculativeConfig``.

    For a registered custom speculative method, vLLM stores the method name in
    ``custom_method`` and sets ``method`` to the speculator's ``base_method``
    (``None`` for standalone custom methods). Built-in methods use ``method``.
    """
    if speculative_config is None:
        return None
    return speculative_config.custom_method or speculative_config.method


# Methods the runner can actually propose drafts for. The requirements table
# below says what a method needs *of the model*; this says what the plugin has
# implemented. Admitting a method with no proposer would start a server that
# takes the speculative flags, drafts nothing, and serves plain decoding while
# reporting a speedup it never achieved.
_PROPOSABLE_METHODS = ("ngram", MODEL_OWNED_DRAFT_METHOD)

_DEVICE_DRAFTER = (SPEC_REQUIREMENT_DEVICE_PROPOSE, SPEC_REQUIREMENT_HIDDEN_FEED)


def _build_method_requirements() -> dict[str, tuple[str, ...]]:
    """Map recognized vLLM method names to model capability requirements.

    Built once from vLLM's own literals rather than hand-copied, so an upstream
    rename drops a name out of this table instead of leaving the plugin mapping
    a name vLLM no longer knows. Execution also requires a proposer implemented
    by the runner and admitted through ``_PROPOSABLE_METHODS``.
    """
    # Imported lazily: vllm.config pulls in a module that resolves
    # current_platform at import time, which loads this plugin, so importing it
    # at module scope from a module on the plugin's own bootstrap path is a
    # cycle. The same reasoning is spelled out at platform.py's vllm.config
    # import.
    from vllm.config.speculative import EagleModelTypes

    table: dict[str, tuple[str, ...]] = {
        # Host drafters ask nothing of the model. The model still needs a
        # spec_plan, because the plugin needs its feasible (max_num_seqs, K)
        # points either way.
        "ngram": (),
        "suffix": (),
        # A separate draft model carries its own growing KV cache, which the
        # scheduler must own.
        "draft_model": (
            SPEC_REQUIREMENT_DEVICE_PROPOSE,
            SPEC_REQUIREMENT_PAGED_DRAFTER_CACHE,
        ),
        # The model's own drafter, proposing on device through
        # ``propose_draft_tokens``. It proposes, and that is all this method
        # can demand: what its drafter reads is the model's own business. An
        # MTP head reads the target hidden state and declares
        # ``hidden_feed`` for it, while a drafter continuing from the committed
        # block alone declares nothing extra, and requiring the declaration
        # here would have forced that model to claim a feed it never uses. The
        # named upstream methods below are different: each one is a drafter
        # architecture that reads the hidden state by construction.
        MODEL_OWNED_DRAFT_METHOD: (SPEC_REQUIREMENT_DEVICE_PROPOSE,),
    }
    # EagleModelTypes flattens to EAGLE, every MTP variant and dFlash. All of
    # them draft on device from the target's hidden state.
    for name in get_args(EagleModelTypes):
        table.setdefault(name, _DEVICE_DRAFTER)
    return table


def method_requirements(method: str) -> tuple[str, ...]:
    """What a vLLM speculative method requires of the model.

    The plugin owns this mapping, so a new upstream method name is a plugin
    change rather than a model release, and a model declares what it can serve
    without ever enumerating method names.
    """
    table = _build_method_requirements()
    if method in table:
        return table[method]
    raise ValueError(
        f"speculative method {method!r} is not supported by the TT backend. "
        f"Set --spec-method, or the 'method' key inside --speculative-config, "
        f"to one of {sorted(table)}"
    )


def resolve_speculative_plan(
    vllm_config: "VllmConfig",
    model_class: type,
    model_capabilities: dict | None,
    max_num_seqs: int,
) -> SpecPlan | None:
    """Resolve a speculative configuration at config time, or refuse it.

    Returns the model's plan when speculation is admitted, and ``None`` when
    the configuration asks for no speculation. Every refusal raises with the
    offending values.

    ``max_num_seqs`` is the concurrency the plan is dimensioned against, passed
    in rather than read off ``vllm_config`` because the platform rewrites
    ``scheduler_config.max_num_seqs`` when it folds data parallelism into lanes.
    Pass the value that is final for the launch.

    The model's ``spec_plan`` classmethod is called with a ``vllm_config`` on
    which no Tenstorrent platform state is guaranteed to be stored, so a
    ``spec_plan`` implementation must not read ``get_tt_*`` helpers off it.
    """
    speculative_config = vllm_config.speculative_config
    if not speculative_config:
        return None

    capabilities = model_capabilities or {}
    if not capabilities.get("supports_spec_decode", False):
        raise ValueError(
            f"{model_class.__name__} does not declare "
            "model_capabilities['supports_spec_decode'], so it cannot serve a "
            "speculative_config. Drop the speculative flags"
        )

    method = resolve_speculative_method(speculative_config)
    required = method_requirements(str(method))
    declared = normalize_declared_values(
        capabilities.get("spec_requirements"),
        SPEC_REQUIREMENTS,
        f"{model_class.__name__} model_capabilities['spec_requirements']",
    )
    missing = [name for name in required if name not in declared]
    if missing:
        raise ValueError(
            f"speculative method {method!r} requires {list(required)}, but "
            f"{model_class.__name__} declares spec_requirements "
            f"{list(declared)}; missing {missing}. Change --spec-method, or "
            "drop the speculative flags"
        )

    # Validated when the hidden state is fed at all, whether the method
    # demands it or the model volunteers it. A model declaring the feed and no
    # handoff has not said how the state reaches its drafter, and the handoff
    # decides below whether a step that produces no hidden handle can still
    # ask that drafter to propose. A typo in a declaration no launch uses
    # stays unvalidated, so it cannot refuse an ngram launch.
    handoff: tuple[str, ...] = ()
    if (
        SPEC_REQUIREMENT_HIDDEN_FEED in required
        or SPEC_REQUIREMENT_HIDDEN_FEED in declared
    ):
        handoff = normalize_declared_values(
            capabilities.get("spec_hidden_handoff"),
            HIDDEN_HANDOFFS,
            f"{model_class.__name__} model_capabilities['spec_hidden_handoff']",
        )
        if not handoff:
            raise ValueError(
                f"speculative method {method!r} feeds the target hidden state "
                f"to its drafter, but {model_class.__name__} declares no "
                f"spec_hidden_handoff; expected one of "
                f"{sorted(HIDDEN_HANDOFFS)}"
            )

    # vLLM's custom-class method carries a dotted proposer path it loads in its
    # own runner. The TT runner loads nothing: the drafter is the model. So the
    # path is pinned to one documented value, because any other one names a
    # proposer that will never be imported and would read as the thing doing
    # the drafting.
    if method == MODEL_OWNED_DRAFT_METHOD:
        declared_model = getattr(speculative_config, "model", None)
        if declared_model != MODEL_OWNED_DRAFT_SENTINEL:
            raise ValueError(
                f"speculative method {method!r} means the model's own drafter, "
                "so its 'model' key must be exactly "
                f"{MODEL_OWNED_DRAFT_SENTINEL!r}, not {declared_model!r}. vLLM "
                "requires a dotted path there and nothing imports it: the "
                f"drafter is {model_class.__name__}.propose_draft_tokens"
            )

    # Refused on the requirement, not only on the returned plan, so a model
    # whose two declarations contradict each other is reported rather than
    # admitted through the gap between them.
    if SPEC_REQUIREMENT_PAGED_DRAFTER_CACHE in required:
        raise ValueError(
            f"speculative method {method!r} needs a scheduler-owned drafter "
            "cache, which the TT backend does not yet allocate. Change "
            "--spec-method, or drop the speculative flags"
        )

    if method not in _PROPOSABLE_METHODS:
        raise ValueError(
            f"speculative method {method!r} is known to the TT backend but no "
            f"proposer drives it yet; the runner proposes for "
            f"{list(_PROPOSABLE_METHODS)}. A host method needs its proposer "
            "wired into the runner, and a device method needs that plus a call "
            "to the model's propose_draft_tokens and the hidden-state handoff. "
            "Set --spec-method, or the 'method' key inside "
            "--speculative-config, or drop the speculative flags"
        )

    spec_plan = getattr(model_class, "spec_plan", None)
    if not callable(spec_plan):
        raise ValueError(
            f"{model_class.__name__} declares supports_spec_decode but its "
            f"spec_plan is {spec_plan!r}, not a callable classmethod, so its "
            "feasible (max_num_seqs, K) points cannot be resolved"
        )

    requested_k = int(speculative_config.num_speculative_tokens)
    outcome = spec_plan(vllm_config, max_num_seqs, requested_k)

    if isinstance(outcome, SpecReject):
        supported = (
            f"; supported draft lengths at max_num_seqs={max_num_seqs}: "
            f"{list(outcome.supported_k)}"
            if outcome.supported_k
            else f"; no draft length is supported at max_num_seqs={max_num_seqs}"
        )
        raise ValueError(
            f"{model_class.__name__} refused speculation at "
            f"max_num_seqs={max_num_seqs}, num_speculative_tokens="
            f"{requested_k}: {outcome.reason}{supported}. Change --spec-tokens "
            "or --max-num-seqs, or drop the speculative flags"
        )
    if not isinstance(outcome, SpecPlan):
        raise ValueError(
            f"{model_class.__name__}.spec_plan must return SpecPlan or "
            f"SpecReject, got {type(outcome).__name__}"
        )
    if outcome.effective_k > requested_k:
        raise ValueError(
            f"{model_class.__name__}.spec_plan returned effective_k="
            f"{outcome.effective_k}, above the requested "
            f"num_speculative_tokens={requested_k}"
        )
    # Checked here rather than in SpecPlan, which does not know the launch's
    # concurrency. Without it the first step with more live rows than the
    # mapping covers would raise inside the runner.
    if outcome.k_by_rows and outcome.k_by_rows[-1][0] < max_num_seqs:
        raise ValueError(
            f"{model_class.__name__}.spec_plan k_by_rows ends at max_rows="
            f"{outcome.k_by_rows[-1][0]}, below max_num_seqs={max_num_seqs}; "
            "every live batch size the launch admits needs a draft cap"
        )
    if outcome.drafter_state == DRAFTER_STATE_PAGED:
        raise ValueError(
            f"{model_class.__name__}.spec_plan declares drafter_state "
            f"{DRAFTER_STATE_PAGED!r}, which needs a scheduler-owned drafter "
            "cache the TT backend does not yet allocate"
        )

    # An ordinary decode returns no VerifyOutput, so it produces no hidden
    # handle, and a model-owned drafter fed its target hidden state through
    # the runner would be asked to draft from nothing after one. Read from the
    # model's declaration rather than the method's requirements, because what
    # the drafter reads is the model's own statement. Revoked in the plan
    # rather than in the runner because per-request admission
    # (TTPlatform._reject_unsupported_speculative_request) runs in the
    # front-end process, where no model is loaded, and has to know whether
    # every decode step of the launch is a verify.
    if (
        outcome.supports_narrow_decode
        and SPEC_REQUIREMENT_DEVICE_PROPOSE in required
        and SPEC_REQUIREMENT_HIDDEN_FEED in declared
        and HIDDEN_HANDOFF_ROUNDTRIP in handoff
    ):
        logger.info(
            "TT speculative decoding: %s feeds its drafter the target hidden "
            "state through the runner, so every decode step stays a verify "
            "and none of them overlaps. A model that keeps its hidden state "
            "on device, or a drafter that needs none, decodes a draftless "
            "step as an ordinary overlapping decode.",
            model_class.__name__,
        )
        outcome = dataclasses.replace(outcome, supports_narrow_decode=False)

    return outcome


SUPPORTS_CHAINED_SPEC_VERIFY = "supports_chained_spec_verify"


def validate_chained_spec_verify(
    model_capabilities: Mapping[str, Any] | None, model_name: str
) -> None:
    """Raise for a ``supports_chained_spec_verify`` declaration the plugin
    cannot honor: not a bool, or without ``supports_async_spec_decode``, whose
    deferred readback a chained step relies on."""
    value = (model_capabilities or {}).get(SUPPORTS_CHAINED_SPEC_VERIFY, False)
    if not isinstance(value, bool):
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_CHAINED_SPEC_VERIFY}="
            f"{value!r}; the capability is a bool"
        )
    if value and not (model_capabilities or {}).get(
        "supports_async_spec_decode", False
    ):
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_CHAINED_SPEC_VERIFY} "
            "without supports_async_spec_decode; a chained verify is "
            "submitted over a verify whose readback is deferred"
        )


SUPPORTS_SPEC_DEVICE_MASK = "supports_spec_device_mask"


def validate_spec_device_mask(
    model_capabilities: Mapping[str, Any] | None, model_name: str
) -> bool:
    """Return the model's ``supports_spec_device_mask``; raise for a
    declaration the plugin cannot honor: not a bool, or without
    ``spec_ids_are_sampled``, whose device draws the masked draws of a verify
    are."""
    value = (model_capabilities or {}).get(SUPPORTS_SPEC_DEVICE_MASK, False)
    if not isinstance(value, bool):
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_SPEC_DEVICE_MASK}="
            f"{value!r}; the capability is a bool"
        )
    if value and (model_capabilities or {}).get("spec_ids_are_sampled") is not True:
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_SPEC_DEVICE_MASK} without "
            "spec_ids_are_sampled; a masked verify answers argmax_ids with the "
            "device sampler's draws"
        )
    return value


# Decode-step capabilities (docs/MODEL_CAPABILITIES.md).
SPEC_IDS_CARRY_PENALTIES = "spec_ids_carry_penalties"
SPEC_MASK_EVERY_STEP = "spec_mask_every_step"
DECODE_RETURNS_IDS_ONLY = "decode_returns_ids_only"

_PENALTIES = {
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
HOST_SAMPLED_CONTROLS: dict[str, Callable[["SamplingParams"], bool]] = {
    "logprobs": lambda p: p.logprobs is not None,
    "logprob_token_ids": lambda p: p.logprob_token_ids is not None,
    "logit_bias": lambda p: bool(p.logit_bias),
    "min_p": lambda p: bool(p.min_p),
    **{
        name: (lambda p, name=name, neutral=neutral: getattr(p, name) != neutral)
        for name, neutral in _PENALTIES.items()
    },
    "structured_outputs": lambda p: p.structured_outputs is not None,
    "allowed_token_ids": lambda p: bool(p.allowed_token_ids),
    "bad_words": lambda p: bool(p.bad_words or p.bad_words_token_ids),
    "min_tokens": lambda p: bool(p.min_tokens),
}
"""Request controls that can make a decode step sample on the host."""
_TOKEN_CONTROLS = {"structured_outputs", "allowed_token_ids", "bad_words", "min_tokens"}


@dataclasses.dataclass(frozen=True)
class DecodeAdmission:
    """The decode-step capabilities request admission reads, stored per launch.

    Attributes
    ----------
    max_device_top_k
        The largest sampled ``top_k`` the device takes, or ``None`` for any.
    supports_device_penalties
        Whether a step with a penalised row may sample on the device.
    """

    decode_returns_ids_only: bool = False
    spec_mask_every_step: bool = False
    spec_ids_carry_penalties: bool = False
    max_device_top_k: int | None = None
    supports_device_penalties: bool = True

    def refusals(
        self, params: "SamplingParams", *, speculating: bool, masks_every_step: bool
    ) -> list[str]:
        """The controls of ``params`` that would make a decode step sample on
        the host, for a ``decode_returns_ids_only`` model; else none.

        ``min_p`` counts only without speculation, which builds no ``min_p``
        processor. Penalties count without device penalties, or beside masks
        the draws do not carry. Token controls count unless
        ``masks_every_step``, and then only in a mix whose mask may allow no
        token: a grammar with another control, or an allowlist with
        ``bad_words`` or ``min_tokens``. A sampled ``top_k`` outside
        ``1..max_device_top_k`` counts even with the full-vocabulary sampler,
        which the runner picks per batch.
        """
        from vllm.sampling_params import SamplingType

        if not self.decode_returns_ids_only:
            return []
        present = [n for n, test in HOST_SAMPLED_CONTROLS.items() if test(params)]
        masked = _TOKEN_CONTROLS.intersection(present)
        may_allow_nothing = len(masked) > 1 and bool(
            masked & {"structured_outputs", "allowed_token_ids"}
        )
        penalties_on_host = not self.supports_device_penalties or (
            masks_every_step and not self.spec_ids_carry_penalties
        )
        refused = [
            name
            for name in present
            if name in ("logprobs", "logprob_token_ids", "logit_bias")
            or (name == "min_p" and not speculating)
            or (name in _PENALTIES and penalties_on_host)
            or (name in masked and (not masks_every_step or may_allow_nothing))
        ]
        top_k = self.max_device_top_k
        if (
            top_k is not None
            and params.sampling_type != SamplingType.GREEDY
            and not 1 <= params.top_k <= top_k
        ):
            refused.append(f"top_k={params.top_k} (the device takes 1..{top_k})")
        return refused


def resolve_decode_admission(
    model_capabilities: Mapping[str, Any] | None,
    model_name: str,
    *,
    sample_on_device_mode: str | None = None,
    seeded_sampling_policy: str | None = None,
    accept_modes: Sequence[str] = (),
) -> DecodeAdmission:
    """Validate the decode-step capabilities against the model and launch.

    Raises
    ------
    ValueError
        If a capability is not a bool, or is ``True`` without its
        prerequisite (``spec_ids_carry_penalties`` needs
        ``spec_ids_are_sampled``, ``spec_mask_every_step`` needs
        ``supports_spec_device_mask``, ``decode_returns_ids_only`` needs
        ``supports_sample_on_device``); or if a ``decode_returns_ids_only``
        launch would sample a decode step on the host by construction.
    """
    capabilities = model_capabilities or {}
    declared: dict[str, bool] = {}
    for key, prerequisite in (
        (SPEC_IDS_CARRY_PENALTIES, "spec_ids_are_sampled"),
        (SPEC_MASK_EVERY_STEP, SUPPORTS_SPEC_DEVICE_MASK),
        (DECODE_RETURNS_IDS_ONLY, "supports_sample_on_device"),
    ):
        value = declared[key] = capabilities.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(
                f"TT model {model_name} declares {key}={value!r}, not a bool"
            )
        if value and capabilities.get(prerequisite) is not True:
            raise ValueError(
                f"TT model {model_name} declares {key} without {prerequisite}"
            )
    host_sampled = {
        f"sample_on_device_mode={sample_on_device_mode!r}": sample_on_device_mode
        not in ("decode_only", "all"),
        "seeded_sampling_policy='host'": seeded_sampling_policy == "host",
        f"the {ACCEPT_MODE_LOGITS!r} accept mode": ACCEPT_MODE_LOGITS in accept_modes,
    }
    for setting, conflicts in host_sampled.items():
        if declared[DECODE_RETURNS_IDS_ONLY] and conflicts:
            raise ValueError(
                f"TT model {model_name} declares {DECODE_RETURNS_IDS_ONLY}, so "
                f"every decode step must sample on the device; {setting} "
                "samples some on the host"
            )
    return DecodeAdmission(
        **declared,
        max_device_top_k=capabilities.get("max_device_top_k"),
        supports_device_penalties=bool(
            capabilities.get("supports_device_penalties", True)
        ),
    )


def refuse_host_sampled_decode(
    runner: "TTModelRunner", row_req_ids: Sequence[str], spec_mode: str | None
) -> None:
    """Raise before an ordinary decode or a ``logits`` verify reaches an
    ids-only model, which has no logits for the host to sample.

    Admission refuses the controls it sees, so this catches the rest (a
    custom logits processor, a grammar only vLLM tracks), naming each row's
    ``HOST_SAMPLED_CONTROLS``.

    Raises
    ------
    VTTRuntimeError
        If the runner's model declares ``decode_returns_ids_only``.
    """
    # ``model_capabilities`` is optional, and ``model`` is None until loaded.
    model = getattr(runner, "model", None)
    capabilities = getattr(model, "model_capabilities", None) or {}
    if not capabilities.get(DECODE_RETURNS_IDS_ONLY, False):
        return
    if spec_mode is not None and spec_mode != ACCEPT_MODE_LOGITS:
        return
    controls = {
        req_id: [n for n, test in HOST_SAMPLED_CONTROLS.items() if test(params)]
        for req_id in row_req_ids
        if (params := getattr(runner.requests.get(req_id), "sampling_params", None))
    }
    raise VTTRuntimeError(
        f"TT model {type(model).__name__} declares {DECODE_RETURNS_IDS_ONLY}, "
        f"but the decode step over {list(row_req_ids)} (spec_mode={spec_mode!r}) "
        f"would sample on the host. Controls on its rows: {controls}."
    )


SUPPORTS_PREFILL_OVER_PENDING_SPEC = "supports_prefill_over_pending_spec"


def validate_prefill_over_pending_spec(
    model_capabilities: Mapping[str, Any] | None, model_name: str
) -> bool:
    """Return the model's ``supports_prefill_over_pending_spec``; raise for a
    declaration the plugin cannot honor: not a bool, or without
    ``supports_async_spec_decode``, whose deferred readback leaves the verify
    unread under the prefill."""
    value = (model_capabilities or {}).get(SUPPORTS_PREFILL_OVER_PENDING_SPEC, False)
    if not isinstance(value, bool):
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_PREFILL_OVER_PENDING_SPEC}="
            f"{value!r}; the capability is a bool"
        )
    if value and not (model_capabilities or {}).get(
        "supports_async_spec_decode", False
    ):
        raise ValueError(
            f"TT model {model_name} declares {SUPPORTS_PREFILL_OVER_PENDING_SPEC} "
            "without supports_async_spec_decode; the prefill runs behind a "
            "verify whose readback is deferred"
        )
    return value


__all__ = [
    "DECODE_RETURNS_IDS_ONLY",
    "DecodeAdmission",
    "HOST_SAMPLED_CONTROLS",
    "SPEC_IDS_CARRY_PENALTIES",
    "SPEC_MASK_EVERY_STEP",
    "SUPPORTS_CHAINED_SPEC_VERIFY",
    "SUPPORTS_PREFILL_OVER_PENDING_SPEC",
    "SUPPORTS_SPEC_DEVICE_MASK",
    "method_requirements",
    "refuse_host_sampled_decode",
    "register_tt_speculative_methods",
    "resolve_decode_admission",
    "resolve_speculative_method",
    "resolve_speculative_plan",
    "validate_chained_spec_verify",
    "validate_prefill_over_pending_spec",
    "validate_spec_device_mask",
]
