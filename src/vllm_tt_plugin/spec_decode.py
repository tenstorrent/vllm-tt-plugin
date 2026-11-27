# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Speculative decoding with drafts the TT model makes itself (model-owned drafts).

Some TT models draft their own speculative tokens on device (Qwen3.8-Flash-Next: its MTP head) and verify them in
the same step. vLLM's speculative decoding is used for what it already does well, the accounting: the server is
started with

    --speculative-config '{"model": "vllm_tt_plugin.spec_decode.ModelOwnedDrafts", "num_speculative_tokens": 3}'

(a custom-class proposer, so vLLM loads no draft model). Each decode step the scheduler schedules a request's last
token plus the drafts the model returned the step before (its ``spec_token_ids``, possibly fewer: token budget,
max_model_len); the runner passes them to the model's ``spec_decode_forward``, which returns per slot the tokens it
emits (the accepted drafts and one more, 1 .. drafts + 1) and the next drafts. The runner reports the emitted tokens
as the request's sampled tokens and the drafts through ``take_draft_token_ids``; vLLM's scheduler then subtracts the
rejected drafts from ``num_computed_tokens``, which keeps the request's position where the model's is, and counts
acceptance per draft position in its spec-decode metrics.

Requirements (checked by ``check_speculative_config``): the model class declares
``model_capabilities["supports_model_owned_spec_decode"]``, the server samples on device (``sample_on_device_mode``
"all" or "decode_only": the model must pick the tokens it verifies), and async scheduling is off (the drafts of a
step must reach the scheduler before the next step is scheduled). A step the device cannot sample (structured
output, host-only sampling parameters) runs as a plain decode step; every request then emits one token and all its
scheduled drafts count as rejected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_tt_logger(__name__)

SUPPORTS_MODEL_OWNED_SPEC_DECODE = "supports_model_owned_spec_decode"


class ModelOwnedDrafts:
    """The --speculative-config ``model`` that selects model-owned drafts (see the module docstring). vLLM's custom-
    class proposer needs an importable class; the TT runner never builds one (the model drafts on device), so a runner
    that tries to has been configured for a GPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "vllm_tt_plugin.spec_decode.ModelOwnedDrafts selects speculative decoding with drafts the TT model makes "
            "itself; it is not a proposer a GPU runner can run"
        )


MODEL_OWNED_PROPOSER = f"{ModelOwnedDrafts.__module__}.{ModelOwnedDrafts.__qualname__}"


def model_owned_spec_tokens(vllm_config: VllmConfig) -> int:
    """num_speculative_tokens of a model-owned-drafts --speculative-config; 0 without speculative decoding. Any other
    speculative method raises: the TT backend has no draft-model / n-gram / EAGLE runner."""
    spec = getattr(vllm_config, "speculative_config", None)
    if not spec:
        return 0
    if getattr(spec, "method", None) != "custom_class" or getattr(spec, "model", None) != MODEL_OWNED_PROPOSER:
        raise ValueError(
            "The TT backend serves speculative decoding only with drafts the model makes itself: "
            f'--speculative-config \'{{"model": "{MODEL_OWNED_PROPOSER}", "num_speculative_tokens": <k>}}\' '
            f"(got method={getattr(spec, 'method', None)!r}, model={getattr(spec, 'model', None)!r})"
        )
    k = int(spec.num_speculative_tokens or 0)
    if k < 1:
        raise ValueError(f"num_speculative_tokens={k}: model-owned drafts need at least 1")
    return k


def check_speculative_config(vllm_config: VllmConfig, model_class: Any, sample_on_device_mode: str | None) -> int:
    """Validate (and adapt) a server's config for model-owned drafts -> num_speculative_tokens (0: none). Turns async
    scheduling off with a warning."""
    k = model_owned_spec_tokens(vllm_config)
    if not k:
        return 0
    name = getattr(model_class, "__name__", str(model_class))
    capabilities = getattr(model_class, "model_capabilities", None) or {}
    if not capabilities.get(SUPPORTS_MODEL_OWNED_SPEC_DECODE, False):
        raise ValueError(
            f"Speculative decoding was requested, but TT model {name} does not declare "
            f"model_capabilities[{SUPPORTS_MODEL_OWNED_SPEC_DECODE!r}]"
        )
    if sample_on_device_mode not in ("all", "decode_only"):
        raise ValueError(
            "Model-owned speculative decoding needs on-device sampling (override_tt_config sample_on_device_mode "
            f"'all' or 'decode_only'; got {sample_on_device_mode!r}): the model picks the tokens it verifies"
        )
    scheduler_config = vllm_config.scheduler_config
    if getattr(scheduler_config, "async_scheduling", False):
        logger.warning(
            "Model-owned speculative decoding: disabling async scheduling (a step's drafts must reach the scheduler "
            "before the next step is scheduled)"
        )
        scheduler_config.async_scheduling = False
    logger.info("Speculative decoding with model-owned drafts: up to %d drafts per request and step (%s)", k, name)
    return k


def apply_emitted_tokens(runner: Any, req_ids: list[str], emitted: list[list[int]]) -> None:
    """The variable-length counterpart of ``TTModelRunner._apply_sampled_tokens_to_state`` (lane mode, captured
    req_ids): append each request's emitted tokens to its row of the persistent batch and to its output tokens."""
    assert len(req_ids) == len(emitted), f"{len(emitted)} outputs for {len(req_ids)} requests"
    batch = runner.input_batch
    max_model_len = runner.model_config.max_model_len
    for req_id, tokens in zip(req_ids, emitted):
        req_state = runner.requests.get(req_id)
        if req_state is None:
            continue
        row = batch.req_id_to_index.get(req_id)
        if row is not None and tokens:
            start = int(batch.num_tokens[row])
            end = start + len(tokens)
            assert end <= max_model_len, (
                f"Speculative tokens exceed the max model length: {end} > max_model_len {max_model_len}"
            )
            batch.token_ids_cpu[row, start:end] = np.asarray(tokens, dtype=batch.token_ids_cpu.dtype)
            batch.num_tokens[row] = end
        req_state.output_token_ids.extend(int(t) for t in tokens)


def build_spec_runner_output(req_ids: list[str], emitted: list[list[int]]):
    """ModelRunnerOutput of a speculative step: each request's emitted tokens as its sampled tokens (vLLM counts
    len - 1 of its scheduled drafts accepted)."""
    from vllm.v1.outputs import ModelRunnerOutput

    return ModelRunnerOutput(
        req_ids=list(req_ids),
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[int(t) for t in tokens] for tokens in emitted],
        logprobs=None,
        prompt_logprobs_dict=dict.fromkeys(req_ids, None),
        pooler_output=[],
    )


def merge_spec_decoding_stats(total, stats):
    """vLLM SpecDecodingStats added up (total None: a copy of stats). The lanes of a TTLaneCoordinator each record
    their own; the coordinator reports the sum, as one scheduler would."""
    import copy

    if total is None:
        return copy.deepcopy(stats)
    total.num_drafts += stats.num_drafts
    total.num_draft_tokens += stats.num_draft_tokens
    total.num_accepted_tokens += stats.num_accepted_tokens
    for name in ("num_accepted_tokens_per_pos", "num_draft_tokens_per_pos"):
        mine, theirs = getattr(total, name), getattr(stats, name)
        if len(mine) < len(theirs):
            mine.extend([0] * (len(theirs) - len(mine)))
        for i, v in enumerate(theirs):
            mine[i] += v
    return total


def draft_token_ids(req_ids: list[str], drafts: list[list[int]]):
    """The drafts a step made, as vLLM's DraftTokenIds (the requests' speculative tokens of the next step)."""
    from vllm.v1.outputs import DraftTokenIds

    return DraftTokenIds(list(req_ids), [[int(t) for t in d] for d in drafts])
