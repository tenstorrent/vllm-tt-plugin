# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Opt-in device draws inside an otherwise ordinary CPU sampling step."""

from dataclasses import dataclass

import torch

from vllm_tt_plugin.config import get_model_capability_flag
from vllm_tt_plugin.model_input import TTSamplingParams


@dataclass(frozen=True)
class TTSeededPlan:
    """Fresh per-submit storage. Only the selected token IDs belong to the device."""

    rows: tuple[int, ...]
    policy: TTSamplingParams
    tokens: torch.Tensor


def selected_plan(runner, params, indices, intermediate, structured, sentinel):
    """Called only for the front-packed, host-routed input builder."""
    if not get_model_capability_flag(
        getattr(runner, "model", None), "device_seeded_companions"
    ):
        return None
    batch = runner.input_batch
    if (
        runner.tt_data_parallel_size != 1
        or runner._num_speculative_tokens
        or runner._output_tokens_per_step != 1
        or runner.sample_on_device_mode != "all"
        or runner.seeded_sampling_policy != "auto"
        or structured
        or not batch.no_allowed_token_ids
        or batch.sampling.bad_words_token_ids
        or batch.sampling.has_active_logitsprocs(ignore_min_p=True)
        or runner.model_config.logits_processors
        or getattr(runner.model_config, "logprobs_mode", "raw_logprobs")
        != "raw_logprobs"
        or runner.host_sampler.logprobs_mode != "raw_logprobs"
        or not get_model_capability_flag(runner.model, "supports_sample_on_device")
        or not get_model_capability_flag(runner.model, "supports_prefill_sampling_mask")
        or not get_model_capability_flag(runner.model, "device_sampler_full_vocab")
        or not get_model_capability_flag(runner.model, "device_prefill_min_p")
        or runner.model.model_capabilities.get("supports_device_penalties", True)
    ):
        return None

    # Use the same order and float32 snapshots as an ordinary device submit.
    n = len(indices)
    allowed = (
        (params.seed[:n] != sentinel)
        & (params.temperature[:n] > 0)
        & ((params.top_k[:n] <= 0) | (params.top_k[:n] >= runner.vocab_size))
        & (params.top_p[:n] == 1.0)
        & (params.presence_penalty[:n] == 0)
        & (params.frequency_penalty[:n] == 0)
        & (params.repetition_penalty[:n] == 1.0)
    )
    if intermediate is not None:
        allowed &= ~intermediate[:n]
    rows = tuple(torch.nonzero(allowed, as_tuple=True)[0].tolist())
    if not rows:
        return None
    size = params.temperature.numel()
    threshold = batch.sampling.prefill_min_p(indices)
    temp, minimum, seeds = [0.0] * size, [0.0] * size, [0] * size
    for i in rows:
        temp[i] = float(params.temperature[i])
        minimum[i] = float(threshold[i])
        seeds[i] = int(params.seed[i])
    policy = TTSamplingParams(
        temperature=temp,
        seed=seeds,
        top_p=[1.0] * size,
        top_k=[runner.vocab_size] * size,
        min_p=minimum,
    )
    return TTSeededPlan(rows, policy, torch.full((size,), -1, dtype=torch.long))


class TTChosenGenerators(dict):
    """Keep the original processor row order until the random sampler."""

    def __init__(self, generators, plan, count, vocab):
        super().__init__(generators)
        if (
            not plan.rows
            or len(set(plan.rows)) != len(plan.rows)
            or min(plan.rows) < 0
            or max(plan.rows) >= count
        ):
            raise ValueError("Device seed rows outside the submitted batch")
        self.device_rows = plan.rows
        self.selected = plan.tokens[:count].clone()
        values = self.selected[list(plan.rows)]
        if (
            values.shape != (len(plan.rows),)
            or (values < 0).any()
            or (values >= vocab).any()
        ):
            raise ValueError("Missing or invalid device-selected IDs")


def sample_remaining(sample, logits, chosen, k, p):
    """Draw other rows on CPU after full-batch logits processing."""
    remaining = [i for i in range(len(logits)) if i not in chosen.device_rows]
    output = chosen.selected.clone()
    if remaining:
        generators = {j: chosen[i] for j, i in enumerate(remaining) if i in chosen}
        values, scores = sample(
            logits[remaining],
            generators,
            k[remaining] if k is not None else None,
            p[remaining] if p is not None else None,
        )
        if scores is not None:
            raise ValueError("Mixed sampling requires raw logprobs mode")
        output[remaining] = values.reshape(-1).to(torch.long)
    return output, None
