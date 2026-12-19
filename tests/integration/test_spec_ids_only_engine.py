# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Penalties and per-step masks on an ids-only model, in engine order.

A real ``TTScheduler`` and ``TTModelRunner`` run ``EngineCore.step``'s
synchronous order. ``IdsOnlyTarget`` answers every decode with token ids,
drawn greedily under each row's presence penalty and, for a deferred verify,
the step's token mask; a decode the host would sample fails the test. Every
output must equal the greedy reference under its controls.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig, SpeculativeConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.support.platform import build_tt_vllm_config
from vllm_tt_plugin.config import store_tt_spec_plan
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.platform import TTPlatform
from vllm_tt_plugin.scheduler import TTScheduler
from vllm_tt_plugin.spec_admission import (
    MODEL_OWNED_DRAFT_METHOD,
    MODEL_OWNED_DRAFT_SENTINEL,
)
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    DRAFTER_STATE_INTERNAL,
    DraftOutput,
    SpecPlan,
    VerifyOutput,
)

K, BLOCK, MAX_LEN, VOCAB, FIRST = 3, 16, 256, 32, 3
"""Drafts per step, KV block size, model length, vocabulary, first id drawn."""
PROMPT = [5, 9, 14, 7, 21, 30, 4, 11]


def scores(prefix: list[int], seen: list[int], presence: float) -> torch.Tensor:
    """``float [VOCAB]`` logits after ``prefix``, less ``presence`` per id in
    ``seen``; ids below ``FIRST`` are never drawn."""
    tail = sum((i + 1) * t for i, t in enumerate(prefix[-3:])) + 7 * len(prefix)
    best, out = FIRST + tail % (VOCAB - FIRST), torch.full((VOCAB,), float("-inf"))
    for token in range(FIRST, VOCAB):
        out[token] = -0.25 * ((token - best) % (VOCAB - FIRST))
        out[token] -= presence * (token in seen)
    return out


def reference(prompt: list[int], params: SamplingParams, count: int) -> list[int]:
    """The greedy output under ``params``' presence penalty and allowlist."""
    output: list[int] = []
    for _ in range(count):
        logits = scores(prompt + output, output, params.presence_penalty)
        allowed = params.allowed_token_ids or range(VOCAB)
        output.append(max(allowed, key=lambda token: logits[token]))
    return output


class DecodeCall(NamedTuple):
    """One ``decode_forward`` call: live rows, drafts per row, whether it
    waits for the step's mask, and the presence penalties handed over."""

    rows: list[str]
    spec_mode: str | None
    num_valid_drafts: list[int]
    deferred: bool
    presence_penalty: list[float] | None


class IdsOnlyTarget:
    """Draws each decode column greedily under the row's penalty and mask;
    ``carries`` is its ``spec_ids_carry_penalties``."""

    def __init__(self, runner: TTModelRunner, carries: bool) -> None:
        self.runner = runner
        self.calls: list[DecodeCall] = []
        self.pending: torch.Tensor | None = None
        declared = ("supports_spec_decode", "supports_sample_on_device")
        declared += ("spec_ids_are_sampled", "supports_spec_device_mask")
        declared += ("spec_mask_every_step", "decode_returns_ids_only")
        self.model_capabilities = dict.fromkeys(declared, True) | {
            "spec_requirements": [],
            "spec_ids_carry_penalties": carries,
        }

    def live(self) -> list[str]:
        """The runner's live request ids, in row order."""
        batch = self.runner.input_batch
        return list(batch.req_ids[: batch.num_reqs])

    def allocate_kv_cache_per_layer(self, specs: object) -> list[str]:
        """No device memory: the model reads token ids only."""
        return ["kv"]

    def prefill_forward(
        self, tokens: torch.Tensor, prompt_lens: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """``[rows, 1, vocab]`` logits for the host to sample the first token."""
        vocab = self.runner.model_config.get_vocab_size()
        logits = torch.full((len(self.live()), 1, vocab), float("-inf"))
        for row in range(logits.shape[0]):
            prompt = tokens[row, : int(prompt_lens[row])].tolist()
            logits[row, 0, :VOCAB] = scores(prompt, [], 0.0)
        return logits

    def decode_forward(
        self, *, tokens: torch.Tensor, start_pos: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor | VerifyOutput:
        """Draw every column, or keep them for ``sample_deferred_decode``."""
        live, sampling = self.live(), kwargs.get("sampling_params")
        deferred = bool(kwargs.get("defer_device_sampling"))
        assert sampling is not None or deferred, "a host-sampled decode of ids only"
        valid = kwargs.get("num_valid_drafts")
        valid = [0] * len(live) if valid is None else valid[: len(live)].tolist()
        presence = None if sampling is None else sampling.presence_penalty[: len(live)]
        spec_mode = kwargs.get("spec_mode")
        self.calls.append(DecodeCall(live, spec_mode, valid, deferred, presence))
        tokens = tokens.reshape(tokens.shape[0], -1)
        logits = torch.full((*tokens.shape, VOCAB), float("-inf"))
        history = kwargs.get("output_tokens")
        for row, req_id in enumerate(live):
            request = self.runner.requests[req_id]
            first = int(start_pos.reshape(tokens.shape[0], -1)[row, 0])
            prefix = (request.prompt_token_ids + request.output_token_ids)[:first]
            # The output so far, as the runner hands it to the device sampler.
            output = (
                [] if history is None else [t for t in history[row].tolist() if t >= 0]
            )
            penalty = request.sampling_params.presence_penalty
            for column in range(valid[row] + 1):
                block = tokens[row, : column + 1].tolist()
                seen = output + block[1:]
                logits[row, column] = scores(prefix + block, seen, penalty)
        if deferred:
            self.pending = logits
            return logits
        ids = logits.argmax(dim=-1).to(torch.int32)
        if spec_mode is None:
            return ids[:, 0]
        return VerifyOutput(spec_mode=ACCEPT_MODE_ARGMAX_IDS, argmax_ids=ids)

    def sample_deferred_decode(
        self,
        payload: torch.Tensor,
        sampling_params: object = None,
        grammar_bitmask: torch.Tensor | None = None,
        num_valid_drafts: torch.Tensor | None = None,
    ) -> VerifyOutput:
        """Draw the deferred columns under the packed token mask."""
        assert payload is self.pending, "a stale deferred payload"
        logits = payload
        if grammar_bitmask is not None:
            bits = (grammar_bitmask.unsqueeze(-1) >> torch.arange(32)) & 1
            allowed = bits.bool().flatten(-2)[..., :VOCAB]
            rows = min(logits.shape[0], allowed.shape[0])
            logits[:rows] = logits[:rows].masked_fill(~allowed[:rows], float("-inf"))
        ids = logits.argmax(dim=-1).to(torch.int32)
        return VerifyOutput(spec_mode=ACCEPT_MODE_ARGMAX_IDS, argmax_ids=ids)

    def propose_draft_tokens(
        self,
        num_drafts: int,
        committed: torch.Tensor,
        positions: torch.Tensor,
        counts: torch.Tensor,
        hidden: object = None,
    ) -> DraftOutput:
        """Propose the unpenalised, unmasked chain after each committed row."""
        drafts = torch.zeros((committed.shape[0], num_drafts), dtype=torch.int32)
        valid = torch.zeros(committed.shape[0], dtype=torch.int32)
        for row, req_id in enumerate(self.live()):
            if int(positions[row, 0]) < 0:
                continue
            request = self.runner.requests[req_id]
            chain = request.prompt_token_ids + request.output_token_ids
            chain += committed[row, : int(counts[row])].tolist()
            for column in range(num_drafts):
                chain.append(int(scores(chain, [], 0.0).argmax()))
                drafts[row, column] = chain[-1]
            valid[row] = num_drafts
        return DraftOutput(draft_token_ids=drafts, num_valid=valid)


def serve(
    monkeypatch: pytest.MonkeyPatch,
    requests: dict[str, SamplingParams],
    carries: bool = True,
) -> tuple[IdsOnlyTarget, dict[str, list[int]]]:
    """Run ``requests`` (prompts rotated from ``PROMPT``) to completion;
    return the model, with its recorded calls, and each request's output."""
    plan = SpecPlan(
        effective_k=K,
        lanes_per_request=1,
        extra_bytes_per_seq=0,
        extra_bytes_per_token=0,
        accept_modes=(ACCEPT_MODE_ARGMAX_IDS,),
        drafter_state=DRAFTER_STATE_INTERNAL,
        supports_narrow_decode=True,
    )
    config = build_tt_vllm_config(
        scheduler_config=SchedulerConfig(
            max_num_seqs=2,
            max_num_batched_tokens=MAX_LEN,
            max_model_len=MAX_LEN,
            is_encoder_decoder=False,
        ),
        cache_config=CacheConfig(block_size=BLOCK),
        max_model_len=MAX_LEN,
    )
    config.speculative_config = SpeculativeConfig(
        method=MODEL_OWNED_DRAFT_METHOD,
        model=MODEL_OWNED_DRAFT_SENTINEL,
        num_speculative_tokens=K,
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
    )
    store_tt_spec_plan(config, plan)
    layer = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.self_attn"], layer)],
    )
    config.cache_config.num_gpu_blocks = kv.num_blocks
    scheduler = TTScheduler(
        vllm_config=config,
        kv_cache_config=kv,
        block_size=BLOCK,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )
    monkeypatch.setattr(TTPlatform, "sample_on_device_mode", "decode_only")
    runner = TTModelRunner(
        vllm_config=config,
        mesh_device=None,
        trace_mode="none",
        enable_model_warmup=False,
        num_devices=1,
    )
    runner.model = model = IdsOnlyTarget(runner, carries)
    runner.initialize_kv_cache(kv)
    added = {}
    for index, (req_id, params) in enumerate(requests.items()):
        params.update_from_generation_config({}, eos_token_id=2)
        prompt = PROMPT[index:] + PROMPT[:index]
        added[req_id] = Request(req_id, prompt, params, pooling_params=None)
        scheduler.add_request(added[req_id])
    for _ in range(500):
        if not scheduler.has_requests():
            return model, {r: list(q.output_token_ids) for r, q in added.items()}
        step = scheduler.schedule()
        output = runner.execute_model(step) or runner.sample_tokens(None)
        scheduler.update_from_output(step, output)
        if (drafts := runner.take_draft_token_ids()) is not None:
            scheduler.update_draft_token_ids(drafts)
    raise AssertionError("the requests did not finish")


def greedy(tokens: int, **controls: Any) -> SamplingParams:
    """Greedy ``SamplingParams`` producing exactly ``tokens`` tokens."""
    return SamplingParams(
        temperature=0.0, max_tokens=tokens, ignore_eos=True, **controls
    )


@pytest.mark.parametrize("carries", [True, False], ids=["carries", "no-capability"])
def test_a_penalised_request_speculates_only_when_the_draws_carry_its_penalty(
    monkeypatch: pytest.MonkeyPatch, carries: bool
) -> None:
    """With ``spec_ids_carry_penalties`` the penalised request is drafted and
    verified with its penalty; without it, it decodes draftless beside a
    drafted plain request. Both outputs equal the reference either way."""
    requests = {"penalised": greedy(24, presence_penalty=1.0), "plain": greedy(24)}
    model, outputs = serve(monkeypatch, requests, carries)
    for index, (req_id, params) in enumerate(requests.items()):
        prompt = PROMPT[index:] + PROMPT[:index]
        assert outputs[req_id] == reference(prompt, params, 24), req_id
    drafted = [
        call.presence_penalty[0]
        for call in model.calls
        if call.rows[0] == "penalised" and call.num_valid_drafts[0] > 0
    ]
    assert drafted == ([1.0] * len(drafted) if carries else [])
    assert bool(drafted) is carries


def test_every_step_with_a_masked_row_is_a_deferred_masked_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the allowlisted request is live every step is a deferred masked
    ``argmax_ids`` verify, also with no draft on its row; after it finishes
    the plain request's steps are not deferred."""
    allowed = list(range(FIRST, VOCAB, 2))
    requests = {"masked": greedy(12, allowed_token_ids=allowed), "plain": greedy(30)}
    model, outputs = serve(monkeypatch, requests)
    assert outputs["masked"] == reference(PROMPT, requests["masked"], 12)
    assert outputs["plain"] == reference(PROMPT[1:] + PROMPT[:1], requests["plain"], 30)
    masked = [call for call in model.calls if "masked" in call.rows]
    assert all(c.deferred and c.spec_mode == ACCEPT_MODE_ARGMAX_IDS for c in masked)
    assert any(c.num_valid_drafts[c.rows.index("masked")] == 0 for c in masked)
    assert not any(c.deferred for c in model.calls if "masked" not in c.rows)
