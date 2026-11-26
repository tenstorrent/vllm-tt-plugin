# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host-only tests for the speculative decode input build.

``TTModelRunner._prepare_model_inputs`` builds the per-step model input. A
plain decode step sends one token per row. Once a launch carries a resolved
``SpecPlan``, the same builder sends the candidate block the contract
specifies: ``[B, 1+K]`` tokens and positions, column 0 being the row's last
committed token and columns 1..K its pending drafts, plus two ``[B]`` side
tensors, ``num_valid_drafts`` saying how many of a row's draft columns are
real and ``accepted_counts`` saying how many tokens that row's previous step
committed.

The per-row speculative state lives on the persistent ``InputBatch``, so these
tests cover both halves: what the builder assembles out of that state, and
whether the state follows a request when ``InputBatch.condense`` moves its row
or ``InputBatch.add_request`` reuses its slot.

The contract is specified in
https://github.com/tenstorrent/vllm-tt-plugin/issues/110.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.input_batch import InputBatch
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    PLACEHOLDER_TOKEN_ID,
    VerifyOutput,
)

from .fake_spec_model import FakeSpecModel

VOCAB_SIZE = 512
BLOCK_SIZE = 16
MAX_MODEL_LEN = 32
MAX_NUM_REQS = 4
PROMPT_LEN = 4
OUTPUT_LEN = 2
# The row's last committed token id and its position, which column 0 of the
# candidate block carries. ``_add_decoding_request`` numbers a request's tokens
# 0..num_tokens-1, so the two coincide.
LAST_TOKEN = LAST_POSITION = PROMPT_LEN + OUTPUT_LEN - 1

# region Test helpers


def _batch() -> InputBatch:
    return InputBatch(
        max_num_reqs=MAX_NUM_REQS,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB_SIZE,
        block_sizes=[BLOCK_SIZE],
    )


def _request(
    req_id: str,
    num_computed_tokens: int,
    temperature: float = 0.0,
    presence_penalty: float = 0.0,
) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=list(range(PROMPT_LEN)),
        mm_features=None,
        sampling_params=SamplingParams(
            temperature=temperature, presence_penalty=presence_penalty
        ),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=num_computed_tokens,
        output_token_ids=list(range(PROMPT_LEN, PROMPT_LEN + OUTPUT_LEN)),
    )


def _add_decoding_request(
    batch: InputBatch,
    req_id: str,
    temperature: float = 0.0,
    presence_penalty: float = 0.0,
) -> CachedRequestState:
    """Add a request whose whole history is computed, so it decodes next."""
    request = _request(
        req_id,
        num_computed_tokens=PROMPT_LEN + OUTPUT_LEN - 1,
        temperature=temperature,
        presence_penalty=presence_penalty,
    )
    batch.add_request(request)
    return request


def _fake_runner(
    batch: InputBatch,
    requests: dict[str, CachedRequestState],
    supports_narrow_decode: bool = False,
    num_speculative_tokens: int = 3,
    accepted_counts: dict[str, int] | None = None,
    spec_ids_are_sampled: bool = False,
    device_sampled: bool = False,
) -> SimpleNamespace:
    runner = SimpleNamespace(
        input_batch=batch,
        requests=requests,
        # the model's declaration the certifiability gate reads, and the step's
        # device-sampling decision (``check_perform_device_sampling``)
        model=SimpleNamespace(
            model_capabilities={"spec_ids_are_sampled": spec_ids_are_sampled}
        ),
        _output_tokens_per_step=1,
        _num_speculative_tokens=num_speculative_tokens,
        # Synchronous harness: the drafts reach the runner through the
        # scheduler output, which is what ``_drafts_to_verify`` reads when
        # asynchronous scheduling is off.
        async_decode_scheduling=False,
        _spec_supports_narrow_decode=supports_narrow_decode,
        # Shared, not copied: a test that watches the runner drop an entry
        # needs to see the same dict the runner mutates.
        _req_accepted_counts=accepted_counts if accepted_counts is not None else {},
        _spec_candidate_block=TTModelRunner._spec_candidate_block,
        _spec_row_state=TTModelRunner._spec_row_state,
        _proposed_draft_token_ids={},
        tt_per_lane_max_num_seqs=MAX_NUM_REQS,
        tt_data_parallel_size=1,
        max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK_SIZE,
        supports_stage_inputs=False,
        supports_prefill_next_token_ids=False,
        model_config=SimpleNamespace(is_multimodal_model=False),
        check_perform_device_sampling=lambda **_: device_sampled,
        _block_tables_per_layer=lambda _: None,
        _alloc_prefill_state_slots=lambda row_req_ids: list(range(len(row_req_ids))),
        _decode_state_slot_remap=lambda row_req_ids: None,
        _sampling_params_for_padded_decode=lambda params, req_indices, n: params,
        _decode_layout_changed_since_last_decode=False,
        _build_host_generators=TTModelRunner._build_host_generators,
    )
    # Bound after construction because it reads runner state: which drafts a
    # step verifies depends on whether this launch schedules asynchronously.
    runner._drafts_to_verify = TTModelRunner._drafts_to_verify.__get__(runner)
    runner._request_is_speculable = TTModelRunner._request_is_speculable.__get__(runner)
    runner._request_is_argmax_certifiable = (
        TTModelRunner._request_is_argmax_certifiable.__get__(runner)
    )
    runner._spec_mode_for_step = TTModelRunner._spec_mode_for_step.__get__(runner)
    runner._decode_device_sampled = TTModelRunner._decode_device_sampled.__get__(runner)
    runner._publish_draft = TTModelRunner._publish_draft.__get__(runner)
    for name in (
        "_spec_decode_rows",
        "_reset_spec_state_for_prefill",
        "_spec_grammar_rows_per_request",
        "_forget_finished_spec_state",
        "_structured_drafts",
        "_pending_min_tokens",
    ):
        setattr(runner, name, getattr(TTModelRunner, name).__get__(runner))
    return runner


def _drafts(**by_req_id) -> dict[str, list[int]]:
    """Drafts as the scheduler delivers them, on the ``SchedulerOutput``."""
    return {req_id: list(ids) for req_id, ids in by_req_id.items()}


def _submit(runner: SimpleNamespace, model: object, model_input) -> None:
    """Drive one decode submission, which is what calls the model."""
    runner.model = model
    runner.kv_caches = object()
    runner.request_specific_rope = False
    runner.supports_stage_outputs = False
    runner.trace_mode = "decode_only"
    runner.note_decode_layout_consumed = lambda: None
    runner.note_decode_state_slots_settled = lambda: None
    TTAsyncDecodeController(runner).submit_decode(model_input, read_from_device=True)


def _prepare(
    runner: SimpleNamespace,
    *rows: tuple[str, int, int],
    drafts: dict[str, list[int]] | None = None,
):
    """Run ``_prepare_model_inputs`` for ``(req_id, num_scheduled, num_computed)``."""
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.scheduled_spec_decode_tokens = dict(drafts or {})
    scheduler_output.num_scheduled_tokens = {r: s for r, s, _ in rows}
    scheduler_output.total_num_scheduled_tokens = sum(s for _, s, _ in rows)
    scheduler_output.scheduled_cached_reqs = CachedRequestData(
        req_ids=[r for r, *_ in rows],
        resumed_req_ids=set(),
        new_token_ids=[[] for _ in rows],
        all_token_ids={},
        new_block_ids=[None for _ in rows],
        num_computed_tokens=[c for _, _, c in rows],
        num_output_tokens=[OUTPUT_LEN for _ in rows],
    )
    return TTModelRunner._prepare_model_inputs(runner, scheduler_output, None)


def _decode(
    runner: SimpleNamespace, *req_ids: str, drafts: dict[str, list[int]] | None = None
):
    return _prepare(
        runner,
        *((r, 1, PROMPT_LEN + OUTPUT_LEN - 1) for r in req_ids),
        drafts=drafts,
    )


# endregion Test helpers

# region The candidate block


def test_decode_block_is_uniformly_wide_without_drafts():
    """A speculating launch sends 1+K columns even when no row has drafts.

    The contract makes the verify width uniform so a model needs one decode
    shape rather than two. With no drafts pending, every column past 0 is a
    padding column: ``PLACEHOLDER_TOKEN_ID`` for the token and -1 for the
    position, which is the same no-position marker a padded row carries.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    model_input = _decode(_fake_runner(batch, {"r": request}), "r")

    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 4)
    assert model_input.input_positions.shape == (MAX_NUM_REQS, 4)
    assert model_input.input_tokens[0].tolist() == [LAST_TOKEN, -1, -1, -1]
    assert model_input.input_positions[0].tolist() == [LAST_POSITION, -1, -1, -1]
    assert model_input.num_valid_drafts.tolist() == [0] * MAX_NUM_REQS
    assert model_input.accepted_counts.tolist() == [1] * MAX_NUM_REQS


def test_decode_block_carries_the_pending_drafts():
    """Columns 1..K are the row's drafts at the K positions that follow."""
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request})

    model_input = _decode(runner, "r", drafts=_drafts(r=[11, 12, 13]))

    assert model_input.input_tokens[0].tolist() == [LAST_TOKEN, 11, 12, 13]
    assert model_input.input_positions[0].tolist() == [
        LAST_POSITION,
        LAST_POSITION + 1,
        LAST_POSITION + 2,
        LAST_POSITION + 3,
    ]
    assert model_input.num_valid_drafts[0] == 3


def test_each_row_pads_at_its_own_draft_count():
    """A row short of K drafts pads only its own tail columns.

    The cap is per row and is never reduced across the batch: one request that
    carries fewer drafts, because its drafter ran out of history or a grammar
    truncated it, must not shorten any other request's speculation.
    """
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests)

    model_input = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13], b=[21]))

    assert model_input.input_tokens[0].tolist() == [LAST_TOKEN, 11, 12, 13]
    assert model_input.input_tokens[1].tolist() == [
        LAST_TOKEN,
        21,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
    ]
    assert model_input.input_positions[1].tolist() == [
        LAST_POSITION,
        LAST_POSITION + 1,
        -1,
        -1,
    ]
    assert model_input.num_valid_drafts[:2].tolist() == [3, 1]


def test_padding_rows_carry_a_valid_accepted_count():
    """Every row of the padded batch carries a count in [1, 1+K], never 0.

    A count of 0 is outside the contract's domain, and a model that reads
    ``accepted_counts - 1`` to select a candidate state slot would index -1.
    Rows past the active requests are padding, and they stand on their own
    input token, which is the count 1.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request}, accepted_counts={"r": 4})

    model_input = _decode(runner, "r")

    assert model_input.accepted_counts.tolist() == [4, 1, 1, 1]
    assert int(model_input.accepted_counts.min()) >= 1
    assert int(model_input.accepted_counts.max()) <= 1 + 3
    assert model_input.input_tokens[1].tolist() == [0, 0, 0, 0]
    assert model_input.input_positions[1].tolist() == [-1, -1, -1, -1]


def test_side_tensors_are_int32():
    """The contract's ``[B]`` side tensors are int32, which a model checks."""
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    model_input = _decode(_fake_runner(batch, {"r": request}), "r")

    assert model_input.num_valid_drafts.dtype == torch.int32
    assert model_input.accepted_counts.dtype == torch.int32


def test_the_drafts_are_padded_with_the_rows():
    """The accept walk reads drafts against the verify's own row count.

    The verify returns one row per padded decode row, so a draft block that
    stopped at the real requests could not be compared against it without a
    second row count to reconcile.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request})

    model_input = _decode(runner, "r", drafts=_drafts(r=[11, 12, 13]))

    assert model_input.draft_token_ids.shape == (MAX_NUM_REQS, 3)
    assert model_input.draft_token_ids[0].tolist() == [11, 12, 13]
    assert model_input.draft_token_ids[1].tolist() == [PLACEHOLDER_TOKEN_ID] * 3
    assert model_input.spec_mode == "argmax_ids"


# endregion The candidate block

# region Narrow decode


def test_a_draftless_step_is_an_ordinary_decode_for_a_narrow_model():
    """Nothing to verify means no verify, which is what lets the step overlap.

    A step where no row carries a draft and no row has a multi-token commit to
    resolve has nothing for a verify to do. For a model that declares
    ``supports_narrow_decode`` it runs as the ordinary decode it is: the plain
    decode's shapes, no ``spec_mode``, and neither side tensor. That is what
    makes it eligible for asynchronous overlap, which a verify never is.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request}, supports_narrow_decode=True)
    built = _count_candidate_builds(runner)

    model_input = _decode(runner, "r")

    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 1)
    assert model_input.input_positions.shape == (MAX_NUM_REQS,)
    assert model_input.spec_mode is None
    assert model_input.accepted_counts is None
    assert model_input.num_valid_drafts is None
    # The declined step: the candidate block the full build would discard is
    # not built at all, so a drafter that declines costs the builder only the
    # plain rows.
    assert built == [], "a step with nothing to verify built the candidate block"


def _count_candidate_builds(runner: SimpleNamespace) -> list:
    """Record each ``_spec_row_state`` call, the start of the full build."""
    built: list = []
    runner._spec_row_state = lambda *args: built.append(args) or (
        TTModelRunner._spec_row_state(*args)
    )
    return built


def test_a_draftless_step_still_verifies_while_a_commit_is_unresolved():
    """The one draftless step that is still a verify, and why.

    ``accepted_counts`` is how a model finds which candidate state slot its
    previous step's commit landed on. A row whose last step committed more than
    one token therefore has to be told, even on a step that drafts nothing, or
    the model continues from the wrong slot. One step resolves it: that step
    commits a single token and records a count of 1, and the step after it is
    an ordinary decode.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(
        batch,
        {"r": request},
        supports_narrow_decode=True,
        accepted_counts={"r": 3},
    )
    built = _count_candidate_builds(runner)

    model_input = _decode(runner, "r")

    assert len(built) == 1, "an unresolved commit took the declined-step path"
    assert model_input.spec_mode is not None
    assert model_input.accepted_counts.tolist()[0] == 3
    assert model_input.num_valid_drafts.tolist() == [0] * MAX_NUM_REQS
    # The wide block, with every row's draft columns padded. A model sees two
    # call shapes and no third: this one, which it already implements for a
    # step whose rows carry fewer drafts than the full width, and its own
    # ordinary decode.
    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 1 + 3)


def test_narrow_decode_widens_when_any_row_carries_a_draft():
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(
        batch,
        requests,
        supports_narrow_decode=True,
    )

    model_input = _decode(runner, "a", "b", drafts=_drafts(b=[21, 22]))

    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 4)
    assert model_input.input_tokens[1].tolist() == [
        LAST_TOKEN,
        21,
        22,
        PLACEHOLDER_TOKEN_ID,
    ]


# endregion Narrow decode

# region A request that is not speculable


def _mixed_batch(
    supports_narrow_decode: bool = True,
    accepted_counts: dict[str, int] | None = None,
    spec_ids_are_sampled: bool = False,
    device_sampled: bool = False,
) -> SimpleNamespace:
    """A greedy request and a sampled one decoding in the same batch."""
    batch = _batch()
    requests = {
        "greedy": _add_decoding_request(batch, "greedy"),
        "sampled": _add_decoding_request(batch, "sampled", temperature=1.0),
    }
    return _fake_runner(
        batch,
        requests,
        supports_narrow_decode=supports_narrow_decode,
        accepted_counts=accepted_counts,
        spec_ids_are_sampled=spec_ids_are_sampled,
        device_sampled=device_sampled,
    )


def test_a_sampled_row_turns_a_drafted_step_into_an_ordinary_decode():
    """Another row's drafts do not pull a sampled request into a verify.

    The runner asks a verify for ``argmax_ids``, which answers every row with
    the target argmax, so on a verify the sampled row would commit a greedy
    token. With the sampled row present the step is the ordinary decode
    instead: the plain shapes, no ``spec_mode``, no ``num_valid_drafts``, and
    the greedy row's drafts are dropped.
    """
    runner = _mixed_batch()

    model_input = _decode(runner, "greedy", "sampled", drafts=_drafts(greedy=[21, 22]))

    assert model_input.spec_mode is None
    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 1)
    assert model_input.input_positions.shape == (MAX_NUM_REQS,)
    assert model_input.num_valid_drafts is None
    assert model_input.draft_token_ids is None
    # Every live count is 1, so there is nothing for the model to resolve.
    assert model_input.accepted_counts is None


def test_an_unresolved_commit_reaches_the_ordinary_decode_a_sampled_row_forces():
    """The count of a multi-token commit is not lost when the step is plain.

    A verify would have resolved the greedy row's count of 3. The sampled row
    makes the step an ordinary decode, so the count travels on that call
    instead, padded with the rows, and the step then commits one token per
    row: the runner forgets the 3, and the next step reads the default of 1.
    """
    runner = _mixed_batch(accepted_counts={"greedy": 3})

    model_input = _decode(runner, "greedy", "sampled")

    assert model_input.spec_mode is None
    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 1)
    assert model_input.num_valid_drafts is None
    assert model_input.accepted_counts.dtype == torch.int32
    assert model_input.accepted_counts.tolist() == [3] + [1] * (MAX_NUM_REQS - 1)
    assert runner._req_accepted_counts == {}

    # The sampled request left. The greedy row has neither drafts nor a count
    # left to resolve, so this is an ordinary decode with no count at all.
    model_input = _decode(runner, "greedy")
    assert model_input.spec_mode is None
    assert model_input.accepted_counts is None


def test_a_sampled_row_does_not_change_a_model_that_only_verifies():
    """Without narrow decode there is no ordinary decode to fall back to.

    Such a model implements the verify shape only, so the step stays a verify.
    Keeping sampled requests off that launch is admission's job
    (``TTPlatform._reject_unsupported_speculative_request``).
    """
    runner = _mixed_batch(supports_narrow_decode=False)

    model_input = _decode(runner, "greedy", "sampled", drafts=_drafts(greedy=[21, 22]))

    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 4)


def test_a_model_that_draws_its_ids_drafts_a_sampled_row_on_a_device_sampled_step():
    """``spec_ids_are_sampled``: the id walk certifies a sampled request while
    the step samples on the device, because that model's ``argmax_ids`` verify
    returns the device sampler's draws for it. The step stays a verify with
    the sampled row inside it, its proposal publishes drafts for the request,
    and a host-sampled step (or a model without the declaration) keeps the
    ordinary decode of
    ``test_a_sampled_row_turns_a_drafted_step_into_an_ordinary_decode``.
    """
    runner = _mixed_batch(spec_ids_are_sampled=True, device_sampled=True)
    model_input = _decode(runner, "greedy", "sampled", drafts=_drafts(greedy=[21, 22]))
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 4)
    assert model_input.num_valid_drafts.tolist()[:2] == [2, 0]
    assert model_input.perform_device_sampling is True
    assert runner._request_is_speculable("sampled", True) is True
    # the proposer's offer for the sampled request stands after that step (the
    # proposal publishes under the step's own submission decision) ...
    runner._publish_draft("sampled", [31, 32], model_input.perform_device_sampling)
    assert runner._proposed_draft_token_ids["sampled"] == [31, 32]
    # ... and is withheld once the step samples on the host
    runner.check_perform_device_sampling = lambda **_: False
    model_input = _decode(runner, "greedy", "sampled", drafts=_drafts(greedy=[21, 22]))
    assert (
        model_input.spec_mode is None and model_input.perform_device_sampling is False
    )
    runner._publish_draft("sampled", [31, 32], model_input.perform_device_sampling)
    assert "sampled" not in runner._proposed_draft_token_ids
    # without the declaration a device-sampled step changes nothing
    runner = _mixed_batch(spec_ids_are_sampled=False, device_sampled=True)
    model_input = _decode(runner, "greedy", "sampled", drafts=_drafts(greedy=[21, 22]))
    assert model_input.spec_mode is None
    assert runner._request_is_speculable("sampled", True) is False
    # only the temperature rule is lifted: a penalised request stays off the
    # drafts on a device-sampled step (the draws carry no penalty history),
    # so with it in the batch the step is the ordinary decode
    batch = _batch()
    requests = {
        "greedy": _add_decoding_request(batch, "greedy"),
        "penalised": _add_decoding_request(
            batch, "penalised", temperature=1.0, presence_penalty=0.5
        ),
    }
    runner = _fake_runner(
        batch,
        requests,
        supports_narrow_decode=True,
        spec_ids_are_sampled=True,
        device_sampled=True,
    )
    assert "penalised" in runner.input_batch.presence_penalties_reqs
    assert runner._request_is_speculable("penalised", True) is False
    model_input = _decode(
        runner, "greedy", "penalised", drafts=_drafts(greedy=[21, 22])
    )
    assert model_input.spec_mode is None and model_input.perform_device_sampling is True
    runner._publish_draft("penalised", [31, 32], model_input.perform_device_sampling)
    assert "penalised" not in runner._proposed_draft_token_ids


# endregion A request that is not speculable

# region The non-speculative path


def test_a_non_speculating_decode_is_unchanged():
    """Without a plan the build is what it was: ``[B, 1]`` and no side tensors.

    ``num_speculative_tokens`` is 0 for every model shipping today, so this
    pins that the widening cannot reach them.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request}, num_speculative_tokens=0)

    model_input = _decode(runner, "r")

    assert model_input.input_tokens.shape == (MAX_NUM_REQS, 1)
    assert model_input.input_positions.shape == (MAX_NUM_REQS,)
    assert model_input.input_tokens[0].tolist() == [LAST_TOKEN]
    assert model_input.input_positions[0] == LAST_POSITION
    assert model_input.num_valid_drafts is None
    assert model_input.accepted_counts is None


def test_a_prefill_drops_stale_speculative_state():
    """A prefilling row's pending drafts are dropped and its count reset to 1.

    A request resumed from preemption replays its own history, so drafts
    proposed against the pre-preemption state no longer sit at the positions
    they were drafted for. A prefill build carries no candidate block, so the
    side tensors are absent from it.
    """
    batch = _batch()
    request = _request("r", num_computed_tokens=0)
    batch.add_request(request)
    accepted_counts = {"r": 3}
    runner = _fake_runner(batch, {"r": request}, accepted_counts=accepted_counts)

    model_input = _prepare(runner, ("r", PROMPT_LEN, 0), drafts=_drafts(r=[11, 12, 13]))

    assert model_input.prompt_lens.tolist() == [PROMPT_LEN]
    assert model_input.num_valid_drafts is None
    assert model_input.accepted_counts is None
    # Dropping the entry is what restores the default count of 1.
    assert "r" not in accepted_counts


# endregion The non-speculative path

# region State ownership


def test_state_follows_the_request_across_a_condense():
    """A request's state is keyed by its id, so a row move cannot lose it.

    ``condense`` moves a surviving request into a lower row when an earlier one
    finishes. Holding the accepted count and the drafts by row would hand the
    moved request whatever the row it moved into used to carry.
    """
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests, accepted_counts={"b": 2})

    removed = batch.remove_request("a")
    batch.condense([removed])
    del requests["a"]

    model_input = _decode(runner, "b", drafts=_drafts(b=[21, 22, 23]))

    assert model_input.row_req_ids == ["b"]
    assert model_input.input_tokens[0].tolist() == [LAST_TOKEN, 21, 22, 23]
    assert model_input.accepted_counts[0] == 2


def test_state_survives_a_request_being_unscheduled_for_one_step():
    """A running request the scheduler skips for one step keeps its state.

    ``_update_states`` removes every request absent from a step's scheduled set
    and keeps its cached state, because a running request may simply be hidden
    for that step rather than preempted. Only an explicit preemption releases
    the model's candidate state, so a request that comes back must still be
    told which candidate its last step committed from: losing the count would
    have the model continue from the wrong candidate and corrupt its output
    with no error anywhere.
    """
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests, accepted_counts={"b": 3})

    # "b" is hidden for one step: out of the persistent batch and back in.
    removed = batch.remove_request("b")
    batch.condense([removed])
    batch.add_request(requests["b"])

    model_input = _decode(runner, "a", "b", drafts=_drafts(b=[21, 22, 23]))

    row = model_input.row_req_ids.index("b")
    assert model_input.accepted_counts[row] == 3
    assert model_input.input_tokens[row].tolist() == [LAST_TOKEN, 21, 22, 23]


def test_a_reused_row_does_not_inherit_another_request_s_state():
    """A new request in a freed row starts from the post-prefill default.

    Nothing writes an entry for a request that has not speculated, so the
    absence of one is the default rather than a stale neighbour's drafts.
    """
    batch = _batch()
    request_a = _add_decoding_request(batch, "a")
    accepted_counts = {"a": 4}
    del request_a

    batch.remove_request("a")
    accepted_counts.pop("a")  # what the prune does once "a" has finished
    request_b = _add_decoding_request(batch, "b")

    model_input = _decode(
        _fake_runner(batch, {"b": request_b}, accepted_counts=accepted_counts), "b"
    )

    assert model_input.accepted_counts[0] == 1
    assert model_input.num_valid_drafts[0] == 0
    assert model_input.input_tokens[0].tolist() == [
        LAST_TOKEN,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
    ]


def test_more_drafts_than_the_block_can_carry_is_refused():
    """A row cannot hold more pending drafts than the block has columns.

    The runner writes this store itself, so an overflow is a drafter bug rather
    than an input to tolerate. Truncating would hide it and silently forfeit
    the speculation that overflowed.
    """
    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request})

    with pytest.raises(RuntimeError, match="above the block's 3"):
        _decode(runner, "r", drafts=_drafts(r=[11, 12, 13, 14]))


def test_the_drafts_come_from_the_scheduler_and_not_from_the_runner():
    """Only the scheduler's drafts are verified, and no others.

    A proposer reports its drafts through ``take_draft_token_ids``; upstream's
    ``Scheduler`` then stores them on the request, truncates them to the token
    budget it can schedule, and runs them through the grammar for a request
    using structured output. What survives arrives as
    ``SchedulerOutput.scheduled_spec_decode_tokens``. Verifying a
    runner-private copy instead would bypass both the budget and the grammar,
    and grammar truncation is the reason a row's draft count is per row rather
    than batch-wide.

    So a step that schedules no drafts for a request verifies none for it, even
    if that request speculated on the step before.
    """
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests, accepted_counts={"a": 2, "b": 2})

    first = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13], b=[21, 22, 23]))
    assert first.num_valid_drafts[:2].tolist() == [3, 3]

    # The scheduler drops "b"'s drafts, as it does for a prefill chunk or when
    # a grammar rejects every one of them.
    second = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13]))

    row_a = second.row_req_ids.index("a")
    row_b = second.row_req_ids.index("b")
    assert int(second.num_valid_drafts[row_a]) == 3
    assert int(second.num_valid_drafts[row_b]) == 0
    assert second.input_tokens[row_b].tolist() == [
        LAST_TOKEN,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
    ]
    # The count is the runner's and is untouched by the scheduler dropping drafts.
    assert int(second.accepted_counts[row_b]) == 2


# endregion State ownership

# region Conformance


def test_the_contract_model_accepts_the_built_block():
    """A contract-conformant model verifies what the builder produced.

    ``FakeSpecModel.decode_forward`` raises on every input the contract
    forbids: a non-uniform width, a ``num_valid_drafts`` outside [0, K], an
    ``accepted_counts`` outside [1, 1+K] or of the wrong dtype. Feeding it the
    built tensors, padding rows included, is what makes the build conformant
    rather than merely self-consistent.
    """
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests, accepted_counts={"a": 2})

    model_input = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13], b=[21]))

    model = FakeSpecModel()
    verify = model.decode_forward(
        tokens=model_input.input_tokens,
        start_pos=model_input.input_positions,
        num_valid_drafts=model_input.num_valid_drafts,
        accepted_counts=model_input.accepted_counts,
        spec_mode=ACCEPT_MODE_ARGMAX_IDS,
    )

    assert verify.argmax_ids.shape == (MAX_NUM_REQS, 4)
    # Column j is the choice draft j has to match, so a row the stand-in agrees
    # with returns its own drafts. Row 0 drafted 3 and all three stand; row 1
    # drafted 1, so only its column 0 is a real candidate.
    assert verify.argmax_ids[0, :3].tolist() == [11, 12, 13]
    assert verify.argmax_ids[1, 0] == 21


def test_the_side_tensors_reach_the_model_s_decode_forward():
    """The two ``[B]`` tensors must cross the runner-to-model boundary.

    Building them onto ``TTModelInput`` is not enough: every decode submission,
    synchronous and asynchronous alike, goes through
    ``TTAsyncDecodeController.submit_decode``, which assembles the kwargs the
    model is actually called with. A model implementing the contract cannot
    mask its padded candidates or advance to the accepted prefix without both.
    """
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            # A verify's own return type, because the submission boundary
            # requires one of every step that sends ``spec_mode``. A recording
            # stub that answered with a plain decode's tensor would be
            # refused there and never record anything.
            return VerifyOutput(
                spec_mode=kwargs["spec_mode"],
                argmax_ids=torch.zeros(kwargs["tokens"].shape, dtype=torch.int32),
            )

    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests, accepted_counts={"a": 2})
    model_input = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13]))

    _submit(runner, Model(), model_input)

    assert torch.equal(calls[0]["num_valid_drafts"], model_input.num_valid_drafts)
    assert torch.equal(calls[0]["accepted_counts"], model_input.accepted_counts)


def test_a_declaring_model_gets_each_row_s_remaining_output_tokens():
    """``decode_output_budgets``: ``max_tokens`` minus the output so far, per row.

    A verify and an ordinary decode carry ``output_budgets`` alike: int32
    ``[B]``, -1 on a padding row and for a request without a limit. A model
    that does not declare it keeps its call shape.
    """
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            if "spec_mode" not in kwargs:
                return torch.zeros((MAX_NUM_REQS, 1))
            return VerifyOutput(
                spec_mode=kwargs["spec_mode"],
                argmax_ids=torch.zeros(kwargs["tokens"].shape, dtype=torch.int32),
            )

    batch = _batch()
    requests = {r: _add_decoding_request(batch, r) for r in ("a", "b", "c")}
    requests["a"].sampling_params.max_tokens = OUTPUT_LEN + 40
    requests["b"].sampling_params.max_tokens = OUTPUT_LEN  # spent: nothing left
    requests["c"].sampling_params.max_tokens = None
    expected = [40, 0, -1] + [-1] * (MAX_NUM_REQS - 3)

    runner = _fake_runner(batch, requests)
    _submit(runner, Model(), _decode(runner, "a", "b", "c"))
    assert "output_budgets" not in calls[-1]

    runner.decode_output_budgets = True
    verify = _decode(runner, "a", "b", "c", drafts=_drafts(a=[11, 12, 13]))
    _submit(runner, Model(), verify)
    assert calls[-1]["spec_mode"] is not None
    assert calls[-1]["output_budgets"].dtype == torch.int32
    assert calls[-1]["output_budgets"].tolist() == expected

    plain = _fake_runner(batch, requests, num_speculative_tokens=0)
    plain.decode_output_budgets = True
    _submit(plain, Model(), _decode(plain, "a", "b", "c"))
    assert "spec_mode" not in calls[-1]
    assert calls[-1]["output_budgets"].tolist() == expected


def test_a_non_speculating_decode_sends_no_side_tensors():
    """A model that never speculates keeps the call shape it has today."""
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((MAX_NUM_REQS, 1))

    batch = _batch()
    request = _add_decoding_request(batch, "r")
    runner = _fake_runner(batch, {"r": request}, num_speculative_tokens=0)
    model_input = _decode(runner, "r")

    _submit(runner, Model(), model_input)

    assert "num_valid_drafts" not in calls[0]
    assert "accepted_counts" not in calls[0]


def test_an_ordinary_decode_carries_an_unresolved_count_alone():
    """The count reaches ``decode_forward`` without the verify's arguments.

    ``spec_mode`` and ``num_valid_drafts`` are what make a call a verify, so an
    ordinary decode that carried either would be read as one.
    """
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((MAX_NUM_REQS, 1))

    runner = _mixed_batch(accepted_counts={"greedy": 3})
    model_input = _decode(runner, "greedy", "sampled")

    _submit(runner, Model(), model_input)

    assert "spec_mode" not in calls[0]
    assert "num_valid_drafts" not in calls[0]
    assert torch.equal(calls[0]["accepted_counts"], model_input.accepted_counts)


# endregion Conformance


def test_the_runner_only_truncates_a_proposal_before_the_verify():
    """A model may answer a verify from a result it computed at proposal time
    (SPEC_DECODE_CONTRACT.md 4a). That holds only if the block it is sent is a
    prefix of what it proposed: the runner copies scheduled ids unchanged and,
    on the asynchronous path, trims the retained proposal to the reservation."""
    drafts, num_valid, counts = TTModelRunner._spec_row_state(
        {"a": 3}, {"a": [11, 12, 13]}, ["a", "b"], 5
    )
    assert drafts[0].tolist() == [
        11,
        12,
        13,
        PLACEHOLDER_TOKEN_ID,
        PLACEHOLDER_TOKEN_ID,
    ]
    assert drafts[1].tolist() == [PLACEHOLDER_TOKEN_ID] * 5
    assert num_valid.tolist() == [3, 0]
    assert counts.tolist() == [3, 1]

    runner = SimpleNamespace(
        async_decode_scheduling=True,
        _proposed_draft_token_ids={"a": [21, 22, 23, 24, 25], "b": [31, 32]},
    )
    runner._drafts_to_verify = TTModelRunner._drafts_to_verify.__get__(runner)
    reserved = SimpleNamespace(
        scheduled_spec_decode_tokens={
            "a": [PLACEHOLDER_TOKEN_ID] * 3,  # a shorter reservation truncates
            "b": [],  # nothing reserved: nothing verified, proposal spent
        }
    )
    assert runner._drafts_to_verify(reserved, ["a", "b"]) == {"a": [21, 22, 23]}
    assert runner._proposed_draft_token_ids == {}
