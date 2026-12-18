# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks deferred device sampling of structured decode, and its failures.

vLLM builds the grammar mask after ``execute_model`` submits the forward. So the
runner submits ``decode_forward(defer_device_sampling=True)`` there, and samples
with ``sample_deferred_decode`` in ``sample_tokens`` once the mask arrives. Each
step's sample must get that step's mask, before token extraction. A failure
after submission poisons the runner: every later step raises.
"""

from collections import deque
from dataclasses import replace
from functools import partial
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from tests.support.device_grammar import (
    VOCAB_WORDS,
    deferred_submission,
    grammar,
    model_input,
    request_state,
    sync_forward,
)
from vllm_tt_plugin.async_decode import (
    AsyncTTModelRunnerOutput,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.model_input import TTModelInput
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.spec_decode import ACCEPT_MODE_ARGMAX_IDS


class TestStepOrder:
    """Checks that the forward runs first and sampling waits for the grammar."""

    def test_sample_tokens_pairs_each_forward_with_its_grammar(self) -> None:
        """Pending samples run first-in, first-out with the grammar passed in."""
        seen: list[tuple[str, object]] = []

        def finisher(tag: str, grammar_output: object) -> str:
            """Record the grammar given to this forward's sampler."""
            seen.append((tag, grammar_output))
            return tag

        runner = SimpleNamespace(
            _pending_samples=deque(
                [partial(finisher, "first"), partial(finisher, "second")]
            )
        )

        assert TTModelRunner.sample_tokens(runner, "grammar-A") == "first"
        assert TTModelRunner.sample_tokens(runner, "grammar-B") == "second"
        assert seen == [("first", "grammar-A"), ("second", "grammar-B")]
        assert not runner._pending_samples

    @pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
    def test_forward_runs_before_the_grammar_arrives(
        self, async_scheduling: bool
    ) -> None:
        """``execute_model`` submits without a mask; ``sample_tokens`` samples."""
        events: list[str] = []
        deferred_input = model_input(
            perform_device_sampling=True, defer_device_sampling=True
        )
        fwd = replace(
            sync_forward(deferred_input),
            perform_device_sampling=True,
            decode_submission=SimpleNamespace(stage_outputs=None),
        )

        def build_model_input(_scheduler_output: object) -> TTModelInput:
            """Build the step input."""
            events.append("build")
            return deferred_input

        def forward(received_input):
            """Submit the forward without a mask."""
            assert received_input.grammar_bitmask == [None]
            events.append("forward")
            return fwd

        def sample_sync(received_fwd):
            """Sample on device with the attached mask."""
            assert received_fwd.model_input.grammar_bitmask[0] is not None
            events.append("device-sample")
            return [torch.tensor([[42]], dtype=torch.int32)], [None]

        runner = SimpleNamespace(
            async_decode=SimpleNamespace(
                can_attempt_steady_decode_from_scheduler=lambda _output: False,
                must_drain_pending_async_steps=lambda *_args: False,
                wait_for_all_pending_async_steps=lambda: events.append("drain"),
                complete_deferred_device_sampling=(
                    lambda _submission, model_input, **_kwargs: sample_sync(
                        replace(fwd, model_input=model_input)
                    )[0][0]
                ),
                submit_async_decode=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError("structured device sampling must not overlap")
                ),
            ),
            async_decode_scheduling=async_scheduling,
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
            input_batch=SimpleNamespace(req_ids=["req-0"], num_reqs=1),
            _pending_samples=deque(),
            build_model_input=build_model_input,
            _forward_with_model_input=forward,
            _sample_sync_forward=sample_sync,
            apply_and_build_runner_output=lambda sampled, _logprobs, **_kwargs: sampled,
            defer_state_apply_and_build_runner_output=(
                lambda sampled, _logprobs, **_kwargs: sampled
            ),
            _num_speculative_tokens=0,
        )
        for name in (
            "_grammar_bitmask_for_input",
            "_apply_grammar_to_input",
            "_finish_front_packed_sync",
        ):
            setattr(runner, name, partial(getattr(TTModelRunner, name), runner))

        assert TTModelRunner.execute_model(runner, SimpleNamespace()) is None
        assert events == ["build", "drain", "forward"]

        output = TTModelRunner.sample_tokens(runner, grammar(1))

        assert events == ["build", "drain", "forward", "device-sample"]
        assert output.tolist() == [[42]]

    def test_front_packed_applies_grammar_before_sampling(self) -> None:
        """The non-DP finisher attaches the mask, samples, then builds output."""
        order: list[str] = []
        bitmask = torch.tensor([[1, 2]], dtype=torch.int32)

        def apply_grammar(received_input, _grammar_output):
            """Attach the mask."""
            order.append("grammar")
            return replace(received_input, grammar_bitmask=[bitmask])

        def sample_sync(fwd):
            """Sample from the masked input."""
            order.append("sample")
            assert fwd.model_input.grammar_bitmask[0] is bitmask
            return [torch.tensor([[42]], dtype=torch.int32)], []

        def build_output(sampled, logprobs, **_kwargs):
            """Build the step output."""
            order.append("build")
            return SimpleNamespace(sampled=sampled, logprobs=logprobs)

        runner = SimpleNamespace(
            _apply_grammar_to_input=apply_grammar,
            _sample_sync_forward=sample_sync,
            apply_and_build_runner_output=build_output,
            _num_speculative_tokens=0,
        )

        output = TTModelRunner._finish_front_packed_sync(
            runner, grammar(1), fwd=sync_forward(model_input())
        )

        assert order == ["grammar", "sample", "build"]
        assert output.sampled.tolist() == [[42]]

    def test_front_packed_defers_state_under_an_async_scheduler(self) -> None:
        """Without device async decode, vLLM's async scheduler still defers state.

        Contract-v0 standard DP disables device async decode, but the engine
        still uses ``AsyncScheduler`` placeholder accounting.
        """
        order: list[str] = []

        def defer_output(sampled, _logprobs, **kwargs):
            """Build the output with deferred runner state."""
            order.append("defer")
            assert kwargs["req_ids"] == ["req-0"]
            return SimpleNamespace(sampled=sampled)

        runner = SimpleNamespace(
            scheduler_config=SimpleNamespace(async_scheduling=True),
            async_decode_scheduling=False,
            input_batch=SimpleNamespace(req_ids=["req-0"], num_reqs=1),
            _apply_grammar_to_input=lambda received_input, *_a, **_k: (
                order.append("grammar") or received_input
            ),
            _sample_sync_forward=lambda _fwd: (
                order.append("sample") or [torch.tensor([[42]], dtype=torch.int32)],
                [],
            ),
            defer_state_apply_and_build_runner_output=defer_output,
            apply_and_build_runner_output=lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("async scheduler output must defer runner state")
            ),
        )

        output = TTModelRunner._finish_front_packed_sync(
            runner, grammar(1), fwd=sync_forward(model_input())
        )

        assert order == ["grammar", "sample", "defer"]
        assert output.sampled.tolist() == [[42]]

    def test_front_packed_without_a_forward_builds_empty_output(self) -> None:
        """A step that submitted nothing builds an empty output."""
        captured: dict[str, object] = {}

        def build_output(sampled, logprobs, **_kwargs):
            """Record the sampled tokens and logprobs."""
            captured.update(sampled=sampled, logprobs=logprobs)
            return "empty"

        runner = SimpleNamespace(apply_and_build_runner_output=build_output)

        assert (
            TTModelRunner._finish_front_packed_sync(runner, None, fwd=None) == "empty"
        )
        assert captured["sampled"].numel() == 0
        assert captured["logprobs"] is None

    def test_lane_orders_request_ids_by_scheduled_row(self) -> None:
        """The lane finisher reports request IDs in scheduled-row order."""
        order: list[str] = []
        captured: dict[str, list[str]] = {}

        def apply_grammar(received_input, _grammar_output):
            """Attach the mask."""
            order.append("grammar")
            return received_input

        def extract_output(
            _runner, _tt_out, _tt_log_probs, _model_input, _rows, *, is_decode
        ):
            """Return one token per scheduled row."""
            order.append("extract")
            return torch.tensor([[11], [12]], dtype=torch.int32), None

        def build_output(sampled, _logprobs, *, req_ids):
            """Record the reported request IDs."""
            order.append("build")
            captured["req_ids"] = req_ids
            return SimpleNamespace(sampled=sampled)

        runner = SimpleNamespace(
            _apply_grammar_to_input=apply_grammar,
            lane_batch=SimpleNamespace(
                extract_output=extract_output, req_ids={4: "req-d", 1: "req-a"}
            ),
            apply_and_build_runner_output=build_output,
            _num_speculative_tokens=0,
        )

        output = TTModelRunner._finish_lane_sync(
            runner,
            grammar(1),
            tt_out=object(),
            tt_log_probs=None,
            model_input=model_input(
                grammar_row_req_ids=(None, "req-a", None, None, "req-d")
            ),
            scheduled_rows=[4, 1],
            is_decode=True,
        )

        assert order == ["grammar", "extract", "build"]
        assert captured["req_ids"] == ["req-d", "req-a"]
        assert output.sampled.tolist() == [[11], [12]]


class TestDeferredSample:
    """Checks that the deferred sample gets its submission and mask once."""

    @pytest.mark.parametrize("layout", ["front-packed", "lane"])
    def test_sample_consumes_the_mask_before_extraction(self, layout: str) -> None:
        """The model samples with the mask; extraction sees a plain decode."""
        bitmask = torch.tensor([[3, 4]], dtype=torch.int32)
        submission = object()
        seen: dict[str, object] = {}

        def complete_deferred(received_submission, received_input):
            """Record the submission and mask given to the model sampler."""
            seen["submission"] = received_submission
            seen["bitmask"] = received_input.grammar_bitmask[0]
            return SimpleNamespace(tt_out=torch.tensor([[42]]), tt_log_probs=None)

        def check_extraction_input(received_input):
            """Extraction must not see a mask or a pending deferred sample."""
            assert received_input.grammar_bitmask == [None]
            assert received_input.defer_device_sampling is False

        runner = SimpleNamespace(
            async_decode=SimpleNamespace(
                complete_deferred_device_sampling=complete_deferred
            ),
            async_decode_scheduling=False,
            _num_speculative_tokens=0,
        )
        deferred_input = model_input(
            perform_device_sampling=True,
            grammar_bitmask=[bitmask],
            defer_device_sampling=True,
        )

        if layout == "front-packed":

            def get_output_tokens(**kwargs):
                """Extract the sampled tokens."""
                check_extraction_input(kwargs["model_input"])
                return [kwargs["tt_out"]], [None]

            runner._get_output_tokens = get_output_tokens
            sampled, _ = TTModelRunner._sample_sync_forward(
                runner,
                replace(
                    sync_forward(deferred_input),
                    perform_device_sampling=True,
                    decode_submission=submission,
                ),
            )
            tokens = sampled[0]
        else:

            def extract_output(
                _runner, tt_out, _log_probs, received_input, _rows, *, is_decode
            ):
                """Extract the sampled tokens per slot."""
                assert is_decode
                check_extraction_input(received_input)
                return tt_out, None

            runner._apply_grammar_to_input = lambda received_input, *_a, **_k: (
                received_input
            )
            runner.lane_batch = SimpleNamespace(
                extract_output=extract_output, req_ids={0: "req-0"}
            )
            runner.apply_and_build_runner_output = (
                lambda sampled, _logprobs, **_kwargs: sampled
            )
            tokens = TTModelRunner._finish_lane_sync(
                runner,
                grammar(1),
                tt_out=object(),
                tt_log_probs=None,
                model_input=deferred_input,
                scheduled_rows=[0],
                is_decode=True,
                decode_submission=submission,
            )

        assert seen == {"submission": submission, "bitmask": bitmask}
        assert tokens.tolist() == [[42]]

    @pytest.mark.parametrize("read_mode", ["sync", "async", "async-failure"])
    def test_controller_samples_with_the_mask_and_reads_tokens(
        self, monkeypatch: pytest.MonkeyPatch, read_mode: str
    ) -> None:
        """``complete_deferred_device_sampling`` samples once, then reads back.

        Sync reads tokens with blocking host conversion. Async starts readback
        and returns an output that waits for the transfer once, reuses the
        result, and repeats a transfer error.
        """
        calls: list[tuple[object, object, torch.Tensor]] = []
        events: list[str] = []
        transfer_complete = Event()
        device_tokens = object()
        sampled = torch.tensor([[17]], dtype=torch.int32)

        def sample_deferred_decode(tt_out, *, sampling_params, grammar_bitmask):
            """Record the sampler inputs; return tokens still on device."""
            calls.append((tt_out, sampling_params, grammar_bitmask))
            events.append("sample")
            return device_tokens

        def read_decode_output(output, *, async_read):
            """Start an async copy of the sampled tokens."""
            assert output is device_tokens
            assert async_read
            events.append("readback-started")
            return sampled, [transfer_complete]

        def wait_for_transfer(event):
            """Wait for the copy; fail it in ``async-failure`` mode."""
            assert event is transfer_complete
            assert event.is_set(), "output was read before the transfer finished"
            events.append("readback-finished")
            if read_mode == "async-failure":
                raise RuntimeError("Token transfer failed.")

        def process_decode_output_host(output, *, is_tokens):
            """Copy the sampled tokens to host, blocking."""
            assert output is device_tokens
            assert is_tokens
            events.append("blocking-host-conversion")
            return sampled

        runner = SimpleNamespace(
            model=SimpleNamespace(
                sample_deferred_decode=sample_deferred_decode,
                read_decode_output=read_decode_output,
                process_decode_output_host=process_decode_output_host,
            ),
            _steady_decode_lock=Lock(),
            async_decode_scheduling=True,
            trace_mode="none",
            _pending_async_steps=deque(),
            _pending_async_overlap_ok=deque(),
            _completed_decode_steps=deque(),
            _tt_committed_width=lambda _tokens: 1,
            _num_speculative_tokens=0,
            _get_output_tokens=lambda **kwargs: ([kwargs["tt_out"]], [None]),
            requests={"req-0": request_state("req-0")},
        )
        runner._build_runner_output = partial(
            TTModelRunner._build_runner_output, runner
        )
        runner._poison_device_grammar = partial(
            TTModelRunner._poison_device_grammar, runner
        )
        monkeypatch.setattr(
            "vllm_tt_plugin.async_decode.ttnn.event_synchronize", wait_for_transfer
        )
        controller = TTAsyncDecodeController(runner)
        submission = deferred_submission(1)
        bitmask = torch.tensor([[5, 6]], dtype=torch.int32)

        finalized = controller.complete_deferred_device_sampling(
            submission,
            model_input(
                perform_device_sampling=True,
                grammar_bitmask=[bitmask],
                defer_device_sampling=True,
            ),
            async_read=read_mode != "sync",
        )

        assert calls == [
            (submission.tt_out, submission.device_sampling_params, bitmask)
        ]
        assert controller.device_grammar_sample_count == 1

        if read_mode == "sync":
            assert events == ["sample", "blocking-host-conversion"]
            assert finalized.tt_out is sampled
            return

        assert isinstance(finalized, AsyncTTModelRunnerOutput)
        assert events == ["sample", "readback-started"]
        assert not finalized.is_resolved(), "output resolved before readback ended"

        transfer_complete.set()
        if read_mode == "async-failure":
            for _ in range(2):
                with pytest.raises(RuntimeError, match="Token transfer failed."):
                    finalized.get_output()
            assert not runner._completed_decode_steps
        else:
            output = finalized.get_output()
            assert output.sampled_token_ids == [[17]]
            assert output.req_ids == ["req-0"]
            assert finalized.get_output() is output
            assert len(runner._completed_decode_steps) == 1

        assert events == ["sample", "readback-started", "readback-finished"]

    @pytest.mark.parametrize("structured", [True, False], ids=["grammar", "no-grammar"])
    def test_token_masked_verify_samples_once_under_both_masks(
        self, structured: bool
    ) -> None:
        """An async token-masked verify samples at ``sample_tokens``, once.

        The grammar mask is ANDed with the step's static token mask. A
        structured row whose drafts were not handed over walks with no drafts.
        Without a grammar, the static mask and the submitted drafts are used.
        """
        static_mask = torch.full((2, 2, VOCAB_WORDS), -1, dtype=torch.int32)
        static_mask[1, :, 0] = 0b011
        grammar_mask = torch.full((2, 2, VOCAB_WORDS), -1, dtype=torch.int32)
        grammar_mask[0, :, 0] = 0b101
        samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        wrapper = SimpleNamespace(
            sample_deferred=lambda mask, drafts: samples.append((mask, drafts)),
            set_grammar_bitmask=lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("a deferred verify samples instead of attaching")
            ),
        )
        runner = SimpleNamespace(
            vocab_size=32 * VOCAB_WORDS,
            _grammar_bitmask_for_input=lambda *_a, **_k: (
                grammar_mask if structured else None
            ),
        )
        runner._grammar_validated_drafts = partial(
            TTModelRunner._grammar_validated_drafts, runner
        )
        verify_input = model_input(
            input_tokens=torch.zeros((2, 2), dtype=torch.int32),
            row_req_ids=["req-0", "req-1"],
            spec_mode=ACCEPT_MODE_ARGMAX_IDS,
            defer_device_sampling=True,
            spec_token_mask=static_mask,
            num_valid_drafts=torch.tensor([1, 1]),
        )
        wrapper.model_input = verify_input

        result = TTModelRunner._finish_async_decode(
            runner,
            grammar(1) if structured else None,
            wrapper=wrapper,
            model_input=verify_input,
        )

        assert result is wrapper
        [(mask, drafts)] = samples
        if structured:
            assert mask[:, :, 0].tolist() == [[0b101, 0b101], [0b011, 0b011]]
            assert drafts.tolist() == [0, 1]
        else:
            assert torch.equal(mask, static_mask)
            assert drafts.tolist() == [1, 1]


class TestFailure:
    """Checks that a failure after deferred submission stops the runner."""

    def test_poisoned_runner_rejects_later_steps(self) -> None:
        """After a failure, ``execute_model`` and ``sample_tokens`` raise."""
        runner = SimpleNamespace(_pending_samples=deque())

        TTModelRunner._poison_device_grammar(runner)

        with pytest.raises(RuntimeError, match="reconstruct the model runner"):
            TTModelRunner.execute_model(runner, SimpleNamespace())
        with pytest.raises(RuntimeError, match="reconstruct the model runner"):
            TTModelRunner.sample_tokens(runner, None)

    def test_front_packed_mask_failure_poisons(self) -> None:
        """A mask reorder error after deferred submission poisons the runner."""
        poisoned: list[bool] = []
        runner = SimpleNamespace(
            _apply_grammar_to_input=lambda *_a, **_k: (_ for _ in ()).throw(
                RuntimeError("missing grammar row")
            ),
            _poison_device_grammar=lambda: poisoned.append(True),
        )
        fwd = sync_forward(
            model_input(
                perform_device_sampling=True,
                defer_device_sampling=True,
                structured_output_req_ids=frozenset({"req-0"}),
            )
        )

        with pytest.raises(RuntimeError, match="missing grammar row"):
            TTModelRunner._finish_front_packed_sync(runner, grammar(1), fwd=fwd)

        assert poisoned == [True]

    @pytest.mark.parametrize(
        ("defer_device_sampling", "poisoned"),
        [(True, [True]), (False, [])],
        ids=["token-masked", "not-deferred"],
    )
    def test_async_verify_mask_failure_poisons_only_when_deferred(
        self, defer_device_sampling: bool, poisoned: list[bool]
    ) -> None:
        """A failed mask reorder poisons only a verify that deferred sampling.

        A token-masked verify's forward has already run, so the failure is
        terminal. A verify that did not defer has no payload waiting.
        """
        calls: list[bool] = []
        runner = SimpleNamespace(
            _grammar_bitmask_for_input=lambda *_a, **_k: (_ for _ in ()).throw(
                RuntimeError("missing grammar row")
            ),
            _poison_device_grammar=lambda: calls.append(True),
        )

        with pytest.raises(RuntimeError, match="missing grammar row"):
            TTModelRunner._finish_async_decode(
                runner,
                grammar(1),
                wrapper=SimpleNamespace(),
                model_input=model_input(
                    spec_mode=ACCEPT_MODE_ARGMAX_IDS,
                    defer_device_sampling=defer_device_sampling,
                ),
            )

        assert calls == poisoned

    @pytest.mark.parametrize(
        ("grammar_bitmask", "sampler_output", "error"),
        [
            (None, AssertionError, "without a sample-time grammar"),
            (
                torch.full((1, VOCAB_WORDS), -1, dtype=torch.int32),
                None,
                "produced no output",
            ),
        ],
        ids=["missing-grammar", "no-output"],
    )
    def test_controller_failure_invalidates_the_decode_chain(
        self,
        grammar_bitmask: torch.Tensor | None,
        sampler_output: type[Exception] | None,
        error: str,
    ) -> None:
        """A missing mask or no sampled output poisons and breaks the chain.

        With a missing mask the model sampler must not run at all.
        """
        poisoned: list[bool] = []

        def sample_deferred_decode(*_args, **_kwargs):
            """Return nothing, or fail if the sampler must not run."""
            if sampler_output is AssertionError:
                raise AssertionError("device sampler must not run without grammar")
            return sampler_output

        runner = SimpleNamespace(
            model=SimpleNamespace(sample_deferred_decode=sample_deferred_decode),
            _poison_device_grammar=lambda: poisoned.append(True),
        )
        controller = TTAsyncDecodeController(runner)
        controller._decode_chain_valid = True
        controller._submitted_page_tables = (torch.zeros((1, 1)),)

        with pytest.raises(RuntimeError, match=error):
            controller.complete_deferred_device_sampling(
                deferred_submission(1),
                model_input(
                    perform_device_sampling=True,
                    grammar_bitmask=[grammar_bitmask],
                    defer_device_sampling=True,
                    structured_output_req_ids=(
                        frozenset({"req-0"}) if grammar_bitmask is None else frozenset()
                    ),
                ),
            )

        assert controller._decode_chain_valid is False
        assert controller._submitted_page_tables is None
        assert poisoned == [True]

    def test_device_tokens_without_a_readback_hook_poison(self) -> None:
        """Async readback needs ``read_decode_output`` or host tokens.

        A sampler that returns device tokens from a model without
        ``read_decode_output`` poisons the runner and breaks the chain.
        """
        poisoned: list[bool] = []
        runner = SimpleNamespace(
            model=SimpleNamespace(sample_deferred_decode=lambda *_a, **_k: object()),
            _poison_device_grammar=lambda: poisoned.append(True),
        )
        controller = TTAsyncDecodeController(runner)
        controller._decode_chain_valid = True

        with pytest.raises(AttributeError, match="read_decode_output"):
            controller.complete_deferred_device_sampling(
                deferred_submission(1),
                model_input(
                    perform_device_sampling=True,
                    grammar_bitmask=[torch.full((1, VOCAB_WORDS), -1)],
                    defer_device_sampling=True,
                ),
                async_read=True,
            )

        assert controller._decode_chain_valid is False
        assert poisoned == [True]
