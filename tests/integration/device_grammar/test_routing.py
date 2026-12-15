# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks when the runner samples structured decode with device grammar.

``TTPlatform.check_and_update_config`` validates and stores the declared
capability at startup. ``TTModelRunner.__init__`` keeps host grammar when the
launch cannot run it on device, ``TTModelRunner.load_model`` when the loaded
model cannot serve a mask, and ``TTModelRunner.check_perform_device_sampling``
routes each step. The load and step checks use fake runners that carry only
the attributes they read.
"""

import logging
from functools import partial
from types import SimpleNamespace

import pytest
from vllm.config import ModelConfig, VllmConfig
from vllm.sampling_params import SamplingParams

from tests.support.device_grammar import build_lane_decode, request_state
from tests.support.platform import LOCAL_MODEL_CONFIG, StubModel, stub_model_resolution
from tests.support.sampling_routing import routing_runner
from vllm_tt_plugin import model_runner
from vllm_tt_plugin.config import get_tt_supports_device_grammar
from vllm_tt_plugin.model_runner import TTModelRunner

DEVICE_GRAMMAR = {"supports_sample_on_device": True, "supports_device_grammar": True}
"""Capabilities of a model that serves device grammar."""


class TestStartup:
    """Checks the platform hook's validation of ``supports_device_grammar``."""

    def test_declared_capability_is_stored(self) -> None:
        """A model that samples on device may declare device grammar."""
        config = _start(DEVICE_GRAMMAR)

        assert get_tt_supports_device_grammar(config)

    @pytest.mark.parametrize(
        ("model_capabilities", "message"),
        [
            (
                {"supports_device_grammar": True},
                "without model_capabilities\\['supports_sample_on_device'\\]",
            ),
            (
                {**DEVICE_GRAMMAR, "output_tokens_per_step": 2},
                "block-output models",
            ),
        ],
        ids=["no-device-sampling", "block-output"],
    )
    def test_unsupported_declaration_fails(
        self, model_capabilities: dict[str, object], message: str
    ) -> None:
        """Device grammar needs device sampling and one token per step."""
        with pytest.raises(ValueError, match=message):
            _start(model_capabilities)


class TestRunnerSetup:
    """Checks when a new runner keeps the declared device grammar."""

    @pytest.mark.parametrize(
        ("trace_mode", "enable_model_warmup", "sample_on_device_mode", "expected"),
        [
            ("none", False, "all", True),
            ("all", True, "all", True),
            ("all", False, "all", False),
            ("none", False, None, False),
        ],
        ids=[
            "untraced",
            "traced-after-warmup",
            "traced-without-warmup",
            "host-sampling",
        ],
    )
    def test_runner_keeps_device_grammar_only_when_it_can_run(
        self,
        trace_mode: str,
        enable_model_warmup: bool,
        sample_on_device_mode: str | None,
        expected: bool,
    ) -> None:
        """Traced decode needs warmup, and device grammar needs device sampling.

        Otherwise the runner keeps host grammar without failing startup.
        """
        config = _start(DEVICE_GRAMMAR, sample_on_device_mode=sample_on_device_mode)

        runner = TTModelRunner(
            vllm_config=config,
            mesh_device=None,
            trace_mode=trace_mode,
            enable_model_warmup=enable_model_warmup,
            num_devices=1,
        )

        assert runner.supports_device_grammar is expected


class TestStepRouting:
    """Checks the per-step choice between device and host grammar."""

    @staticmethod
    def runner(*, supports_device_grammar: bool) -> SimpleNamespace:
        """Build a device sampler that supports sampled token logprobs."""
        runner = routing_runner("auto", cap=None)
        runner.supports_device_grammar = supports_device_grammar
        runner.num_devices = 8
        runner.supports_topk_logprobs = False
        return runner

    @pytest.mark.parametrize(
        "supports_device_grammar", [False, True], ids=["undeclared", "declared"]
    )
    def test_structured_decode_follows_the_capability(
        self, supports_device_grammar: bool
    ) -> None:
        """Structured decode samples on device only with device grammar."""
        runner = self.runner(supports_device_grammar=supports_device_grammar)

        assert (
            TTModelRunner.check_perform_device_sampling(
                runner, is_decode=True, has_structured_outputs=True
            )
            is supports_device_grammar
        )

    def test_structured_prefill_samples_on_host(self) -> None:
        """Structured prefill keeps host grammar even with the capability."""
        runner = self.runner(supports_device_grammar=True)

        assert not TTModelRunner.check_perform_device_sampling(
            runner, is_decode=False, has_structured_outputs=True
        )

    def test_structured_logprobs_sample_on_host(self) -> None:
        """A structured row with ``logprobs=0`` keeps host grammar."""
        runner = self.runner(supports_device_grammar=True)
        runner.input_batch.sampling.num_logprobs[0] = 0

        assert not TTModelRunner.check_perform_device_sampling(
            runner, is_decode=True, has_structured_outputs=True
        )

    @pytest.mark.parametrize(
        ("scheduled", "plain_logprobs", "device_sampled", "deferred"),
        [
            (("plain",), None, True, False),
            (("plain", "structured"), None, True, True),
            (("plain", "structured"), 0, False, False),
        ],
        ids=["structured-unscheduled", "both-scheduled", "plain-row-logprobs"],
    )
    def test_lane_step_routes_on_its_scheduled_rows(
        self,
        scheduled: tuple[str, ...],
        plain_logprobs: int | None,
        device_sampled: bool,
        deferred: bool,
    ) -> None:
        """Only scheduled structured rows defer; any row's logprobs go to host.

        Slot 0 holds a plain request and slot 1 a structured one. Scheduling
        only slot 0 samples on device without a mask. Scheduling both defers
        sampling for the mask, unless the plain row asks for logprobs, which
        keeps the whole step on host.
        """
        plain = request_state("plain")
        plain.sampling_params = SamplingParams(temperature=0.0, logprobs=plain_logprobs)
        requests = {
            "plain": plain,
            "structured": request_state("structured", structured=True),
        }
        runner = self.runner(supports_device_grammar=True)
        runner.check_perform_device_sampling = partial(
            TTModelRunner.check_perform_device_sampling, runner
        )

        lane_input = build_lane_decode(
            runner,
            requests,
            {"plain": 0, "structured": 1},
            scheduled=scheduled,
            num_lanes=1,
            per_lane=2,
        )

        assert lane_input.perform_device_sampling == device_sampled
        assert lane_input.defer_device_sampling == deferred


class TestModelLoad:
    """Checks device-grammar activation when the runner loads the model."""

    @staticmethod
    def load(
        monkeypatch: pytest.MonkeyPatch,
        model: object,
        mode: str | None = "decode_only",
        *,
        output_tokens_per_step: int = 1,
    ) -> SimpleNamespace:
        """Load the adapter with device grammar eligible for device sampling."""

        class Loader:
            """Returns ``model`` from ``load_model``."""

            def __init__(self, _load_config: object) -> None:
                """Accept the runner's load config."""

            def load_model(self, **_kwargs: object) -> object:
                """Return the prepared model."""
                return model

        monkeypatch.setattr("vllm_tt_plugin.model_runner.TTModelLoader", Loader)
        runner = SimpleNamespace(
            load_config=object(),
            vllm_config=object(),
            model_config=object(),
            sample_on_device_mode=mode,
            supports_device_grammar=mode is not None and output_tokens_per_step == 1,
            _output_tokens_per_step=output_tokens_per_step,
            _spec_supports_narrow_decode=False,
        )
        TTModelRunner.load_model(runner)
        return runner

    @pytest.mark.parametrize("mode", ["all", "decode_only", None])
    def test_missing_sampler_warns_only_for_device_requests(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mode: str | None,
    ) -> None:
        """Warn at load when the adapter cannot honor the requested sampling mode."""
        monkeypatch.setattr(model_runner.logger, "handlers", [caplog.handler])
        monkeypatch.setattr(model_runner.logger, "propagate", False)
        caplog.set_level(logging.WARNING, logger=model_runner.logger.name)
        adapter = SimpleNamespace(
            model_capabilities={"supports_sample_on_device": False}
        )
        runner = self.load(monkeypatch, adapter, mode)
        assert not runner.supports_device_grammar
        warnings = [r for r in caplog.records if r.name == model_runner.logger.name]
        if mode is None:
            assert not warnings
        else:
            [warning] = warnings
            message = warning.getMessage()
            assert "SimpleNamespace" in message and mode in message
            assert "host sampling" in message

    @pytest.mark.parametrize("bound", [-1, True, False, "32", 1.5])
    def test_invalid_loaded_sampling_bound(
        self, monkeypatch: pytest.MonkeyPatch, bound: object
    ) -> None:
        """Reject invalid instance limits before activating device grammar."""

        class Adapter(SimpleNamespace):
            """Override the valid class limit on the loaded instance."""

            model_capabilities = {**DEVICE_GRAMMAR, "max_device_top_k": 32}

        loaded = {**Adapter.model_capabilities, "max_device_top_k": bound}
        adapter = Adapter(model_capabilities=loaded)
        with pytest.raises(ValueError, match="Adapter.*max_device_top_k") as error:
            self.load(monkeypatch, adapter)
        assert repr(bound) in str(error.value)

    @pytest.mark.parametrize("bound", [0, 32])
    def test_block_output_rejects_instance_sampling_bound(
        self, monkeypatch: pytest.MonkeyPatch, bound: int
    ) -> None:
        """A loaded block-output adapter cannot introduce host fallback."""

        class Adapter(SimpleNamespace):
            """Declare a block width and no class-level sampling bound."""

            model_capabilities = {
                "supports_sample_on_device": True,
                "output_tokens_per_step": 4,
            }

        loaded = {**Adapter.model_capabilities, "max_device_top_k": bound}
        adapter = Adapter(model_capabilities=loaded)
        with pytest.raises(ValueError, match="Adapter.*max_device_top_k.*block-output"):
            self.load(monkeypatch, adapter, mode="all", output_tokens_per_step=4)

    @pytest.mark.parametrize("support", [True, False])
    @pytest.mark.parametrize("bound", [None, 0, 1, 32])
    def test_activation_requires_loaded_device_sampling(
        self, monkeypatch: pytest.MonkeyPatch, support: bool, bound: int | None
    ) -> None:
        """Only a loaded device sampler can enable device grammar."""
        events: list[str] = []

        class Model:
            """Enables device grammar when asked."""

            model_capabilities = {
                "supports_sample_on_device": support,
                "max_device_top_k": bound,
            }
            device_grammar_enabled = False

            def enable_device_grammar(self) -> None:
                """Record the call and enable the runtime."""
                events.append("activate")
                self.device_grammar_enabled = True

            def sample_deferred_decode(self, *_args: object, **_kwargs: object) -> None:
                """Accept a deferred sample."""

        runner = self.load(monkeypatch, Model())

        assert events == (["activate"] if support else [])
        assert runner.supports_device_grammar is support

    @pytest.mark.parametrize(
        "model",
        [
            SimpleNamespace(
                model_capabilities=DEVICE_GRAMMAR,
                device_grammar_enabled=False,
                sample_deferred_decode=lambda *_args, **_kwargs: None,
            ),
            SimpleNamespace(
                model_capabilities=DEVICE_GRAMMAR, device_grammar_enabled=True
            ),
        ],
        ids=["runtime-disabled", "no-sample-api"],
    )
    def test_incompatible_model_keeps_host_grammar(
        self, monkeypatch: pytest.MonkeyPatch, model: SimpleNamespace
    ) -> None:
        """A disabled runtime or a missing deferred sampler drops the capability."""
        runner = self.load(monkeypatch, model)

        assert runner.supports_device_grammar is False


def _start(
    model_capabilities: dict[str, object],
    *,
    sample_on_device_mode: str | None = None,
) -> VllmConfig:
    """Run the platform hook for a model class declaring ``model_capabilities``.

    Parameters
    ----------
    model_capabilities : dict[str, object]
        The model class's ``model_capabilities``.
    sample_on_device_mode : str or None
        The ``tt.sample_on_device_mode`` launch option; ``None`` leaves it unset.
    """
    model = type("Model", (StubModel,), {"model_capabilities": model_capabilities})
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    additional_config = (
        {}
        if sample_on_device_mode is None
        else {"tt": {"sample_on_device_mode": sample_on_device_mode}}
    )
    with stub_model_resolution(model):
        return VllmConfig(
            model_config=model_config, additional_config=additional_config
        )
