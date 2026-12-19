# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A grammar key compiled before is ready at its request's first schedule.

vLLM's ``StructuredOutputManager.grammar_init`` runs with the xgrammar backend
over a character vocabulary. The one compile thread is held busy while a
request is initialized, so a compile left on it is still pending; the scheduler
promotes a request only once ``structured_output_request.grammar`` is set.
"""

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import xgrammar as xgr
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.support.platform import build_tt_vllm_config, capture_platform_log
from vllm_tt_plugin import platform

VOCAB = [chr(code) for code in range(32, 127)] + ["</s>"]
SCHEMA = {"json": '{"type": "integer"}'}
OTHER = {"json": '{"type": "string"}'}
BROKEN = {"grammar": "root ::= missing_rule"}


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[StructuredOutputManager]:
    """A patched manager with one compile thread and ``VOCAB`` as tokenizer."""
    info = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[95])
    monkeypatch.setattr(xgr.TokenizerInfo, "from_huggingface", lambda *_, **__: info)
    build_tt_vllm_config()
    model = SimpleNamespace(
        skip_tokenizer_init=True,
        get_vocab_size=lambda: len(VOCAB),
        hf_config=SimpleNamespace(model_type="char"),
    )
    manager = StructuredOutputManager(
        SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            model_config=model,
            structured_outputs_config=SimpleNamespace(
                enable_in_reasoning=False, disable_any_whitespace=False
            ),
            speculative_config=None,
        )
    )
    manager.tokenizer = SimpleNamespace(
        get_vocab=lambda: {t: i for i, t in enumerate(VOCAB)}
    )
    manager.executor = ThreadPoolExecutor(max_workers=1)
    yield manager
    manager.executor.shutdown(cancel_futures=True)


def init_held(manager: StructuredOutputManager, **outputs: dict) -> dict[str, bool]:
    """``grammar_init`` one request per ``outputs`` entry (``StructuredOutputsParams``
    fields, optionally ``stop_token_ids``) with the compile thread held; return
    which were ready, after letting the pool finish."""
    release = threading.Event()
    manager.executor.submit(release.wait, 10)
    ready = {}
    for req_id, fields in outputs.items():
        fields = dict(fields)
        stops = fields.pop("stop_token_ids", None)
        structured = StructuredOutputsParams(**fields)
        structured._backend = "xgrammar"
        params = SamplingParams(structured_outputs=structured, stop_token_ids=stops)
        req = Request(
            request_id=req_id,
            prompt_token_ids=[1, 2],
            sampling_params=params,
            pooling_params=None,
        )
        manager.grammar_init(req)
        ready[req_id] = req.structured_output_request._grammar
    release.set()
    for grammar in ready.values():
        if hasattr(grammar, "exception"):
            grammar.exception(timeout=10)
    return {r: not hasattr(g, "exception") for r, g in ready.items()}


def test_a_key_compiled_before_is_ready_at_the_first_schedule(
    manager: StructuredOutputManager,
) -> None:
    """A repeated schema is ready without the pool; another schema or other
    stop ids still wait for it."""
    assert init_held(manager, first=SCHEMA) == {"first": False}
    stops = {**SCHEMA, "stop_token_ids": [7]}
    ready = init_held(manager, repeat=SCHEMA, other=OTHER, stops=stops)
    assert ready == {"repeat": True, "other": False, "stops": False}


def test_a_failed_compile_is_not_remembered(manager: StructuredOutputManager) -> None:
    """A key whose compile raised compiles on the pool again."""
    assert init_held(manager, first=BROKEN) == {"first": False}
    assert init_held(manager, again=BROKEN) == {"again": False}


def test_a_second_install_changes_and_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The platform installs the patch from two hooks; the second call keeps
    the first wrapper and logs nothing."""
    platform._install_tt_sync_cached_grammar_patch()
    installed = StructuredOutputManager.grammar_init
    with capture_platform_log(caplog):
        platform._install_tt_sync_cached_grammar_patch()
    assert StructuredOutputManager.grammar_init is installed
    assert not caplog.records
