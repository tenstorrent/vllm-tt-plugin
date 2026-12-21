# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks that the TT platform hook fixes the API server's tool-call parsing."""

import pytest
from vllm.parser import qwen3
from vllm.parser.engine import parser_engine
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

from tests.support.tool_calls import Call, extract
from vllm_tt_plugin import platform as tt_platform


def _skip_other_startup_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stubs the hook's other patches and registrations; these tests need none."""
    for name in (
        "_install_tt_harmony_truncation_patch",
        "_install_diffusion_gemma_architecture_patch",
    ):
        monkeypatch.setattr(tt_platform, name, lambda: None)
    monkeypatch.setattr(
        tt_platform, "register_tt_models", lambda register_test_models=False: None
    )


def test_platform_hook_installs_tool_call_patches(monkeypatch: pytest.MonkeyPatch):
    """``pre_register_and_update`` fixes typing and splitting for later parsers.

    The API server runs the hook from its CLI parser and again from
    ``create_engine_config``, before any request, so the hook must accept the
    pinned vLLM and the second run must not wrap the patches twice. The root
    fixture restores the patched vLLM attributes afterward.
    """
    _skip_other_startup_patches(monkeypatch)
    tools = {
        "f": {
            "$defs": {"Count": {"type": "integer"}},
            "properties": {"n": {"$ref": "#/$defs/Count"}, "s": {"type": "string"}},
        }
    }
    output = (
        "<tool_call>\n<function=f>\n<parameter=n>\n2\n</parameter>\n"
        "<parameter=s>\na</parameter>b\n</function>\n</tool_call>"
    )

    tt_platform.TTPlatform.pre_register_and_update()
    tt_platform.TTPlatform.pre_register_and_update()

    assert extract(tools, output) == [Call("f", {"n": 2, "s": "a</parameter>b"})]


def _converter_without_closed(raw_args: str, partial: bool) -> str:
    """Stands in for vLLM 0.33's converter, which has no ``closed`` parameter."""
    return "{}"


class _ClosedParamsWithoutParams:
    """Stands in for a ``_ClosedParams`` that no longer stores parameters."""

    def __init__(self) -> None:
        self.text = ""
        self.end = 0


@pytest.mark.parametrize(
    ("name", "replacement", "message"),
    [
        pytest.param(
            "_qwen3_arg_converter",
            _converter_without_closed,
            r"_qwen3_arg_converter takes \['raw_args', 'partial'\]",
            id="converter-without-closed",
        ),
        pytest.param(
            "_ClosedParams",
            _ClosedParamsWithoutParams,
            r"_ClosedParams has no \['params'\]",
            id="closed-params-without-params",
        ),
    ],
)
def test_incompatible_vllm_refuses_before_any_patch(
    monkeypatch: pytest.MonkeyPatch, name: str, replacement: object, message: str
):
    """Startup fails on a vLLM whose Qwen3 parser the replacements do not fit.

    The parser engine catches a ``TypeError`` from a converter and drops the
    delta, so a replacement that does not fit would lose arguments without an
    error. The schema patches would also change every parser-engine parser,
    so the hook checks both before it installs either.
    """
    _skip_other_startup_patches(monkeypatch)
    monkeypatch.setattr(qwen3, name, replacement)
    untouched = [
        (parser_engine, "find_tool_properties"),
        (ParserEngine, "_coerce_value"),
        (qwen3, "_qwen3_arg_converter"),
        (qwen3, "_qwen3_arg_value_extender"),
        (StreamingParserEngine, "_on_terminal"),
        (StreamingParserEngine, "_emit_for_state"),
    ]
    before = [owner.__dict__[attribute] for owner, attribute in untouched]

    with pytest.raises(RuntimeError, match=message):
        tt_platform.TTPlatform.pre_register_and_update()

    assert [owner.__dict__[attribute] for owner, attribute in untouched] == before
    assert not any(
        attribute.startswith("_tt_original")
        for owner in (parser_engine, ParserEngine, qwen3, StreamingParserEngine)
        for attribute in vars(owner)
    )
