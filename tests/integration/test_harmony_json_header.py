# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""GPT-OSS JSON response formats accept the model's plain final header.

Requests go through vLLM's ``HarmonyParser.adjust_request``, and xgrammar
compiles the resulting structural tag over a character vocabulary with
Harmony's special tokens. The patch is installed as a launch installs it, by
building a TT ``VllmConfig``.
"""

from collections.abc import Callable

import pytest
import vllm.parser.harmony as harmony
import xgrammar as xgr
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.harmony import HarmonyParser

from tests.support.platform import build_tt_vllm_config, capture_platform_log
from vllm_tt_plugin import platform

SPECIAL = ["<|channel|>", "<|message|>", "<|constrain|>", "<|end|>", "<|start|>"]
VOCAB = SPECIAL + [chr(code) for code in range(32, 127)] + ["</s>"]
"""Harmony's special tokens, one token per printable character, and a stop."""
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}}
ANALYSIS = "<|channel|>analysis<|message|>Fine.<|end|><|start|>assistant"
PLAIN = "<|channel|>final<|message|>"
"""The final header GPT-OSS writes when its prompt names no format."""
HEADERS = (
    PLAIN,
    "<|channel|>final json<|message|>",
    "<|channel|>final <|constrain|>json<|message|>",
)
BODY = '{"name": "Al"}'


def chat(**fields: object) -> ChatCompletionRequest:
    """A one-message chat request with ``fields``."""
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "x"}], **fields
    )


REQUESTS = {
    "json-object": lambda: chat(response_format={"type": "json_object"}),
    "json-schema": lambda: chat(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "p", "schema": SCHEMA},
        }
    ),
    "responses": lambda: ResponsesRequest(
        model="m",
        input="x",
        text={"format": {"type": "json_schema", "name": "p", "schema": SCHEMA}},
    ),
}


def tag(request: ChatCompletionRequest | ResponsesRequest) -> str:
    """The structural tag ``HarmonyParser.adjust_request`` gives ``request``."""
    return HarmonyParser(None).adjust_request(request).structured_outputs.structural_tag


def accepts(structural_tag: str, text: str) -> bool:
    """Whether the compiled ``structural_tag`` accepts every token of ``text``."""
    info = xgr.TokenizerInfo(
        VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(VOCAB) - 1]
    )
    grammar = xgr.GrammarCompiler(info).compile_structural_tag(structural_tag)
    matcher = xgr.GrammarMatcher(grammar)
    ids, i = [], 0
    while i < len(text):
        piece = next((s for s in SPECIAL if text.startswith(s, i)), text[i])
        ids.append(VOCAB.index(piece))
        i += len(piece)
    return all(matcher.accept_token(token) for token in ids)


@pytest.fixture(autouse=True)
def stock_adjust() -> None:
    """Start from vLLM's own ``_adjust_output_format``; the autouse
    ``reset_tt_platform_class_state`` fixture restores it after the test."""
    original = harmony.__dict__.pop("_tt_original_adjust_output_format", None)
    if original is not None:
        harmony._adjust_output_format = original


@pytest.mark.parametrize("make_request", REQUESTS.values(), ids=REQUESTS)
def test_a_json_response_accepts_the_plain_final_header(
    make_request: Callable[[], ChatCompletionRequest | ResponsesRequest],
) -> None:
    """The stock tag forbids the plain header. After the TT config hook the
    tag accepts all three headers, after an analysis message too, and still
    holds the body to JSON."""
    assert not accepts(tag(make_request()), PLAIN + BODY)
    build_tt_vllm_config()
    patched = tag(make_request())
    for prefix in ("", ANALYSIS):
        for header in HEADERS:
            assert accepts(patched, prefix + header + BODY), prefix + header
        assert not accepts(patched, prefix + PLAIN + "```json")


def test_other_formats_keep_vllms_tag() -> None:
    """A regex output keeps vLLM's tag unchanged."""
    stock = tag(chat(structured_outputs={"regex": "[a-z]+"}))
    build_tt_vllm_config()
    assert tag(chat(structured_outputs={"regex": "[a-z]+"})) == stock


def test_a_second_install_changes_and_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The platform installs the patch from two hooks; the second call keeps
    the first wrapper and logs nothing."""
    platform._install_tt_harmony_json_header_patch()
    installed = harmony._adjust_output_format
    with capture_platform_log(caplog):
        platform._install_tt_harmony_json_header_patch()
    assert harmony._adjust_output_format is installed
    assert not caplog.records


def test_a_vllm_without_the_hooks_keeps_its_tag_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A vLLM whose Harmony module lacks a name the patch reads is left alone."""
    monkeypatch.delattr(harmony, "_JSON_CONSTRAINS")
    stock = harmony._adjust_output_format
    with capture_platform_log(caplog):
        platform._install_tt_harmony_json_header_patch()
        platform._install_tt_harmony_json_header_patch()
    assert harmony._adjust_output_format is stock
    [warning] = caplog.records
    assert "_JSON_CONSTRAINS" in warning.getMessage()
