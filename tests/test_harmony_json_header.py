# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""GPT-OSS JSON response formats accept the model's plain final header."""

import json

import pytest
import vllm.parser.harmony as harmony
import xgrammar as xgr
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

from vllm_tt_plugin import platform

SPECIAL = ["<|channel|>", "<|message|>", "<|constrain|>", "<|end|>", "<|start|>"]
VOCAB = SPECIAL + [chr(code) for code in range(32, 127)] + ["\n", "</s>"]
SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}
ANALYSIS = "<|channel|>analysis<|message|>Fine.<|end|><|start|>assistant"
BODY = '{"name": "Al"}'


def tokenize(text: str) -> list[int]:
    ids, i = [], 0
    while i < len(text):
        for special in SPECIAL:
            if text.startswith(special, i):
                ids.append(VOCAB.index(special))
                i += len(special)
                break
        else:
            ids.append(VOCAB.index(text[i]))
            i += 1
    return ids


def compiled(response_format: dict) -> xgr.CompiledGrammar:
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        response_format=response_format,
    )
    request = harmony._adjust_output_format(request)
    assert request.response_format is None
    info = xgr.TokenizerInfo(
        VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(VOCAB) - 1]
    )
    return xgr.GrammarCompiler(info).compile_structural_tag(
        request.structured_outputs.structural_tag
    )


def accepts(grammar: xgr.CompiledGrammar, text: str) -> bool:
    matcher = xgr.GrammarMatcher(grammar)
    return all(matcher.accept_token(t) for t in tokenize(text))


@pytest.fixture
def original_adjust(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(harmony, "_adjust_output_format", harmony._adjust_output_format)
    if hasattr(harmony, "_tt_original_adjust_output_format"):
        monkeypatch.setattr(
            harmony, "_adjust_output_format", harmony._tt_original_adjust_output_format
        )
        monkeypatch.delattr(harmony, "_tt_original_adjust_output_format")
    yield


@pytest.mark.usefixtures("original_adjust")
@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "p", "schema": SCHEMA}},
    ],
)
def test_plain_final_header_allowed(response_format: dict) -> None:
    before = compiled(response_format)
    assert not accepts(before, "<|channel|>final<|message|>" + BODY)

    platform._install_tt_harmony_json_header_patch()
    patched = harmony._adjust_output_format
    platform._install_tt_harmony_json_header_patch()
    assert harmony._adjust_output_format is patched

    after = compiled(response_format)
    for prefix in ("", ANALYSIS):
        for header in (
            "<|channel|>final<|message|>",
            "<|channel|>final json<|message|>",
            "<|channel|>final <|constrain|>json<|message|>",
        ):
            assert accepts(after, prefix + header + BODY), header
        # The body stays JSON-only.
        assert not accepts(after, prefix + "<|channel|>final<|message|>```json")
        assert not accepts(after, prefix + "<|channel|>final<|message|>Sure")


@pytest.mark.usefixtures("original_adjust")
def test_non_json_formats_keep_vllm_tag() -> None:
    platform._install_tt_harmony_json_header_patch()
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        structured_outputs={"regex": "[a-z]+"},
    )
    request = harmony._adjust_output_format(request)
    tag = json.loads(request.structured_outputs.structural_tag)
    assert tag["format"]["elements"][-1]["begin"] == "<|channel|>final<|message|>"
