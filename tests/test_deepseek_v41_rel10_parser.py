# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

import json

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import entrypoints

NAME = "deepseek_v41_rel10"

# Ids of the real DeepSeek-V4.1 vocabulary; the parser looks the think tags up by
# text, and a stand-in keeps the tests independent of a cached checkpoint.
_VOCAB = {
    "<｜end▁of▁sentence｜>": 1,
    "<think>": 128821,
    "</think>": 128822,
    "｜DSML｜": 128825,
}
_THINK, _END_THINK = _VOCAB["<think>"], _VOCAB["</think>"]


class _StubTokenizer:
    def get_vocab(self):
        return dict(_VOCAB)

    def decode(self, token_ids, **kwargs):
        by_id = {v: k for k, v in _VOCAB.items()}
        return "".join(by_id.get(t, "") for t in token_ids)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "path": {"type": "string"},
                    "cmd": {"type": "string"},
                    "days": {"type": "integer"},
                    "units": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }
    for name in ("get_weather", "delete_file", "run", "get_time", "foo")
]


def _invoke(name, params):
    lines = [f'<｜DSML｜ invoke name="{name}">']
    for key, (value, is_str) in params.items():
        lines.append(
            f'<｜DSML｜ parameter name="{key}" string="{is_str}">'
            f"{value}</｜DSML｜ parameter>"
        )
    lines.append("</｜DSML｜ invoke>")
    return "\n".join(lines)


def _calls(*invokes):
    return "<｜DSML｜ calls>\n" + "\n".join(invokes) + "\n</｜DSML｜ calls>"


PARIS = _invoke("get_weather", {"city": ("Paris", "true")})
TOKYO = _invoke("get_weather", {"city": ("Tokyo", "true"), "days": ("3", "false")})
TIME = _invoke("get_time", {})


@pytest.fixture(scope="module")
def parser_cls():
    from vllm.parser.parser_manager import ParserManager

    entrypoints._register_tt_reasoning_parsers()
    entrypoints._register_tt_tool_parsers()
    return ParserManager.get_parser(
        tool_parser_name=NAME, reasoning_parser_name=NAME, enable_auto_tools=True
    )


def _request(thinking, tool_choice="auto", tools=TOOLS):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    kwargs = {"tools": tools, "tool_choice": tool_choice} if tools else {}
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs={"thinking": thinking},
        **kwargs,
    )


def _new(parser_cls, request):
    return parser_cls(
        _StubTokenizer(),
        request.tools,
        chat_template_kwargs=request.chat_template_kwargs,
    )


def _prompt_ids(thinking):
    # The template ends the prompt with <think> (thinking) or </think> (chat).
    return [7, _THINK if thinking else _END_THINK]


def _stream(
    parser_cls, text, chunk, thinking, tool_choice="auto", tools=TOOLS, stream_args=True
):
    request = _request(thinking, tool_choice, tools)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DSV41_PARSER_STREAM_ARGS", "1" if stream_args else "0")
        parser = _new(parser_cls, request)
    pieces = [text[i : i + chunk] for i in range(0, len(text), chunk)] or [""]
    content, reasoning, calls = [], [], {}
    for n, piece in enumerate(pieces):
        delta = parser.parse_delta(
            piece,
            [],
            request,
            prompt_token_ids=_prompt_ids(thinking),
            finished=n == len(pieces) - 1,
        )
        if delta is None:
            continue
        content.append(delta.content or "")
        reasoning.append(delta.reasoning or "")
        for tc in delta.tool_calls or []:
            slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
            slot["id"] = slot["id"] or tc.id
            slot["name"] += tc.function.name or ""
            slot["arguments"] += tc.function.arguments or ""
    assert sorted(calls) == list(range(len(calls)))
    # An invoke dropped after its start streamed keeps its index; its arguments
    # never become JSON, so a client cannot run it.
    out_calls = []
    for i in sorted(calls):
        if _is_json(calls[i]["arguments"]):
            out_calls.append(calls[i])
        else:
            assert stream_args and calls[i]["arguments"].startswith("{"), calls[i]
    return "".join(content) or None, "".join(reasoning) or None, out_calls


def _is_json(text):
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _parse(parser_cls, text, thinking, tool_choice="auto", tools=TOOLS):
    request = _request(thinking, tool_choice, tools)
    reasoning, content, calls = _new(parser_cls, request).parse(
        text, request, enable_auto_tools=True
    )
    calls = [
        {"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls or []
    ]
    return content, reasoning, calls


def _plain(calls):
    return [(c["name"], json.loads(c["arguments"])) for c in calls]


def _check(
    parser_cls,
    text,
    thinking,
    content,
    reasoning,
    calls,
    tool_choice="auto",
    tools=TOOLS,
):
    """Non-streaming and every streaming chunking give the same result."""
    results = [("full", _parse(parser_cls, text, thinking, tool_choice, tools))]
    for chunk in (1, 2, 3, 7, 16, 64, max(len(text), 1)):
        results.append(
            (chunk, _stream(parser_cls, text, chunk, thinking, tool_choice, tools))
        )
    # DSV41_PARSER_STREAM_ARGS=0: one delta per complete call, nothing else.
    for chunk in (1, 7, max(len(text), 1)):
        got = _stream(
            parser_cls, text, chunk, thinking, tool_choice, tools, stream_args=False
        )
        results.append((f"atomic {chunk}", got))
    for how, (got_content, got_reasoning, got_calls) in results:
        assert got_content == content, how
        assert got_reasoning == reasoning, how
        assert _plain(got_calls) == calls, how
        assert all(c["id"] for c in got_calls), how


def test_registered_next_to_kolibri1():
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    from vllm_tt_plugin.deepseek_v41_rel10_parser import (
        DeepSeekV41Rel10ParserReasoningAdapter,
        DeepSeekV41Rel10ParserToolAdapter,
    )

    for _ in range(2):  # vLLM calls register() in every process
        entrypoints._register_tt_reasoning_parsers()
        entrypoints._register_tt_tool_parsers()
    assert {"kolibri1", NAME} <= set(ToolParserManager.list_registered())
    assert {"kolibri1", NAME} <= set(ReasoningParserManager.list_registered())
    assert ToolParserManager.get_tool_parser(NAME) is DeepSeekV41Rel10ParserToolAdapter
    assert (
        ReasoningParserManager.get_reasoning_parser(NAME)
        is DeepSeekV41Rel10ParserReasoningAdapter
    )
    assert DeepSeekV41Rel10ParserToolAdapter.structural_tag_model == "deepseek_v4_1"
    # The upstream name keeps resolving to the upstream parser.
    assert ToolParserManager.get_tool_parser("deepseek_v41") is not (
        DeepSeekV41Rel10ParserToolAdapter
    )


# ── Synthetic audit cases (rel10 inputs/ptest/scripts/t.py) ───────────────


def test_truncated_invoke_is_not_a_call(parser_cls):
    text = (
        'Let me check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="delete_file">\n'
        '<｜DSML｜ parameter name="path" string="true">/tmp/fo'
    )
    _check(parser_cls, text, False, "Let me check.", None, [])


def test_marker_mid_line_in_reasoning_stays_reasoning(parser_cls):
    reasoning = (
        "I should not write <｜DSML｜ calls> literally here; "
        "first think more about Paris."
    )
    text = reasoning + "\n</think>\n\n" + _calls(PARIS)
    _check(
        parser_cls, text, True, None, reasoning, [("get_weather", {"city": "Paris"})]
    )


def test_bare_invoke_mid_sentence_is_text(parser_cls):
    text = 'The syntax is <｜DSML｜ invoke name="foo"> and then you close it.'
    _check(parser_cls, text, False, text, None, [])


def test_well_formed_call(parser_cls):
    _check(
        parser_cls,
        _calls(PARIS),
        False,
        None,
        None,
        [("get_weather", {"city": "Paris"})],
    )


def test_calls_closer_without_invoke_closer_is_not_a_call(parser_cls):
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="run">\n'
        '<｜DSML｜ parameter name="cmd" string="true">rm -r</｜DSML｜ calls>'
    )
    _check(parser_cls, text, False, None, None, [])


# ── Parallel invokes ──────────────────────────────────────────────────────


def test_parallel_invokes_in_order(parser_cls):
    text = "Checking both.\n\n" + _calls(PARIS, TOKYO, TIME)
    _check(
        parser_cls,
        text,
        False,
        "Checking both.",
        None,
        [
            ("get_weather", {"city": "Paris"}),
            ("get_weather", {"city": "Tokyo", "days": 3}),
            ("get_time", {}),
        ],
    )


def test_parallel_invokes_after_reasoning(parser_cls):
    text = "Two cities.</think>\n\n" + _calls(PARIS, TOKYO)
    _check(
        parser_cls,
        text,
        True,
        None,
        "Two cities.",
        [
            ("get_weather", {"city": "Paris"}),
            ("get_weather", {"city": "Tokyo", "days": 3}),
        ],
    )


def test_truncated_second_invoke_keeps_the_first(parser_cls):
    text = "<｜DSML｜ calls>\n" + PARIS + "\n" + TOKYO[:60]
    _check(parser_cls, text, False, None, None, [("get_weather", {"city": "Paris"})])


def test_malformed_invoke_is_dropped_and_indices_stay_dense(parser_cls):
    broken = (
        '<｜DSML｜ invoke name="run">\n'
        '<｜DSML｜ parameter name="cmd" string="true">ls\n</｜DSML｜ invoke>'
    )
    text = _calls(broken, PARIS)
    _check(parser_cls, text, False, None, None, [("get_weather", {"city": "Paris"})])


def test_two_calls_blocks(parser_cls):
    text = _calls(PARIS) + "\n\n" + _calls(TOKYO)
    _check(
        parser_cls,
        text,
        False,
        None,
        None,
        [
            ("get_weather", {"city": "Paris"}),
            ("get_weather", {"city": "Tokyo", "days": 3}),
        ],
    )


def test_text_after_calls_block_is_dropped(parser_cls):
    text = _calls(PARIS) + "\nDone."
    _check(parser_cls, text, False, None, None, [("get_weather", {"city": "Paris"})])


# ── Line-start rule ──────────────────────────────────────────────────────


def test_marker_mid_line_in_content_stays_content(parser_cls):
    text = "Use the <｜DSML｜ calls> block to call tools."
    _check(parser_cls, text, False, text, None, [])


def test_marker_at_line_start_in_reasoning_ends_reasoning(parser_cls):
    text = "Need the weather.\n" + _calls(PARIS)
    _check(
        parser_cls,
        text,
        True,
        None,
        "Need the weather.",
        [("get_weather", {"city": "Paris"})],
    )


def test_marker_right_after_think_end(parser_cls):
    text = "Plan.</think>" + _calls(PARIS)
    _check(parser_cls, text, True, None, "Plan.", [("get_weather", {"city": "Paris"})])


def test_bare_invoke_at_line_start_is_a_call(parser_cls):
    text = "Calling.\n" + PARIS
    _check(
        parser_cls,
        text,
        False,
        "Calling.\n",
        None,
        [("get_weather", {"city": "Paris"})],
    )


# ── Content and arguments ────────────────────────────────────────────────


def test_plain_answer_keeps_trailing_whitespace(parser_cls):
    text = "Paris is sunny.\n\n"
    _check(parser_cls, text, False, text, None, [])


def test_only_the_template_separator_is_removed(parser_cls):
    text = "Line one.\n\n\n" + _calls(PARIS)
    _check(
        parser_cls,
        text,
        False,
        "Line one.\n",
        None,
        [("get_weather", {"city": "Paris"})],
    )


def test_json_and_string_parameters(parser_cls):
    call = _invoke(
        "get_weather",
        {
            "city": (' "quoted" <b>', "true"),
            "days": ("7", "false"),
            "units": ('["c", "f"]', "false"),
        },
    )
    _check(
        parser_cls,
        _calls(call),
        False,
        None,
        None,
        [("get_weather", {"city": ' "quoted" <b>', "days": 7, "units": ["c", "f"]})],
    )


def test_tool_choice_none_returns_no_calls(parser_cls):
    text = "Sure.\n\n" + _calls(PARIS)
    _check(parser_cls, text, False, "Sure.", None, [], tool_choice="none")


# A request without tools (AgentX sends none) gets tool_choice="none"; the calls
# the parser returns are stripped. Read as markup, a turn that opens with a calls
# block left the client a stream without any content (aiperf: "No responses with
# actual content"); with no tool to call, the block is the model's text.
_NO_TOOLS_CALL = _calls(_invoke("Bash", {"command": ("ls -la", "true")}))


@pytest.mark.parametrize(
    "text",
    [
        _NO_TOOLS_CALL,
        "\n\n" + _NO_TOOLS_CALL,
        _NO_TOOLS_CALL + "\nand some text after the block",
        _NO_TOOLS_CALL[:60],  # cut by max_tokens inside the invoke
        "Done.\n\n" + _NO_TOOLS_CALL,
    ],
    ids=["block", "separator_block", "text_after", "truncated", "content_block"],
)
@pytest.mark.parametrize("thinking", [False, True])
def test_request_without_tools_keeps_dsml_as_text(parser_cls, text, thinking):
    prefix = "plan</think>" if thinking else ""
    _check(
        parser_cls,
        prefix + text,
        thinking,
        text,
        "plan" if thinking else None,
        [],
        tools=None,
    )


# ── Reference encoder output (HF deepseek-ai/DeepSeek-V4.1-Flash-1214) ────

# encoding/test_encoding.py V41_TOOL_CALL_OUTPUT after "</think>summary".
_REF_CALL = (
    "\n\n<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls><｜end▁of▁sentence｜>"
)


def test_reference_roundtrip_output(parser_cls):
    text = "  reason  </think>summary" + _REF_CALL
    _check(
        parser_cls,
        text,
        True,
        "summary",
        "  reason",
        [("lookup", {"query": "value", "limit": 2})],
    )


def test_reference_parallel_output(parser_cls):
    # encode_messages() of an assistant turn with two tool calls (chat mode).
    text = (
        "Checking.\n\n<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="get_time">\n\n</｜DSML｜ invoke>\n'
        "</｜DSML｜ calls><｜end▁of▁sentence｜>"
    )
    _check(
        parser_cls,
        text,
        False,
        "Checking.",
        None,
        [("get_weather", {"city": "Paris"}), ("get_time", {})],
    )
