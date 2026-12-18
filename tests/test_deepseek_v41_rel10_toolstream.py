# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Tool-call arguments of the deepseek_v41_rel10 parser stream incrementally.

The calls go through vLLM's serving stream generator
(OpenAIServingChat.chat_completion_stream_generator, which calls
Parser.parse_delta once per engine output) and through parse_delta directly,
one model token per call, for tool_choice "required", named and "auto".
"""

import asyncio
import json
import re

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import entrypoints

NAME = "deepseek_v41_rel10"
EOS = "<｜end▁of▁sentence｜>"
_VOCAB = {EOS: 1, "<think>": 128821, "</think>": 128822, "｜DSML｜": 128825}
_END_THINK = _VOCAB["</think>"]
# Roughly the model's token boundaries: the DSML marker is one token.
_TOKEN_RE = re.compile(r"｜DSML｜|<｜end▁of▁sentence｜>|\s+|\w+|[^\w\s]")


class _Tokenizer:
    """Vocabulary of the real think / DSML ids; other pieces get ids on demand."""

    def __init__(self):
        self._ids = dict(_VOCAB)
        self._text = {v: k for k, v in _VOCAB.items()}

    def get_vocab(self):
        return dict(_VOCAB)

    def encode_pieces(self, text):
        pieces = _TOKEN_RE.findall(text)
        assert "".join(pieces) == text
        ids = []
        for piece in pieces:
            if piece not in self._ids:
                self._ids[piece] = 1000 + len(self._ids)
                self._text[self._ids[piece]] = piece
            ids.append(self._ids[piece])
        return pieces, ids

    def decode(self, token_ids, **kwargs):
        return "".join(self._text.get(t, "") for t in token_ids)


def _tool(name, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {"type": "object", "properties": properties},
        },
    }


TOOLS = [
    _tool(
        "search_flights",
        {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "date": {"type": "string"},
            "passengers": {"type": "integer"},
            "cabin": {"type": "string", "enum": ["economy", "business"]},
        },
    ),
    _tool(
        "create_itinerary",
        {
            "title": {"type": "string"},
            "days": {"type": "array", "items": {"type": "object"}},
        },
    ),
    _tool("get_weather", {"city": {"type": "string"}, "unit": {"type": "string"}}),
    _tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}}),
    _tool("set_count", {"n": {"type": "integer"}, "label": {"type": "string"}}),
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


FLIGHTS = _invoke(
    "search_flights",
    {
        "origin": ("CDG", "true"),
        "destination": ("HND", "true"),
        "date": ("2027-03-14", "true"),
        "passengers": ("2", "false"),
        "cabin": ("business", "true"),
    },
)
FLIGHTS_ARGS = {
    "origin": "CDG",
    "destination": "HND",
    "date": "2027-03-14",
    "passengers": 2,
    "cabin": "business",
}
DAYS = [
    {"day": 1, "city": "Tokyo", "activities": ["Tsukiji breakfast", "Meiji Shrine"]},
    {"day": 2, "city": "Kyoto", "activities": ["Fushimi Inari hike"]},
]
ITINERARY = _invoke(
    "create_itinerary",
    {
        "title": ("Japan for Two: Food, Temples & Trails (10 Days)", "true"),
        "days": (json.dumps(DAYS, indent=2), "false"),
    },
)
ITINERARY_ARGS = {
    "title": "Japan for Two: Food, Temples & Trails (10 Days)",
    "days": DAYS,
}
WEATHER = _invoke(
    "get_weather", {"city": ("Berlin", "true"), "unit": ("celsius", "true")}
)
WEATHER_ARGS = {"city": "Berlin", "unit": "celsius"}

NAMED = {"type": "function", "function": {"name": "create_itinerary"}}
# (tool_choice, model output, call name, arguments, finish_reason vLLM reports)
CASES = {
    "required": (
        "required",
        _calls(FLIGHTS) + EOS,
        "search_flights",
        FLIGHTS_ARGS,
        "tool_calls",
    ),
    "named": (
        NAMED,
        _calls(ITINERARY) + EOS,
        "create_itinerary",
        ITINERARY_ARGS,
        "stop",
    ),
    "auto": ("auto", _calls(WEATHER) + EOS, "get_weather", WEATHER_ARGS, "tool_calls"),
}


@pytest.fixture(scope="module")
def parser_cls():
    from vllm.parser.parser_manager import ParserManager

    entrypoints._register_tt_reasoning_parsers()
    entrypoints._register_tt_tool_parsers()
    return ParserManager.get_parser(
        tool_parser_name=NAME, reasoning_parser_name=NAME, enable_auto_tools=True
    )


def _request(tool_choice, stream=True, max_tokens=None):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    kwargs = {"max_tokens": max_tokens} if max_tokens else {}
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "plan it"}],
        tools=TOOLS,
        tool_choice=tool_choice,
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
        chat_template_kwargs={"thinking": False},
        **kwargs,
    )


def _non_stream(parser_cls, tokenizer, text, tool_choice):
    """What chat_completion_full_generator hands the client."""
    request = _request(tool_choice, stream=False)
    parser = parser_cls(
        tokenizer, request.tools, chat_template_kwargs={"thinking": False}
    )
    _, content, calls = parser.parse(text, request, enable_auto_tools=True)
    return content, [(c.name, c.arguments) for c in calls or []]


# ── parse_delta, one token per call ───────────────────────────────────────


def _parse_delta_stream(parser_cls, text, tool_choice, cut=None):
    tok = _Tokenizer()
    request = _request(tool_choice)
    parser = parser_cls(tok, request.tools, chat_template_kwargs={"thinking": False})
    pieces, ids = tok.encode_pieces(text)
    if cut is not None:
        pieces, ids = pieces[:cut], ids[:cut]
    deltas = []
    for n, (piece, tid) in enumerate(zip(pieces, ids)):
        delta = parser.parse_delta(
            piece,
            [tid],
            request,
            prompt_token_ids=[7, _END_THINK],
            finished=n == len(pieces) - 1,
        )
        if delta is not None:
            deltas.append(delta)
    return tok, deltas


def _tool_deltas(deltas):
    return [tc for d in deltas for tc in d.tool_calls or []]


@pytest.mark.parametrize("case", sorted(CASES))
def test_parse_delta_streams_arguments_incrementally(parser_cls, case):
    tool_choice, text, name, args, _ = CASES[case]
    tok, deltas = _parse_delta_stream(parser_cls, text, tool_choice)
    tcs = _tool_deltas(deltas)
    assert not any(d.content for d in deltas)
    assert {tc.index for tc in tcs} == {0}
    assert tcs[0].id and tcs[0].function.name == name and tcs[0].type == "function"
    assert all(tc.id is None and tc.function.name is None for tc in tcs[1:])
    arg_parts = [tc.function.arguments for tc in tcs if tc.function.arguments]
    assert len(arg_parts) > 1, arg_parts
    streamed = "".join(arg_parts)
    assert json.loads(streamed) == args
    # Byte-equal to the non-streaming arguments.
    assert _non_stream(parser_cls, tok, text, tool_choice) == (None, [(name, streamed)])
    # Only the last delta closes the object.
    assert not _parses("".join(arg_parts[:-1]))


def test_long_string_argument_streams_token_by_token(parser_cls):
    body = "\n".join(f'line {i}: x = {i} * 2  # "quoted" \\ <b>' for i in range(40))
    text = _calls(
        _invoke(
            "write_file", {"path": ("/tmp/a.py", "true"), "content": (body, "true")}
        )
    )
    tok, deltas = _parse_delta_stream(parser_cls, text, "auto")
    parts = [
        tc.function.arguments for tc in _tool_deltas(deltas) if tc.function.arguments
    ]
    n_body_tokens = len(_TOKEN_RE.findall(body))
    assert len(parts) > n_body_tokens // 2, (len(parts), n_body_tokens)
    streamed = "".join(parts)
    assert json.loads(streamed) == {"path": "/tmp/a.py", "content": body}
    assert _non_stream(parser_cls, tok, text, "auto")[1] == [("write_file", streamed)]


def _parses(text):
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("cut_at", ["path", "content", "invoke_end"])
def test_cut_invoke_never_streams_valid_arguments(parser_cls, cut_at):
    body = "print('hello')\n" * 5
    text = _calls(
        _invoke(
            "write_file", {"path": ("/tmp/a.py", "true"), "content": (body, "true")}
        )
    )
    marker = {
        "path": "/tmp/a",
        "content": "hello')\nprint",
        "invoke_end": "</｜DSML｜ invoke",
    }[cut_at]
    pieces = _TOKEN_RE.findall(text)
    prefix_len = text.index(marker) + len(marker)
    cut = next(n for n in range(len(pieces)) if len("".join(pieces[:n])) >= prefix_len)
    tok, deltas = _parse_delta_stream(parser_cls, text, "auto", cut=cut)
    tcs = _tool_deltas(deltas)
    assert tcs, "the call streamed its start"
    streamed = "".join(tc.function.arguments or "" for tc in tcs)
    assert streamed.startswith("{") and not _parses(streamed)
    cut_text = "".join(pieces[:cut])
    assert _non_stream(parser_cls, tok, cut_text, "auto") == (None, [])


def test_malformed_invoke_keeps_its_index_and_the_next_call_completes(parser_cls):
    broken = (
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris\n</｜DSML｜ invoke>'
    )
    text = _calls(broken, WEATHER) + EOS
    tok, deltas = _parse_delta_stream(parser_cls, text, "auto")
    by_index = {}
    for tc in _tool_deltas(deltas):
        by_index[tc.index] = by_index.get(tc.index, "") + (tc.function.arguments or "")
    assert sorted(by_index) == [0, 1]
    assert not _parses(by_index[0])
    assert json.loads(by_index[1]) == WEATHER_ARGS
    assert _non_stream(parser_cls, tok, text, "auto")[1] == [
        ("get_weather", by_index[1])
    ]


@pytest.mark.parametrize(
    "params, expected",
    [
        # string="true" for an integer: the value is coerced when it closes.
        (
            {"n": ("42", "true"), "label": ("a b c", "true")},
            {"n": 42, "label": "a b c"},
        ),
        # A sole wrapper key is unwrapped: held until the invoke closes.
        ({"arguments": ('{"n": 3, "label": "x"}', "false")}, {"n": 3, "label": "x"}),
        ({"n": ("1", "false"), "label": ("first", "true")}, {"n": 1, "label": "first"}),
    ],
    ids=["coerced", "wrapper", "json_param"],
)
def test_streamed_arguments_equal_the_final_ones(parser_cls, params, expected):
    text = _calls(_invoke("set_count", params)) + EOS
    tok, deltas = _parse_delta_stream(parser_cls, text, "auto")
    streamed = "".join(tc.function.arguments or "" for tc in _tool_deltas(deltas))
    assert json.loads(streamed) == expected
    assert _non_stream(parser_cls, tok, text, "auto")[1] == [("set_count", streamed)]


def test_repeated_key_is_not_streamed_past_the_repeat(parser_cls):
    text = (
        _calls(
            '<｜DSML｜ invoke name="set_count">\n'
            '<｜DSML｜ parameter name="label" string="true">a</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="n" string="false">1</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="label" string="true">b</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>"
        )
        + EOS
    )
    tok, deltas = _parse_delta_stream(parser_cls, text, "auto")
    streamed = "".join(tc.function.arguments or "" for tc in _tool_deltas(deltas))
    final = _non_stream(parser_cls, tok, text, "auto")[1]
    assert json.loads(final[0][1]) == {"label": "b", "n": 1}
    # The stream cannot take back "a": it stops short of valid JSON instead of
    # sending arguments that differ from the call.
    assert not _parses(streamed)


def test_stream_args_off_sends_one_delta_per_call(parser_cls, monkeypatch):
    monkeypatch.setenv("DSV41_PARSER_STREAM_ARGS", "0")
    tool_choice, text, name, args, _ = CASES["required"]
    _, deltas = _parse_delta_stream(parser_cls, text, tool_choice)
    tcs = _tool_deltas(deltas)
    assert len(tcs) == 1 and tcs[0].function.name == name
    assert json.loads(tcs[0].function.arguments) == args


def test_required_and_named_use_the_dsml_parser():
    # VLLM_ENFORCE_STRICT_TOOL_CALLING (default on) with a structural tag model:
    # required / named are constrained to DSML and parsed by this parser, not by
    # vLLM's JSON-array path for tool_choice="required" / named.
    import vllm.envs as envs

    from vllm_tt_plugin.deepseek_v41_rel10_parser import (
        DeepSeekV41Rel10ParserToolAdapter,
    )

    assert envs.VLLM_ENFORCE_STRICT_TOOL_CALLING
    assert DeepSeekV41Rel10ParserToolAdapter.supports_required_and_named is False


# ── The serving stream generator ──────────────────────────────────────────


def _serving(parser_cls):
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    srv = object.__new__(OpenAIServingChat)
    srv.parser_cls = parser_cls
    srv.model_config = None
    srv.response_role = "assistant"
    srv.enable_force_include_usage = False
    srv.enable_log_outputs = False
    srv.enable_log_deltas = False
    srv.request_logger = None
    srv.system_fingerprint = None
    srv.enable_per_request_metrics = False
    srv.enable_prompt_tokens_details = False
    srv._include_reasoning_tokens_details = False
    return srv


async def _engine_outputs(pieces, ids, finish_reason):
    from vllm.outputs import CompletionOutput, RequestOutput

    for n, (piece, tid) in enumerate(zip(pieces, ids)):
        last = n == len(pieces) - 1
        yield RequestOutput(
            request_id="r",
            prompt=None,
            prompt_token_ids=[7, _END_THINK],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=piece,
                    token_ids=[tid],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=finish_reason if last else None,
                )
            ],
            finished=last,
            num_cached_tokens=0,
        )


def _serve_stream(parser_cls, text, tool_choice, finish_reason="stop", cut=None):
    from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata

    tok = _Tokenizer()
    pieces, ids = tok.encode_pieces(text)
    if cut is not None:
        pieces, ids = pieces[:cut], ids[:cut]
    request = _request(tool_choice)

    async def run():
        gen = _serving(parser_cls).chat_completion_stream_generator(
            request,
            _engine_outputs(pieces, ids, finish_reason),
            "r",
            "m",
            [],
            tok,
            RequestResponseMetadata(request_id="r"),
            chat_template_kwargs={"thinking": False},
        )
        return [line async for line in gen]

    lines = asyncio.run(run())
    assert lines[-1] == "data: [DONE]\n\n"
    chunks = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
    assert not any("error" in c for c in chunks), chunks
    return tok, chunks


@pytest.mark.parametrize("case", sorted(CASES))
def test_serving_stream_tool_call_is_incremental(parser_cls, case):
    tool_choice, text, name, args, finish = CASES[case]
    tok, chunks = _serve_stream(parser_cls, text, tool_choice)
    choice_chunks = [c for c in chunks if c["choices"]]
    assert choice_chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    finishes = [c["choices"][0]["finish_reason"] for c in choice_chunks]
    assert finishes[-1] == finish and finishes.count(finish) == 1
    assert "usage" in chunks[-1] and not chunks[-1]["choices"]

    tcs = [
        tc
        for c in choice_chunks
        for tc in c["choices"][0]["delta"].get("tool_calls") or []
    ]
    assert {tc["index"] for tc in tcs} == {0}
    assert tcs[0]["id"] and tcs[0]["function"]["name"] == name
    assert all("id" not in tc and not tc["function"].get("name") for tc in tcs[1:])
    arg_parts = [
        tc["function"].get("arguments") for tc in tcs if tc["function"].get("arguments")
    ]
    # structured_suite stream_check: more than one arguments delta.
    assert len(arg_parts) > 1, arg_parts
    streamed = "".join(arg_parts)
    assert json.loads(streamed) == args
    assert not any(c["choices"][0]["delta"].get("content") for c in choice_chunks)
    assert _non_stream(parser_cls, tok, text, tool_choice) == (None, [(name, streamed)])


def test_serving_stream_cut_by_max_tokens(parser_cls):
    tool_choice, text, *_ = CASES["required"]
    cut = len(_TOKEN_RE.findall(text)) // 2
    _, chunks = _serve_stream(
        parser_cls, text, tool_choice, finish_reason="length", cut=cut
    )
    choice_chunks = [c for c in chunks if c["choices"]]
    assert choice_chunks[-1]["choices"][0]["finish_reason"] == "length"
    tcs = [
        tc
        for c in choice_chunks
        for tc in c["choices"][0]["delta"].get("tool_calls") or []
    ]
    streamed = "".join(tc["function"].get("arguments") or "" for tc in tcs)
    assert tcs and not _parses(streamed)


def test_random_values_and_chunkings_match_the_non_streaming_calls(parser_cls):
    import random

    rng = random.Random(1214)
    alphabet = list('ab \n\t"\\/{}[]:,=>|') + [
        "<",
        "<b>",
        "</",
        "｜",
        "é",
        "</｜DSML｜ para",
        "<｜DSML｜",
    ]
    for _ in range(150):
        invokes = []
        for _ in range(rng.randint(1, 3)):
            params = {}
            for key in rng.sample(
                ["path", "content", "n", "label", "x"], rng.randint(0, 3)
            ):
                value = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
                if key == "n" or rng.random() < 0.2:
                    params[key] = (
                        rng.choice(["3", "[1, 2]", '{"a": 1}', value]),
                        "false",
                    )
                else:
                    params[key] = (value, "true")
            invokes.append(_invoke(rng.choice(["write_file", "set_count"]), params))
        text = _calls(*invokes) + EOS
        if rng.random() < 0.3:
            text = text[: rng.randint(0, len(text))]
        tok = _Tokenizer()
        request = _request("auto")
        parser = parser_cls(
            tok, request.tools, chat_template_kwargs={"thinking": False}
        )
        pos, by_index = 0, {}
        while pos < len(text):
            step = rng.randint(1, 9)
            piece = text[pos : pos + step]
            pos += step
            delta = parser.parse_delta(
                piece,
                [],
                request,
                prompt_token_ids=[7, _END_THINK],
                finished=pos >= len(text),
            )
            for tc in (delta.tool_calls if delta else None) or []:
                by_index[tc.index] = by_index.get(tc.index, "") + (
                    tc.function.arguments or ""
                )
        assert sorted(by_index) == list(range(len(by_index)))
        streamed = [a for _, a in sorted(by_index.items()) if _parses(a)]
        assert all(a.startswith("{") for a in by_index.values())
        final = [args for _, args in _non_stream(parser_cls, tok, text, "auto")[1]]
        assert streamed == final, text
