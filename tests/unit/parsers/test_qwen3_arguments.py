# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks Qwen3 tool-call arguments through vLLM's ``qwen3_coder`` parser.

Each case runs the upstream parser class after ``install_patches``, on the
complete output and on the output streamed one and four tokens per delta.
A streamed call's argument deltas must join into the same JSON as the
non-streamed arguments.
"""

import functools
import random
from collections.abc import Callable, Iterator

import pytest
from vllm.parser import qwen3
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

from tests.support import parser_patches
from tests.support.tool_calls import (
    Call,
    CharTokenizer,
    call_text,
    extract,
    request,
    stream,
)
from vllm_tt_plugin.parsers import qwen3_arguments

Parse = Callable[[dict[str, dict], str], list[Call]]

TOOLS = {
    "edit": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
    }
}
HEAD = "<tool_call>\n<function=edit>\n<parameter=path>\na.html\n</parameter>\n"


@pytest.fixture(autouse=True)
def installed() -> Iterator[None]:
    """Installs the patches for one test and restores upstream vLLM afterward."""
    restore = parser_patches.snapshot()
    qwen3_arguments.install_patches()
    yield
    restore()


@pytest.fixture(
    params=[
        pytest.param(extract, id="one-shot"),
        pytest.param(stream, id="streamed"),
        pytest.param(functools.partial(stream, step=4), id="streamed-4-tokens"),
    ]
)
def parse(request: pytest.FixtureRequest) -> Parse:
    """Parses a model output on the non-streaming or a streaming path."""
    return request.param


@pytest.mark.parametrize(
    ("tail", "text"),
    [
        pytest.param("\n</function>\n</tool_call>", "<p>hi</p>", id="closer-omitted"),
        pytest.param("\n</tool_call>", "<p>hi</p>", id="closers-omitted"),
        pytest.param("\n</function>\n</tool_call>", "x  ", id="trailing-spaces"),
        pytest.param("", "<p>h", id="generation-stopped"),
    ],
)
def test_keeps_last_parameter_without_closer(parse: Parse, tail: str, text: str):
    """A last value without ``</parameter>`` stays in the arguments."""
    output = f"{HEAD}<parameter=text>\n{text}{tail}"
    assert parse(TOOLS, output) == [Call("edit", {"path": "a.html", "text": text})]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("<x></parameter></x>", id="inline-parameter-closer"),
        pytest.param("<x>\n</parameter>\n</x>", id="parameter-closer-line"),
        pytest.param("a</function>b", id="inline-function-closer"),
        pytest.param("<x>\n</function>\n</x>", id="function-closer-line"),
        pytest.param("a</parameter>\n</function>\nb", id="both-closers"),
        pytest.param("a <parameter=b> c", id="inline-parameter-opener"),
    ],
)
def test_keeps_literal_tags_in_value(parse: Parse, text: str):
    """Tag text that the template does not continue stays in the value."""
    output = call_text("edit", {"path": "a.html", "text": text})
    assert parse(TOOLS, output) == [Call("edit", {"path": "a.html", "text": text})]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        pytest.param(
            call_text("edit", {"path": "a", "text": "x\n\ny"})
            + "\n"
            + call_text("edit", {"path": "b", "text": ""}),
            [
                Call("edit", {"path": "a", "text": "x\n\ny"}),
                Call("edit", {"path": "b", "text": ""}),
            ],
            id="two-calls",
        ),
        pytest.param(
            f"{HEAD}</function>\n<function=edit>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>",
            [Call("edit", {"path": "a.html"}), Call("edit", {"path": "b"})],
            id="next-function-in-same-block",
        ),
        pytest.param(
            f"{HEAD}<parameter=text>\nx\n<parameter=more>\ny\n</parameter>\n</function>\n</tool_call>",
            [Call("edit", {"path": "a.html", "text": "x", "more": "y"})],
            id="closer-dropped-before-next-parameter",
        ),
    ],
)
def test_call_boundaries_match_template(
    parse: Parse, output: str, expected: list[Call]
):
    """Tags in the template's positions still end values and calls."""
    assert parse(TOOLS, output) == expected


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param("</parameter >\n</function>\n</tool_call>", id="parameter-gt"),
        pytest.param("< /parameter>\n</function>\n</tool_call>", id="parameter-slash"),
        pytest.param("</function >\n</tool_call>", id="function-gt"),
        pytest.param("< /function>\n</tool_call>", id="function-slash"),
        pytest.param("</tool_call >", id="tool-call-gt"),
    ],
)
def test_closer_with_inner_whitespace_ends_value(parse: Parse, tail: str):
    """A closer with whitespace inside the tag ends the value on every path.

    The lexer passes such a tag to the arguments as text, one delta at a
    time. A stream that showed its first characters as value text could not
    take them back when the tag completes, and its JSON would not close.
    """
    output = f"{HEAD}<parameter=text>\nhello\n{tail}"
    assert parse(TOOLS, output) == [Call("edit", {"path": "a.html", "text": "hello"})]


@pytest.mark.parametrize("seed", range(4))
def test_streaming_matches_complete_output(seed: int):
    """Streamed and non-streamed arguments agree for random values and tags.

    Values without tags must also come back unchanged. Parameter names are
    unique, because a repeated key changes an earlier value and upstream
    streaming cannot express that.
    """
    rng = random.Random(seed)
    tools = {"f": {"type": "object", "properties": {}}}
    for case in range(40):
        params = _random_params(rng, with_tags=bool(case % 2))
        output = call_text("f", params)
        if case % 3 == 0:
            output = output[
                : rng.randint(len("<tool_call>\n<function=f>\n"), len(output))
            ]
        complete = extract(tools, output)
        assert stream(tools, output) == complete, output
        assert stream(tools, output, step=3) == complete, output
        if case % 2 == 0 and case % 3 != 0:
            assert complete == [Call("f", params)], output


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("x{}", id="plain"),
        pytest.param("x{}</parameter>y{}", id="literal-closer"),
    ],
)
def test_plain_deltas_skip_conversion(monkeypatch: pytest.MonkeyPatch, value: str):
    """Streaming a ten times longer value scans the arguments as often.

    ``convert_arguments`` and ``extend_open_value`` both start with ``_scan``,
    which reads the whole argument text. Without the fast path, every delta
    of the value would scan once more.
    """
    scans = 0
    scan = qwen3_arguments._scan

    def counting_scan(*args: object, **kwargs: object) -> qwen3_arguments._Scan:
        nonlocal scans
        scans += 1
        return scan(*args, **kwargs)

    monkeypatch.setattr(qwen3_arguments, "_scan", counting_scan)

    counts = []
    for length in (100, 1000):
        text = value.format("x" * length, "x" * length)
        output = call_text("edit", {"path": "a.html", "text": text})
        scans = 0
        assert stream(TOOLS, output) == [Call("edit", {"path": "a.html", "text": text})]
        counts.append(scans)
    assert counts[0] == counts[1]


def test_install_is_idempotent():
    """A second install keeps the upstream functions as the originals."""
    upstream = qwen3._tt_original_qwen3_arg_converter

    qwen3_arguments.install_patches()

    assert qwen3._qwen3_arg_converter is qwen3_arguments.convert_arguments
    assert qwen3._tt_original_qwen3_arg_converter is upstream
    assert upstream is not qwen3_arguments.convert_arguments


def test_each_parser_binds_its_own_closed_params():
    """``Qwen3Parser`` passes one ``closed`` object per parser to both replacements.

    vLLM 0.34 binds ``closed=_ClosedParams()`` to the configured converter and
    extender when they are ``qwen3``'s module functions. After
    ``install_patches`` those are the replacements, so each parser keeps its
    own closed parameters and no state is shared between requests.
    """
    tools = request({"f": {"type": "object", "properties": {}}}).tools
    engines = [
        Qwen3EngineToolParser(CharTokenizer(), tools)._parser_engine for _ in range(2)
    ]

    bound = []
    for engine in engines:
        converter, extender = engine._arg_converter, engine._arg_value_extender
        assert converter.func is qwen3_arguments.convert_arguments
        assert extender.func is qwen3_arguments.extend_open_value
        assert converter.keywords["closed"] is extender.keywords["closed"]
        bound.append(converter.keywords["closed"])
    assert isinstance(bound[0], qwen3._ClosedParams)
    assert bound[0] is not bound[1]


def _arguments(params: dict[str, str]) -> str:
    """Returns the argument text that the parser engine collects for ``call_text``."""
    return call_text("f", params).removeprefix("<tool_call>\n<function=f>")[
        : -len("</tool_call>")
    ]


def _random_params(rng: random.Random, with_tags: bool) -> dict[str, str]:
    """Returns up to three parameters with random values, tag text if ``with_tags``."""
    plain = ["x", " ", "\n", '"', "\\", "é", "<", ">", "/", "<div>", "</div>"]
    tags = [
        "</parameter>",
        "</function>",
        "</tool_call>",
        "</parameter>\n",
        "\n</function>\n",
        "</parameter >",
        "< /function>",
        "</tool_call >",
    ]
    atoms = plain + (tags if with_tags else [])
    return {
        key: "".join(rng.choice(atoms) for _ in range(rng.randint(0, 10)))
        for key in rng.sample("abc", rng.randint(1, 3))
    }


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            _arguments({"a": "x</parameter>y", "b": "<p>\n</parameter>\n</p>"}),
            id="literal-parameter-closers",
        ),
        pytest.param(
            _arguments({"a": "a</function>b", "b": "\n</function>\n", "c": "z"}),
            id="literal-function-closers",
        ),
        pytest.param(
            "\n<parameter=a>\nx\n<parameter=b>\ny\n</parameter>\n<parameter=c>\nz",
            id="closer-omitted",
        ),
        pytest.param(
            _arguments({"a": "1", "b": "2"}) + "<parameter=a>\n3\n</parameter>\n",
            id="repeated-name",
        ),
        pytest.param(
            "\n<parameter=a>\nx\n</parameter>\n</function>\n<function=g>\n",
            id="next-call-after-closer",
        ),
    ]
    + [
        pytest.param(
            _arguments(_random_params(random.Random(seed), True)), id=f"random-{seed}"
        )
        for seed in range(8)
    ],
)
def test_closed_params_give_the_full_scan_result(text: str):
    """Reusing ``closed`` gives what a scan of the whole text gives, at every prefix.

    The text grows one character at a time, as streamed arguments do, so
    ``closed`` sees each partially closed value: a ``</parameter>`` before
    the text that decides it, and literal tags inside values.
    """
    closed = qwen3._ClosedParams()
    for end in range(len(text) + 1):
        prefix, delta = text[:end], text[end : end + 4]
        assert qwen3_arguments.convert_arguments(
            prefix, True, closed
        ) == qwen3_arguments.convert_arguments(prefix, True), prefix
        reused = qwen3_arguments.extend_open_value(prefix, closed)
        scanned = qwen3_arguments.extend_open_value(prefix)
        assert (reused is None) == (scanned is None), prefix
        if reused is not None:
            assert reused(delta) == scanned(delta), prefix
    assert qwen3_arguments.convert_arguments(
        text, False, closed
    ) == qwen3_arguments.convert_arguments(text, False)


def test_consecutive_calls_keep_their_own_arguments(parse: Parse):
    """Closed parameters of one call do not leak into the next call.

    The second call starts like the first up to a ``</parameter>`` that the
    first call's next ``<parameter=`` makes real and the second call's text
    makes literal, so it must not reuse the first call's ``a``. The fourth
    call starts like the first and may reuse it.
    """
    params = [
        {"a": "x", "b": "y</parameter>z"},
        {"a": "x\n</parameter>\nw"},
        {"c": "w"},
        {"a": "x", "d": "v"},
    ]
    output = "\n".join(call_text("f", one) for one in params)

    assert parse({"f": {"type": "object", "properties": {}}}, output) == [
        Call("f", one) for one in params
    ]


def test_long_stream_decides_each_parameter_once(
    parse: Parse, monkeypatch: pytest.MonkeyPatch
):
    """A call with many parameters parses right and closes each value once.

    Every third value holds a literal ``</parameter>``, so the converter runs
    on most deltas. Without the closed parameters that ``Qwen3Parser`` binds,
    each streamed conversion would close every earlier parameter again. The
    last value closes only in the final conversion, which runs on complete
    arguments.
    """
    closes = 0
    value_end = qwen3_arguments._value_end

    def counting_value_end(
        text: str, start: int, partial: bool
    ) -> qwen3_arguments._ValueEnd:
        nonlocal closes
        end = value_end(text, start, partial)
        closes += partial and end.closed
        return end

    monkeypatch.setattr(qwen3_arguments, "_value_end", counting_value_end)
    params = {
        f"p{i}": f"v{i}</parameter>w" if i % 3 == 0 else f"v{i}" for i in range(200)
    }

    assert parse(
        {"f": {"type": "object", "properties": {}}}, call_text("f", params)
    ) == [Call("f", params)]
    assert closes == len(params) - 1
