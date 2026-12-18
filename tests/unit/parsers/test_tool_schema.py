# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks argument types that vLLM's parser engine derives from tool schemas.

Each case runs the upstream ``qwen3_coder`` parser class after
``install_patches``, on the complete output and on the streamed output. The
model writes every argument as text; the tool schema decides its JSON type.
Native JSON values go through the ``llama3_json`` parser class.
"""

import copy
import json
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import pytest
from vllm.tool_parsers.llama_json_engine_tool_parser import LlamaJsonEngineToolParser

from tests.support import parser_patches
from tests.support.tool_calls import (
    Call,
    CharTokenizer,
    call_text,
    extract,
    request,
    stream,
)
from vllm_tt_plugin.parsers import tool_schema

Parse = Callable[[dict[str, dict], str], list[Call]]

POINT = {
    "type": "object",
    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
}


class Case(NamedTuple):
    """One tool parameters schema, the argument text, and the parsed value."""

    parameters: dict
    text: str
    expected: Any


@pytest.fixture(autouse=True)
def installed() -> Iterator[None]:
    """Installs the patches for one test and restores upstream vLLM afterward."""
    restore = parser_patches.snapshot()
    tool_schema.install_patches()
    yield
    restore()


@pytest.fixture(
    params=[pytest.param(extract, id="one-shot"), pytest.param(stream, id="streamed")]
)
def parse(request: pytest.FixtureRequest) -> Parse:
    """Parses a model output on the non-streaming or the streaming path."""
    return request.param


def _parse_arg(parse: Parse, parameters: dict, text: str) -> Any:
    """Returns the parsed value of the single argument ``arg`` of tool ``f``."""
    calls = parse({"f": parameters}, call_text("f", {"arg": text}))
    assert [call.name for call in calls] == ["f"]
    return calls[0].arguments["arg"]


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case(
                {
                    "$defs": {"Point": POINT},
                    "properties": {"arg": {"$ref": "#/$defs/Point"}},
                },
                '{"x": 1, "y": 2}',
                {"x": 1, "y": 2},
            ),
            id="ref-to-object",
        ),
        pytest.param(
            Case(
                {
                    "$defs": {"Count": {"type": "integer"}},
                    "properties": {
                        "arg": {"$ref": "#/$defs/Count", "description": "n"}
                    },
                },
                "12",
                12,
            ),
            id="ref-with-sibling-keys",
        ),
        pytest.param(
            Case(
                {
                    "definitions": {"Count": {"type": "integer"}},
                    "properties": {"arg": {"$ref": "#/definitions/Count"}},
                },
                "3",
                3,
            ),
            id="definitions-ref",
        ),
        pytest.param(
            Case(
                {
                    "$defs": {"Point": POINT},
                    "properties": {"arg": {"allOf": [{"$ref": "#/$defs/Point"}]}},
                },
                '{"x": 1, "y": 2}',
                {"x": 1, "y": 2},
            ),
            id="allof-ref-property",
        ),
        pytest.param(
            Case(
                {
                    "$defs": {"Point": POINT},
                    "properties": {
                        "arg": {"anyOf": [{"$ref": "#/$defs/Point"}, {"type": "null"}]}
                    },
                },
                '{"x": 1, "y": 2}',
                {"x": 1, "y": 2},
            ),
            id="optional-ref",
        ),
        pytest.param(
            Case(
                {
                    "allOf": [
                        {"type": "object", "properties": {"arg": {"type": "integer"}}}
                    ]
                },
                "5",
                5,
            ),
            id="allof-at-root",
        ),
        pytest.param(
            Case(
                {
                    "$defs": {
                        "Node": {
                            "type": "object",
                            "properties": {
                                "children": {
                                    "type": "array",
                                    "items": {"$ref": "#/$defs/Node"},
                                }
                            },
                        }
                    },
                    "properties": {"arg": {"$ref": "#/$defs/Node"}},
                },
                '{"children": [{"children": []}]}',
                {"children": [{"children": []}]},
            ),
            id="recursive-ref",
        ),
    ],
)
def test_reference_gives_argument_type(parse: Parse, case: Case):
    """A parameter typed through ``$ref`` or ``allOf`` gets that JSON type."""
    assert _parse_arg(parse, case.parameters, case.text) == case.expected


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        pytest.param(
            {
                "$defs": {"My Type": {"type": "integer"}},
                "properties": {"n": {"$ref": "#/$defs/My%20Type"}},
            },
            {"n": {"type": "integer"}},
            id="percent-encoded-name",
        ),
        pytest.param(
            {
                "$defs": {"a/b~c": {"type": "integer"}},
                "properties": {"n": {"$ref": "#/$defs/a~1b~0c"}},
            },
            {"n": {"type": "integer"}},
            id="escaped-name",
        ),
        pytest.param(
            {"": {"type": "integer"}, "properties": {"n": {"$ref": "#/"}}},
            {"n": {"type": "integer"}},
            id="empty-name",
        ),
        pytest.param(
            {
                "$defs": {"X": {"$anchor": "properties", "type": "integer"}},
                "properties": {"n": {"$ref": "#properties"}},
            },
            {"n": {}},
            id="anchor-not-a-pointer",
        ),
    ],
)
def test_reference_follows_json_pointer_fragment(parameters: dict, expected: dict):
    """A ``$ref`` fragment resolves as a percent-encoded RFC 6901 pointer.

    A fragment that is not a pointer, such as a ``$anchor`` name, is
    dropped like any other reference that points nowhere, so it cannot
    select a key at the schema root.
    """
    assert tool_schema.resolve_properties(parameters) == expected


def test_unresolvable_reference_keeps_string(parse: Parse):
    """A reference that points nowhere leaves the value a string, as upstream."""
    parameters = {"properties": {"arg": {"$ref": "#/$defs/Missing"}}}
    assert _parse_arg(parse, parameters, "12") == "12"


@pytest.mark.parametrize(
    ("types", "text", "expected"),
    [
        pytest.param(["string", "integer"], "007", "007", id="leading-zeros"),
        pytest.param(["string", "number"], "1.50", "1.50", id="trailing-zero"),
        pytest.param(["str", "int"], "+5", "+5", id="type-aliases"),
        pytest.param(["string", "integer"], "42", 42, id="exact-integer"),
        pytest.param(["string", "boolean"], "true", True, id="exact-boolean"),
        pytest.param(["string", "null"], "null", None, id="exact-null"),
        pytest.param(["integer"], "007", 7, id="no-string-type"),
    ],
)
def test_string_union_keeps_value_as_written(
    parse: Parse, types: list[str], text: str, expected: Any
):
    """A union with ``string`` converts a scalar only when nothing is lost."""
    parameters = {"properties": {"arg": {"type": types}}}
    assert _parse_arg(parse, parameters, text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("1.0", 1.0, id="whole-float"),
        pytest.param("0.0", 0.0, id="zero"),
        pytest.param("-0.0", 0.0, id="negative-zero"),
        pytest.param("1e20", 1e20, id="exponent"),
        pytest.param('"007"', "007", id="string"),
    ],
)
def test_string_union_keeps_native_json_type(text: str, expected: Any):
    """A JSON-native parser's number stays a number, and its string a string.

    ``ParserEngine._coerce_value`` passes ``json.dumps`` of a native number to
    ``coerce_to_schema_type``. That text is not what the model wrote, so the
    string union must not keep it as a string.
    """
    req = request({"f": {"properties": {"arg": {"type": ["string", "number"]}}}})
    parser = LlamaJsonEngineToolParser(CharTokenizer(), req.tools)
    output = f'{{"name": "f", "parameters": {{"arg": {text}}}}}'

    [call] = parser.extract_tool_calls(output, req).tool_calls
    value = json.loads(call.function.arguments)["arg"]

    assert isinstance(value, str) == isinstance(expected, str)
    assert value == expected


@pytest.mark.parametrize(
    "order", [pytest.param(1, id="as-written"), pytest.param(-1, id="reversed")]
)
@pytest.mark.parametrize(
    ("members", "text", "expected"),
    [
        pytest.param(
            [{"type": ["integer", "string"]}, {"type": "integer"}],
            "007",
            7,
            id="integer-only",
        ),
        pytest.param(
            [{"type": ["number", "string"]}, {"type": "integer"}],
            "007",
            7,
            id="integer-within-number",
        ),
        pytest.param(
            [{"type": ["integer", "string"]}, {"type": ["string", "integer"]}],
            "007",
            "007",
            id="both-allow-string",
        ),
        pytest.param(
            [{"type": ["str", "int"]}, {"type": "string"}], "42", "42", id="string-only"
        ),
    ],
)
def test_all_of_allows_only_common_types(
    parse: Parse, order: int, members: list[dict], text: str, expected: Any
):
    """A value gets a type that every ``allOf`` member allows, in either order."""
    parameters = {"properties": {"arg": {"allOf": members[::order]}}}
    assert _parse_arg(parse, parameters, text) == expected


@pytest.mark.parametrize(
    ("target", "sibling"),
    [
        pytest.param(
            {"type": "integer"}, {"type": ["integer", "string"]}, id="narrower-target"
        ),
        pytest.param(
            {"type": ["integer", "string"]}, {"type": "integer"}, id="narrower-sibling"
        ),
    ],
)
def test_reference_and_sibling_type_both_hold(
    parse: Parse, target: dict, sibling: dict
):
    """A ``$ref`` target and a ``type`` next to the ``$ref`` both restrict the value."""
    parameters = {
        "$defs": {"Id": target},
        "properties": {"arg": {"$ref": "#/$defs/Id", **sibling}},
    }
    assert _parse_arg(parse, parameters, "007") == 7


INTEGER_OR_STRING = [{"type": "integer"}, {"type": "string"}]


@pytest.mark.parametrize(
    "order", [pytest.param(1, id="as-written"), pytest.param(-1, id="reversed")]
)
@pytest.mark.parametrize(
    "union",
    [
        pytest.param({"anyOf": INTEGER_OR_STRING}, id="anyof"),
        pytest.param({"oneOf": INTEGER_OR_STRING}, id="oneof"),
        pytest.param({"enum": ["007", 7]}, id="enum"),
    ],
)
def test_type_narrows_union_through_all_of(parse: Parse, order: int, union: dict):
    """An ``allOf`` ``type`` member removes the types it excludes from a union.

    The parser engine types a schema by the union of its ``type``, ``anyOf``,
    ``oneOf``, and ``enum``, so the merged schema must not keep the wider
    union next to the narrower ``type``.
    """
    members = [union, {"type": "integer"}][::order]
    parameters = {"properties": {"arg": {"allOf": members}}}
    assert _parse_arg(parse, parameters, "007") == 7


@pytest.mark.parametrize(
    "union",
    [
        pytest.param({"anyOf": INTEGER_OR_STRING}, id="anyof"),
        pytest.param({"enum": ["007", 7]}, id="enum"),
    ],
)
def test_type_next_to_reference_narrows_its_union(parse: Parse, union: dict):
    """A ``type`` next to a ``$ref`` removes the types it excludes from the target."""
    parameters = {
        "$defs": {"Id": union},
        "properties": {"arg": {"$ref": "#/$defs/Id", "type": "integer"}},
    }
    assert _parse_arg(parse, parameters, "007") == 7


@pytest.mark.parametrize(
    "members",
    [
        pytest.param([{"type": "string"}, {"type": "integer"}], id="no-common-type"),
        pytest.param(
            [{"enum": ["a", "b"]}, {"type": "integer"}], id="enum-without-common-type"
        ),
    ],
)
def test_conflicting_all_of_stays_unmerged(members: list[dict]):
    """Members that one schema cannot express stay under ``allOf``.

    The parser engine then types the value by the union of their types, as
    upstream does, instead of by whichever member came first.
    """
    parameters = {"properties": {"arg": {"description": "d", "allOf": members}}}

    assert tool_schema.resolve_properties(parameters) == {
        "arg": {"description": "d", "allOf": members}
    }


@pytest.mark.parametrize(
    "order", [pytest.param(1, id="as-written"), pytest.param(-1, id="reversed")]
)
@pytest.mark.parametrize(
    ("boolean", "expected"),
    [
        pytest.param(True, {"type": "integer"}, id="true-allows-anything"),
        pytest.param(False, False, id="false-allows-nothing"),
    ],
)
def test_boolean_property_schema_merges_in_either_order(
    order: int, boolean: bool, expected: Any
):
    """A boolean property schema in ``allOf`` combines with a schema the same way.

    ``true`` gives way to the other schema and ``false`` replaces it,
    whichever ``allOf`` member comes first.
    """
    members = [
        {"properties": {"a": boolean}},
        {"properties": {"a": {"type": "integer"}}},
    ]
    parameters = {"allOf": members[::order]}

    assert tool_schema.resolve_properties(parameters) == {"a": expected}


def test_streamed_call_resolves_its_schema_once(monkeypatch: pytest.MonkeyPatch):
    """A streamed call resolves its tool's schema once, not on every delta.

    The parser engine looks up the properties on every streamed conversion.
    A request with another schema object still gets its own types.
    """
    resolves = 0
    resolve = tool_schema.resolve_properties

    def counting_resolve(parameters: dict[str, Any]) -> dict[str, Any]:
        nonlocal resolves
        resolves += 1
        return resolve(parameters)

    monkeypatch.setattr(tool_schema, "resolve_properties", counting_resolve)
    params = {"n": "12345", "m": "678"}

    def parameters(count_type: str) -> dict:
        return {
            "$defs": {"Count": {"type": count_type}},
            "properties": {
                "n": {"$ref": "#/$defs/Count"},
                "m": {"$ref": "#/$defs/Count"},
            },
        }

    assert stream({"f": parameters("integer")}, call_text("f", params)) == [
        Call("f", {"n": 12345, "m": 678})
    ]
    assert resolves == 1
    assert stream({"f": parameters("string")}, call_text("f", params)) == [
        Call("f", params)
    ]


def test_resolve_properties_leaves_request_schema_unchanged():
    """The request's schema is read, never modified."""
    parameters = {
        "$defs": {"Point": POINT},
        "allOf": [{"properties": {"at": {"$ref": "#/$defs/Point"}}}],
    }
    before = copy.deepcopy(parameters)

    assert tool_schema.resolve_properties(parameters) == {"at": POINT}
    assert parameters == before
