# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Types parser-engine tool-call arguments by the complete tool schema.

``ParserEngine`` (``vllm.parser.engine.parser_engine``) is the base class of
every engine-based parser in ``vllm.parser``, not only Qwen3: Qwen3, GLM-4.7,
Gemma 4, MiniMax-M2, Kimi-K2, Mistral, and the others, and the ``*_engine``
tool parsers built on them. ``ParserEngine._fix_arg_types`` receives argument
values as text and converts each value to the JSON type that the tool schema
declares for its parameter. In vLLM 0.34.0 that conversion has two defects:

- ``find_tool_properties`` returns the raw ``properties`` of the tool
  parameters. A parameter declared through a local ``$ref`` (Pydantic writes
  one for every nested model) or through ``allOf`` therefore has no type, and
  its value stays a JSON string (vLLM issue 46924, plugin issue 349).
- ``coerce_to_schema_type`` tries the integer, number, boolean, and null types
  before ``string``. For a union such as ``["string", "integer"]`` it turns the
  string ``007`` into ``7`` (vLLM issue 62252).

``install_patches`` replaces ``find_tool_properties`` in the ``parser_engine``
module, which imports it from ``vllm.tool_parsers.utils``, and wraps
``ParserEngine._coerce_value``. The patches therefore change the arguments of
every parser-engine parser. Parsers that import those functions into their own
namespace (``deepseek_v4``, ``minimax_m3``, and the ``k2_horizon`` and
``step3`` tool parsers) keep the upstream behavior.

TODO: remove each patch once the pinned vLLM fixes its issue.
"""

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import unquote

from vllm.parser.engine import parser_engine
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.tool_parsers import utils as tool_utils
from vllm.tool_parsers.utils import Tool

__all__ = (
    "check_upstream",
    "install_patches",
    "keeps_raw_string",
    "resolve_properties",
)

# Bounds the nesting depth of ``_resolve`` on recursive or very deep schemas.
_MAX_DEPTH = 32

# Schema keys whose value maps names to subschemas.
_SCHEMA_MAPS = ("properties", "patternProperties")
# Schema keys whose value is one subschema, or a list of subschemas.
_SCHEMA_ITEMS = ("items", "additionalProperties", "prefixItems", "anyOf", "oneOf")
# Keys that ``extract_types_from_schema`` reads to type a value. It types a
# schema by the union of what they allow, so ``_merge`` replaces them by one
# ``type`` when both merged schemas have some of them.
_TYPING_KEYS = ("type", "enum", "anyOf", "oneOf", "allOf")

# Upstream functions that the patches wrap or call, with their parameters. A
# patched name keeps its upstream function in ``_original_name(name)``.
_UPSTREAM_PARAMETERS = (
    (parser_engine, "find_tool_properties", ["tools", "tool_name"]),
    (parser_engine, "coerce_to_schema_type", ["value", "schema_type"]),
    (parser_engine, "extract_types_from_schema", ["schema"]),
    (ParserEngine, "_coerce_value", ["value", "schema"]),
)
# ``vllm.tool_parsers.utils`` names that ``_find_parameters`` and
# ``keeps_raw_string`` read.
_UPSTREAM_NAMES = (
    "FunctionTool",
    "NamespaceTool",
    "CustomTool",
    "iter_response_function_tool_info",
    "_is_function_tool",
    "_extract_tool_info",
    "_TYPE_ALIASES",
)


def install_patches() -> None:
    """Installs the ``$ref``/``allOf`` resolution and the string-union fix.

    Runs ``check_upstream`` before it changes anything. Each patch stores the
    replaced function in a ``_tt_original_*`` attribute of the patched module
    or class; a second call finds that marker and changes nothing.

    Raises
    ------
    RuntimeError
        From ``check_upstream``.
    """
    check_upstream()
    _install_properties_patch()
    _install_string_union_patch()


def check_upstream() -> None:
    """Raises unless vLLM has the functions that the patches wrap and read.

    Raises
    ------
    RuntimeError
        If a function in ``_UPSTREAM_PARAMETERS`` is missing or takes other
        parameters, or ``vllm.tool_parsers.utils`` lacks a name in
        ``_UPSTREAM_NAMES``.
    """
    for owner, name, expected in _UPSTREAM_PARAMETERS:
        function = getattr(owner, _original_name(name), getattr(owner, name, None))
        found = (
            None if function is None else list(inspect.signature(function).parameters)
        )
        if found != expected:
            raise RuntimeError(
                f"{owner.__name__}.{name} takes {found}, expected {expected}; "
                "update vllm_tt_plugin.parsers.tool_schema."
            )
    missing = [name for name in _UPSTREAM_NAMES if not hasattr(tool_utils, name)]
    if missing:
        raise RuntimeError(
            f"vllm.tool_parsers.utils has no {missing}; "
            "update vllm_tt_plugin.parsers.tool_schema."
        )


def resolve_properties(parameters: dict[str, Any]) -> dict[str, Any]:
    """Returns the parameter schemas of a tool with local references resolved.

    Parameters
    ----------
    parameters
        JSON schema of the tool's parameters, as the request supplied it. It is
        not modified.

    Returns
    -------
    dict
        The ``properties`` of ``parameters`` after ``_resolve`` merged each
        ``allOf``, including ``allOf`` at the schema root, and each local
        ``$ref`` (``#/...``) with the keys next to it. A merged schema allows
        only the types that every merged schema allows. Members that
        ``_merge`` cannot combine stay under ``allOf``, and the parser engine
        types the value by the union of their types, as upstream does. Empty
        when the resolved schema has no ``properties`` object. A reference
        that is not local, points nowhere, or refers to a schema that
        contains it is dropped, so that subschema is typed by its other keys
        as upstream types it.

    Examples
    --------
    >>> from vllm_tt_plugin.parsers.tool_schema import resolve_properties
    >>> resolve_properties(
    ...     {
    ...         "$defs": {"Point": {"type": "object"}},
    ...         "properties": {"at": {"$ref": "#/$defs/Point"}},
    ...     }
    ... )
    {'at': {'type': 'object'}}
    """
    properties = _resolve(parameters, parameters, ()).get("properties")
    return properties if isinstance(properties, dict) else {}


def keeps_raw_string(value: str, schema_type: str | list[str], result: Any) -> bool:
    """Tells whether a coerced scalar must stay the model's original text.

    Parameters
    ----------
    value
        Argument text that the model wrote as a string.
    schema_type
        JSON schema type name or names of the parameter, before alias
        normalization (``"str"``, ``"int"``, ...).
    result
        What upstream ``coerce_to_schema_type`` returned for ``value``.

    Returns
    -------
    bool
        True when the schema allows ``"string"``, ``result`` is a JSON scalar
        (null, boolean, or number), and serializing ``result`` does not give
        back ``value`` (without surrounding whitespace). The string is then
        the only schema type that keeps the value unchanged.

    Examples
    --------
    >>> from vllm_tt_plugin.parsers.tool_schema import keeps_raw_string
    >>> keeps_raw_string("007", ["string", "integer"], 7)
    True
    >>> keeps_raw_string("7", ["string", "integer"], 7)
    False
    """
    if not (result is None or isinstance(result, (int, float))):
        return False
    names = _type_names(schema_type) or set()
    return "string" in names and json.dumps(result) != value.strip()


def _install_properties_patch() -> None:
    """Makes the parser engine read parameter types through ``resolve_properties``.

    The replacement returns upstream's result for a schema without ``$ref`` or
    ``allOf``, so only schemas that use them change.

    The parser engine looks up the properties on every streamed conversion.
    The replacement keeps the result for the last ``parameters`` object it
    saw, compared by identity, and holds that object so its ``id`` cannot be
    reused. vLLM does not change a request's tool schemas while it parses the
    output. Concurrent requests replace each other's entry, which costs a
    new resolution but cannot give another schema's result.
    """
    if hasattr(parser_engine, _original_name("find_tool_properties")):
        return
    original = parser_engine.find_tool_properties
    setattr(parser_engine, _original_name("find_tool_properties"), original)
    # (parameters, resolved properties or None for upstream's result), replaced
    # as one tuple so a concurrent reader never pairs two different schemas.
    last: tuple[dict | None, dict | None] = (None, None)

    def find_tool_properties(
        tools: list[Tool] | None, tool_name: str
    ) -> dict[str, Any]:
        nonlocal last
        parameters = _find_parameters(tools, tool_name)
        if not isinstance(parameters, dict):
            return original(tools, tool_name)
        seen, resolved = last
        if seen is not parameters:
            if _uses_ref_or_all_of(parameters):
                resolved = resolve_properties(parameters)
            else:
                resolved = None
            last = (parameters, resolved)
        return original(tools, tool_name) if resolved is None else resolved

    parser_engine.find_tool_properties = find_tool_properties


def _install_string_union_patch() -> None:
    """Keeps a string value as written when ``keeps_raw_string`` says coercion loses it.

    Wraps ``ParserEngine._coerce_value``, not ``coerce_to_schema_type``:
    ``_coerce_value`` also passes ``json.dumps`` of a native JSON number, which
    JSON-native parsers such as Llama 3 and Gemma 4 produce, to
    ``coerce_to_schema_type``. That text is not what the model wrote, so for
    ``["string", "number"]`` the number ``1.0`` would become the string
    ``"1.0"``. Values that are not strings take the upstream path unchanged.
    ``_coerce_value`` reaches nested values through ``ParserEngine``, so they
    get the wrapper too.
    """
    if _original_name("_coerce_value") in vars(ParserEngine):
        return
    original: Callable[[object, dict], tuple[object, bool]] = ParserEngine._coerce_value
    setattr(ParserEngine, _original_name("_coerce_value"), staticmethod(original))

    def coerce_value(value: object, schema: dict) -> tuple[object, bool]:
        if not isinstance(value, str):
            return original(value, schema)
        types = parser_engine.extract_types_from_schema(schema)
        result = parser_engine.coerce_to_schema_type(value, types)
        if result is value or keeps_raw_string(value, types, result):
            return value, False
        return result, True

    ParserEngine._coerce_value = staticmethod(coerce_value)


def _original_name(name: str) -> str:
    """Returns the attribute that keeps the upstream function of a patched ``name``."""
    return "_tt_original_" + name.lstrip("_")


def _find_parameters(tools: Sequence[Tool] | None, name: str) -> dict[str, Any] | None:
    """Returns the parameters schema of the function tool ``name``, or None.

    Walks ``tools`` the way upstream ``find_tool_properties`` does: Responses
    tools through ``iter_response_function_tool_info``, chat tools through
    ``_extract_tool_info``. The first tool with that name wins.
    """
    responses_tools = (
        tool_utils.FunctionTool,
        tool_utils.NamespaceTool,
        tool_utils.CustomTool,
    )
    for tool in tools or ():
        if isinstance(tool, responses_tools):
            infos = tool_utils.iter_response_function_tool_info(tool)
        elif tool_utils._is_function_tool(tool):
            infos = [tool_utils._extract_tool_info(tool)]
        else:
            continue
        for tool_name, parameters in infos:
            if tool_name == name:
                return parameters
    return None


def _uses_ref_or_all_of(node: Any) -> bool:
    """Tells whether a schema contains a ``$ref`` or ``allOf`` key at any depth."""
    if isinstance(node, dict):
        return (
            "$ref" in node
            or "allOf" in node
            or any(map(_uses_ref_or_all_of, node.values()))
        )
    if isinstance(node, list):
        return any(map(_uses_ref_or_all_of, node))
    return False


def _resolve(node: Any, root: dict, refs: tuple[str, ...], depth: int = 0) -> Any:
    """Returns a copy of ``node`` with local ``$ref`` replaced and ``allOf`` merged.

    Parameters
    ----------
    node
        Subschema to resolve. A non-dict value is returned as it is.
    root
        Schema that ``#/...`` pointers are relative to.
    refs
        References being resolved on the path to ``node``. A reference to one
        of them is a cycle and is dropped.
    depth
        Nesting depth of this call. At ``_MAX_DEPTH`` the node is returned
        unresolved.

    Notes
    -----
    A ``$ref`` target and the keys next to the ``$ref`` must both hold, so
    ``_conjoin`` combines them as it combines ``allOf`` members. Only
    subschemas under the keys in ``_SCHEMA_MAPS`` and ``_SCHEMA_ITEMS`` are
    resolved; other values are deep-copied.
    """
    if not isinstance(node, dict) or depth >= _MAX_DEPTH:
        return node
    ref = node.get("$ref")
    if isinstance(ref, str):
        rest = {key: value for key, value in node.items() if key != "$ref"}
        resolved_rest = _resolve(rest, root, refs, depth + 1)
        target = _resolve_pointer(root, ref) if ref.startswith("#") else None
        if ref in refs or not isinstance(target, dict):
            return resolved_rest
        return _conjoin(
            resolved_rest, [_resolve(target, root, (*refs, ref), depth + 1)]
        )

    resolved: dict[str, Any] = {}
    for key, value in node.items():
        if key == "allOf":
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            resolved[key] = {
                name: _resolve(sub, root, refs, depth + 1)
                for name, sub in value.items()
            }
        elif key in _SCHEMA_ITEMS and isinstance(value, dict):
            resolved[key] = _resolve(value, root, refs, depth + 1)
        elif key in _SCHEMA_ITEMS and isinstance(value, list):
            resolved[key] = [_resolve(sub, root, refs, depth + 1) for sub in value]
        else:
            resolved[key] = copy.deepcopy(value)
    members = node.get("allOf")
    if not isinstance(members, list):
        return resolved
    return _conjoin(
        resolved,
        [
            _resolve(member, root, refs, depth + 1)
            for member in members
            if isinstance(member, dict)
        ],
    )


def _resolve_pointer(root: dict, ref: str) -> Any:
    """Returns the node that the JSON pointer fragment ``ref`` names, or None.

    ``ref`` is a URI fragment: ``#`` and a percent-encoded RFC 6901 pointer
    (empty, or ``/`` and tokens). Other fragments, such as ``$anchor`` names,
    give None.
    """
    pointer = unquote(ref.removeprefix("#"))
    if not pointer:
        return root
    if not pointer.startswith("/"):
        return None
    node: Any = root
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdecimal() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _conjoin(base: dict, members: list[dict]) -> dict:
    """Returns one schema that requires ``base`` and every schema in ``members``.

    ``_merge`` folds the members into ``base`` in order. If any step fails,
    the result is ``base`` with the members added to its ``allOf``, which the
    parser engine types by the union of all their types, as upstream does.
    Whether a step fails does not depend on the order of ``members``.
    """
    merged: dict | None = base
    for member in members:
        merged = _merge(merged, member)
        if merged is None:
            return {**base, "allOf": [*base.get("allOf", ()), *members]}
    return merged


def _merge(base: dict, other: dict) -> dict | None:
    """Returns one schema that requires both ``base`` and ``other``, or None.

    Combines the keys that the parser engine reads to type a value:

    - ``_TYPING_KEYS``: when both schemas have some, the result has only a
      ``type``: ``_intersect_types`` of the types that
      ``extract_types_from_schema`` reads from each schema. The engine types
      a schema by the union of these keys, so a ``type`` next to an ``anyOf``,
      ``oneOf``, or ``enum`` from the other schema would add back types that
      one schema excludes. When only one schema has some, they stay as
      written.
    - ``properties``: per name; a name in both gets ``_conjoin`` of its two
      schemas. The boolean schema ``true`` allows anything and ``false``
      nothing, so ``true`` gives way to the other schema and ``false``
      replaces it. ``items``: ``_conjoin`` of the two schemas.
    - ``required``: lists are joined without duplicates.

    Any other key keeps the value in ``base``; the parser engine does not
    read it. The engine ignores ``properties`` and ``items`` inside an
    ``anyOf`` or ``oneOf`` member, so replacing those keys loses nothing.

    Returns None when the two cannot be combined: the type intersection is
    empty, or ``items`` differs and is not two schemas.
    """
    merged = dict(base)
    for key, value in other.items():
        if key not in merged:
            merged[key] = value
            continue
        current = merged[key]
        if key == "properties" and isinstance(value, dict):
            properties = dict(current) if isinstance(current, dict) else {}
            for name, schema in value.items():
                prior = properties.get(name, True)
                if isinstance(prior, dict) and isinstance(schema, dict):
                    properties[name] = _conjoin(prior, [schema])
                elif prior is True or schema is False:
                    properties[name] = schema
            merged[key] = properties
        elif key == "items" and current != value:
            if not (isinstance(current, dict) and isinstance(value, dict)):
                return None
            merged[key] = _conjoin(current, [value])
        elif key == "required" and isinstance(value, list):
            current = current if isinstance(current, list) else []
            merged[key] = current + [name for name in value if name not in current]
    if any(key in base for key in _TYPING_KEYS) and any(
        key in other for key in _TYPING_KEYS
    ):
        types = _intersect_types(
            parser_engine.extract_types_from_schema(base),
            parser_engine.extract_types_from_schema(other),
        )
        if types is None:
            return None
        for key in _TYPING_KEYS:
            merged.pop(key, None)
        merged["type"] = types
    return merged


def _intersect_types(first: Any, second: Any) -> str | list[str] | None:
    """Returns the JSON types that both ``type`` values allow, or None.

    Names are normalized as ``coerce_to_schema_type`` normalizes them
    (``"int"`` is ``"integer"``). ``"integer"`` is part of ``"number"``, so
    ``"number"`` and ``["integer", "string"]`` give ``"integer"``. The result
    is one name, or a sorted list of names. None when the intersection is
    empty or either value is neither a string nor a list of strings.
    """
    names = [_type_names(first), _type_names(second)]
    if names[0] is None or names[1] is None:
        return None
    for one in names:
        if "number" in one:
            one.add("integer")
    common = names[0] & names[1]
    if "number" in common:
        common.discard("integer")
    if not common:
        return None
    return common.pop() if len(common) == 1 else sorted(common)


def _type_names(schema_type: Any) -> set[str] | None:
    """Returns the normalized names of a ``type`` value, or None if malformed."""
    types = [schema_type] if isinstance(schema_type, str) else schema_type
    if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
        return None
    aliases = tool_utils._TYPE_ALIASES
    return {aliases.get(t.strip().lower(), t.strip().lower()) for t in types}
