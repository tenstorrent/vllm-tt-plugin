# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 reasoning and DSML tool-call parser with strict call boundaries.

Same grammar and argument decoding as vLLM's ``deepseek_v41`` parser
(``vllm.parser.deepseek_v41``), registered under its own name so a launch opts
in with ``--tool-call-parser deepseek_v41_rel10 --reasoning-parser
deepseek_v41_rel10``. The rules follow the DeepSeek reference decoder
(``encoding/encoding.py``, ``parse_message_from_completion_text``) and the
EvolvingInfra DSML detector:

* A tool call exists only once its invoke is closed by ``</｜DSML｜ invoke>``.
  An invoke cut off by max_tokens or a stop string, closed by the calls closer
  instead, or holding a parameter tag that did not parse, is not a call. The
  upstream parser turns each of these into a call with partial arguments,
  which an agent then executes.
* ``<｜DSML｜ calls>`` (and an invoke outside a calls block) is markup only at
  the start of a line, at the start of the output or right after a think tag.
  Mid-line it is text, so a model that mentions the syntax in its reasoning or
  answer neither ends its reasoning nor emits a call.
* A call's arguments stream while the model writes them: the name once the
  first parameter tag is complete, then the JSON of each parameter, a string
  parameter character by character. The closing brace is sent only when the
  invoke closes and its body parses, so the arguments a client accumulates
  are valid JSON only for a call that exists; for those they equal the
  non-streaming arguments, and the calls come in generation order (the 1214
  checkpoint emits several invokes per turn). A streamed invoke that turns out
  cut off or malformed keeps its index with unterminated arguments; the
  non-streaming result leaves it out. DSV41_PARSER_STREAM_ARGS=0 sends each
  call as one delta when its invoke closes instead.
* The blank line the encoder writes between the content and the calls block
  is not content. A client that sends the message back gets the same prompt
  bytes the model generated, so the turn stays a prefix-cache hit.
* A request without tools has nothing to call, so DSML there is text. The
  serving layer gives such a request tool_choice="none" and strips every call
  the parser returns; read as markup, a turn that opens with a calls block
  (and the text the engine drops after the block) reached the client as an
  empty message.
"""

from __future__ import annotations

import functools
import json
import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.logger import init_logger
from vllm.parser.deepseek_v4 import _unwrap_wrapper_args
from vllm.parser.deepseek_v41 import (
    _PARAM_RE,
    _PARTIAL_PARAM_RE,
    DSML_INVOKE_END,
    DSML_PARAM_CLOSE,
    DSML_PARAM_START,
    DeepSeekV41Parser,
    deepseek_v41_config,
)
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ToolCallSlot
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.tool_parsers.utils import extract_types_from_schema, find_tool_properties

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

logger = init_logger(__name__)

PARSER_NAME = "deepseek_v41_rel10"

_DSML = "｜DSML｜"
# Terminals that open a tool region from plain text; they need a line start.
_LINE_START_TERMINALS = frozenset({"TOOL_START", "INVOKE_PREFIX"})
# The encoder renders reasoning as "<think>...</think>" with no newline, so the
# position after a think tag is a line start for the content that follows.
_SECTION_TERMINALS = frozenset({"THINK_START", "THINK_END"})
_PLAIN_STATES = frozenset({ParserState.CONTENT, ParserState.REASONING})
_TOOL_STATES = frozenset(
    {
        ParserState.TOOL_PREAMBLE,
        ParserState.TOOL_NAME,
        ParserState.TOOL_ARGS,
        ParserState.TOOL_BETWEEN,
    }
)
# The reference encoder joins the content and the calls block with this.
_CALLS_SEPARATOR = "\n\n"
# A parameter value can end in the first characters of one of these.
_VALUE_END_MARKERS = (DSML_PARAM_CLOSE, DSML_PARAM_START, DSML_INVOKE_END)
_MAX_MARKER_LEN = max(map(len, _VALUE_END_MARKERS))
# Value text without a character of any tag: it cannot end the value.
_PLAIN_VALUE_TEXT = re.compile(r"[^<>=｜]*")
# Sole keys that _unwrap_wrapper_args replaces by their contents.
_WRAPPER_KEYS = ("arguments", "input")


def _stream_args_enabled() -> bool:
    value = os.environ.get("DSV41_PARSER_STREAM_ARGS", "1").strip().lower()
    return value not in ("0", "false", "off", "no")


def _stable_value_len(value: str) -> int:
    """Length of the part of an open parameter value that no later text can
    turn into markup: a trailing "<" may begin the parameter's closing tag."""
    pos = value.find("<", max(0, len(value) - _MAX_MARKER_LEN + 1))
    while pos >= 0:
        tail = value[pos:]
        if any(marker.startswith(tail) for marker in _VALUE_END_MARKERS):
            return pos
        pos = value.find("<", pos + 1)
    return len(value)


def _json_key(key: str) -> str:
    return json.dumps(key, ensure_ascii=False) + ": "


class _OpenCall:
    """The invoke being read, and what of its arguments the client has.

    ``done_json`` is the arguments object up to the last complete parameter,
    without the closing brace: the exact prefix json.dumps gives for the
    finished call. ``sent`` is the part already streamed.
    """

    __slots__ = (
        "engine_index",
        "name_parts",
        "raw",
        "scan_pos",
        "keys",
        "done_json",
        "sent",
        "properties",
        "slot",
        "stream_index",
        "frozen",
        "open_mode",
    )

    def __init__(self, engine_index: int) -> None:
        self.engine_index = engine_index
        self.name_parts: list[str] = []
        self.raw = ""
        self.scan_pos = 0
        self.keys: list[str] = []
        self.done_json = ""
        self.sent = ""
        self.properties: dict | None = None
        self.slot: ToolCallSlot | None = None
        self.stream_index: int | None = None
        # Nothing more is streamed for this call before its invoke closes.
        self.frozen = False
        # Set when the call ends inside a parameter value with nothing held
        # back: "string" streams the value, "wait" a value sent when it closes.
        self.open_mode: str | None = None

    @property
    def name(self) -> str:
        return "".join(self.name_parts).strip()


@functools.cache
def deepseek_v41_rel10_config(thinking: bool = False) -> ParserEngineConfig:
    return replace(deepseek_v41_config(thinking=thinking), name=PARSER_NAME)


class _StrictDsmlEngine(StreamingParserEngine):
    """Line-start gating for tool openers and a record of properly closed invokes.

    Installed by swapping the class of the engine the base parser built
    (``_adopt``), which saves building the lexer and drop tables a second time
    for every request.
    """

    def _adopt(self) -> None:
        self.closed_calls: set[int] = set()
        self.entered_tool_region = False
        self._at_line_start = True

    def reset(self, initial_state: ParserState | None = None) -> None:
        super().reset(initial_state=initial_state)
        self._adopt()

    def _emit_for_state(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        if text:
            self._at_line_start = text.endswith("\n")
        return super()._emit_for_state(text, token_count)

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        state = self.state
        if (
            terminal in _LINE_START_TERMINALS
            and state in _PLAIN_STATES
            and not self._at_line_start
        ):
            return self._emit_for_state(value, token_count)
        events = super()._on_terminal(terminal, value, token_count)
        if self.state in _TOOL_STATES and not self.skip_tool_parsing:
            self.entered_tool_region = True
        if (
            terminal == "INVOKE_END"
            and state is ParserState.TOOL_ARGS
            and self.state is ParserState.TOOL_BETWEEN
            and not self.skip_tool_parsing
        ):
            self.closed_calls.add(self.tool_index)
        self._at_line_start = terminal in _SECTION_TERMINALS
        return events


def _malformed_invoke_body(raw_args: str) -> bool:
    """A body whose text outside the parsed parameters still holds DSML markup
    has a parameter that did not parse (unclosed, no name); a body with text and
    no parameter at all is not a DSML argument list either."""
    leftover = _PARAM_RE.sub("", raw_args)
    if _DSML in leftover:
        return True
    return not _PARAM_RE.search(raw_args) and bool(leftover.strip())


class DeepSeekV41Rel10Parser(DeepSeekV41Parser):
    parser_config = staticmethod(deepseek_v41_rel10_config)

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        self._engine.__class__ = _StrictDsmlEngine
        self._engine._adopt()
        self._stream_args = _stream_args_enabled()
        self._init_strict_state()

    def _init_strict_state(self) -> None:
        self._open_call: _OpenCall | None = None
        self._calls: list[ToolCall] = []
        # Stream indices handed out, including invokes dropped after they started.
        self._stream_count = 0
        self._held_ws = ""

    def _reset(self, initial_state: ParserState | None = None) -> None:
        super()._reset(initial_state=initial_state)
        self._init_strict_state()

    def _check_skip_tool_parsing(self, request) -> None:
        super()._check_skip_tool_parsing(request)
        if not getattr(request, "tools", None):
            self.skip_tool_parsing = True

    def _single_pass_parse(self, text, token_ids, initial_state=None):
        # Non-streaming: the result is built from the completed calls only.
        stream_args = self._stream_args
        self._stream_args = False
        try:
            return super()._single_pass_parse(text, token_ids, initial_state)
        finally:
            self._stream_args = stream_args

    def finish_streaming(self) -> DeltaMessage | None:
        events = self._engine.finish()
        if events or self._held_ws:
            return self._events_to_delta(events, finished=True)
        return None

    def _events_to_delta(
        self,
        events: list[SemanticEvent],
        finished: bool = False,
    ) -> DeltaMessage | None:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_deltas: list[DeltaToolCall] = []
        for event in events:
            match event.type:
                case EventType.TEXT_CHUNK:
                    content_parts.append(event.value)
                case EventType.REASONING_CHUNK:
                    reasoning_parts.append(event.value)
                case EventType.REASONING_END:
                    self._reasoning_ended = True
                case EventType.TOOL_CALL_START:
                    self._open_call = _OpenCall(event.tool_index)
                case EventType.TOOL_NAME:
                    call = self._open_call
                    if call is not None and call.engine_index == event.tool_index:
                        call.name_parts.append(event.value)
                case EventType.ARG_VALUE_CHUNK:
                    call = self._open_call
                    if call is not None and call.engine_index == event.tool_index:
                        call.raw += event.value
                        if self._stream_args and not call.frozen:
                            delta = self._advance_call(call, event.value)
                            if delta is not None:
                                tool_deltas.append(delta)
                case EventType.TOOL_CALL_END:
                    call = self._open_call
                    if call is None or call.engine_index != event.tool_index:
                        continue
                    self._open_call = None
                    # The engine also ends a call at the calls closer and at
                    # end of stream; only a closed invoke is a call.
                    if event.tool_index not in self._engine.closed_calls:
                        self._drop_call(call, "unclosed")
                        continue
                    delta = self._complete_call(call)
                    if delta is not None:
                        tool_deltas.append(delta)

        if len(tool_deltas) > 1:
            tool_deltas = self._coalesce_tool_call_deltas(tool_deltas)
        content = self._settle_content("".join(content_parts), finished)
        reasoning = "".join(reasoning_parts) or None
        if content is None and reasoning is None and not tool_deltas:
            return None
        kwargs: dict[str, object] = {}
        if content is not None:
            kwargs["content"] = content
        if reasoning is not None:
            kwargs["reasoning"] = reasoning
        if tool_deltas:
            kwargs["tool_calls"] = tool_deltas
        return DeltaMessage(**kwargs)

    def _settle_content(self, text: str, finished: bool) -> str | None:
        if self.skip_tool_parsing:
            # Reasoning pass: the content is handed to the tool pass verbatim,
            # which settles the whitespace itself.
            return text or None
        text = self._held_ws + text
        body = text.rstrip()
        # Trailing whitespace may be the separator ahead of a calls block: hold
        # it until the next text, the block, or the end of the stream decides.
        held = text[len(body) :]
        self._held_ws = ""
        if body.strip():
            self._content_has_nonws = True
        if self._engine.entered_tool_region:
            # Whitespace-only content before a tool block is dropped, as upstream.
            if self._content_has_nonws:
                body += held.removesuffix(_CALLS_SEPARATOR)
        elif finished:
            body += held
        else:
            self._held_ws = held
        return body or None

    # ── Streaming the arguments of an open invoke ──────────────────────────

    def _call_properties(self, call: _OpenCall) -> dict:
        if call.properties is None:
            call.properties = (
                find_tool_properties(self._tools, call.name) if self._tools else {}
            )
        return call.properties

    def _streamable_string(self, call: _OpenCall, key: str) -> bool:
        """A string="true" value that the schema coercion leaves as it is."""
        prop = self._call_properties(call).get(key)
        if not isinstance(prop, dict):
            return True
        return set(extract_types_from_schema(prop)) == {"string"}

    def _key_streams(self, call: _OpenCall, key: str) -> bool:
        if key in call.keys:
            # json.dumps keeps a repeated key at its first position.
            return False
        properties = self._call_properties(call)
        # A sole wrapper key is unwrapped when the invoke closes.
        return not (
            not call.keys
            and properties
            and key in _WRAPPER_KEYS
            and key not in properties
        )

    def _param_json(
        self, call: _OpenCall, key: str, is_str: str | None, value: str
    ) -> str:
        """The parameter as the finished call serialises it (_dsml_arg_converter,
        then _fix_arg_types)."""
        decoded: object = value
        if is_str != "true":
            try:
                decoded = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                decoded = value
        prop = self._call_properties(call).get(key)
        if isinstance(prop, dict):
            decoded, _ = self._coerce_value(decoded, prop)
        return json.dumps(decoded, ensure_ascii=False)

    def _advance_call(self, call: _OpenCall, chunk: str) -> DeltaToolCall | None:
        if call.open_mode is not None and _PLAIN_VALUE_TEXT.fullmatch(chunk):
            # Text that can neither close the value nor start markup: skip the
            # rescan, which would cost the length of the value on every token.
            if call.open_mode == "wait" or not chunk:
                return None
            piece = json.dumps(chunk, ensure_ascii=False)[1:-1]
            call.sent += piece
            return DeltaToolCall(
                index=call.stream_index,
                function=DeltaFunctionCall(arguments=piece),
            )
        call.open_mode = None
        raw = call.raw
        while (m := _PARAM_RE.search(raw, call.scan_pos)) is not None:
            key, is_str, value = m.group(1), m.group(2), m.group(3)
            if not self._key_streams(call, key):
                call.frozen = True
                return None
            call.done_json += (", " if call.keys else "{") + _json_key(key)
            call.done_json += self._param_json(call, key, is_str, value)
            call.keys.append(key)
            call.scan_pos = m.end()
        target = call.done_json
        pm = _PARTIAL_PARAM_RE.search(raw, call.scan_pos)
        if pm is not None:
            key, is_str, value = pm.group(1), pm.group(2), pm.group(3)
            if not self._key_streams(call, key):
                call.frozen = True
                return None
            target += (", " if call.keys else "{") + _json_key(key)
            if is_str == "true" and self._streamable_string(call, key):
                if _DSML in value:
                    # Markup inside a value: the invoke closes malformed or the
                    # value ends somewhere the scan cannot tell yet.
                    call.frozen = True
                    return None
                stable_len = _stable_value_len(value)
                target += '"' + json.dumps(value[:stable_len], ensure_ascii=False)[1:-1]
                if stable_len == len(value):
                    call.open_mode = "string"
            else:
                call.open_mode = "wait"
        if not target:
            return None
        if not target.startswith(call.sent):
            logger.warning("DSML invoke of %r: streamed arguments diverged", call.name)
            call.frozen = True
            return None
        diff = target[len(call.sent) :]
        if call.stream_index is None:
            if not self._start_call(call):
                call.frozen = True
                return None
            call.sent = target
            return DeltaToolCall(
                index=call.stream_index,
                id=call.slot.id,
                type="function",
                function=DeltaFunctionCall(name=call.slot.name, arguments=diff),
            )
        if not diff:
            return None
        call.sent = target
        return DeltaToolCall(
            index=call.stream_index,
            function=DeltaFunctionCall(arguments=diff),
        )

    def _start_call(self, call: _OpenCall) -> bool:
        name = call.name
        if self._suppress_tool_calls or not self._accept_tool_name(name):
            return False
        slot = ToolCallSlot()
        slot.name = name
        slot.name_sent = True
        self._ensure_tool_id(slot, name)
        call.slot = slot
        call.stream_index = self._stream_count
        self._stream_count += 1
        return True

    def _drop_call(self, call: _OpenCall, why: str) -> None:
        if call.stream_index is not None:
            # Its arguments stay without the closing brace, so they never parse.
            logger.warning(
                "DSML invoke of %r (%s) dropped after streaming its start",
                call.name,
                why,
            )
        else:
            logger.debug("Dropping %s DSML invoke", why)

    # ── Closing an invoke ─────────────────────────────────────────────────

    def _final_args(self, name: str, raw_args: str) -> str | None:
        if _malformed_invoke_body(raw_args):
            logger.warning("Dropping malformed DSML invoke of %r", name)
            return None
        converter = self.parser_engine_config.arg_converter
        try:
            args_json = converter(raw_args, False) if raw_args.strip() else "{}"
            json.loads(args_json)
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.warning("Dropping DSML invoke of %r: arguments do not decode", name)
            return None
        args_json = _unwrap_wrapper_args(args_json, self._tools, name)
        return self._fix_arg_types(args_json, name)

    def _complete_call(self, call: _OpenCall) -> DeltaToolCall | None:
        name = call.name
        if self._suppress_tool_calls or not self._accept_tool_name(name):
            return None
        args_json = self._final_args(name, call.raw)
        if args_json is None:
            self._drop_call(call, "rejected")
            return None

        slot = call.slot
        if slot is None:
            slot = ToolCallSlot()
            slot.name = name
            slot.name_sent = True
            self._ensure_tool_id(slot, name)
        slot.append_args(call.raw)
        slot.streamed_json = args_json
        self._tool_slots.append(slot)
        self._calls.append(
            ToolCall(id=slot.id, function=FunctionCall(name=name, arguments=args_json))
        )
        if call.stream_index is None:
            index = self._stream_count
            self._stream_count += 1
            return DeltaToolCall(
                index=index,
                id=slot.id,
                type="function",
                function=DeltaFunctionCall(name=name, arguments=args_json),
            )
        if not args_json.startswith(call.sent):
            logger.warning(
                "DSML invoke of %r: final arguments do not extend the streamed ones",
                name,
            )
            return None
        return DeltaToolCall(
            index=call.stream_index,
            function=DeltaFunctionCall(arguments=args_json[len(call.sent) :]),
        )

    def _build_extracted_result(
        self,
        *deltas: DeltaMessage | None,
    ) -> ExtractedToolCallInformation:
        content = "".join(d.content for d in deltas if d is not None and d.content)
        tool_calls = list(self._calls)
        return ExtractedToolCallInformation(
            tools_called=bool(tool_calls),
            tool_calls=tool_calls,
            content=self._strip_content_whitespace(content, bool(tool_calls)),
        )


(
    DeepSeekV41Rel10ParserReasoningAdapter,
    _DeepSeekV41Rel10ParserToolAdapterBase,
) = make_adapters(DeepSeekV41Rel10Parser)


class DeepSeekV41Rel10ParserToolAdapter(_DeepSeekV41Rel10ParserToolAdapterBase):  # type: ignore[valid-type, misc]
    # Same DSML grammar as upstream deepseek_v41, so the same structural tag
    # serves tool_choice="required" / named / strict.
    structural_tag_model = "deepseek_v4_1"


DeepSeekV41Rel10Parser.tool_parser_cls = DeepSeekV41Rel10ParserToolAdapter  # type: ignore[attr-defined]
