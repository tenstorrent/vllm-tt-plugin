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
* Every complete call is streamed as one delta carrying the name and the full
  arguments, with indices counted over complete calls only. Streaming and
  non-streaming therefore return the same calls, in generation order; the
  1214 checkpoint emits several invokes per turn.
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
from vllm.parser.deepseek_v41 import _PARAM_RE, DeepSeekV41Parser, deepseek_v41_config
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ToolCallSlot
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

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
        self._init_strict_state()

    def _init_strict_state(self) -> None:
        # (engine tool index, name parts, argument parts) of the invoke being read.
        self._open_call: tuple[int, list[str], list[str]] | None = None
        self._calls: list[ToolCall] = []
        self._held_ws = ""

    def _reset(self, initial_state: ParserState | None = None) -> None:
        super()._reset(initial_state=initial_state)
        self._init_strict_state()

    def _check_skip_tool_parsing(self, request) -> None:
        super()._check_skip_tool_parsing(request)
        if not getattr(request, "tools", None):
            self.skip_tool_parsing = True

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
                    self._open_call = (event.tool_index, [], [])
                case EventType.TOOL_NAME:
                    if self._open_call and self._open_call[0] == event.tool_index:
                        self._open_call[1].append(event.value)
                case EventType.ARG_VALUE_CHUNK:
                    if self._open_call and self._open_call[0] == event.tool_index:
                        self._open_call[2].append(event.value)
                case EventType.TOOL_CALL_END:
                    open_call = self._open_call
                    if open_call is None or open_call[0] != event.tool_index:
                        continue
                    self._open_call = None
                    # The engine also ends a call at the calls closer and at
                    # end of stream; only a closed invoke is a call.
                    if event.tool_index not in self._engine.closed_calls:
                        logger.debug("Dropping unclosed DSML invoke")
                        continue
                    delta = self._complete_call(
                        "".join(open_call[1]), "".join(open_call[2])
                    )
                    if delta is not None:
                        tool_deltas.append(delta)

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

    def _complete_call(self, name: str, raw_args: str) -> DeltaToolCall | None:
        name = name.strip()
        if self._suppress_tool_calls or not self._accept_tool_name(name):
            return None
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
        args_json = self._fix_arg_types(args_json, name)

        slot = ToolCallSlot()
        slot.name = name
        slot.name_sent = True
        slot.append_args(raw_args)
        slot.streamed_json = args_json
        self._ensure_tool_id(slot, name)
        self._tool_slots.append(slot)
        index = len(self._calls)
        self._calls.append(
            ToolCall(id=slot.id, function=FunctionCall(name=name, arguments=args_json))
        )
        return DeltaToolCall(
            index=index,
            id=slot.id,
            type="function",
            function=DeltaFunctionCall(name=name, arguments=args_json),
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
