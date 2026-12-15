# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-1214 prompt encoding for ``--tokenizer-mode deepseek_v41``.

vLLM 0.31.0 builds the V4.1 prompt as one string (an adaptation of the 1017
reference encoder) and tokenizes it with the Hugging Face tokenizer, which turns
every added-token spelling into its control token, wherever it came from. A user
message, system message or tool result that contains ``<think>``, ``</think>``,
``｜DSML｜``, ``<｜Assistant｜>`` or ``<｜end▁of▁sentence｜>`` therefore reaches the
model as the real control tokens: a tool result can close its own block, end
the reasoning or forge an assistant turn.

The 1214 reference encoder (vendored as ``deepseek_v41_encoding_1214``) keeps
the template's control-token spans and its ``tokenize_prompt`` encodes all other
text with the added tokens disabled, so such spellings stay text. The eight
grounding markers stay control tokens inside assistant content. It also rejects
an image placeholder typed into a text block. With ``DSV41_PARSER_LITERAL_TEXT=1``
the V4.1 tokenizer renders and tokenizes chat prompts with that encoder; the
request handling (roles, content parts, tools, thinking switches, reasoning
effort) stays the vLLM one. Prompts without control-token spellings in their
text get the same token ids either way.
"""

from __future__ import annotations

import copy
import os
from typing import Any

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

FLAG = "DSV41_PARSER_LITERAL_TEXT"
_PATCHED_ATTR = "_tt_dsv41_literal_text"
_TEXT_PARTS = ("text", "input_text", "output_text")
_IMAGE_PARTS = ("image_url", "input_image", "image_pil")
_ROLES = ("system", "developer", "user", "assistant", "tool")


def enabled() -> bool:
    return os.environ.get(FLAG, "0").strip().lower() in ("1", "true", "on", "yes")


def _content_blocks(content: list[Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for block in content:
        part_type = block.get("type")
        if part_type in _TEXT_PARTS:
            blocks.append({"type": "text", "text": block.get("text", "")})
        elif part_type in _IMAGE_PARTS:
            # The encoder only places the image; the pixels travel as vLLM mm data.
            blocks.append({"type": "image_url", "image_url": {"url": "vllm-mm-item"}})
        else:
            raise ValueError(
                f"DeepSeek V4.1 supports text and image content only; got {part_type!r}"
            )
    return blocks


def reference_messages(
    messages: list[Any], tools: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """The OpenAI request messages in the reference encoder's input form."""
    conversation = [dict(m) for m in copy.deepcopy(list(messages))]
    for message in conversation:
        role = message.get("role")
        if role not in _ROLES:
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
        if isinstance(message.get("content"), list):
            message["content"] = _content_blocks(message["content"])
    if tools:
        system = next((m for m in conversation if m["role"] == "system"), None)
        if system is None:
            system = {"role": "system", "content": ""}
            conversation.insert(0, system)
        system["tools"] = tools
    return conversation


def encode_prompt(
    messages: list[Any],
    tools: list[dict[str, Any]] | None,
    *,
    thinking: bool,
    reasoning_effort: str | int,
    drop_thinking: bool,
):
    """Render with the 1214 encoder; the result keeps its control-token spans."""
    from vllm.tokenizers.deepseek_v41_encoding import REASONING_EFFORT_MAPPINGS

    from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc

    # vLLM accepts more effort aliases than the reference ("xhigh"); pass the budget.
    if isinstance(reasoning_effort, str):
        reasoning_effort = REASONING_EFFORT_MAPPINGS[reasoning_effort]
    return enc.encode_messages(
        reference_messages(messages, tools),
        thinking_mode="thinking" if thinking else "chat",
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
    )


def _upstream_factory():
    import vllm.tokenizers.deepseek_v41 as dsv41

    factory = dsv41.get_deepseek_v41_tokenizer
    return getattr(factory, "__wrapped__", factory)


def _rebuild(tokenizer):
    # Module-level so a pickled tokenizer (vLLM ships tokenizers to worker
    # processes) rebuilds in a process where the patch may not be installed.
    return wrap_tokenizer(_upstream_factory()(tokenizer), tokenizer)


def wrap_tokenizer(wrapped, tokenizer):
    """Give a V4.1-wrapped tokenizer the 1214 ``apply_chat_template``."""
    base = wrapped.__class__

    class _LiteralTextTokenizer(base):  # type: ignore[misc, valid-type]
        def apply_chat_template(self, messages, tools=None, **kwargs):
            if not enabled() or any(k in kwargs for k in ("truncation", "max_length")):
                return super().apply_chat_template(messages, tools=tools, **kwargs)
            thinking, effort = _thinking_and_effort(kwargs)
            prompt = encode_prompt(
                messages,
                tools,
                thinking=thinking,
                reasoning_effort=effort,
                drop_thinking=kwargs.get("drop_thinking", True),
            )
            if not kwargs.get("tokenize", True):
                return str(prompt)
            from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc

            return enc.tokenize_prompt(prompt, self)

        def __reduce__(self):
            return _rebuild, (tokenizer,)

    _LiteralTextTokenizer.__name__ = base.__name__
    wrapped.__class__ = _LiteralTextTokenizer
    return wrapped


def wrap_get_tokenizer(original):
    """Wrap ``vllm.tokenizers.deepseek_v41.get_deepseek_v41_tokenizer``."""
    if getattr(original, _PATCHED_ATTR, False):
        return original

    def get_deepseek_v41_tokenizer(tokenizer):
        return wrap_tokenizer(original(tokenizer), tokenizer)

    get_deepseek_v41_tokenizer.__wrapped__ = original
    setattr(get_deepseek_v41_tokenizer, _PATCHED_ATTR, True)
    return get_deepseek_v41_tokenizer


def _thinking_and_effort(kwargs: dict[str, Any]) -> tuple[bool, str | int]:
    """vLLM's own switches (``vllm.tokenizers.deepseek_v41``), unchanged."""
    from vllm.tokenizers.deepseek_v41_encoding import REASONING_EFFORT_MAPPINGS

    thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        thinking = False
        effort = None
    if effort is None:
        effort = "high"
    if not (
        (type(effort) is int and 1 <= effort <= 100)
        or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
    ):
        raise ValueError(
            "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
            "or an integer within [1, 100] in chat_template_kwargs"
        )
    return thinking, effort


def install() -> None:
    """Patch the V4.1 tokenizer factory; the flag is read per request."""
    try:
        import vllm.tokenizers.deepseek_v41 as dsv41
    except Exception as exc:  # pragma: no cover - vLLM without the V4.1 tokenizer
        logger.debug("Skipping the DSV4.1 literal-text patch: %s", exc)
        return
    dsv41.get_deepseek_v41_tokenizer = wrap_get_tokenizer(
        dsv41.get_deepseek_v41_tokenizer
    )
