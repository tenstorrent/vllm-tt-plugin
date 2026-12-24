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

The served chat path (``OnlineRenderer.preprocess_chat`` for chat completions,
responses and ``/tokenize``) asks for ``tokenize=False`` and tokenizes the
returned string itself with added-token parsing, which would undo the spans.
The rendered string therefore carries its 1214 token ids, and the DeepSeek V4
renderer hands those ids to the engine instead of re-tokenizing.

A typed image placeholder is served as plain text instead of the reference's
error: the reference rejects it because a string-tokenized prompt would turn it
into an image slot with no image behind it. Here it is encoded with the added
tokens disabled like any other control spelling, so it cannot become a slot.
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


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _hide_image_placeholders(conversation: list[dict[str, Any]]) -> str | None:
    """Swap typed image placeholders for a same-length stand-in the encoder accepts.

    Only the fields the encoder rejects the placeholder in are touched; they are
    copied into the prompt verbatim, so the stand-in comes back unchanged and at
    the same offsets. Returns the stand-in, or None when nothing was swapped.
    """
    from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc

    placeholder = enc.IMAGE_PLACEHOLDER
    if not any(placeholder in text for text in _strings(conversation)):
        return None
    used = set().union(*(set(text) for text in _strings(conversation)))
    # A private-use character absent from the request: every stand-in in the
    # rendered prompt is then one of ours (the templates use none).
    char = next(chr(c) for c in range(0xE000, 0xF900) if chr(c) not in used)
    stand_in = char * len(placeholder)

    def hide(text: Any) -> Any:
        return text.replace(placeholder, stand_in) if isinstance(text, str) else text

    for message in conversation:
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = hide(content)
        elif isinstance(content, list):
            for block in content:
                if block.get("type") == "text":
                    block["text"] = hide(block.get("text"))
        if "reasoning_content" in message:
            message["reasoning_content"] = hide(message["reasoning_content"])
    return stand_in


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
    conversation = reference_messages(messages, tools)
    stand_in = _hide_image_placeholders(conversation)
    prompt = enc.encode_messages(
        conversation,
        thinking_mode="thinking" if thinking else "chat",
        drop_thinking=drop_thinking,
        reasoning_effort=reasoning_effort,
    )
    if stand_in is None:
        return prompt
    return enc._Prompt(
        str(prompt).replace(stand_in, enc.IMAGE_PLACEHOLDER), prompt.special_spans
    )


class LiteralPrompt(str):
    """A rendered chat prompt that carries its 1214 token ids."""

    prompt_token_ids: list[int]

    def __new__(cls, text: str, prompt_token_ids: list[int]) -> LiteralPrompt:
        result = super().__new__(cls, text)
        result.prompt_token_ids = prompt_token_ids
        return result

    def __reduce__(self):
        return LiteralPrompt, (str(self), self.prompt_token_ids)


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
            from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc

            from vllm_tt_plugin import srv292

            token_ids = (srv292.tokenize_prompt_cached if srv292.tokcache_on() else enc.tokenize_prompt)(prompt, self)
            if kwargs.get("tokenize", True):
                return token_ids
            return LiteralPrompt(str(prompt), token_ids)

        def __call__(self, text=None, *args, **kwargs):
            # DSV41_PH_TOKPAR: a long completion prompt is encoded as safe-cut pieces (vllm_tt_plugin.tokpar) with the same ids and
            # the same BatchEncoding as the stock call; every other call is the stock one.
            from vllm_tt_plugin import tokpar

            ids = tokpar.call_ids(self.backend_tokenizer, text, args, kwargs) if tokpar.enabled() else None
            if ids is None:
                return super().__call__(text, *args, **kwargs)
            from transformers import BatchEncoding

            return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})

        def __reduce__(self):
            return _rebuild, (tokenizer,)

    _LiteralTextTokenizer.__name__ = base.__name__
    wrapped.__class__ = _LiteralTextTokenizer
    # Here rather than at plugin registration: the renderer module pulls in
    # most of vLLM, and its renderer is built from this tokenizer.
    _install_renderer_hook()
    return wrapped


def _install_renderer_hook() -> None:
    """Make the DeepSeek V4 renderer use a ``LiteralPrompt``'s token ids."""
    import vllm.renderers.deepseek_v4 as renderer

    original = renderer.parse_dec_only_prompt
    if getattr(original, _PATCHED_ATTR, False):
        return

    def parse_dec_only_prompt(prompt):
        if isinstance(prompt, LiteralPrompt):
            # Token ids skip the renderer's own tokenization; the text stays
            # for logging and echo, as with a re-tokenized prompt.
            return {
                "prompt_token_ids": list(prompt.prompt_token_ids),
                "prompt": str(prompt),
            }
        return original(prompt)

    parse_dec_only_prompt.__wrapped__ = original
    setattr(parse_dec_only_prompt, _PATCHED_ATTR, True)
    renderer.parse_dec_only_prompt = parse_dec_only_prompt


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
