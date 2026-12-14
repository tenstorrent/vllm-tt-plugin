# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""tencent/Hy4 behind ``vllm serve`` is text only: the hy4_incremental renderer refuses, in vLLM's API server, every
prompt that holds one of the checkpoint's image / video token ids or carries multimodal data (a ValueError, which
vLLM answers with HTTP 400 for that request alone), before the request reaches the engine, whose prefill pass would
refuse it on the device's thread. A checkpoint without vision tokens (the preview) is not checked.

The real checkpoint's tokenizer: HY4_TEST_HY4_DIR (as tests/unit/test_hy4_prompt.py); the rest on a stand-in encoder.
"""

import os

import numpy as np
import pytest

pytest.importorskip("vllm.renderers.hf")

from vllm_tt_plugin.hy4 import vllm_renderer  # noqa: E402
from vllm_tt_plugin.hy4.prompt import PromptEncoder  # noqa: E402

VISION = frozenset({120000, 120001, 120005})


class StandIn:
    """What the renderer reads of its PromptEncoder for the check."""

    def __init__(self, vision_ids=VISION):
        self.vision_ids = frozenset(vision_ids)

    def check_text_only(self, ids, where="prepare"):
        bad = [int(t) for t in np.asarray(ids) if int(t) in self.vision_ids]
        if bad:
            raise ValueError(f"vision token {bad[0]} ({where})")


def renderer(encoder):
    cls = vllm_renderer.Hy4IncrementalRenderer
    r = cls.__new__(cls)  # (no vLLM config: only the check's state)
    r.hy4_encoder, r.hy4_calls = encoder, {"incremental": 0, "base": 0}
    return r


def test_text_passes():
    renderer(StandIn()).hy4_text_only({"prompt_token_ids": [1, 2, 3, 119999]})
    renderer(StandIn()).hy4_text_only({"prompt": "no ids yet"})


@pytest.mark.parametrize("token", sorted(VISION))
def test_a_vision_token_is_refused(token):
    r = renderer(StandIn())
    with pytest.raises(ValueError, match="serves text only.*vision token"):
        r.hy4_text_only({"prompt_token_ids": [5, 6, token, 7]})
    assert r.hy4_calls["refused"] == 1


def test_multimodal_data_is_refused():
    with pytest.raises(ValueError, match="multimodal data \\(image\\)"):
        renderer(StandIn()).hy4_text_only({"prompt_token_ids": [1, 2], "multi_modal_data": {"image": object()}})


def test_a_checkpoint_without_vision_tokens_is_not_checked():
    r = renderer(StandIn(vision_ids=()))
    r.hy4_text_only({"prompt_token_ids": sorted(VISION), "multi_modal_data": {"image": 1}})
    assert "refused" not in r.hy4_calls


def test_process_tokens_checks_before_the_base_class(monkeypatch):
    """Both of vLLM's paths into the engine (_process_tokens and its async twin) go through the check first."""
    import asyncio

    from vllm.renderers.hf import HfRenderer

    seen = []
    monkeypatch.setattr(HfRenderer, "_process_tokens", lambda self, prompt, **kw: seen.append("sync") or "ok")

    async def base_async(self, prompt, **kw):
        seen.append("async")
        return "ok"

    monkeypatch.setattr(HfRenderer, "_process_tokens_async", base_async)
    r = renderer(StandIn())
    assert r._process_tokens({"prompt_token_ids": [1, 2]}) == "ok"
    assert asyncio.run(r._process_tokens_async({"prompt_token_ids": [1, 2]})) == "ok"
    with pytest.raises(ValueError):
        r._process_tokens({"prompt_token_ids": [120001]})
    with pytest.raises(ValueError):
        asyncio.run(r._process_tokens_async({"prompt_token_ids": [120001]}))
    assert seen == ["sync", "async"]


HY4_DIR = os.environ.get("HY4_TEST_HY4_DIR")


@pytest.mark.skipif(not HY4_DIR, reason="HY4_TEST_HY4_DIR: the tencent/Hy4 checkpoint directory (its tokenizer)")
def test_the_real_tokenizer_literal_is_refused():
    enc = PromptEncoder(HY4_DIR)
    assert enc.vision_ids, "tencent/Hy4 declares image / video tokens"
    r = renderer(enc)
    literal = enc.special["image_token"]
    ids = enc.tokenizer.encode(f"Look: {literal} what is it?", add_special_tokens=False).ids
    with pytest.raises(ValueError, match="serves text only"):
        r.hy4_text_only({"prompt_token_ids": ids})
    r.hy4_text_only({"prompt_token_ids": enc.tokenizer.encode("Look: what is it?", add_special_tokens=False).ids})
