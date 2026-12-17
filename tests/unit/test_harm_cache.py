# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""VLLM_HARM_CACHE: off by default, and the mode parsing."""

import pathlib

import pytest

from vllm_tt_plugin import harm_cache


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset, 0, or an unreadable value leaves vLLM's Harmony render alone."""
    monkeypatch.delenv("VLLM_HARM_CACHE", raising=False)
    assert harm_cache.apply() is False
    for raw in ("0", "no"):
        monkeypatch.setenv("VLLM_HARM_CACHE", raw)
        assert harm_cache.apply() is False


def test_file_mode(tmp_path: pathlib.Path) -> None:
    """``file:PATH`` reads the mode per request; a missing file means off."""
    path = tmp_path / "mode"
    assert harm_cache._mode(f"file:{path}") == 0
    path.write_text("2\n")
    assert harm_cache._mode(f"file:{path}") == 2
