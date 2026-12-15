# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Unit tests for ``TT_MODEL_CLASS_OVERRIDES`` parsing in ``model_registry``."""

import pytest

from vllm_tt_plugin import model_registry
from vllm_tt_plugin.model_registry import VTTModelRegistryError


class TestParseOverrides:
    """``_parse_overrides`` maps architectures to ``module:Class`` targets."""

    def test_unset_is_empty(self, monkeypatch: pytest.MonkeyPatch):
        """An unset variable yields no overrides."""
        monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
        assert model_registry._parse_overrides() == {}

    def test_multiple_entries(self, monkeypatch: pytest.MonkeyPatch):
        """Comma-separated entries parse; whitespace and empty entries are ignored."""
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES",
            "ArchA=pkg.mod:ClassA , ArchB=other.mod:ClassB,",
        )
        assert model_registry._parse_overrides() == {
            "ArchA": "pkg.mod:ClassA",
            "ArchB": "other.mod:ClassB",
        }

    @pytest.mark.parametrize(
        "raw",
        ["ArchOnlyNoTarget", "Arch=missing.colon.Class", "=pkg.mod:Class"],
        ids=["no-equals", "no-colon", "empty-arch"],
    )
    def test_malformed_entry_raises(self, monkeypatch: pytest.MonkeyPatch, raw: str):
        """An entry not of the form ``Arch=module:Class`` raises."""
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", raw)
        with pytest.raises(VTTModelRegistryError, match="TT_MODEL_CLASS_OVERRIDES"):
            model_registry._parse_overrides()


def test_builtin_registers_tthyv4_for_causal_lm():
    """``TTHYV4ForCausalLM`` maps to ``HYV4EngineForCausalLM`` by default."""
    assert model_registry._BUILTIN_MODELS["TTHYV4ForCausalLM"] == (
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine:"
        "HYV4EngineForCausalLM"
    )
