# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Unit tests for ``TTModelLoader`` optional ``kv_role`` forwarding."""

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_tt_plugin.config import (
    is_tt_kv_consumer_decode_only,
    store_tt_kv_consumer_decode_only,
)
from vllm_tt_plugin.loader import TTModelLoader, model_accepts_kv_role


def _fake_configs(kv_role: str | None = None) -> tuple[Any, Any]:
    """Build minimal ``VllmConfig`` and ``ModelConfig`` namespaces for loader tests."""
    kv_transfer_config = (
        SimpleNamespace(kv_role=kv_role) if kv_role is not None else None
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="fake"),
        max_model_len=4096,
    )
    vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device="fake_mesh"),
        additional_config={"tt": {"optimizations": "performance"}},
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        kv_transfer_config=kv_transfer_config,
    )
    return vllm_config, model_config


class TestTTModelLoaderKvRoleForwarding:
    """``TTModelLoader.load_model`` forwards ``kv_role`` only when opted in."""

    @pytest.mark.parametrize(
        "kv_role",
        [None, "kv_producer", "kv_consumer", "kv_both"],
    )
    def test_forwards_kv_role_when_factory_declares_it(
        self, monkeypatch: pytest.MonkeyPatch, kv_role: str | None
    ) -> None:
        captured: dict[str, Any] = {}

        class RoleAwareModel:
            @classmethod
            def initialize_vllm_model(
                cls,
                hf_config,
                mesh_device,
                max_batch_size,
                max_seq_len=None,
                tt_data_parallel=1,
                optimizations=None,
                *,
                kv_role=None,
            ):
                captured["kv_role"] = kv_role
                captured["max_batch_size"] = max_batch_size
                captured["max_seq_len"] = max_seq_len
                return "loaded_role_aware"

        monkeypatch.setattr(
            "vllm_tt_plugin.loader.get_model_architecture",
            lambda _cfg: (RoleAwareModel, "RoleAwareModel"),
        )
        vllm_config, model_config = _fake_configs(kv_role=kv_role)

        result = TTModelLoader(load_config=None).load_model(vllm_config, model_config)

        assert result == "loaded_role_aware"
        assert captured == {
            "kv_role": kv_role,
            "max_batch_size": 8,
            "max_seq_len": 4096,
        }

    def test_omits_kv_role_for_legacy_factory_without_parameter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class LegacyModel:
            @classmethod
            def initialize_vllm_model(
                cls,
                hf_config,
                mesh_device,
                max_batch_size,
                max_seq_len=None,
                tt_data_parallel=1,
                optimizations=None,
            ):
                captured["called"] = True
                return "loaded_legacy"

        monkeypatch.setattr(
            "vllm_tt_plugin.loader.get_model_architecture",
            lambda _cfg: (LegacyModel, "LegacyModel"),
        )
        vllm_config, model_config = _fake_configs(kv_role="kv_consumer")

        result = TTModelLoader(load_config=None).load_model(vllm_config, model_config)

        assert result == "loaded_legacy"
        assert captured == {"called": True}

    def test_does_not_inject_kv_role_into_unrelated_var_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_kwargs: dict[str, Any] = {}

        class VarKwargsModel:
            @classmethod
            def initialize_vllm_model(
                cls,
                hf_config,
                mesh_device,
                max_batch_size,
                **kwargs,
            ):
                captured_kwargs.update(kwargs)
                return "loaded_varkwargs"

        monkeypatch.setattr(
            "vllm_tt_plugin.loader.get_model_architecture",
            lambda _cfg: (VarKwargsModel, "VarKwargsModel"),
        )
        vllm_config, model_config = _fake_configs(kv_role="kv_producer")

        result = TTModelLoader(load_config=None).load_model(vllm_config, model_config)

        assert result == "loaded_varkwargs"
        assert "kv_role" not in captured_kwargs

    def test_model_accepts_kv_role_and_decode_only_config_flag(self) -> None:
        class RoleAware:
            @classmethod
            def initialize_vllm_model(cls, hf_config, mesh_device, *, kv_role=None):
                return None

        class Legacy:
            @classmethod
            def initialize_vllm_model(cls, hf_config, mesh_device, **kwargs):
                return None

        assert model_accepts_kv_role(RoleAware) is True
        assert model_accepts_kv_role(Legacy) is False

        cfg = SimpleNamespace(additional_config={})
        assert is_tt_kv_consumer_decode_only(cfg) is False
        store_tt_kv_consumer_decode_only(cfg, True)
        assert is_tt_kv_consumer_decode_only(cfg) is True
        store_tt_kv_consumer_decode_only(cfg, False)
        assert is_tt_kv_consumer_decode_only(cfg) is False
