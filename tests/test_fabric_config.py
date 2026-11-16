# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Which fabric the TT worker sets up from the ``fabric_config`` option."""

import types

import pytest
import ttnn

from vllm_tt_plugin import worker


@pytest.fixture(autouse=True)
def not_a_galaxy(monkeypatch):
    # The default depends on the cluster type; keep it off the real hardware.
    monkeypatch.setattr(
        ttnn.cluster, "get_cluster_type", lambda: ttnn.cluster.ClusterType.T3K
    )


@pytest.mark.parametrize(
    "name",
    ["DISABLED", "FABRIC_1D", "FABRIC_1D_RING", "FABRIC_2D", "FABRIC_2D_TORUS_XY"],
)
def test_named_fabric_config_is_used(name):
    fabric = worker.get_fabric_config({"fabric_config": name}, num_devices=32)

    assert fabric == getattr(ttnn.FabricConfig, name)


def test_unknown_fabric_config_is_rejected():
    with pytest.raises(AssertionError, match="Invalid fabric_config"):
        worker.get_fabric_config({"fabric_config": "FABRIC_3D"}, num_devices=32)


def test_single_device_mesh_gets_no_fabric():
    fabric = worker.get_fabric_config({"fabric_config": "FABRIC_2D"}, num_devices=1)

    assert fabric is None


@pytest.fixture
def fabric_calls(monkeypatch):
    """The ttnn.set_fabric_config calls, as (args, kwargs)."""
    calls = []
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda *a, **k: calls.append((a, k)))
    return calls


def test_default_router_config_is_not_passed(fabric_calls):
    worker.set_fabric({"fabric_config": "FABRIC_2D_TORUS_XY"}, num_devices=32)

    [(args, kwargs)] = fabric_calls
    assert args[0] == ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    assert "router_config" not in kwargs


def test_model_router_config_is_passed(fabric_calls):
    router = object()
    worker.set_fabric(
        {"fabric_config": "FABRIC_2D_TORUS_XY"}, num_devices=32, router_config=router
    )

    [(args, kwargs)] = fabric_calls
    assert args[0] == ttnn.FabricConfig.FABRIC_2D_TORUS_XY
    assert kwargs["router_config"] is router


def test_router_config_without_fabric_sets_nothing(fabric_calls):
    worker.set_fabric(
        {"fabric_config": "FABRIC_2D"}, num_devices=1, router_config=object()
    )

    assert fabric_calls == []


class _ModelWithRouterConfig:
    seen = []

    @classmethod
    def fabric_router_config(cls, vllm_config):
        cls.seen.append(vllm_config)
        return "router"


class _ModelWithoutRouterConfig:
    pass


@pytest.mark.parametrize(
    "model_cls, expected",
    [(_ModelWithRouterConfig, "router"), (_ModelWithoutRouterConfig, None)],
)
def test_model_hook_supplies_the_router_config(model_cls, expected):
    vllm_config = object()
    fake = types.SimpleNamespace(
        vllm_config=vllm_config, _resolve_tt_model_cls=lambda: model_cls
    )

    assert worker.TTWorker._model_fabric_router_config(fake) == expected
    if model_cls is _ModelWithRouterConfig:
        assert _ModelWithRouterConfig.seen[-1] is vllm_config, (
            "the hook gets the vLLM config"
        )
