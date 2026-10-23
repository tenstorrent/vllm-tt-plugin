# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Which fabric the TT worker sets up from the ``fabric_config`` option."""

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
