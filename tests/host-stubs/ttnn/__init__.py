# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

r"""Import-only ``ttnn`` stand-in so the unit suite can run without tt-metal.

``vllm_tt_plugin.entrypoints.platform_plugin`` gates the whole TT platform on
``import ttnn``, and several plugin modules import it at module scope, so a
stock runner cannot even collect the tests without something answering to that
name. This module supplies only the attributes the plugin touches.

Every entry point that would reach a device raises. The suite either monkey-
patches these (``patch("vllm_tt_plugin.worker.ttnn.get_arch_name", ...)``) or
never reaches them, so a test that starts depending on real hardware fails
loudly here instead of silently passing against a fake device.

Put this directory's parent on ``PYTHONPATH`` to use it:

    PYTHONPATH=tests/host-stubs \
        "$VIRTUAL_ENV/bin/python" -m pytest tests/ --ignore=tests/tt
"""

from enum import Enum
from types import SimpleNamespace


def _no_device(name):
    def raise_no_device(*args, **kwargs):
        raise RuntimeError(
            f"ttnn.{name} needs Tenstorrent hardware; this is the host-CI stub. "
            "Patch it in the test, or move the test to a TT environment."
        )

    raise_no_device.__name__ = name
    return raise_no_device


class FabricConfig(Enum):
    DISABLED = "disabled"
    FABRIC_1D = "fabric_1d"
    FABRIC_1D_RING = "fabric_1d_ring"
    FABRIC_2D = "fabric_2d"
    FABRIC_2D_TORUS_XY = "fabric_2d_torus_xy"
    CUSTOM = "custom"


class FabricReliabilityMode(Enum):
    STRICT_INIT = "strict_init"
    RELAXED_INIT = "relaxed_init"


class DispatchCoreAxis(Enum):
    ROW = "row"
    COL = "col"


class DispatchCoreConfig:
    def __init__(self, axis=None):
        self.axis = axis


class MeshShape:
    """Iterable like native ttnn's, whose ``dims`` is a method, not the dimensions."""

    def __init__(self, *dims):
        self._dims = dims

    def __iter__(self):
        return iter(self._dims)


class MeshDevice:
    """Annotation target only (``TTModelRunner.__init__``); never instantiated."""


class ClusterType(Enum):
    INVALID = "invalid"
    N150 = "n150"
    N300 = "n300"
    T3K = "t3k"
    GALAXY = "galaxy"
    P100 = "p100"
    P150 = "p150"
    P150_X2 = "p150_x2"
    P150_X4 = "p150_x4"
    BLACKHOLE_GALAXY = "blackhole_galaxy"
    SIMULATOR_WORMHOLE_B0 = "simulator_wormhole_b0"
    SIMULATOR_BLACKHOLE = "simulator_blackhole"


class BufferType(Enum):
    DRAM = "dram"
    L1 = "l1"
    L1_SMALL = "l1_small"
    TRACE = "trace"


class TensorMemoryLayout(Enum):
    INTERLEAVED = "interleaved"
    HEIGHT_SHARDED = "height_sharded"
    WIDTH_SHARDED = "width_sharded"
    BLOCK_SHARDED = "block_sharded"
    ND_SHARDED = "nd_sharded"


class ShardDistributionStrategy(Enum):
    ROUND_ROBIN_1D = "round_robin_1d"
    GRID_2D = "grid_2d"
    CONTIGUOUS_1D = "contiguous_1d"


class ShardOrientation(Enum):
    ROW_MAJOR = "row_major"
    COL_MAJOR = "col_major"


class CoreCoord:
    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y


class CoreRange:
    def __init__(self, start: CoreCoord, end: CoreCoord) -> None:
        self.start = start
        self.end = end


class CoreRangeSet:
    def __init__(self, core_ranges) -> None:
        self._ranges = list(core_ranges)

    def ranges(self):
        return list(self._ranges)

    def num_cores(self) -> int:
        return sum(
            (r.end.x - r.start.x + 1) * (r.end.y - r.start.y + 1) for r in self._ranges
        )


class NdShardSpec:
    def __init__(
        self,
        shard_shape,
        grid: CoreRangeSet,
        orientation: ShardOrientation = ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy: ShardDistributionStrategy = (
            ShardDistributionStrategy.ROUND_ROBIN_1D
        ),
    ) -> None:
        self.shard_shape = tuple(shard_shape)
        self.grid = grid
        self.orientation = orientation
        self.shard_distribution_strategy = shard_distribution_strategy


class _Cluster:
    ClusterType = ClusterType
    get_cluster_type = staticmethod(_no_device("cluster.get_cluster_type"))
    get_dram_bank_table = staticmethod(_no_device("cluster.get_dram_bank_table"))
    serialize_cluster_descriptor = staticmethod(
        _no_device("cluster.serialize_cluster_descriptor")
    )


cluster = _Cluster()


class _PrivateExperimental:
    DramBankDmabuf = staticmethod(
        _no_device("_ttnn.operations.experimental.DramBankDmabuf")
    )


# ttnn keeps DramBankDmabuf private, under its compiled module.
_ttnn = SimpleNamespace(operations=SimpleNamespace(experimental=_PrivateExperimental()))

get_arch_name = _no_device("get_arch_name")
get_num_devices = _no_device("get_num_devices")
using_distributed_env = _no_device("using_distributed_env")
open_mesh_device = _no_device("open_mesh_device")
close_mesh_device = _no_device("close_mesh_device")
set_fabric_config = _no_device("set_fabric_config")
SetDefaultDevice = _no_device("SetDefaultDevice")
GetDefaultDevice = _no_device("GetDefaultDevice")
ReadDeviceProfiler = _no_device("ReadDeviceProfiler")
event_synchronize = _no_device("event_synchronize")
copy_host_to_device_tensor = _no_device("copy_host_to_device_tensor")

# The plugin only compares a tensor's dtype and layout against these.
bfloat8_b = "bfloat8_b"
bfloat16 = "bfloat16"
bfloat4_b = "bfloat4_b"
float32 = "float32"
TILE_LAYOUT = "TILE_LAYOUT"
ROW_MAJOR_LAYOUT = "ROW_MAJOR_LAYOUT"
