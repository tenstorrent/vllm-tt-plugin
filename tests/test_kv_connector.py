# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The KV connector lifecycle on the single-process TT path.

No bytes move here. A fake connector records what the plugin asks of it and
reports the transfers each test scripts. vLLM's NixlConnector worker runs with
a fake NIXL agent that records the card memory it registers and the
descriptors it prepares.
"""

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.support.device_grammar import model_input as _model_input
from tests.support.device_grammar import sync_forward as _sync_forward
from tests.support.kv_cache import (
    BANKS,
    TILE_BYTES,
    Cluster,
    FakeKVCache,
    fake_cluster,
)
from tests.test_block_scheduler import BLOCK_SIZE, _request
from tests.test_block_scheduler import _runner_output as _block_runner_output
from tests.test_block_scheduler import _scheduler as _real_scheduler
from vllm_tt_plugin.async_decode import AsyncTTModelRunnerOutput
from vllm_tt_plugin.kv.dram import DramRegion, KVDramLayout, kv_dram_layout
from vllm_tt_plugin.kv.layout import KVLayout, KVPart
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.platform import (
    TTPlatform,
    _install_tt_nixl_chunked_push_patch,
    _install_tt_nixl_dmabuf_backend_patch,
    _install_tt_nixl_dram_registration_patch,
    _install_tt_nixl_single_rank_patch,
)


class FakeKVMetadata(KVConnectorMetadata):
    def __init__(self, loads: dict[str, list[int]]):
        # Request ID to the block IDs its external KV should be written into.
        self.loads = loads


class FakeKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Both halves of a connector, with the transfers scripted by the test."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.calls: list[str] = []
        # Scheduler half: tokens of external KV to offer per request ID.
        self.external_tokens: dict[str, int] = {}
        self.pending_loads: dict[str, list[int]] = {}
        # Either half: finished requests it was told of. The scheduler half hears
        # when building metadata, the worker half when asked what has finished.
        self.finished_requests: set[str] = set()
        # Worker half: loads it was told to start, and what to report next.
        self.loads_started: dict[str, list[int]] = {}
        self.finished_recving: set[str] = set()
        self.finished_sending: set[str] = set()
        # Scheduler half: keep a finished request's blocks until its KV is sent.
        self.delay_free = False

    # Worker half.

    def register_kv_caches(self, kv_caches):
        self.kv_caches = kv_caches

    def bind_connector_metadata(self, connector_metadata):
        self.calls.append("bind")
        super().bind_connector_metadata(connector_metadata)

    def start_load_kv(self, forward_context, **kwargs):
        self.calls.append("start_load_kv")
        self.loads_started.update(self._get_connector_metadata().loads)

    def wait_for_layer_load(self, layer_name):
        raise AssertionError("TT never calls the per-layer connector hooks")

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        raise AssertionError("TT never calls the per-layer connector hooks")

    def wait_for_save(self):
        self.calls.append("wait_for_save")

    def get_finished(self, finished_req_ids):
        self.calls.append("get_finished")
        self.finished_requests |= finished_req_ids
        finished_sending, self.finished_sending = self.finished_sending, set()
        finished_recving, self.finished_recving = self.finished_recving, set()
        return finished_sending, finished_recving

    def clear_connector_metadata(self):
        self.calls.append("clear")
        super().clear_connector_metadata()

    # Scheduler half.

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        num_tokens = self.external_tokens.get(request.request_id, 0)
        return num_tokens, num_tokens > 0

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            (block_ids,) = blocks.get_block_ids()
            self.pending_loads[request.request_id] = block_ids

    def build_connector_meta(self, scheduler_output):
        self.finished_requests |= scheduler_output.finished_req_ids
        meta = FakeKVMetadata(self.pending_loads)
        self.pending_loads = {}
        return meta

    def request_finished_all_groups(self, request, block_ids):
        return self.delay_free, None


@pytest.fixture
def vllm_config():
    return _real_scheduler(output_width=1).vllm_config


@pytest.fixture
def worker_connector(monkeypatch, vllm_config):
    """The worker-side connector, installed where ``TTWorker`` would put it."""
    config = SimpleNamespace(kv_transfer_config=object())
    connector = FakeKVConnector(config, KVConnectorRole.WORKER, None)
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    return connector


def _scheduler_output() -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.kv_connector_metadata = FakeKVMetadata({"parked": [3]})
    output.num_scheduled_tokens = {"req-0": 1}
    output.total_num_scheduled_tokens = 1
    return output


def _runner(vllm_config, calls: list[str], *, async_decode: bool) -> SimpleNamespace:
    """A runner whose forward and sampling are doubles, as in the grammar tests."""
    model_input = _model_input()
    scheduled: list[str] = []

    def build_model_input(scheduler_output):
        scheduled[:] = scheduler_output.num_scheduled_tokens
        return model_input if scheduled else None

    def _runner_output(*_args, **_kwargs):
        return ModelRunnerOutput(
            req_ids=list(scheduled),
            sampled_token_ids=[[7] for _ in scheduled],
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    def forward(received_input):
        calls.append("forward")
        return _sync_forward(received_input)

    def submit_async_decode(received_input, **_kwargs):
        calls.append("forward")
        controller = SimpleNamespace(
            complete_decode_step=lambda **_kwargs: SimpleNamespace(),
            build_runner_output_from_completed_step=_runner_output,
            enqueue_completed_decode_step=lambda _done: None,
        )
        return AsyncTTModelRunnerOutput(
            controller, object(), received_input, threading.Event(), object()
        )

    runner = SimpleNamespace(
        vllm_config=vllm_config,
        async_decode=SimpleNamespace(
            can_attempt_steady_decode_from_scheduler=lambda _output: False,
            must_drain_pending_async_steps=lambda *_args: False,
            can_use_steady_decode_fast_path=lambda _input: False,
            submit_async_decode=submit_async_decode,
        ),
        async_decode_scheduling=async_decode,
        scheduler_config=SimpleNamespace(async_scheduling=async_decode),
        _pending_samples=deque(),
        build_model_input=build_model_input,
        _forward_with_model_input=forward,
        _sample_sync_forward=lambda _fwd: ([torch.tensor([[42]])], [None]),
        apply_and_build_runner_output=_runner_output,
        _num_speculative_tokens=0,
    )
    for name in (
        "_grammar_bitmask_for_input",
        "_apply_grammar_to_input",
        "_finish_front_packed_sync",
        "_finish_async_decode",
    ):
        setattr(runner, name, partial(getattr(TTModelRunner, name), runner))
    return runner


@pytest.mark.parametrize("async_decode", [False, True], ids=["sync", "async_decode"])
def test_a_forward_step_runs_inside_the_connector_step(
    vllm_config, worker_connector, async_decode
):
    worker_connector.finished_recving = {"parked"}
    calls = worker_connector.calls
    runner = _runner(vllm_config, calls, async_decode=async_decode)

    assert TTModelRunner.execute_model(runner, _scheduler_output()) is None
    output = TTModelRunner.sample_tokens(runner, None)
    if async_decode:
        output = output.get_output()

    assert calls == [
        "bind",
        "forward",
        "start_load_kv",
        "wait_for_save",
        "get_finished",
        "clear",
    ]
    assert worker_connector.loads_started == {"parked": [3]}
    assert output.req_ids == ["req-0"]
    assert output.kv_connector_output.finished_recving == {"parked"}


def test_an_async_step_reports_its_connector_output_without_a_readback(
    vllm_config, worker_connector
):
    # vLLM reads the connector output this way when ``get_output`` raised, so
    # finished transfers are not lost with a failed readback.
    worker_connector.finished_recving = {"parked"}
    runner = _runner(vllm_config, worker_connector.calls, async_decode=True)

    assert TTModelRunner.execute_model(runner, _scheduler_output()) is None
    output = TTModelRunner.sample_tokens(runner, None)

    assert output.get_kv_connector_output().finished_recving == {"parked"}


def test_a_step_without_a_connector_reports_no_connector_output(vllm_config):
    runner = _runner(vllm_config, [], async_decode=False)

    assert TTModelRunner.execute_model(runner, _scheduler_output()) is None
    output = TTModelRunner.sample_tokens(runner, None)

    assert output.kv_connector_output is None


CHIPS = 2
NUM_BLOCKS = 4
HEAD_SIZE = 128  # With BLOCK_SIZE, 16 pages a head: 2 in each DRAM bank.
LAYER_NAMES = ["model.layers.1.self_attn", "model.layers.0.self_attn"]


@pytest.fixture
def cluster(monkeypatch, tmp_path) -> Cluster:
    """Devices 0 to 3 on cards 10 to 13, each with 8 banks at distinct bases."""
    return fake_cluster(monkeypatch, tmp_path)


def _initialize_kv_cache(
    kv_caches: list,
    model=None,
    tt_kv_parts=None,
    kv_connector: str = "NixlConnector",
) -> None:
    """``TTModelRunner.initialize_kv_cache`` over a model holding ``kv_caches``.

    ``tt_kv_parts`` is the connector's ``"tt_kv_parts"`` extra config.
    """
    spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=CHIPS,
        head_size=HEAD_SIZE,
        dtype=torch.float32,
    )
    extra = {} if tt_kv_parts is None else {"tt_kv_parts": tt_kv_parts}
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector=kv_connector,
                kv_role="kv_producer",
                kv_connector_extra_config=extra,
            )
        ),
        tt_max_batch_size=2,
        model_config=SimpleNamespace(max_model_len=BLOCK_SIZE),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=BLOCK_SIZE),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
        vocab_size=8,
        _is_lane_mode=False,
        _host_logitsprocs=None,
        _is_block_output_model=False,
        _output_tokens_per_step=1,
        _validate_kv_cache_groups=TTModelRunner._validate_kv_cache_groups,
        _allocate_kv_caches=lambda _kv_cache_config: kv_caches,
        model=model if model is not None else SimpleNamespace(),
    )
    TTModelRunner.initialize_kv_cache(
        runner,
        KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(LAYER_NAMES, spec)],
        ),
    )


def _kv_caches(
    num_layers: int = 2,
    heads: int = 1,
    chips: int = CHIPS,
    block_size: int = BLOCK_SIZE,
) -> list:
    """A bfloat8_b K and V per layer, each at its own buffer address."""
    return [
        [
            FakeKVCache(
                blocks=NUM_BLOCKS,
                heads=heads,
                chips=chips,
                block_size=block_size,
                head_dim=HEAD_SIZE,
                address=0x100000 * (2 * layer + i + 1),
            )
            for i in range(2)
        ]
        for layer in range(num_layers)
    ]


def _offset(region: DramRegion) -> int:
    """Where block 0 of ``region`` is in its bank."""
    return region.addr & 0xFFFFFFFF


class TestKVDramRegistration:
    """``initialize_kv_cache`` hands the connector the KV's DRAM regions."""

    def test_each_layer_name_gets_its_caches_regions_on_each_chip(
        self, worker_connector, cluster
    ):
        kv_caches = _kv_caches()
        _initialize_kv_cache(kv_caches)

        layout = worker_connector.kv_caches
        assert isinstance(layout, KVDramLayout)
        assert list(layout.regions) == LAYER_NAMES
        bank_0 = cluster.banks[0][0]["base_addr"]
        for name in LAYER_NAMES:
            k, v = kv_caches[int(name.split(".")[2])]
            regions = layout.regions[name]
            # K then V; in each, chip 0's 8 banks, then chip 1's.
            assert len(regions) == 2 * CHIPS * BANKS
            assert [_offset(r) - bank_0 for r in regions[::BANKS]] == [
                k.address,
                k.address,
                v.address,
                v.address,
            ]
            assert [r.card for r in regions[::BANKS]] == [10, 11, 10, 11]
            # A head of a block is 2 pages in each bank.
            assert {(r.block_bytes, r.block_stride) for r in regions} == {
                (2 * TILE_BYTES, 2 * TILE_BYTES)
            }

    def test_tt_kv_parts_lists_a_chip_as_that_many_chips(
        self, worker_connector, cluster
    ):
        # One chip with both heads, listed as the two chips of a 2-chip server
        # hold them.
        _initialize_kv_cache(_kv_caches(heads=CHIPS, chips=1), tt_kv_parts=CHIPS)

        for regions in worker_connector.kv_caches.regions.values():
            assert len(regions) == 2 * CHIPS * BANKS
            assert {(r.block_bytes, r.block_stride) for r in regions} == {
                (2 * TILE_BYTES, 4 * TILE_BYTES)
            }

    def test_a_model_layout_replaces_the_default_one(self, worker_connector, cluster):
        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                # One latent per layer instead of a K and V pair.
                k = kv_caches[0][0]
                return {name: [(k, k.block_bytes, [[0], [1]])] for name in LAYER_NAMES}

        _initialize_kv_cache(_kv_caches(), Model())

        for regions in worker_connector.kv_caches.regions.values():
            assert len(regions) == CHIPS * BANKS

    def test_kv_that_cannot_be_mapped_to_layer_names_is_refused(self, worker_connector):
        with pytest.raises(ValueError, match="allocated 3 \\[k, v\\] entries for 2"):
            _initialize_kv_cache(_kv_caches(num_layers=3))

    def test_no_connector_is_handed_kv_without_a_transfer_group(self):
        # Without --kv-transfer-config the model's KV caches are not inspected.
        _initialize_kv_cache([["not", "a", "kv", "cache"]])

    def test_non_nixl_connector_does_not_receive_kv_dram_layout(self, worker_connector):
        _initialize_kv_cache(
            [["not", "a", "kv", "cache"]], kv_connector="FakeKVConnector"
        )
        assert not hasattr(worker_connector, "kv_caches")


class FakeNixlConfig:
    """Stands in for NIXL's agent config, ``nixl._api.nixl_agent_config``.

    Attributes
    ----------
    backends
        The backends the agent creates by itself.
    num_threads
        The thread count the agent gives those backends.
    """

    def __init__(self, backends=("UCX",), num_threads=0, capture_telemetry=False):
        self.backends = list(backends)
        self.num_threads = num_threads


@dataclass
class FakeTransfer:
    """A transfer a ``FakeNixlAgent`` was asked to start.

    Attributes
    ----------
    operation
        ``"WRITE"`` or ``"READ"``.
    to
        Name of the remote agent.
    local, remote
        Indices into the local and the remote prepared descriptor list.
    notif
        What the remote agent is told when the transfer ends; empty for
        nothing.
    polls_left
        How many more ``check_xfer_state`` calls answer ``"PROC"``.
    done
        Whether ``check_xfer_state`` has answered ``"DONE"``.
    """

    operation: str
    to: str
    local: list[int]
    remote: list[int]
    notif: bytes
    polls_left: int = 0
    done: bool = False


class FakeNixlAgent:
    """Stands in for NIXL's agent, ``nixl._api.nixl_agent``.

    It records its backends, the memory a connector worker registers, the
    descriptor lists it prepares and the transfers it is asked for. It moves
    no bytes; notifications do reach the other fake agent.

    Attributes
    ----------
    agents
        Every agent by name, so one can notify another. The ``fake_nixl``
        fixture empties it.
    backends
        Per backend, the parameters ``create_backend`` got; none for a backend
        the agent created by itself, from its config.
    registered
        Per ``register_memory`` call still registered, the ``(ranges,
        mem_type)`` given to ``get_reg_descs``.
    prepared
        Per agent name, the last ``prep_xfer_dlist`` rows ``(address, bytes,
        device ID, stride, count)`` and memory type. The local agent is
        ``"NIXL_INIT_AGENT"``; a remote one is named by its metadata.
    transfers
        Every transfer ``make_prepped_xfer`` made, oldest first.
    polls_until_done
        How many ``check_xfer_state`` calls a new transfer answers ``"PROC"``
        to before it ends.
    fail_transfers
        Whether ``check_xfer_state`` answers ``"ERR"``.
    """

    agents: dict[str, "FakeNixlAgent"] = {}

    def __init__(self, name: str, config: FakeNixlConfig):
        self.name = name
        self.agents[name] = self
        self.backends: dict[str, dict[str, str]] = {
            backend: {} for backend in config.backends
        }
        self.registered: list[tuple[list, str]] = []
        self.prepared: dict[str, tuple[list[list[int]], str]] = {}
        self.transfers: list[FakeTransfer] = []
        self.polls_until_done = 0
        self.fail_transfers = False
        self._dlist_agents: list[str] = []
        self._notifs: dict[str, list[bytes]] = {}
        self._notifs_lock = threading.Lock()

    def create_backend(self, backend: str, params: dict[str, str]) -> None:
        self.backends[backend] = params

    def get_agent_metadata(self) -> bytes:
        return self.name.encode()

    def add_remote_agent(self, metadata: bytes) -> str:
        return metadata.decode()

    def remove_remote_agent(self, name: str) -> None:
        pass

    def get_reg_descs(self, ranges: list, mem_type: str) -> tuple[list, str]:
        return ranges, mem_type

    def register_memory(self, descs: tuple[list, str], backends=None) -> None:
        self.registered.append(descs)

    def deregister_memory(self, descs: tuple[list, str]) -> None:
        self.registered.remove(descs)

    def prep_xfer_dlist(self, agent_name: str, descs: np.ndarray, mem_type: str):
        self.prepared[agent_name] = (descs.tolist(), mem_type)
        self._dlist_agents.append(agent_name)
        return len(self._dlist_agents) - 1

    def release_dlist_handle(self, handle) -> None:
        pass

    def release_xfer_handle(self, handle) -> None:
        pass

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        receiver = self.agents[agent_name]
        with receiver._notifs_lock:
            receiver._notifs.setdefault(self.name, []).append(notif_msg)

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        with self._notifs_lock:
            notifs, self._notifs = self._notifs, {}
        return notifs

    def make_prepped_xfer(
        self,
        operation,
        local_side,
        local_indices,
        remote_side,
        remote_indices,
        notif_msg: bytes = b"",
    ) -> FakeTransfer:
        transfer = FakeTransfer(
            operation,
            self._dlist_agents[remote_side],
            [int(i) for i in local_indices],
            [int(i) for i in remote_indices],
            notif_msg,
            self.polls_until_done,
        )
        self.transfers.append(transfer)
        return transfer

    def transfer(self, handle: FakeTransfer) -> str:
        return "PROC"

    def check_xfer_state(self, handle: FakeTransfer) -> str:
        """As NIXL does, notify the remote agent when the ended transfer is seen."""
        if self.fail_transfers:
            return "ERR"
        if handle.polls_left:
            handle.polls_left -= 1
            return "PROC"
        if not handle.done and handle.notif:
            self.send_notif(handle.to, handle.notif)
        handle.done = True
        return "DONE"

    def get_xfer_telemetry(self, handle: FakeTransfer) -> SimpleNamespace:
        return SimpleNamespace(
            xferDuration=0, postDuration=0, totalBytes=0, descCount=len(handle.local)
        )


@pytest.fixture
def fake_nixl(monkeypatch) -> None:
    """NIXL connector workers get a ``FakeNixlAgent``, with or without nixl."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

    monkeypatch.setattr(base_worker, "NixlWrapper", FakeNixlAgent)
    monkeypatch.setattr(base_worker, "nixl_agent_config", FakeNixlConfig)
    monkeypatch.setattr(FakeNixlAgent, "agents", {})


def _nixl_connector(
    kv_role: str = "kv_producer",
    block_size: int = BLOCK_SIZE,
    name: str = "NixlConnector",
    role: KVConnectorRole = KVConnectorRole.WORKER,
    *,
    use_mla: bool = False,
    layer_name: str = LAYER_NAMES[1],
):
    """One side of a NIXL connector for one attention layer, as a server builds it.

    ``name`` is the ``kv_connector`` of the launch: ``NixlConnector`` pulls,
    ``NixlPushConnector`` pushes. ``role`` picks the worker side or the
    scheduler side. Each call has its own ``VllmConfig``, so its own engine ID.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

    vllm_config = _real_scheduler(output_width=1).vllm_config
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector=name, kv_role=kv_role, kv_buffer_device="tt"
    )
    vllm_config.cache_config.block_size = block_size
    model_config = vllm_config.model_config
    if use_mla:
        model_config.model_arch_config.is_deepseek_mla = True
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=model_config.get_head_size(),
            dtype=model_config.dtype,
        )
    else:
        spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=model_config.get_total_num_kv_heads(),
            head_size=model_config.get_head_size(),
            dtype=model_config.dtype,
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
    )
    # The platform config hook installs these in a server.
    _install_tt_nixl_single_rank_patch()
    _install_tt_nixl_dmabuf_backend_patch()
    _install_tt_nixl_dram_registration_patch()
    connector_cls = getattr(connector, name)
    return connector_cls(vllm_config, role, kv_cache_config)


def _dram_layout(
    device_ids: list[int], heads: int = 1, parts=None, block_size: int = BLOCK_SIZE
) -> KVDramLayout:
    """The DRAM layout of one layer's K and V, split over ``device_ids``."""
    (k, v) = _kv_caches(
        num_layers=1, heads=heads, chips=len(device_ids), block_size=block_size
    )[0]
    shards = tuple((chip,) for chip in range(len(device_ids)))
    for cache in (k, v):
        cache.device_ids = device_ids
    layout = KVLayout(
        {LAYER_NAMES[1]: tuple(KVPart(c, c.block_bytes, shards) for c in (k, v))}
    )
    return kv_dram_layout(layout, NUM_BLOCKS, parts)


def _handshake_metadata(connector):
    """What the worker sends another server in a NIXL handshake."""
    import msgspec
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    payload = connector.connector_worker.xfer_handshake_metadata
    return msgspec.msgpack.decode(payload.agent_metadata_bytes, type=NixlAgentMetadata)


def _rows(
    cluster: Cluster, layout: KVDramLayout, reader: KVDramLayout | None = None
) -> list[list[int]]:
    """The NIXL descriptor of each region of ``layout``'s one layer.

    A row is ``(address, bytes, 0, block stride, blocks)``: the address is the
    region's offset past the address ttnn gave its bank's dma-buf. With
    ``reader``, the bytes are those of the reader's region in the same place:
    a pull reads as many bytes as the local region holds.
    """
    devices = {card: device for device, card in cluster.cards.items()}
    (regions,) = layout.regions.values()
    (sizes,) = (reader or layout).regions.values()
    return [
        [
            cluster.dmabufs[devices[r.card], r.addr >> 32].address + _offset(r),
            size.block_bytes,
            0,
            r.block_stride,
            NUM_BLOCKS,
        ]
        for r, size in zip(regions, sizes, strict=True)
    ]


class TestNixlConnectorOnTT:
    """What vLLM's NixlConnector worker asks of TT, and records, when it starts."""

    def test_nixl_accepts_tt_with_its_kv_in_card_dram_only(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
            _NIXL_SUPPORTED_DEVICE,
        )
        from vllm.platforms import current_platform

        # No CPU buffer: NIXL transfers card memory.
        assert _NIXL_SUPPORTED_DEVICE[current_platform.device_type] == ("tt",)

    def test_nixl_finds_tt_attention_and_keeps_the_block_size(self, vllm_config):
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_current_attn_backends,
        )
        from vllm.v1.worker.utils import select_common_block_size

        # TT runs no vLLM attention layer, so NIXL asks the platform. Two
        # servers compare the backend name; a kernel block size other than the
        # block size would split each block.
        (backend,) = get_current_attn_backends(vllm_config)
        assert backend.get_name() == "TT"
        assert select_common_block_size(BLOCK_SIZE, [backend]) == BLOCK_SIZE

    def test_the_nixl_worker_is_rank_0_of_1(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

        # TT creates no tensor-parallel group to ask.
        _install_tt_nixl_single_rank_patch()

        assert base_worker.get_tensor_model_parallel_rank() == 0
        assert base_worker.get_tensor_model_parallel_world_size() == 1

    def test_the_nixl_backend_is_created_for_dmabuf_memory(self, fake_nixl):
        connector = _nixl_connector()
        try:
            # The CPU cannot read or write the KV's dma-bufs, and NIXL's UCX
            # backend only keeps it off them when created with this parameter.
            # The threads are the worker's default.
            assert connector.connector_worker.nixl_wrapper.backends == {
                "UCX": {"num_threads": "4", "dmabuf_memory": "true"}
            }
        finally:
            connector.shutdown()

    def test_the_nixl_worker_transfers_card_memory(self, fake_nixl):
        connector = _nixl_connector()
        try:
            worker = connector.connector_worker
            # What NIXL's Tenstorrent build calls card memory.
            assert not worker.use_host_buffer
            assert worker.nixl_memory_type == "VRAM"
            # The worker hands the platform its NIXL device ID before a
            # handshake; TT needs no device context for it.
            TTPlatform.set_device(worker.device_id)
        finally:
            connector.shutdown()

    @pytest.mark.parametrize("name", ["NixlConnector", "NixlPushConnector"])
    def test_the_nixl_worker_registers_banks_and_describes_regions(
        self, fake_nixl, cluster, name
    ):
        connector = _nixl_connector(name=name)
        # Mesh index 0 is device 2 (card 12), index 1 is device 1 (card 11).
        layout = _dram_layout([2, 1])
        try:
            connector.register_kv_caches(layout)

            agent = connector.connector_worker.nixl_wrapper
            # Each bank once, whole, through the dma-buf ttnn exported for it.
            assert sorted(cluster.dmabufs) == [
                (device, bank) for device in (1, 2) for bank in range(BANKS)
            ]
            assert agent.registered == [
                (
                    [
                        (b.address, b.size, 0, f"dmabuf_fd={b.fd},offset=0")
                        for b in cluster.dmabufs.values()
                    ],
                    "VRAM",
                )
            ]
            # A strided descriptor per region, in its bank's dma-buf: K's
            # banks on each chip, then V's.
            assert agent.prepared["NIXL_INIT_AGENT"] == (
                _rows(cluster, layout),
                "VRAM",
            )
            # What the other server learns in the handshake.
            metadata = _handshake_metadata(connector)
            (regions,) = layout.regions.values()
            assert metadata.block_lens == [r.block_bytes for r in regions]
            assert metadata.block_strides == [r.block_stride for r in regions]
            assert metadata.region_mem_types == ["VRAM"] * len(regions)
            assert metadata.region_names == [LAYER_NAMES[1]] * len(regions)
        finally:
            connector.shutdown()

    def test_shutdown_closes_the_dmabufs_after_deregistering(self, fake_nixl, cluster):
        connector = _nixl_connector()
        connector.register_kv_caches(_dram_layout([0]))
        agent = connector.connector_worker.nixl_wrapper
        fds = [bank.fd for bank in cluster.dmabufs.values()]
        # NIXL must let go of a dma-buf before its fd is closed.
        agent.deregister_memory = lambda descs: [os.fstat(fd) for fd in fds]

        connector.shutdown()

        # ttnn got every address range back, and every fd is closed.
        assert cluster.dmabufs == {}
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)

    def test_a_tt_metal_without_dram_bank_dmabuf_is_refused(
        self, fake_nixl, cluster, monkeypatch
    ):
        import ttnn

        monkeypatch.delattr(ttnn._ttnn.operations.experimental, "DramBankDmabuf")
        connector = _nixl_connector()
        try:
            with pytest.raises(RuntimeError, match="DramBankDmabuf"):
                connector.register_kv_caches(_dram_layout([0]))
            assert cluster.dmabufs == {}
        finally:
            connector.shutdown()

    def test_a_decode_worker_reads_each_region_from_the_prefill_cards(
        self, fake_nixl, cluster
    ):
        """A 1-chip prefill server listed in 2 parts hands its KV to a 2-chip
        decode server: the handshake passes vLLM's checks, and the decode
        worker reads each of its regions from the prefill region in the same
        place, on the prefill server's card."""
        prefill = _nixl_connector("kv_producer")
        decode = _nixl_connector("kv_consumer")
        sent = _dram_layout([0], heads=CHIPS, parts=CHIPS)
        received = _dram_layout([1, 2])
        try:
            prefill.register_kv_caches(sent)
            decode.register_kv_caches(received)

            worker = decode.connector_worker
            agent_name = worker.add_remote_agent(_handshake_metadata(prefill))

            # Each read takes the decode region's bytes, from the prefill
            # region's address, block after block at its stride.
            assert worker.nixl_wrapper.prepared[agent_name] == (
                _rows(cluster, sent, reader=received),
                "VRAM",
            )
            assert worker.nixl_wrapper.prepared["NIXL_INIT_AGENT"] == (
                _rows(cluster, received),
                "VRAM",
            )
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_a_peer_with_another_block_size_is_refused_before_any_read(
        self, fake_nixl, cluster
    ):
        """vLLM pairs a larger block with smaller ones by cutting it into
        contiguous byte ranges. A TT block is tiles per bank, heads first, so
        those ranges are not whole token blocks and a read would put tiles in
        the wrong place. The handshake refuses the peer before any descriptor
        for it exists."""
        prefill = _nixl_connector("kv_producer", block_size=BLOCK_SIZE // 2)
        decode = _nixl_connector("kv_consumer")
        try:
            prefill.register_kv_caches(_dram_layout([0], block_size=BLOCK_SIZE // 2))
            decode.register_kv_caches(_dram_layout([1]))
            worker = decode.connector_worker

            with pytest.raises(NotImplementedError, match="block size"):
                worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_kv_shared_sink_layer_with_empty_parts_is_skipped_in_nixl(
        self, fake_nixl, cluster
    ):
        """A KV-shared sink layer declaring ``()`` registers zero NIXL regions so
        only the source layer transfers its shared DRAM buffer."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

        layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]

        def build(kv_role: str):
            vllm_config = _real_scheduler(output_width=1).vllm_config
            vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector="NixlConnector", kv_role=kv_role, kv_buffer_device="tt"
            )
            vllm_config.cache_config.block_size = BLOCK_SIZE
            model_config = vllm_config.model_config
            spec = FullAttentionSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=model_config.get_total_num_kv_heads(),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
            )
            kv_cache_config = KVCacheConfig(
                num_blocks=NUM_BLOCKS,
                kv_cache_tensors=[],
                kv_cache_groups=[KVCacheGroupSpec(layer_names, spec)],
            )
            _install_tt_nixl_single_rank_patch()
            _install_tt_nixl_dmabuf_backend_patch()
            _install_tt_nixl_dram_registration_patch()
            return connector.NixlConnector(
                vllm_config, KVConnectorRole.WORKER, kv_cache_config
            )

        def make_layout(device_id: int) -> KVDramLayout:
            (k, v) = _kv_caches(num_layers=1, heads=1, chips=1, block_size=BLOCK_SIZE)[
                0
            ]
            for cache in (k, v):
                cache.device_ids = [device_id]
            layout = KVLayout(
                {
                    layer_names[0]: (
                        KVPart(k, k.block_bytes, ((0,),)),
                        KVPart(v, v.block_bytes, ((0,),)),
                    ),
                    layer_names[1]: (),
                }
            )
            return kv_dram_layout(layout, NUM_BLOCKS)

        prefill = build("kv_producer")
        decode = build("kv_consumer")
        try:
            prefill.register_kv_caches(make_layout(0))
            decode.register_kv_caches(make_layout(1))
            meta = _handshake_metadata(prefill)
            assert set(meta.region_names) == {layer_names[0]}
            assert meta.layer_group_ids == {layer_names[0]: 0}
            assert layer_names[1] not in meta.region_names

            worker = decode.connector_worker
            agent_name = worker.add_remote_agent(meta)
            assert len(worker.nixl_wrapper.prepared[agent_name][0]) == 2 * BANKS
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_multi_group_hma_shared_buffer_with_heterogeneous_block_sizes(
        self, fake_nixl, cluster
    ):
        """Sliding and full groups with different block sizes sharing one DRAM
        buffer register once per bank and handshake cleanly (Gemma 4 HMA)."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

        sliding_name = "model.layers.0.self_attn"
        full_name = "model.layers.5.self_attn"

        def build(kv_role: str):
            vllm_config = _real_scheduler(output_width=1).vllm_config
            vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector="NixlConnector", kv_role=kv_role, kv_buffer_device="tt"
            )
            vllm_config.cache_config.block_size = BLOCK_SIZE
            model_config = vllm_config.model_config
            sliding_spec = SlidingWindowSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=model_config.get_total_num_kv_heads(),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
                sliding_window=1024,
            )
            full_spec = FullAttentionSpec(
                block_size=BLOCK_SIZE * 2,
                num_kv_heads=max(1, model_config.get_total_num_kv_heads() // 2),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
            )
            kv_cache_config = KVCacheConfig(
                num_blocks=NUM_BLOCKS,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec([sliding_name], sliding_spec),
                    KVCacheGroupSpec([full_name], full_spec),
                ],
            )
            _install_tt_nixl_single_rank_patch()
            _install_tt_nixl_dmabuf_backend_patch()
            _install_tt_nixl_dram_registration_patch()
            return connector.NixlConnector(
                vllm_config, KVConnectorRole.WORKER, kv_cache_config
            )

        def make_layout(device_id: int) -> KVDramLayout:
            # Both layers share the same physical K and V DRAM buffers (HMA).
            (shared_k, shared_v) = _kv_caches(
                num_layers=1, heads=1, chips=1, block_size=BLOCK_SIZE
            )[0]
            for cache in (shared_k, shared_v):
                cache.device_ids = [device_id]
            parts = (
                KVPart(shared_k, shared_k.block_bytes, ((0,),)),
                KVPart(shared_v, shared_v.block_bytes, ((0,),)),
            )
            return kv_dram_layout(
                KVLayout({sliding_name: parts, full_name: parts}), NUM_BLOCKS
            )

        prefill = build("kv_producer")
        decode = build("kv_consumer")
        try:
            prefill.register_kv_caches(make_layout(0))
            decode.register_kv_caches(make_layout(1))
            worker = decode.connector_worker
            assert worker._physical_blocks_per_logical_kv_block == 1
            assert len(worker.tt_dram_banks) == BANKS
            assert set(worker.region_group_ids) == {0, 1}

            agent_name = worker.add_remote_agent(_handshake_metadata(prefill))
            assert len(worker.nixl_wrapper.prepared[agent_name][0]) == 4 * BANKS
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_multi_group_hma_peer_with_different_group_block_sizes_is_refused(
        self, fake_nixl, cluster
    ):
        """Peers with the same LCM block_size, region_names, block_lens, and
        striping but different per-group logical block sizes (e.g. Gemma 4 12B
        P: sliding=128/full=64 vs D: sliding=128/full=128 with tt_kv_parts) are
        refused in both compat_hash and add_remote_agent."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

        sliding_name = "model.layers.0.self_attn"
        full_name = "model.layers.5.self_attn"

        def build(kv_role: str, sliding_bs: int, full_bs: int):
            vllm_config = _real_scheduler(output_width=1).vllm_config
            vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector="NixlConnector", kv_role=kv_role, kv_buffer_device="tt"
            )
            vllm_config.cache_config.block_size = min(sliding_bs, full_bs)
            model_config = vllm_config.model_config
            sliding_spec = SlidingWindowSpec(
                block_size=sliding_bs,
                num_kv_heads=model_config.get_total_num_kv_heads(),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
                sliding_window=1024,
            )
            full_spec = FullAttentionSpec(
                block_size=full_bs,
                num_kv_heads=max(1, model_config.get_total_num_kv_heads() // 2),
                head_size=model_config.get_head_size(),
                dtype=model_config.dtype,
            )
            kv_cache_config = KVCacheConfig(
                num_blocks=NUM_BLOCKS,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec([sliding_name], sliding_spec),
                    KVCacheGroupSpec([full_name], full_spec),
                ],
            )
            _install_tt_nixl_single_rank_patch()
            _install_tt_nixl_dmabuf_backend_patch()
            _install_tt_nixl_dram_registration_patch()
            return connector.NixlConnector(
                vllm_config, KVConnectorRole.WORKER, kv_cache_config
            )

        def make_layout(
            device_ids: list[int], heads: int, parts: int | None
        ) -> KVDramLayout:
            (shared_k, shared_v) = _kv_caches(
                num_layers=1, heads=heads, chips=len(device_ids), block_size=BLOCK_SIZE
            )[0]
            for cache in (shared_k, shared_v):
                cache.device_ids = device_ids
            shards = tuple((i,) for i in range(len(device_ids)))
            layer_parts = (
                KVPart(shared_k, shared_k.block_bytes, shards),
                KVPart(shared_v, shared_v.block_bytes, shards),
            )
            return kv_dram_layout(
                KVLayout({sliding_name: layer_parts, full_name: layer_parts}),
                NUM_BLOCKS,
                parts=parts,
            )

        # P has sliding=2*B, full=B across 2 chips; D has sliding=2*B, full=2*B
        # on 1 chip split into parts=2. Both share LCM block_size=2*B, identical
        # region_names, identical per-region block_lens, and identical striping.
        prefill = build("kv_producer", BLOCK_SIZE * 2, BLOCK_SIZE)
        decode = build("kv_consumer", BLOCK_SIZE * 2, BLOCK_SIZE * 2)
        try:
            prefill.register_kv_caches(make_layout([0, 1], heads=1, parts=None))
            decode.register_kv_caches(make_layout([2], heads=2, parts=2))
            p_worker = prefill.connector_worker
            d_worker = decode.connector_worker
            assert p_worker.block_size == d_worker.block_size == BLOCK_SIZE * 2
            assert p_worker.region_names == d_worker.region_names
            assert p_worker.block_len_per_layer == d_worker.block_len_per_layer
            assert p_worker.compat_hash != d_worker.compat_hash

            with pytest.raises(ValueError, match="per-group logical block sizes"):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_registering_card_dram_records_what_upstream_records_for_tensors(
        self, fake_nixl, cluster
    ):
        """The DRAM registration replaces an upstream method whose records
        other upstream code reads. It fails when a vLLM update makes the
        upstream method record more."""
        upstream = _nixl_connector()
        ours = _nixl_connector()
        (group,) = upstream.connector_worker.kv_cache_config.kv_cache_groups
        page_bytes = group.kv_cache_spec.page_size_bytes
        # A torch cache NIXL registers in place, one page per block.
        kv_caches = {
            LAYER_NAMES[1]: torch.zeros(NUM_BLOCKS, page_bytes, dtype=torch.uint8)
        }
        try:
            by_upstream = _changed_attributes(
                upstream.connector_worker,
                lambda: upstream.register_kv_caches(kv_caches),
            )
            by_ours = _changed_attributes(
                ours.connector_worker,
                lambda: ours.register_kv_caches(_dram_layout([0])),
            )
            assert by_upstream - by_ours == set()
        finally:
            upstream.shutdown()
            ours.shutdown()

    def test_mla_packed_pool_registers_and_handshakes_between_peers(
        self, fake_nixl, cluster
    ):
        """MLA with one logical layer carrying packed latent + index parts."""
        from tests.unit.kv.test_dram import FakeNdShardedCache

        pool_name = "model.hy4.kv_pool"

        def _hy4_layout(device_ids: list[int], latent_layers: int) -> KVDramLayout:
            latent = FakeNdShardedCache(
                frames=NUM_BLOCKS,
                layers=latent_layers,
                width=656,
                page_size=704,
                pages_per_shard=32,
                chips=len(device_ids),
                address=0x10000,
            )
            index = FakeNdShardedCache(
                frames=NUM_BLOCKS,
                layers=21,
                width=128,
                page_size=1088,
                pages_per_shard=4,
                chips=len(device_ids),
                address=0x20000000,
            )
            latent.device_ids = index.device_ids = device_ids
            shards = tuple((i,) for i in range(len(device_ids)))
            layout = KVLayout(
                {
                    pool_name: (
                        KVPart(latent, latent.block_bytes, shards),
                        KVPart(index, index.block_bytes, shards),
                    )
                }
            )
            return kv_dram_layout(layout, NUM_BLOCKS)

        prefill = _nixl_connector("kv_producer", use_mla=True, layer_name=pool_name)
        decode = _nixl_connector("kv_consumer", use_mla=True, layer_name=pool_name)
        sent = _hy4_layout([0, 1], latent_layers=78)
        received = _hy4_layout([2, 3], latent_layers=78)
        try:
            prefill.register_kv_caches(sent)
            decode.register_kv_caches(received)

            p_worker = prefill.connector_worker
            d_worker = decode.connector_worker
            assert p_worker.transfer_topo.is_mla is True
            assert d_worker.transfer_topo.is_mla is True
            assert d_worker._region_is_mla == [True] * (2 * 2 * BANKS)
            assert p_worker.compat_hash == d_worker.compat_hash

            agent_name = d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert d_worker.nixl_wrapper.prepared[agent_name] == (
                _rows(cluster, sent, reader=received),
                "VRAM",
            )
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_handshake_refuses_mismatched_block_lens_before_any_descriptor(
        self, fake_nixl, cluster
    ):
        """A 78-layer P and a 79-layer D (MTP) are refused on per-region block_lens."""
        from tests.unit.kv.test_dram import FakeNdShardedCache

        pool_name = "model.hy4.kv_pool"

        def _hy4_layout(device_ids: list[int], latent_layers: int) -> KVDramLayout:
            latent = FakeNdShardedCache(
                frames=NUM_BLOCKS,
                layers=latent_layers,
                width=656,
                page_size=704,
                pages_per_shard=32,
                chips=len(device_ids),
                address=0x10000,
            )
            index = FakeNdShardedCache(
                frames=NUM_BLOCKS,
                layers=21,
                width=128,
                page_size=1088,
                pages_per_shard=4,
                chips=len(device_ids),
                address=0x20000000,
            )
            latent.device_ids = index.device_ids = device_ids
            shards = tuple((i,) for i in range(len(device_ids)))
            layout = KVLayout(
                {
                    pool_name: (
                        KVPart(latent, latent.block_bytes, shards),
                        KVPart(index, index.block_bytes, shards),
                    )
                }
            )
            return kv_dram_layout(layout, NUM_BLOCKS)

        prefill = _nixl_connector("kv_producer", use_mla=True, layer_name=pool_name)
        decode = _nixl_connector("kv_consumer", use_mla=True, layer_name=pool_name)
        try:
            prefill.register_kv_caches(_hy4_layout([0], latent_layers=78))
            decode.register_kv_caches(_hy4_layout([1], latent_layers=79))
            d_worker = decode.connector_worker

            with pytest.raises(ValueError, match="block_lens.*1779712.*1757184"):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(d_worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_handshake_refuses_mismatched_region_names_before_any_descriptor(
        self, fake_nixl, cluster
    ):
        prefill = _nixl_connector("kv_producer", layer_name="model.layers.0.self_attn")
        decode = _nixl_connector("kv_consumer", layer_name="model.hy4.kv_pool")
        try:
            k0, v0 = _kv_caches(num_layers=1, heads=1, chips=1)[0]
            k0.device_ids = v0.device_ids = [0]
            k1, v1 = _kv_caches(num_layers=1, heads=1, chips=1)[0]
            k1.device_ids = v1.device_ids = [1]
            prefill.register_kv_caches(
                kv_dram_layout(
                    KVLayout(
                        {
                            "model.layers.0.self_attn": (
                                KVPart(k0, k0.block_bytes, ((0,),)),
                                KVPart(v0, v0.block_bytes, ((0,),)),
                            )
                        }
                    ),
                    NUM_BLOCKS,
                )
            )
            decode.register_kv_caches(
                kv_dram_layout(
                    KVLayout(
                        {
                            "model.hy4.kv_pool": (
                                KVPart(k1, k1.block_bytes, ((0,),)),
                                KVPart(v1, v1.block_bytes, ((0,),)),
                            )
                        }
                    ),
                    NUM_BLOCKS,
                )
            )
            d_worker = decode.connector_worker

            with pytest.raises(
                ValueError, match="region_names.*model.hy4.kv_pool.*model.layers.0"
            ):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(d_worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_handshake_refuses_different_page_striping_with_equal_block_lens(
        self, fake_nixl, cluster
    ):
        """Interleaved 1-page striping vs ND 2-page striping have equal block_lens
        but place different pages in each bank; the handshake must refuse them."""
        from tests.unit.kv.test_dram import FakeNdShardedCache

        layer = LAYER_NAMES[1]
        # Interleaved producer: 16 pages/block of 2,048 B -> 4,096 B/bank.
        interleaved = FakeKVCache(
            blocks=NUM_BLOCKS,
            heads=4,
            chips=1,
            block_size=64,
            head_dim=64,
            address=0x1000,
        )
        interleaved.buffer_aligned_page_size = lambda: 2048
        interleaved.block_bytes = 16 * 2048
        interleaved.device_ids = [0]
        # ND-sharded consumer: 8 shards/block of 2 pages (4,096 B) -> 4,096 B/bank.
        nd = FakeNdShardedCache(
            frames=NUM_BLOCKS,
            layers=1,
            width=64,
            page_size=2048,
            pages_per_shard=2,
            chips=1,
            address=0x2000,
        )
        nd.device_ids = [1]
        assert interleaved.block_bytes == nd.block_bytes

        prefill = _nixl_connector("kv_producer", layer_name=layer)
        decode = _nixl_connector("kv_consumer", layer_name=layer)
        try:
            prefill.register_kv_caches(
                kv_dram_layout(
                    KVLayout(
                        {
                            layer: (
                                KVPart(interleaved, interleaved.block_bytes, ((0,),)),
                            )
                        }
                    ),
                    NUM_BLOCKS,
                )
            )
            decode.register_kv_caches(
                kv_dram_layout(
                    KVLayout({layer: (KVPart(nd, nd.block_bytes, ((0,),)),)}),
                    NUM_BLOCKS,
                )
            )
            p_worker = prefill.connector_worker
            d_worker = decode.connector_worker
            assert p_worker.block_len_per_layer == d_worker.block_len_per_layer
            assert p_worker.compat_hash != d_worker.compat_hash
            # Default handshake refuses on compatibility_hash mismatch before
            # add_remote_agent decodes NixlAgentMetadata.
            assert (
                p_worker.xfer_handshake_metadata.compatibility_hash
                != d_worker.compat_hash
            )

            # Second guard when enforce_handshake_compat=False or direct call.
            with pytest.raises(ValueError, match="bank striping"):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(d_worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_handshake_refuses_equal_byte_nd_shards_with_different_shard_shapes(
        self, fake_nixl, cluster
    ):
        """Two ND-sharded peers with [4, 8, 64, 32] caches and equal 4,096 B shards
        but shard_shape [1, 1, 64, 32] vs [1, 2, 32, 32] map different pages to each
        bank and must be refused at handshake."""
        from tests.unit.kv.test_dram import FakeNdShardedCache

        layer = LAYER_NAMES[1]
        prod = FakeNdShardedCache(
            frames=NUM_BLOCKS,
            layers=1,
            width=32,
            page_size=2048,
            pages_per_shard=2,
            chips=1,
            address=0x1000,
        )
        prod.shape = (NUM_BLOCKS, 8, 64, 32)
        prod.shard_shape = (1, 1, 64, 32)
        prod.block_bytes = 8 * 4096
        prod.buffer_num_pages = lambda: NUM_BLOCKS * 8 * 2
        prod.device_ids = [0]

        cons = FakeNdShardedCache(
            frames=NUM_BLOCKS,
            layers=1,
            width=32,
            page_size=2048,
            pages_per_shard=2,
            chips=1,
            address=0x2000,
        )
        cons.shape = (NUM_BLOCKS, 8, 64, 32)
        cons.shard_shape = (1, 2, 32, 32)
        cons.block_bytes = 8 * 4096
        cons.buffer_num_pages = lambda: NUM_BLOCKS * 8 * 2
        cons.device_ids = [1]

        prefill = _nixl_connector("kv_producer", layer_name=layer)
        decode = _nixl_connector("kv_consumer", layer_name=layer)
        try:
            prefill.register_kv_caches(
                kv_dram_layout(
                    KVLayout({layer: (KVPart(prod, prod.block_bytes, ((0,),)),)}),
                    NUM_BLOCKS,
                )
            )
            decode.register_kv_caches(
                kv_dram_layout(
                    KVLayout({layer: (KVPart(cons, cons.block_bytes, ((0,),)),)}),
                    NUM_BLOCKS,
                )
            )
            p_worker = prefill.connector_worker
            d_worker = decode.connector_worker
            assert p_worker.block_len_per_layer == d_worker.block_len_per_layer
            assert p_worker.compat_hash != d_worker.compat_hash

            with pytest.raises(ValueError, match="bank striping"):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(d_worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()

    def test_handshake_refuses_row_major_vs_tile_with_identical_shard_bytes(
        self, fake_nixl, cluster
    ):
        """A ROW_MAJOR and a TILE ND-sharded peer with bf16 (1, 1, 32, 1024)
        (32 x 2048 B = 65,536 B in both layouts) have identical block_lens and
        shard_shapes but incompatible within-page byte order; handshake must
        refuse them."""
        import ttnn

        from tests.unit.kv.test_dram import FakeNdShardedCache

        layer = LAYER_NAMES[1]
        prod = FakeNdShardedCache(
            frames=NUM_BLOCKS,
            layers=1,
            width=1024,
            page_size=2048,
            pages_per_shard=32,
            chips=1,
            address=0x1000,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        prod.device_ids = [0]

        cons = FakeNdShardedCache(
            frames=NUM_BLOCKS,
            layers=1,
            width=1024,
            page_size=2048,
            pages_per_shard=32,
            chips=1,
            address=0x2000,
            layout=ttnn.TILE_LAYOUT,
        )
        cons.device_ids = [1]

        prefill = _nixl_connector("kv_producer", layer_name=layer)
        decode = _nixl_connector("kv_consumer", layer_name=layer)
        try:
            prefill.register_kv_caches(
                kv_dram_layout(
                    KVLayout({layer: (KVPart(prod, prod.block_bytes, ((0,),)),)}),
                    NUM_BLOCKS,
                )
            )
            decode.register_kv_caches(
                kv_dram_layout(
                    KVLayout({layer: (KVPart(cons, cons.block_bytes, ((0,),)),)}),
                    NUM_BLOCKS,
                )
            )
            p_worker = prefill.connector_worker
            d_worker = decode.connector_worker
            assert p_worker.block_len_per_layer == d_worker.block_len_per_layer
            assert p_worker.compat_hash != d_worker.compat_hash

            with pytest.raises(ValueError, match="bank striping"):
                d_worker.add_remote_agent(_handshake_metadata(prefill))
            assert set(d_worker.nixl_wrapper.prepared) == {"NIXL_INIT_AGENT"}
        finally:
            prefill.shutdown()
            decode.shutdown()


def test_kv_connector_notifies_model_of_loaded_blocks(worker_connector):
    """``note_kv_blocks_loaded`` receives local block IDs from pull/push loads,
    recurses into MultiKVConnectorMetadata, and passes ``None`` on unrecognized
    metadata (even when it defines a non-NIXL ``reqs_to_recv`` attribute)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    loaded: list[list[int] | None] = []

    class NotifiedModel:
        def note_kv_blocks_loaded(self, block_ids):
            loaded.append(None if block_ids is None else list(block_ids))

    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        "req-pull",
        ([3, 7],),
        {
            "remote_block_ids": ([1, 2],),
            "remote_engine_id": "p0",
            "remote_request_id": "req-pull",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
        },
    )
    meta.push_registrations["req-push"] = {"local_block_ids": ([9, 11],)}
    meta.loads = {}

    vllm_config = _real_scheduler(output_width=1).vllm_config
    sched_out = SimpleNamespace(
        kv_connector_metadata=meta,
        has_sync_kv_loads=False,
        finished_req_ids=set(),
    )
    model = NotifiedModel()

    TTModelRunner.kv_connector_no_forward(sched_out, vllm_config, model=model)
    assert loaded == [[3, 7, 9, 11]]

    # MultiKVConnectorMetadata recurses into sub-connector metadata.
    empty_nixl = NixlConnectorMetadata()
    multi_ok = MultiKVConnectorMetadata(metadata=(empty_nixl, meta))
    multi_ok.loads = {}
    TTModelRunner.kv_connector_no_forward(
        SimpleNamespace(
            kv_connector_metadata=multi_ok,
            has_sync_kv_loads=False,
            finished_req_ids=set(),
        ),
        vllm_config,
        model=model,
    )
    assert loaded == [[3, 7, 9, 11], [3, 7, 9, 11]]

    # MultiKVConnectorMetadata with no loads triggers no notification.
    multi_empty = MultiKVConnectorMetadata(metadata=(empty_nixl,))
    multi_empty.loads = {}
    TTModelRunner.kv_connector_no_forward(
        SimpleNamespace(
            kv_connector_metadata=multi_empty,
            has_sync_kv_loads=False,
            finished_req_ids=set(),
        ),
        vllm_config,
        model=model,
    )
    assert loaded == [[3, 7, 9, 11], [3, 7, 9, 11]]

    # Custom metadata with a non-NIXL reqs_to_recv attribute triggers None
    # rather than being misread as NIXL metadata.
    class CustomNestedMetadata(KVConnectorMetadata):
        def __init__(self):
            self.reqs_to_recv = {"engine-0": {"req-1": [1]}}
            self.loads = {}

    TTModelRunner.kv_connector_no_forward(
        SimpleNamespace(
            kv_connector_metadata=CustomNestedMetadata(),
            has_sync_kv_loads=False,
            finished_req_ids=set(),
        ),
        vllm_config,
        model=model,
    )
    assert loaded == [[3, 7, 9, 11], [3, 7, 9, 11], None]

    # Other unrecognized custom metadata also triggers None.
    custom_out = SimpleNamespace(
        kv_connector_metadata=FakeKVMetadata({"req-custom": [5]}),
        has_sync_kv_loads=False,
        finished_req_ids=set(),
    )
    TTModelRunner.kv_connector_no_forward(custom_out, vllm_config, model=model)
    assert loaded == [[3, 7, 9, 11], [3, 7, 9, 11], None, None]


def _changed_attributes(worker, register) -> set[str]:
    """Names of ``worker``'s attributes that ``register()`` sets or resizes."""

    def snapshot():
        return {
            name: (id(value), len(value) if hasattr(value, "__len__") else None)
            for name, value in vars(worker).items()
        }

    before = snapshot()
    register()
    after = snapshot()
    return {name for name in after if before.get(name) != after[name]}


def _scheduler_with_running_decode():
    """A two-slot scheduler with a connector, whose request ``A`` is decoding."""
    scheduler = _real_scheduler(
        output_width=1,
        max_num_seqs=2,
        kv_transfer_config=KVTransferConfig(
            kv_connector="FakeKVConnector",
            kv_connector_module_path=__name__,
            kv_role="kv_both",
        ),
    )
    scheduler.add_request(_request(8, request_id="A"))
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, _block_runner_output(prefill, [7]))
    return scheduler


def _run_step(scheduler, runner) -> SchedulerOutput:
    """One engine step: schedule, run the forward, sample, report back."""
    step = scheduler.schedule()
    output = TTModelRunner.execute_model(runner, step)
    if output is None:
        output = TTModelRunner.sample_tokens(runner, None)
    scheduler.update_from_output(step, output)
    return step


@pytest.mark.parametrize("another_request_is_decoding", [False, True])
def test_a_request_loads_remote_kv_then_holds_its_blocks_until_sent(
    worker_connector, another_request_is_decoding
):
    """One request through the whole connector lifecycle, scheduler to runner."""
    scheduler = _scheduler_with_running_decode()
    runner = _runner(scheduler.vllm_config, [], async_decode=False)
    # C is aborted before the step, so the step must tell both halves about it.
    scheduler.add_request(_request(8, request_id="C"))
    aborted = {"C"} if another_request_is_decoding else {"A", "C"}
    scheduler.finish_requests(aborted, RequestStatus.FINISHED_ABORTED)
    scheduler.connector.external_tokens["B"] = BLOCK_SIZE
    scheduler.connector.delay_free = True
    request = _request(1, request_id="B", prompt_length=BLOCK_SIZE + 40)
    scheduler.add_request(request)

    # B is parked on its load. The instruction reaches the worker half, either
    # with A's decode or on a step that schedules no tokens at all.
    step = _run_step(scheduler, runner)
    scheduled = {"A"} if another_request_is_decoding else set()
    assert set(step.num_scheduled_tokens) == scheduled
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (b_block_ids,) = scheduler.kv_cache_manager.get_block_ids("B")
    assert worker_connector.loads_started == {"B": b_block_ids}
    assert scheduler.connector.finished_requests == aborted
    assert worker_connector.finished_requests == aborted

    # The worker half reports the load; the scheduler hears it on that step's
    # output and prefills the rest of B's prompt on the next one.
    worker_connector.finished_recving = {"B"}
    _run_step(scheduler, runner)
    step = _run_step(scheduler, runner)
    assert step.num_scheduled_tokens["B"] == 40

    # B's one token finished it, but the connector asked to send its KV first.
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    block_pool = scheduler.kv_cache_manager.block_pool
    free_blocks_while_held = block_pool.get_num_free_blocks()
    assert "B" in scheduler.requests
    worker_connector.finished_sending = {"B"}
    _run_step(scheduler, runner)
    assert "B" not in scheduler.requests
    assert block_pool.get_num_free_blocks() == free_blocks_while_held + 2


class NotifyingFakeKVConnector(FakeKVConnector):
    """Like NixlConnector: a finished request leaves a notice for the next build."""

    def request_finished_all_groups(self, request, block_ids):
        self.pending_loads[request.request_id] = []
        return False, None


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_a_notice_recorded_between_steps_reaches_the_returned_step(async_scheduling):
    """Work the connector recorded before ``schedule`` reaches the step it returns,
    also when an async release pass runs first and is then dropped."""
    scheduler = _real_scheduler(
        output_width=1,
        max_num_seqs=1,
        async_scheduling=async_scheduling,
        kv_transfer_config=KVTransferConfig(
            kv_connector="NotifyingFakeKVConnector",
            kv_connector_module_path=__name__,
            kv_role="kv_both",
        ),
    )
    scheduler.add_request(_request(8, request_id="A"))
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, _block_runner_output(prefill, [7]))
    decode = scheduler.schedule()  # Under async scheduling this step stays held.
    if not async_scheduling:
        scheduler.update_from_output(decode, _block_runner_output(decode, [7]))
    # B cannot be admitted (max_num_seqs=1); C is aborted before admission.
    scheduler.add_request(_request(8, request_id="B"))
    scheduler.add_request(_request(8, request_id="C"))
    scheduler.finish_requests({"C"}, RequestStatus.FINISHED_ABORTED)

    step = scheduler.schedule()

    assert set(step.num_scheduled_tokens) == {"A"}
    assert step.kv_connector_metadata.loads == {"C": []}


PUSH_REGIONS = 2 * BANKS  # K and V, on the 8 banks of one chip


def _push_descs(blocks: list[int]) -> list[int]:
    """Descriptor indices of ``blocks`` in a one-chip ``_dram_layout``: each
    region lists ``NUM_BLOCKS`` blocks, region after region."""
    return [
        region * NUM_BLOCKS + block
        for region in range(PUSH_REGIONS)
        for block in blocks
    ]


def _wait_for(condition, seconds: float = 5.0) -> None:
    """Wait for something the worker's writer thread does."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the writer thread did not get there in time")
        time.sleep(0.001)


@pytest.fixture
def push_pair(fake_nixl, cluster):
    """A prefill and a decode ``NixlPushConnector`` worker, on devices 0 and 1.

    A handshake between the two skips the socket: each worker takes the
    other's handshake metadata straight from it.
    """
    pair = {}

    def build(install=lambda: None):
        install()
        prefill = _nixl_connector("kv_producer", name="NixlPushConnector")
        decode = _nixl_connector("kv_consumer", name="NixlPushConnector")
        prefill.register_kv_caches(_dram_layout([0]))
        decode.register_kv_caches(_dram_layout([1]))
        pair.update({prefill.engine_id: prefill, decode.engine_id: decode})
        for connector in (prefill, decode):
            worker = connector.connector_worker
            worker._nixl_handshake = partial(_handshake_without_socket, worker, pair)
        return prefill, decode

    yield build
    for connector in pair.values():
        connector.shutdown()


def _handshake_without_socket(
    worker,
    pair,
    host,
    port,
    tp_size,
    engine_id,
    dcp_size=1,
    pp_size=1,
    notif_agents_only=False,
):
    """What ``_nixl_handshake`` returns, with the other worker's metadata."""
    metadata = _handshake_metadata(pair[engine_id])
    if notif_agents_only:
        name = worker._add_notif_only_remote_agent(metadata, tp_size)
    else:
        name = worker.add_remote_agent(metadata, 0, tp_size)
    return {(0, 0): name}, 0.0


def _registration(prefill, decode, request_id: str, blocks: list[int]) -> dict:
    """What the decode scheduler stores for ``request_id``: fill these blocks."""
    return {
        "request_id": request_id,
        "decode_engine_id": decode.engine_id,
        "decode_host": "localhost",
        "decode_port": 0,
        "decode_tp_size": 1,
        "local_block_ids": (blocks,),
        "remote_engine_id": prefill.engine_id,
        "remote_host": "localhost",
        "remote_port": 0,
        "remote_tp_size": 1,
        "remote_pp_size": 1,
    }


def test_a_push_writes_the_finished_request_into_the_registered_blocks(push_pair):
    """vLLM's push connector on TT, start to end: the decode worker sends its
    registration, the prefill worker writes its blocks of the request into
    the registered ones, and the write tells the decode worker it is done."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    prefill, decode = push_pair()
    registered = NixlConnectorMetadata()
    registered.push_registrations = {
        "cmpl-A-0-0000000d": _registration(prefill, decode, "cmpl-A-0-0000000d", [2, 0])
    }
    finished = NixlConnectorMetadata()
    finished.push_finished_blocks = {"cmpl-A-0-0000000a": ([1, 3],)}

    decode.connector_worker.start_load_kv(registered)
    prefill.connector_worker.start_load_kv(finished)

    agent = prefill.connector_worker.nixl_wrapper
    _wait_for(lambda: agent.transfers)
    assert agent.transfers == [
        FakeTransfer(
            "WRITE",
            to=decode.connector_worker.nixl_wrapper.name,
            local=_push_descs([1, 3]),
            remote=_push_descs([2, 0]),
            notif=b"cmpl-A-0-0000000d:1",
        )
    ]


def _chunked_push_scheduler():
    """The scheduler side of a prefill server's push connector, as the plugin
    builds it for a ``NixlPushConnector`` launch."""
    _install_tt_nixl_chunked_push_patch()
    connector = _nixl_connector(
        name="NixlPushConnector", role=KVConnectorRole.SCHEDULER
    )
    return connector.connector_scheduler


def _prefill_request(request_id: str, blocks: int, remote_decode: bool = True):
    """What the push scheduler reads of a request whose prompt takes ``blocks``
    blocks, the last one not full."""
    return SimpleNamespace(
        request_id=request_id,
        kv_transfer_params={"do_remote_decode": remote_decode},
        num_prompt_tokens=blocks * BLOCK_SIZE - 3,
        num_computed_tokens=0,
    )


def _prefill_step(scheduler, request, blocks: list[int], *, first_step: bool):
    """One engine step that fills ``blocks`` for ``request``; returns the
    connector metadata of the step.

    As in vLLM's scheduler output, a request's first step (also its first
    after a preemption) carries its block list as a new request's, and a
    later step as a cached request's new blocks.
    """
    tokens = min(
        len(blocks) * BLOCK_SIZE,
        request.num_prompt_tokens - request.num_computed_tokens,
    )
    new, cached = [], SimpleNamespace(req_ids=[], new_block_ids=[])
    if first_step:
        scheduler.update_state_after_alloc(request, None, 0)
        new = [SimpleNamespace(req_id=request.request_id, block_ids=(blocks,))]
    else:
        cached.req_ids, cached.new_block_ids = [request.request_id], [(blocks,)]
    meta = scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=new,
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={request.request_id: tokens},
        )
    )
    request.num_computed_tokens += tokens
    return meta


class TestChunkedPushScheduler:
    """The prefill scheduler lists the blocks each step fills."""

    def test_each_step_lists_its_blocks_and_where_they_are_in_the_prompt(self):
        from vllm_tt_plugin.kv.push import PushChunk

        scheduler = _chunked_push_scheduler()
        request = _prefill_request("A", blocks=5)

        first = _prefill_step(scheduler, request, [7, 2], first_step=True)
        second = _prefill_step(scheduler, request, [9, 4], first_step=False)
        last = _prefill_step(scheduler, request, [1], first_step=False)

        assert first.push_chunks == {"A": PushChunk(0, [7, 2], total=5)}
        assert second.push_chunks == {"A": PushChunk(2, [9, 4], total=5)}
        assert last.push_chunks == {"A": PushChunk(4, [1], total=5)}
        # With its last chunk listed, the scheduler keeps nothing of the request.
        assert scheduler._reqs_need_save == {}
        assert scheduler._blocks_listed == {}

    def test_a_preempted_request_is_listed_from_its_start_again(self):
        from vllm_tt_plugin.kv.push import PushChunk

        scheduler = _chunked_push_scheduler()
        request = _prefill_request("A", blocks=5)
        _prefill_step(scheduler, request, [7, 2], first_step=True)

        # Preempted: its blocks are freed and it prefills again, into others.
        request.num_computed_tokens = 0
        again = _prefill_step(scheduler, request, [3, 8], first_step=True)

        assert again.push_chunks == {"A": PushChunk(0, [3, 8], total=5)}

    def test_a_request_that_is_decoded_here_lists_nothing(self):
        scheduler = _chunked_push_scheduler()
        request = _prefill_request("A", blocks=5, remote_decode=False)

        step = _prefill_step(scheduler, request, [7, 2], first_step=True)

        assert step.push_chunks == {}

    def test_a_launch_with_an_obstacle_lists_nothing(self, monkeypatch):
        from vllm_tt_plugin.kv import push as kv_push

        monkeypatch.setattr(
            kv_push, "chunked_push_obstacle", lambda *_: "chunks split blocks"
        )
        scheduler = _chunked_push_scheduler()
        request = _prefill_request("A", blocks=5)

        step = _prefill_step(scheduler, request, [7, 2], first_step=True)

        # Upstream's behavior: nothing is sent before the prefill ends.
        assert scheduler.push_chunks_obstacle == "chunks split blocks"
        assert step.push_chunks == {}
        assert scheduler._reqs_need_save == {}


PREFILL_REQUEST = "cmpl-A-0-0000000a"  # the same request on the prefill server
DECODE_REQUEST = "cmpl-A-0-0000000d"  # and on the decode server
PROMPT_BLOCKS = [3, 1, 2, 0]  # the prefill server's blocks of a 4-block prompt
DONE = DECODE_REQUEST.encode() + b":1"  # what tells the decode server it has the KV


@pytest.fixture
def chunked_pair(push_pair):
    """A push pair built with the plugin's chunked push classes; the prefill
    worker is connected to the decode worker."""
    prefill, decode = push_pair(_install_tt_nixl_chunked_push_patch)
    worker = prefill.connector_worker
    worker._ensure_handshake(decode.engine_id, "localhost", 0, 1)
    _wait_for(lambda: decode.engine_id in worker._remote_agents)
    return prefill, decode


def _register(prefill, decode, blocks: list[int]) -> dict:
    """The decode server's registration, as it waits in the prefill worker."""
    registration = _registration(prefill, decode, DECODE_REQUEST, blocks)
    prefill.connector_worker._pending_d_registrations[DECODE_REQUEST] = registration
    return registration


def _chunk(prefill, first: int, blocks: list[int]) -> None:
    """The writer thread's call for the chunk a step hands over."""
    from vllm_tt_plugin.kv.push import PushChunk

    chunk = PushChunk(first, blocks, total=len(PROMPT_BLOCKS))
    prefill.connector_worker._do_start_push_kv(
        PREFILL_REQUEST, (blocks,), {"chunk": chunk}
    )


def _finish(prefill, registration: dict) -> None:
    """The writer thread's call when the prefill has ended: upstream's final write."""
    prefill.connector_worker._do_start_push_kv(
        PREFILL_REQUEST, (PROMPT_BLOCKS,), registration
    )


def _written(prefill) -> list[tuple[list[int], list[int], bytes]]:
    """Per write the prefill worker started: its blocks, the decode worker's
    blocks they go into, and the notification."""
    writes = []
    for transfer in prefill.connector_worker.nixl_wrapper.transfers:
        local = transfer.local[: len(transfer.local) // PUSH_REGIONS]
        remote = transfer.remote[: len(transfer.remote) // PUSH_REGIONS]
        # Every region of the block, on both sides.
        assert transfer.operation == "WRITE"
        assert transfer.local == _push_descs(local)
        assert transfer.remote == _push_descs(remote)
        writes.append((local, remote, transfer.notif))
    return writes


class TestChunkedPushWorker:
    """The prefill worker writes a step's blocks when the step has run."""

    def test_a_chunk_goes_into_the_registered_blocks_at_the_same_place(
        self, chunked_pair
    ):
        prefill, decode = chunked_pair
        _register(prefill, decode, [0, 2, 1, 3])

        _chunk(prefill, 0, [3, 1])
        _chunk(prefill, 2, [2])

        # No notification: the decode server must wait for the rest.
        assert _written(prefill) == [([3, 1], [0, 2], b""), ([2], [1], b"")]
        # Upstream's final write finds the registration where it left it.
        assert DECODE_REQUEST in prefill.connector_worker._pending_d_registrations

    def test_a_step_hands_its_chunks_to_the_writer_thread(self, chunked_pair):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            NixlConnectorMetadata,
        )

        from vllm_tt_plugin.kv.push import PushChunk

        prefill, decode = chunked_pair
        _register(prefill, decode, [0, 2, 1, 3])
        metadata = NixlConnectorMetadata()
        metadata.push_chunks = {PREFILL_REQUEST: PushChunk(0, [3, 1], total=4)}

        prefill.connector_worker.start_load_kv(metadata)

        _wait_for(lambda: prefill.connector_worker.nixl_wrapper.transfers)
        assert _written(prefill) == [([3, 1], [0, 2], b"")]

    def test_blocks_wait_for_a_late_registration(self, chunked_pair):
        prefill, decode = chunked_pair

        _chunk(prefill, 0, [3, 1])
        assert _written(prefill) == []

        _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 2, [2])
        assert _written(prefill) == [([3, 1, 2], [0, 2, 1], b"")]

    def test_a_registration_still_in_nixl_meets_the_first_chunk(self, chunked_pair):
        """The writer thread reads NIXL notifications after the chunks it was
        woken for. A registration that reached the prefill server while the
        first chunk was computed still gets that chunk written."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            NixlConnectorMetadata,
        )

        prefill, decode = chunked_pair
        registered = NixlConnectorMetadata()
        registered.push_registrations = {
            DECODE_REQUEST: _registration(prefill, decode, DECODE_REQUEST, [0, 2, 1, 3])
        }
        decode.connector_worker.start_load_kv(registered)
        _wait_for(lambda: prefill.connector_worker.nixl_wrapper._notifs)

        _chunk(prefill, 0, [3, 1])

        assert _written(prefill) == [([3, 1], [0, 2], b"")]

    def test_blocks_wait_while_the_decode_server_is_being_connected(self, push_pair):
        prefill, decode = push_pair(_install_tt_nixl_chunked_push_patch)
        worker = prefill.connector_worker
        _register(prefill, decode, [0, 2, 1, 3])

        # This call starts the handshake, in the background.
        _chunk(prefill, 0, [3, 1])
        assert _written(prefill) == []

        _wait_for(lambda: decode.engine_id in worker._remote_agents)
        _chunk(prefill, 2, [2])
        assert _written(prefill) == [([3, 1, 2], [0, 2, 1], b"")]

    @pytest.mark.parametrize(
        ("registered", "writes"),
        [
            # Decode holds prompt block 0: only block 1 of the first chunk goes.
            ([2, 1, 3], [([1], [2], b""), ([2], [1], b"")]),
            # Decode holds prompt blocks 0 and 1: the first chunk is skipped.
            ([1, 3], [([2], [1], b"")]),
        ],
        ids=["one block held", "a whole chunk held"],
    )
    def test_blocks_the_decode_server_holds_are_skipped(
        self, chunked_pair, registered, writes
    ):
        """On a prefix cache hit the decode server registers only the blocks
        it lacks, the end of the prompt."""
        prefill, decode = chunked_pair
        _register(prefill, decode, registered)

        _chunk(prefill, 0, [3, 1])
        _chunk(prefill, 2, [2])

        assert _written(prefill) == writes

    def test_a_preempted_request_is_sent_from_its_start_again(self, chunked_pair):
        prefill, decode = chunked_pair
        agent = prefill.connector_worker.nixl_wrapper
        agent.polls_until_done = 3
        _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        (stale_write,) = agent.transfers

        # The stale pre-preemption write must finish before the recomputed
        # blocks reuse the same remote decode blocks.
        ended_before = []
        make_prepped_xfer = agent.make_prepped_xfer

        def record_then_make(*args, **kwargs):
            ended_before.append(stale_write.done)
            return make_prepped_xfer(*args, **kwargs)

        agent.make_prepped_xfer = record_then_make

        # The request lost blocks 3 and 1 and computes the prompt again.
        _chunk(prefill, 0, [2, 0])

        assert ended_before == [True]
        assert _written(prefill)[-1] == ([2, 0], [0, 2], b"")

    def test_the_final_write_starts_when_the_chunk_writes_have_ended(
        self, chunked_pair
    ):
        """The final write tells the decode server its KV is complete, so no
        chunk write may still be running."""
        prefill, decode = chunked_pair
        agent = prefill.connector_worker.nixl_wrapper
        agent.polls_until_done = 3
        registration = _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        (chunk_write,) = agent.transfers
        ended_before = []
        make_prepped_xfer = agent.make_prepped_xfer

        def record_then_make(*args, **kwargs):
            ended_before.append(chunk_write.done)
            return make_prepped_xfer(*args, **kwargs)

        agent.make_prepped_xfer = record_then_make

        _finish(prefill, registration)

        assert ended_before == [True]
        assert _written(prefill)[-1][2] == DONE
        assert prefill.connector_worker._pushes == {}


class TestChunkedPushFinalWrite:
    """Upstream's final write sends what the chunk writes did not."""

    def test_the_final_write_sends_only_the_unsent_blocks(self, chunked_pair):
        prefill, decode = chunked_pair
        registration = _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])

        _finish(prefill, registration)

        assert _written(prefill) == [([3, 1], [0, 2], b""), ([2, 0], [1, 3], DONE)]

    def test_the_final_write_sends_the_last_block_when_none_is_unsent(
        self, chunked_pair
    ):
        # Upstream sends no notification for an empty write, and the decode
        # server would wait for its KV until the request expires.
        prefill, decode = chunked_pair
        registration = _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        _chunk(prefill, 2, [2, 0])

        _finish(prefill, registration)

        assert _written(prefill)[-1] == ([0], [3], DONE)

    def test_the_final_write_sends_every_block_after_a_failed_chunk_write(
        self, chunked_pair
    ):
        prefill, decode = chunked_pair
        registration = _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        prefill.connector_worker.nixl_wrapper.fail_transfers = True

        _finish(prefill, registration)

        assert _written(prefill)[-1] == (PROMPT_BLOCKS, [0, 2, 1, 3], DONE)

    def test_timed_out_chunk_write_retains_handle_and_skips_overlapping_fallback(
        self, chunked_pair, monkeypatch
    ):
        from vllm_tt_plugin.kv import push as kv_push

        prefill, decode = chunked_pair
        worker = prefill.connector_worker
        agent = worker.nixl_wrapper
        agent.polls_until_done = 10_000
        monkeypatch.setattr(kv_push, "_CHUNK_WRITE_TIMEOUT_S", 0.01)

        registration = _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        assert len(agent.transfers) == 1

        _finish(prefill, registration)
        _wait_for(lambda: PREFILL_REQUEST in worker._send_failures)

        # No overlapping fallback write was started, and the live handle was
        # transferred to _sending_transfers so it will be released rather than
        # leaked.
        assert len(agent.transfers) == 1
        assert len(worker._sending_transfers[PREFILL_REQUEST]) == 1
        assert PREFILL_REQUEST in worker._send_failures

    def test_the_final_write_sends_every_block_when_no_chunk_was_written(
        self, chunked_pair
    ):
        prefill, decode = chunked_pair
        # The registration arrives when the prefill has ended.
        _chunk(prefill, 0, [3, 1])
        _chunk(prefill, 2, [2, 0])

        _finish(prefill, _registration(prefill, decode, DECODE_REQUEST, [0, 2, 1, 3]))

        assert _written(prefill) == [(PROMPT_BLOCKS, [0, 2, 1, 3], DONE)]

    def test_the_final_write_skips_blocks_the_decode_server_holds(self, chunked_pair):
        prefill, decode = chunked_pair
        # The decode server holds prompt block 0 and registered the other three.
        registration = _register(prefill, decode, [2, 1, 3])
        _chunk(prefill, 0, [3, 1])

        _finish(prefill, registration)

        assert _written(prefill) == [([1], [2], b""), ([2, 0], [1, 3], DONE)]

    def test_sub_block_chunks_overlap_and_avoid_resending_final_frame(
        self, chunked_pair
    ):
        """A sub-block chunked prefill (block_size=8192, alignment=4096) pushes
        frames 0..2 as they complete and sends frame 3 once with DONE."""
        from tests.unit.kv.test_push import _make_request, _make_scheduler, _step

        prefill, decode = chunked_pair
        registration = _register(prefill, decode, [0, 2, 1, 3])
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        # Exact 4-frame prompt (32,768 tokens) across 8 steps of 4,096 tokens.
        request = _make_request(PREFILL_REQUEST, prompt_tokens=4 * 8192)
        worker = prefill.connector_worker
        steps = [
            (4096, [PROMPT_BLOCKS[0]], True),
            (4096, None, False),
            (4096, [PROMPT_BLOCKS[1]], False),
            (4096, None, False),
            (4096, [PROMPT_BLOCKS[2]], False),
            (4096, None, False),
            (4096, [PROMPT_BLOCKS[3]], False),
            (4096, None, False),
        ]
        for tokens, blocks, first in steps:
            meta = _step(scheduler, request, tokens, blocks, first_step=first)
            if meta.push_chunks:
                before = len(worker.nixl_wrapper.transfers)
                worker.start_load_kv(meta)
                _wait_for(lambda b=before: len(worker.nixl_wrapper.transfers) > b)

        _finish(prefill, registration)

        assert _written(prefill) == [
            ([3], [0], b""),
            ([1], [2], b""),
            ([2], [1], b""),
            ([0], [3], DONE),
        ]

    def test_sub_block_chunks_with_late_registration_and_decode_prefix_hit(
        self, chunked_pair
    ):
        """When D holds block 0 and registers after frame 1 finishes, frame 1
        and frame 2 push together on frame 2's completion and frame 3 carries DONE."""
        from tests.unit.kv.test_push import _make_request, _make_scheduler, _step

        prefill, decode = chunked_pair
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        request = _make_request(PREFILL_REQUEST, prompt_tokens=30_000)
        worker = prefill.connector_worker

        # Frames 0 and 1 complete before D registers.
        for tokens, blocks, first in [
            (4096, [PROMPT_BLOCKS[0]], True),
            (4096, None, False),
            (4096, [PROMPT_BLOCKS[1]], False),
            (4096, None, False),
        ]:
            worker.start_load_kv(
                _step(scheduler, request, tokens, blocks, first_step=first)
            )
        _wait_for(
            lambda: PREFILL_REQUEST in worker._pushes
            and len(worker._pushes[PREFILL_REQUEST].blocks) == 2
        )

        # D holds frame 0 in its prefix cache and registers frames 1, 2, 3.
        registration = _register(prefill, decode, [2, 1, 3])
        worker.start_load_kv(
            _step(scheduler, request, 4096, [PROMPT_BLOCKS[2]], first_step=False)
        )
        worker.start_load_kv(_step(scheduler, request, 4096, None, first_step=False))
        _wait_for(lambda: len(worker.nixl_wrapper.transfers) == 1)
        # Final partial frame (5,424 tokens) left for _finish.
        worker.start_load_kv(
            _step(scheduler, request, 5424, [PROMPT_BLOCKS[3]], first_step=False)
        )

        _finish(prefill, registration)

        assert _written(prefill) == [
            ([1, 2], [2, 1], b""),
            ([0], [3], DONE),
        ]


class TestChunkedPushCleanup:
    """A prefill that gets no final write leaves nothing in the worker."""

    def test_a_cancelled_prefill_is_forgotten_when_its_chunk_writes_have_ended(
        self, chunked_pair
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            NixlConnectorMetadata,
        )

        prefill, decode = chunked_pair
        worker = prefill.connector_worker
        worker.nixl_wrapper.polls_until_done = 3
        _register(prefill, decode, [0, 2, 1, 3])
        _chunk(prefill, 0, [3, 1])
        (chunk_write,) = worker.nixl_wrapper.transfers
        # The scheduler lists a request aborted before its prefill ended here.
        metadata = NixlConnectorMetadata()
        metadata.reqs_not_processed = {PREFILL_REQUEST}

        worker.start_load_kv(metadata)

        _wait_for(lambda: worker._pushes == {})
        assert chunk_write.done

    def test_a_prefill_no_decode_server_asked_for_is_forgotten_when_it_expires(
        self, chunked_pair
    ):
        prefill, _ = chunked_pair
        worker = prefill.connector_worker
        _chunk(prefill, 0, [3, 1])
        assert PREFILL_REQUEST in worker._pushes
        # The prefill ended, and its blocks were held for a decode server
        # until a moment ago.
        worker._reqs_to_process.add(PREFILL_REQUEST)
        worker._reqs_to_send[PREFILL_REQUEST] = time.perf_counter() - 1

        results = worker.get_transfer_results()

        assert results.finished_sending == {PREFILL_REQUEST}
        _wait_for(lambda: worker._pushes == {})


def test_ids_the_dropped_release_pass_drained_reach_the_connector():
    """The connector hears of a request the dropped async release pass drained.

    A held decode of A is followed by an abort of A and a prompt B too large for
    the free blocks. The release pass drains A's ID, the prefill pass schedules
    nothing, and no decode runs, so ``schedule`` returns the prefill pass with
    the release pass's cleanup added to it.
    """
    scheduler = _real_scheduler(
        output_width=1,
        async_scheduling=True,
        num_blocks=2,
        kv_transfer_config=KVTransferConfig(
            kv_connector="FakeKVConnector",
            kv_connector_module_path=__name__,
            kv_role="kv_both",
        ),
    )
    scheduler.add_request(_request(8, request_id="A"))
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, _block_runner_output(prefill, [7]))
    scheduler.schedule()  # The decode of A stays held.
    scheduler.finish_requests({"A"}, RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(_request(8, request_id="B", prompt_length=2 * BLOCK_SIZE))

    step = scheduler.schedule()

    assert step.total_num_scheduled_tokens == 0
    assert step.finished_req_ids == {"A"}
    assert scheduler.connector.finished_requests == {"A"}


class TestDecodeOnlyKvConsumerPreemptionGuard:
    """Temporary Option A preemption/admission guards for decode-only kv_consumer."""

    @staticmethod
    def _decode_only_scheduler(
        *,
        max_num_seqs: int,
        max_model_len: int,
        num_blocks: int,
        decode_only: bool,
        kv_role: str = "kv_consumer",
        kv_load_failure_policy: str = "fail",
    ):
        from vllm.config import (
            CacheConfig,
            DeviceConfig,
            ModelConfig,
            ParallelConfig,
            SchedulerConfig,
            VllmConfig,
        )
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
        )
        from vllm.v1.kv_cache_layout import KVCacheLayout
        from vllm.v1.structured_output import StructuredOutputManager

        from tests.test_block_scheduler import (
            LOCAL_MODEL_CONFIG,
            ResumingStubModel,
            _stub_model_resolution,
        )
        from vllm_tt_plugin.config import store_tt_output_tokens_per_step
        from vllm_tt_plugin.scheduler import TTScheduler

        class RoleAwareResumingStubModel(ResumingStubModel):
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
                return None

        model_config = ModelConfig(
            model=str(LOCAL_MODEL_CONFIG),
            dtype="float16",
            seed=42,
            skip_tokenizer_init=True,
        )
        model_config.max_model_len = max_model_len
        scheduler_config = SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_model_len,
            max_model_len=max_model_len,
            enable_chunked_prefill=False,
            async_scheduling=False,
            is_encoder_decoder=model_config.is_encoder_decoder,
        )
        cache_config = CacheConfig(
            block_size=BLOCK_SIZE,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        )
        kv_cfg = KVTransferConfig(
            kv_connector="FakeKVConnector",
            kv_connector_module_path=__name__,
            kv_role=kv_role,
            kv_load_failure_policy=kv_load_failure_policy,
        )
        stub = RoleAwareResumingStubModel if decode_only else ResumingStubModel
        with _stub_model_resolution(stub):
            vllm_config = VllmConfig(
                scheduler_config=scheduler_config,
                model_config=model_config,
                cache_config=cache_config,
                parallel_config=ParallelConfig(),
                device_config=DeviceConfig(device="cpu"),
                kv_transfer_config=kv_cfg,
            )
        vllm_config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
        store_tt_output_tokens_per_step(vllm_config, 1)
        cache_config.num_gpu_blocks = num_blocks
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["layer"],
                    FullAttentionSpec(
                        block_size=BLOCK_SIZE,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
        return TTScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=BLOCK_SIZE,
            log_stats=False,
        )

    def test_refuses_undersized_kv_pool_only_for_role_aware_kv_consumer(self):
        # max_num_seqs=2, max_model_len=2*BLOCK_SIZE -> needs 4 usable blocks (5 total).
        with pytest.raises(ValueError, match="decode-only kv_consumer"):
            self._decode_only_scheduler(
                max_num_seqs=2,
                max_model_len=2 * BLOCK_SIZE,
                num_blocks=4,
                decode_only=True,
            )
        # Legacy model without kv_role on initialize_vllm_model is unaffected.
        legacy = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=4,
            decode_only=False,
        )
        assert legacy._cap_kv_holding_to_max_seqs is False

    def test_caps_kv_holders_to_max_num_seqs_and_prevents_preemption_under_pressure(
        self,
    ):
        """With 5 concurrent async-KV requests and room for 2 full sequences
        (4 usable blocks = 2 seqs x 2 blocks), only 2 requests allocate blocks
        at once, both grow across the block boundary with 0 preemptions, and
        request 3 starts loading as soon as request 0 finishes."""
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        def _runner_out(
            step,
            tokens_by_req: dict[str, int] | None = None,
            finished_recving: set[str] | None = None,
        ) -> ModelRunnerOutput:
            req_ids = list(step.num_scheduled_tokens)
            return ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=(
                    [[tokens_by_req[rid]] for rid in req_ids] if tokens_by_req else []
                ),
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                kv_connector_output=(
                    KVConnectorOutput(finished_recving=finished_recving)
                    if finished_recving is not None
                    else None
                ),
            )

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=5,
            decode_only=True,
        )
        assert scheduler._cap_kv_holding_to_max_seqs is True

        req_ids = [f"R{i}" for i in range(5)]
        for rid in req_ids:
            scheduler.connector.external_tokens[rid] = BLOCK_SIZE
            req = _request(max_tokens=4, request_id=rid, prompt_length=BLOCK_SIZE)
            req.kv_transfer_params = {"do_remote_prefill": True}
            scheduler.add_request(req)

        # Step 1: only R0 and R1 may start async KV loads (2 of 4 usable blocks).
        step1 = scheduler.schedule()
        assert set(step1.kv_connector_metadata.loads) == {"R0", "R1"}
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 2

        # Complete R0 and R1 remote loads via connector output.
        scheduler.update_from_output(
            step1, _runner_out(step1, finished_recving={"R0", "R1"})
        )

        # Step 2: R0 and R1 admit into RUNNING (1-token tail); R2..R4 stay parked.
        step2 = scheduler.schedule()
        assert step2.kv_connector_metadata.loads == {}
        assert {r.request_id for r in scheduler.running} == {"R0", "R1"}
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 2
        scheduler.update_from_output(step2, _runner_out(step2, {"R0": 10, "R1": 11}))

        # Step 3: decode crosses BLOCK_SIZE -> both R0 and R1 allocate block #2
        # (using all 4/4 usable blocks) with ZERO preemptions.
        step3 = scheduler.schedule()
        assert {r.request_id for r in scheduler.running} == {"R0", "R1"}
        assert all(r.num_preemptions == 0 for r in scheduler.running)
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
        assert step3.kv_connector_metadata.loads == {}
        scheduler.update_from_output(step3, _runner_out(step3, {"R0": 12, "R1": 13}))

        # Finish R0 -> frees its 2 blocks and lets R2 start its async KV load.
        scheduler.finish_requests({"R0"}, RequestStatus.FINISHED_ABORTED)
        step4 = scheduler.schedule()
        assert set(step4.kv_connector_metadata.loads) == {"R2"}
        assert "R3" not in step4.kv_connector_metadata.loads

    def test_validate_request_rejects_unrouted_multi_token_prompt_on_decode_only_d(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=5,
            decode_only=True,
        )
        assert scheduler._cap_kv_holding_to_max_seqs is True
        # stub_model_resolution resets TTPlatform._tt_vllm_config on exit so
        # configs do not leak between tests; install this engine's handle here.
        monkeypatch.setattr(TTPlatform, "_tt_vllm_config", scheduler.vllm_config)

        # Bare multi-token prompt without kv_transfer_params is rejected.
        with pytest.raises(VLLMValidationError, match="decode-only kv_consumer"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]}, SamplingParams()
            )

        # Non-empty kv_transfer_params with do_remote_prefill=False is rejected.
        with pytest.raises(VLLMValidationError, match="do_remote_prefill=True"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]},
                SamplingParams(
                    extra_args={"kv_transfer_params": {"do_remote_prefill": False}}
                ),
            )

        # Missing peer coordinates (remote_host/remote_port/remote_engine_id) rejected.
        with pytest.raises(VLLMValidationError, match="peer coordinates"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]},
                SamplingParams(
                    extra_args={"kv_transfer_params": {"do_remote_prefill": True}}
                ),
            )

        # skip_reading_prefix_cache=True is rejected (would discard remote match).
        valid_params = {
            "do_remote_prefill": True,
            "remote_host": "10.0.0.1",
            "remote_port": 5600,
            "remote_engine_id": "p-0",
        }
        with pytest.raises(VLLMValidationError, match="skip_reading_prefix_cache"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]},
                SamplingParams(
                    skip_reading_prefix_cache=True,
                    extra_args={"kv_transfer_params": valid_params},
                ),
            )

        # Complete routed multi-token prompt is accepted.
        TTPlatform.validate_request(
            {"prompt_token_ids": [1, 2, 3]},
            SamplingParams(extra_args={"kv_transfer_params": valid_params}),
        )

        # Single-token prompt is accepted (1-token tail runs on DecodeModel).
        TTPlatform.validate_request({"prompt_token_ids": [1]}, SamplingParams())

    def test_mixed_local_1token_and_async_kv_loads_do_not_preempt(self):
        """Finding 1: a direct 1-token prompt arriving alongside 2 async KV loads
        (max_num_seqs=2, 8 usable blocks) must wait instead of taking the 8th
        block and getting preempted when A grows to its 4th block."""
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        def _out(step, tokens=None, finished_recving=None):
            req_ids = list(step.num_scheduled_tokens)
            return ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=(
                    [[tokens[rid]] for rid in req_ids] if tokens else []
                ),
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                kv_connector_output=(
                    KVConnectorOutput(finished_recving=finished_recving)
                    if finished_recving is not None
                    else None
                ),
            )

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=4 * BLOCK_SIZE,
            num_blocks=9,
            decode_only=True,
        )
        # A needs 3 blocks (grows to 4), B needs 4 blocks, C is a 1-token local prompt.
        scheduler.connector.external_tokens["A"] = 3 * BLOCK_SIZE
        scheduler.connector.external_tokens["B"] = 3 * BLOCK_SIZE + 1
        req_a = _request(max_tokens=4, request_id="A", prompt_length=3 * BLOCK_SIZE)
        req_a.kv_transfer_params = {"do_remote_prefill": True}
        req_b = _request(max_tokens=4, request_id="B", prompt_length=3 * BLOCK_SIZE + 1)
        req_b.kv_transfer_params = {"do_remote_prefill": True}
        req_c = _request(max_tokens=2, request_id="C", prompt_length=1)
        scheduler.add_request(req_a)
        scheduler.add_request(req_b)
        scheduler.add_request(req_c)

        # Step 1: A (3 blocks) and B (4 blocks) start loads; C MUST WAIT (0 blocks).
        step1 = scheduler.schedule()
        assert set(step1.kv_connector_metadata.loads) == {"A", "B"}
        assert scheduler.running == []
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 1

        # Complete A while B loads; A admits and grows to block #4 with 0 preemptions.
        scheduler.update_from_output(step1, _out(step1, finished_recving={"A"}))
        step2 = scheduler.schedule()
        assert [r.request_id for r in scheduler.running] == ["A"]
        scheduler.update_from_output(step2, _out(step2, tokens={"A": 42}))
        step3 = scheduler.schedule()
        assert [r.request_id for r in scheduler.running] == ["A"]
        assert req_a.num_preemptions == 0 and req_c.num_preemptions == 0
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
        scheduler.update_from_output(step3, _out(step3, tokens={"A": 43}))

        # Finish A -> frees 4 blocks; C admits cleanly alongside B with 0 preemptions.
        scheduler.finish_requests({"A"}, RequestStatus.FINISHED_ABORTED)
        step4 = scheduler.schedule()
        assert [r.request_id for r in scheduler.running] == ["C"]
        assert req_c.num_preemptions == 0
        scheduler.update_from_output(step4, _out(step4, tokens={"C": 55}))

    def test_prefill_only_producer_rejects_direct_generation_and_multi_token_output(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Finding 2: prefill-only kv_producer accepts only routed prefill
        (do_remote_decode=True, max_tokens=1)."""
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=5,
            decode_only=True,
            kv_role="kv_producer",
        )
        monkeypatch.setattr(TTPlatform, "_tt_vllm_config", scheduler.vllm_config)

        # Direct client prompt without do_remote_decode is rejected.
        with pytest.raises(VLLMValidationError, match="prefill-only kv_producer"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]}, SamplingParams(max_tokens=1)
            )
        # Routed prompt with max_tokens > 1 is rejected.
        with pytest.raises(VLLMValidationError, match="max_tokens=1"):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2, 3]},
                SamplingParams(
                    max_tokens=2,
                    extra_args={"kv_transfer_params": {"do_remote_decode": True}},
                ),
            )
        # Valid router prefill request is accepted.
        TTPlatform.validate_request(
            {"prompt_token_ids": [1, 2, 3]},
            SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": {"do_remote_decode": True}},
            ),
        )

    def test_decode_only_refuses_recompute_policy_and_protects_forced_reset(self):
        """Findings 5 & 6: refuse kv_load_failure_policy='recompute', and include
        decode-only kv_consumer in tt_requests_cannot_resume so forced prefix
        cache reset aborts instead of queuing local replay."""
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

        from vllm_tt_plugin.config import tt_requests_cannot_resume

        with pytest.raises(ValueError, match="kv_load_failure_policy"):
            self._decode_only_scheduler(
                max_num_seqs=2,
                max_model_len=2 * BLOCK_SIZE,
                num_blocks=5,
                decode_only=True,
                kv_load_failure_policy="recompute",
            )

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=5,
            decode_only=True,
            kv_load_failure_policy="fail",
        )
        assert tt_requests_cannot_resume(scheduler.vllm_config) is True

        # Admit request A into RUNNING and emit 1 token.
        scheduler.connector.external_tokens["A"] = BLOCK_SIZE
        req_a = _request(max_tokens=4, request_id="A", prompt_length=BLOCK_SIZE)
        req_a.kv_transfer_params = {"do_remote_prefill": True}
        scheduler.add_request(req_a)
        step1 = scheduler.schedule()
        scheduler.update_from_output(
            step1,
            ModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                kv_connector_output=KVConnectorOutput(finished_recving={"A"}),
            ),
        )
        step2 = scheduler.schedule()
        scheduler.update_from_output(
            step2,
            ModelRunnerOutput(
                req_ids=["A"],
                sampled_token_ids=[[77]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        # Direct scheduler forced reset refuses to preempt+replay locally.
        with pytest.raises(RuntimeError, match="Cannot reset prefix cache"):
            scheduler.reset_prefix_cache(reset_running_requests=True)
        assert req_a.num_preemptions == 0
        assert [r.request_id for r in scheduler.running] == ["A"]

        # EngineCore pause_generation(mode="keep", clear_cache=True) is refused,
        # and EngineCoreProc forced reset aborts the live request cleanly instead.
        import vllm.v1.engine.core as engine_core

        aborted_batches: list = []

        class _FakeEngineCoreProc:
            def __init__(self, sched):
                self.scheduler = sched

            def _send_abort_outputs(self, aborted):
                aborted_batches.append(aborted)

        fake_engine = _FakeEngineCoreProc(scheduler)
        with pytest.raises(ValueError, match="pause_generation"):
            engine_core.EngineCore.pause_scheduler(
                fake_engine, mode="keep", clear_cache=True
            )
        assert (
            engine_core.EngineCore.reset_prefix_cache(
                fake_engine, reset_running_requests=True
            )
            is True
        )
        assert len(aborted_batches) == 1
        assert req_a.num_preemptions == 0
        assert scheduler.running == []

    def test_kv_both_is_not_treated_as_decode_only_or_prefill_only(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Finding 7: kv_role='kv_both' builds a combined model and must not
        trigger decode-only or prefill-only restrictions."""
        from vllm.sampling_params import SamplingParams

        from vllm_tt_plugin.config import (
            is_tt_kv_consumer_decode_only,
            is_tt_kv_producer_prefill_only,
        )

        scheduler = self._decode_only_scheduler(
            max_num_seqs=2,
            max_model_len=2 * BLOCK_SIZE,
            num_blocks=4,  # below 2*2+1=5: allowed for kv_both
            decode_only=True,
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
        )
        assert is_tt_kv_consumer_decode_only(scheduler.vllm_config) is False
        assert is_tt_kv_producer_prefill_only(scheduler.vllm_config) is False
        monkeypatch.setattr(TTPlatform, "_tt_vllm_config", scheduler.vllm_config)
        TTPlatform.validate_request({"prompt_token_ids": [1, 2, 3]}, SamplingParams())
