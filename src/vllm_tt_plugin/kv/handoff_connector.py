# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# ruff: noqa: E501
"""TTHandoffConnector: vLLM 0.32 KV connector (role kv_consumer) that imports a Tenstorrent prefill.

Design: docs/pd-handoff.md. Wire format: docs/pd-handoff.md.

A request carries ``kv_transfer_params = {"tt_handoff": <handoff id>, "n_tokens": n, "prefix_tokens": p}``:
TT prefilled tokens [0, n) (n <= N - 1, the N-1 rule) and ships KV for [p, n) plus the GDN state after n tokens.

Scheduler side: ``get_num_new_matched_tokens`` reports n - num_computed as an async external hit, so the request
parks in WAITING_FOR_REMOTE_KVS while the bytes stream in (and TT may still be prefilling). Requests asking for more
than N - 1 tokens are refused (the GPU must compute token N itself so that it samples the first output token, and the
GDN state it continues from is h(N-1)); requests whose GPU-local prefix is shorter than p load nothing and prefill
locally.

Worker side: once the handoff is complete in the source (receiver ring, broker, or a recorded stream), the packed
blocks this rank needs (its KV heads, its tokens) are copied H2D and a Triton kernel (handoff_bfp.py) unpacks bfp8_b K
and bfp4_b V tiles into the fp8 paged cache at vLLM's block size and offsets; the GDN recurrent state (bf16) and the
three live conv rows are written into the request's mamba state slot (handoff_state.py). All of it runs on a side CUDA
stream; the request is reported finished-receiving when its event completes.

MTP draft-layer KV (round 3, wire v1.1): when the handoff carries MTP_KV frames (TT's MTP layer warmed over the prompt,
QWEN36_PD_EXPORT_MTP), the connector unpacks them into the draft layer's KV exactly like a target attention layer, for
the contiguous run of blocks TT sent that ends at the last imported block; positions below that run (or all of them,
with no MTP_KV frames or ``mtp_kv_import: false``) are zeroed as before. Banner ``TT_HANDOFF_MTP_KV engaged``.

Delta export (router ``--export-prefix delta``, extra config ``divergent_hits`` + ``fill_allow``): the router asks TT
to ship only [p, n) when the RTX GPU pool probably holds the prompt's first p tokens, from this session or any other
(a shared family head). A request with ``"attn_hit": true`` in its params takes vLLM 0.32's divergent hybrid hit
(``get_computed_blocks_for_connector``: the full-attention prefix hit, even where vLLM keeps no GDN checkpoint), capped
one block below n; TT's GDN state at n replaces the missing checkpoint. If that hit is below p (the RTX evicted part of
the prefix since the router decided), the connector does not refuse: it asks TT itself (``"fill": {url, model,
target}``, url checked against ``fill_allow``) for a second export of [floor2048(hit), p) with the request's own
token ids, and the load waits for both handoffs (``fill_timeout_s``; a failed load is recomputed by vLLM). Banners
``TT_HANDOFF_DIVERGENT engaged``, ``TT_HANDOFF_DELTA``.

Every TT layout mapping is a field of handoff.HandoffLayout, set from
``kv_connector_extra_config["tt_layout"]``; the defaults are verified for Qwen3.8-27B (docs/pd-handoff.md).

kv_connector_extra_config:
  source: {"kind": "dir", "path": "/srv/pd/..."}            recorded wire streams <path>/<handoff>.pdw
          {"kind": "broker", "name": "pd-handoff"}             transport/broker.py daemon (TP>1 production)
          {"kind": "receiver", "port": 18731, "arena_mb": N}   in-process receiver (TP=1 only)
  tt_layout: {...}                                             handoff.HandoffLayout fields
  load_timeout_s: 600                                          a handoff not complete by then fails the load
  lean_rpc: true                                               collect worker outputs from every TP rank only while a
                                                               load is in flight (vLLM otherwise waits for all ranks'
                                                               outputs on every step once any connector is loaded)
  mtp_kv_import: true                                          import MTP_KV frames into the draft layer (default true;
                                                               false = zero the draft KV of imported positions, r2)
  divergent_hits: false                                        requests with params "attn_hit" take the full-attention
                                                               prefix hit (delta export; see above)
  fill_allow: []                                               TT base URLs a fill export may be sent to (scheme, host
                                                               and port compared exactly; empty = no fills: a short
                                                               hit is refused and prefilled locally)
  report_failures: false                                       on a failed load, tell the broker (op "fail", before the
                                                               release) so a router with --rescue-lost-handoff aborts
                                                               the request and serves it on TT instead of this engine
                                                               re-prefilling it (kv_load_failure_policy recompute
                                                               restarts at num_computed_tokens 0: only the local GPU
                                                               prefix hit survives, the rest is prefilled here).
                                                               Off: a failed import of a claimed handoff ends
                                                               "consumed" in the broker and is not rescued
  fill_timeout_s: 30                                           a fill export not complete by then fails the load
                                                               (sooner: TT error / export refused, via a status file
                                                               in $PD_FILL_STATUS_DIR or $TMPDIR/pd-fill-status);
                                                               run with kv_load_failure_policy "recompute"

Engine env PD_MTP_SWA=W: the MTP draft layer is built as a W-key sliding-window layer (see _install_mtp_swa), so
imported positions older than the last W are outside the drafter's view instead of being zero keys.

Diagnostics (round 2, RTX-only, no TT): a request with ``kv_transfer_params = {"tt_mtp_probe": {"keep_tail": k}}`` is
prefilled locally as usual; at its first decode step the connector zeroes the MTP draft-layer KV of positions
[0, N-1-k), exactly what an N-1 import does to positions it imports (k = 0), or what an import with a k-token MTP tail
leaves zero (k > 0). Acceptance of probe vs plain requests isolates the MTP-KV effect from TT numerics.

Diagnostic (round 3): ``kv_transfer_params`` with ``"tt_mtp_dump": {"dir": D, "tag": T}`` (any request, P/D or plain)
makes every rank write, at the request's first decode step, its draft-layer K/V (dequantised fp8 x scale, float16) of
positions [0, N-1) to ``D/T-rank<r>.npz`` (and of the attention layers listed in ``"attn": [ordinals]``), so an
imported drafter KV can be compared per position and head with the RTX's own prefill of the same prompt.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec  # noqa: E402

from vllm_tt_plugin.kv import handoff_bfp as bfp_unpack
from vllm_tt_plugin.kv import handoff_sources as sources
from vllm_tt_plugin.kv import handoff_state as state_import
from vllm_tt_plugin.kv.handoff import HandoffLayout as TTLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

log = logging.getLogger("vllm.tt_handoff")

# Test hook: the most recent worker instance in this process (in-process engines only).
WORKERS: list[TTHandoffConnector] = []
SCHEDULERS: list = []  # scheduler-side instances (tests read delta_stats from here)
FINISHED_BLOCKS: dict[
    str, tuple[list[int], ...]
] = {}  # req_id -> block ids at finish (tests, in-process only)


# PD_MTP_SWA=W (engine environment): the MTP draft attention layer attends to its last W keys, set up by
# tools/pd-split/rtx/swa/sitecustomize.py before the model is constructed (this module is imported later): its own
# FlashInfer backend subclass, hence its own attention group and metadata builder, planned with window_left = W-1 for
# every pass -- also the draft PREFILL pass, which vLLM's v2 speculator runs on the target runner's metadata (round 2:
# patching only the drafter's builder left that first pass on full attention; a real sliding-window KV spec moved
# the layer to its own KV group and cost 22% of the KV pool).
_SWA = int(os.environ.get("PD_MTP_SWA", "0") or 0)


def _install_lean_rpc(conn: TTHandoffConnector) -> None:
    """lean_rpc: with any KV connector loaded, vLLM's MultiprocExecutor collects execute_model and sample_tokens
    outputs from EVERY TP rank on every step (kv_output_aggregator), instead of only the output rank. This connector
    reports per-rank results only for loads it handed out, so the aggregation is needed only while one is in flight:
    the scheduler-side instance (same process as the executor) says when. Off: vLLM's behaviour."""
    from vllm.v1.executor import multiproc_executor as me

    cls = me.MultiprocExecutor
    if getattr(cls, "_tt_lean", False):
        return
    orig = cls.collective_rpc

    def collective_rpc(self, method, *a, kv_output_aggregator=None, **kw):
        if (
            kv_output_aggregator is not None
            and method in ("execute_model", "sample_tokens")
            and not conn.needs_all_ranks()
        ):
            kv_output_aggregator = None
        return orig(self, method, *a, kv_output_aggregator=kv_output_aggregator, **kw)

    cls.collective_rpc = collective_rpc
    cls._tt_lean = True
    log.warning(
        "TT_HANDOFF_LEAN_RPC engaged: all-rank output collection only while a TT load is in flight"
    )


def _install_divergent(conn: TTHandoffConnector) -> None:
    """divergent_hits: a request carrying tt_handoff params with "attn_hit" takes the full-attention prefix hit
    (vLLM's get_computed_blocks_for_connector, the path nixl uses), capped below its n_tokens; every other request keeps
    vLLM's reconciled hybrid hit. vLLM only offers it engine-wide, to connectors that all declare
    supports_divergent_local_hybrid_hits, and the host tier (OffloadingConnector) does not, so it is per request here."""
    from vllm.v1.core.sched import scheduler as sm

    cls = sm.Scheduler
    if getattr(cls, "_tt_divergent", False):
        return
    orig = cls._get_local_prefix_cache_hit

    def _get_local_prefix_cache_hit(self, request, *args, **kwargs):
        p = request.kv_transfer_params
        if (
            p
            and p.get("tt_handoff")
            and p.get("attn_hit")
            and not p.get("_tt_scheduled")
        ):
            try:
                return conn.divergent_hit(
                    self.kv_cache_manager,
                    request,
                    orig_hit=lambda: orig(self, request, *args, **kwargs),
                    max_cache_hit_length=(
                        args[0] if args else kwargs.get("max_cache_hit_length")
                    ),
                )
            except Exception:  # noqa: BLE001 - never fail scheduling: fall back to vLLM's own lookup
                log.exception(
                    "TT_HANDOFF %s: divergent hit failed; vLLM's reconciled hit",
                    request.request_id,
                )
        return orig(self, request, *args, **kwargs)

    cls._get_local_prefix_cache_hit = _get_local_prefix_cache_hit
    cls._tt_divergent = True
    log.warning(
        "TT_HANDOFF_DIVERGENT engaged: attn_hit requests take the full-attention prefix hit"
    )


def _mamba_manager_cls():
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    return MambaManager


def _url_key(url: str) -> tuple | None:
    """(scheme, host, port) of an http(s) URL with no userinfo, else None (fill_allow compares these exactly)."""
    from urllib.parse import urlsplit

    try:
        u = urlsplit(url)
        if (
            u.scheme not in ("http", "https", "test")
            or u.username
            or u.password
            or not u.hostname
        ):
            return None
        return (
            u.scheme,
            u.hostname.lower(),
            u.port or (443 if u.scheme == "https" else 80),
        )
    except ValueError:
        return None


def _status_dir() -> str:
    import tempfile

    d = os.environ.get("PD_FILL_STATUS_DIR") or os.path.join(
        tempfile.gettempdir(), "pd-fill-status"
    )
    os.makedirs(d, exist_ok=True)
    return d


def _fill_failed(hid: str) -> str | None:
    """The fill thread's verdict, visible to the worker processes (another process than the scheduler's)."""
    try:
        with open(os.path.join(_status_dir(), hid + ".err")) as f:
            return f.read()[:300] or "failed"
    except OSError:
        return None


def _clear_fill_status(hid: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(_status_dir(), hid + ".err"))


def _prune_fill_status(max_age_s: float = 3600.0) -> int:
    """Delete fill verdict files older than max_age_s (a crashed or aborted load never cleared its own)."""
    d, n, now = _status_dir(), 0, time.time()
    try:
        for name in os.listdir(d):
            p = os.path.join(d, name)
            try:
                if name.endswith(".err") and now - os.path.getmtime(p) > max_age_s:
                    os.unlink(p)
                    n += 1
            except OSError:
                pass
    except OSError:
        pass
    return n


def _broker_op(name: str | None, obj: dict, timeout: float = 5.0) -> dict:
    """One JSON op on the local broker (the router's probe protocol): a "poll" with "probe": true never claims."""
    import socket

    if not name:
        return {"error": "no broker"}
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(timeout)
        s.connect("\0" + name)
        _, fds, _, _ = socket.recv_fds(s, 4096, 4)
        for fd in fds:
            os.close(fd)
        f = s.makefile("rwb")
        f.write(json.dumps(obj).encode() + b"\n")
        f.flush()
        return json.loads(f.readline() or b"{}")
    except (OSError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    finally:
        s.close()


def _post_fill(
    url: str,
    model: str,
    target: str,
    hid: str,
    ids: list,
    lo: int,
    timeout: float,
    out: dict,
    broker: str | None = None,
    grace_s: float = 10.0,
) -> None:
    """The fill export: TT prefills ids (a prefix of the request's prompt it just exported, so a TT prefix hit) and
    ships its KV past lo to the broker under hid. Runs in a thread of the scheduler process. A TT error, or a 200
    whose export never completes in the broker within grace_s (TT refuses an export -- session cap, target -- and
    still answers 200), writes <status dir>/<hid>.err, which fails the waiting load at once instead of at
    fill_timeout_s."""
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 1.0,
        "kv_transfer_params": {
            "pd_export": {"target": target, "req_id": hid, "prefix_tokens": lo}
        },
    }
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
            out["status"] = r.status
        if broker:
            t_end = time.monotonic() + grace_s
            while True:
                st = _broker_op(broker, {"op": "poll", "id": hid, "probe": True})
                if st.get("ready") or st.get(
                    "consumed"
                ):  # consumed: the RTX imported it before TT's 200 came back
                    break
                if time.monotonic() > t_end:
                    out["error"] = (
                        f"TT answered {out['status']} but the export is not complete after {grace_s} s"
                    )
                    break
                time.sleep(0.05)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    out["s"] = round(time.monotonic() - t0, 3)
    if "error" in out:
        try:
            with open(os.path.join(_status_dir(), hid + ".err"), "w") as f:
                f.write(out["error"])
        except OSError:
            pass
        _broker_op(broker, {"op": "drop", "id": hid})
    lvl = logging.WARNING if "error" in out else logging.INFO
    log.log(lvl, "TT_HANDOFF_FILL %s [%d, %d) -> %s", hid, lo, len(ids), out)


def _lo(pend) -> int:
    return pend.mtp_lo if pend.mtp_lo is not None else pend.spec.n_tokens


def _token_digest(tokens) -> str:
    return hashlib.blake2b(
        ",".join(map(str, tokens)).encode(), digest_size=16
    ).hexdigest()


@dataclass
class LoadSpec:
    req_id: str
    handoff: str
    n_tokens: int
    prefix_tokens: int
    t_lo: (
        int  # first token this load writes (max of the GPU-local hit and the TT prefix)
    )
    block_ids: tuple  # per KV cache group, the request's full block list
    token_digest: str  # of prompt[:n_tokens]
    fill: str | None = (
        None  # delta export: handoff id of the fill export [fill_lo, prefix_tokens)
    )
    fill_lo: int = 0
    fill_digest: str = ""  # of prompt[:prefix_tokens]
    visual_positions: list | None = None
    visual_grids: list | None = None


@dataclass
class ZeroSpec:
    """Zero the MTP draft-layer KV of tokens [t_lo, t_hi) (diagnostic probe, see the module docstring); with ``dump``
    set, write it to disk instead (tt_mtp_dump)."""

    req_id: str
    t_lo: int
    t_hi: int
    block_ids: tuple
    dump: dict | None = None


@dataclass
class TTHandoffMetadata(KVConnectorMetadata):
    loads: list[LoadSpec] = field(default_factory=list)
    zeros: list[ZeroSpec] = field(default_factory=list)


@dataclass
class _Pending:
    spec: LoadSpec
    t0: float
    event: torch.cuda.Event | None = None
    keep: list = field(
        default_factory=list
    )  # device buffers alive until the event completes
    failed: str | None = None
    mtp_lo: int | None = (
        None  # first position whose MTP KV came from TT (n_tokens: none)
    )
    ready: Any = None  # the main handoff, once complete
    fill_ready: Any = None  # the fill handoff, once complete


class _Merged:
    """A delta load's frames: KV blocks below `split` from the fill export, everything else from TT's export."""

    def __init__(self, main, fill, split: int):
        self.main, self.fill, self.split = main, fill, split
        self.manifest = main.manifest

    def _src(self, key: str):
        if key.startswith("kv/") and int(key.split("/", 2)[1]) < self.split:
            return self.fill
        return self.main

    def frame(self, key: str):
        return self._src(key).frame(key)

    def has(self, key: str) -> bool:
        return self._src(key).has(key)


class TTHandoffConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self.extra = extra
        self.load_timeout = float(extra.get("load_timeout_s", 600))
        hf = vllm_config.model_config.hf_text_config
        self.layout = TTLayout.from_config(
            extra.get("tt_layout"),
            kv_heads=hf.num_key_value_heads,
            head_dim=hf.head_dim,
            gdn_k_heads=hf.linear_num_key_heads,
            gdn_v_heads=hf.linear_num_value_heads,
            gdn_dk=hf.linear_key_head_dim,
            gdn_dv=hf.linear_value_head_dim,
            conv_kernel=hf.linear_conv_kernel_dim,
        )
        self.num_hidden_layers = hf.num_hidden_layers
        # scheduler state
        self._pending_loads: list[LoadSpec] = []
        self._probe: dict[
            str, dict
        ] = {}  # req_id -> {"N", "keep", "blocks", "done"} (tt_mtp_probe)
        self._inflight: set[str] = (
            set()
        )  # loads handed to the workers and not yet reported finished by all ranks
        self.mtp_window = _SWA
        self.lean_rpc = bool(extra.get("lean_rpc", False))
        self.mtp_import = bool(extra.get("mtp_kv_import", True))
        self.divergent = bool(extra.get("divergent_hits", False))
        self.fill_allow = [
            k for k in (_url_key(str(x)) for x in (extra.get("fill_allow") or [])) if k
        ]
        if self.fill_allow:
            _prune_fill_status()
        self.fill_timeout = float(extra.get("fill_timeout_s", 30))
        self.report_failures = bool(extra.get("report_failures", False))
        src = extra.get("source") or {}
        self.broker_name = (
            src.get("name", "pd-handoff") if src.get("kind") == "broker" else None
        )
        self._fills: dict[
            str, dict
        ] = {}  # req_id -> {"hid", "lo", "hi", "digest", "out"} (scheduler side)
        self.delta_stats = {"divergent": 0, "fills": 0, "fill_refused": 0, "capped": 0}
        self.mtp_stats = {
            "imported_tokens": 0,
            "zeroed_tokens": 0,
            "loads_with_mtp": 0,
            "loads_without_mtp": 0,
        }
        # worker state
        self._source = None
        self._pending: dict[str, _Pending] = {}
        self._done: set[str] = set()
        self._failed: set[str] = set()
        self._stream = None
        log.warning("TT_HANDOFF engaged role=%s layout=%s", role.name, self.layout)
        if role == KVConnectorRole.WORKER:
            WORKERS.append(self)
        else:
            SCHEDULERS.append(self)
            if self.lean_rpc:
                _install_lean_rpc(self)
            if self.divergent:
                _install_divergent(self)

    # =========================================================================================================
    # Scheduler side
    # =========================================================================================================
    def _params(self, request: Request) -> dict | None:
        p = request.kv_transfer_params
        if not p or "tt_handoff" not in p or p.get("_tt_scheduled"):
            return None
        return p

    def divergent_hit(
        self, kvm, request: Request, orig_hit=None, max_cache_hit_length=None
    ):
        """(blocks, local tokens, shared-prefix boundary, hit_diverged) for an attn_hit request: vLLM's full-attention
        hit, capped at the largest block boundary below n_tokens (so the load always has a block to write and the GDN
        state at n to supply). hit_diverged=True whenever the GDN group may lag, so vLLM reconciles if we load nothing."""
        p = request.kv_transfer_params
        n = int(p["n_tokens"])
        blocks, num_local, boundary, diverged = kvm.get_computed_blocks_for_connector(
            request, max_cache_hit_length
        )
        # vLLM 0.32 falls back to the reconciled hybrid hit when a GDN group hits DEEPER than full attention. With MTP
        # that is the normal case for a head this engine imported before: the eagle group drops its last block, the
        # GDN checkpoint does not (prod W2 2026-11-08: "Mamba:29952 x3, FullAttention:29120" -> reconciled hit 0, a
        # fill on every request). TT supplies the GDN state at n, so take the full-attention hit and give the GDN groups
        # no hit at all: the same shape as a head another prompt prefilled locally (test_e2e_delta arms D and I).
        coord = kvm.coordinator
        fa = getattr(coord, "full_attention_group_id", None)
        if fa is not None and hasattr(coord, "find_longest_cache_hit_per_group"):
            hit_limit = (
                request.num_tokens - 1
                if max_cache_hit_length is None
                else min(request.num_tokens - 1, max_cache_hit_length)
            )
            computed, per = coord.find_longest_cache_hit_per_group(
                request.block_hashes, hit_limit
            )
            mamba = _mamba_manager_cls()
            # Only the shape this was verified on: one full-attention group plus GDN (Mamba) groups. Another group kind
            # (sliding window, ...) would need its own rule; keep vLLM's own hit for it instead of guessing.
            only_fa_gdn = all(
                g == fa or isinstance(m, mamba)
                for g, m in enumerate(coord.single_type_managers)
            )
            if (
                not only_fa_gdn
                and per[fa] > num_local
                and any(h > per[fa] for h in per)
            ):
                self.delta_stats["deeper_gdn_other_group"] = (
                    self.delta_stats.get("deeper_gdn_other_group", 0) + 1
                )
            if only_fa_gdn and per[fa] > num_local and any(h > per[fa] for h in per):
                fa_bs = int(coord.single_type_managers[fa].block_size)
                keep = tuple(
                    list(b[: per[fa] // fa_bs]) if g == fa else []
                    for g, (b, m) in enumerate(
                        zip(computed, coord.single_type_managers)
                    )
                )
                blocks = kvm.create_kv_cache_blocks(keep)
                num_local, boundary, diverged = per[fa], 0, True
                self.delta_stats["deeper_gdn"] = (
                    self.delta_stats.get("deeper_gdn", 0) + 1
                )
        align = 1
        for m in kvm.coordinator.single_type_managers:
            bs = int(m.block_size)
            a, b = align, bs
            while b:
                a, b = b, a % b
            align = align * bs // a
        cap = ((n - 1) // align) * align
        if num_local > cap:
            blocks = kvm.truncate_computed_blocks(blocks, cap)
            num_local, diverged = cap, True
            self.delta_stats["capped"] += 1
        self.delta_stats["divergent"] += 1
        self.delta_stats["last_hit"] = num_local
        groups = ""
        if num_local < int(
            p.get("prefix_tokens", 0)
        ):  # a miss the router did not expect: say which group lacks it
            try:
                _, per = kvm.coordinator.find_longest_cache_hit_per_group(
                    request.block_hashes,
                    request.num_tokens - 1
                    if max_cache_hit_length is None
                    else min(request.num_tokens - 1, max_cache_hit_length),
                )
                kinds = [
                    type(m).__name__.replace("Manager", "")
                    for m in kvm.coordinator.single_type_managers
                ]
                groups = " groups " + ",".join(f"{k}:{h}" for k, h in zip(kinds, per))
            except Exception as e:  # noqa: BLE001 - diagnostics only
                groups = f" groups ?({type(e).__name__})"
        log.info(
            "TT_HANDOFF_DELTA %s: full-attention hit %d (diverged %s, n %d, prefix %d)%s",
            request.request_id,
            num_local,
            diverged,
            n,
            int(p.get("prefix_tokens", 0)),
            groups,
        )
        return blocks, num_local, (0 if diverged else boundary), bool(diverged)

    def _fill(self, request: Request, p: dict, have: int, prefix: int) -> dict | None:
        """Start (once per request and hit) the fill export of [floor2048(have), prefix) from TT. None if the request
        carries no usable fill target."""
        f = p.get("fill")
        if not isinstance(f, dict) or not self.fill_allow:
            return None
        url = str(f.get("url", ""))
        if _url_key(url) not in self.fill_allow:
            log.error(
                "TT_HANDOFF %s: fill url %r not in fill_allow; refusing",
                request.request_id,
                url[:200],
            )
            self.delta_stats["fill_refused"] += 1
            return None
        lo = (have // 2048) * 2048
        cur = self._fills.get(request.request_id)
        if cur is not None and cur["lo"] <= lo and cur["hi"] == prefix:
            return cur
        if cur is not None:
            self._drop_fill(cur)  # the hit shrank since: this fill no longer covers it
        hid = f"{p['tt_handoff']}-f{lo}-{os.urandom(3).hex()}"  # unique per attempt: a retried fill never reads
        # an earlier attempt's broker state (consumed) as its own
        now = time.monotonic()
        if (
            now - getattr(self, "_fill_pruned", 0.0) > 60.0
        ):  # verdict files live >= 10 min (every TP rank reads them)
            self._fill_pruned = now
            _prune_fill_status(600.0)
        ids = [int(x) for x in request.prompt_token_ids[:prefix]]
        out: dict = {}
        cur = {
            "hid": hid,
            "lo": lo,
            "hi": prefix,
            "digest": _token_digest(ids),
            "out": out,
        }
        self._fills[request.request_id] = cur
        self.delta_stats["fills"] += 1
        threading.Thread(
            target=_post_fill,
            name=f"tt-fill-{hid}",
            daemon=True,
            args=(
                url,
                str(f.get("model", "")),
                str(f.get("target", "")),
                hid,
                ids,
                lo,
                self.fill_timeout,
                out,
                self.broker_name,
            ),
        ).start()
        log.warning(
            "TT_HANDOFF_FILL %s: GPU holds %d tokens, TT shipped from %d: fill export %s of [%d, %d)",
            request.request_id,
            have,
            prefix,
            hid,
            lo,
            prefix,
        )
        return cur

    def _drop_fill(self, fill: dict | None) -> None:
        """A fill nobody will import (hit grew back, request aborted, superseded): free it in the broker now."""
        if fill is None or not self.broker_name:
            return
        threading.Thread(
            target=_broker_op,
            args=(self.broker_name, {"op": "drop", "id": fill["hid"]}),
            daemon=True,
        ).start()

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        q0 = request.kv_transfer_params or {}
        if q0.get("tt_mtp_dump") and request.request_id not in self._probe:
            d = q0["tt_mtp_dump"] if isinstance(q0["tt_mtp_dump"], dict) else {}
            self._probe[request.request_id] = {
                "N": request.num_prompt_tokens,
                "keep": 0,
                "blocks": None,
                "done": False,
                "dump": dict(d),
            }
            log.warning(
                "TT_MTP_DUMP engaged req=%s N=%d dir=%s",
                request.request_id,
                request.num_prompt_tokens,
                d.get("dir"),
            )
        p = self._params(request)
        if p is None:
            q = request.kv_transfer_params
            if q and "tt_mtp_probe" in q and request.request_id not in self._probe:
                cfg = q["tt_mtp_probe"] if isinstance(q["tt_mtp_probe"], dict) else {}
                self._probe[request.request_id] = {
                    "N": request.num_prompt_tokens,
                    "keep": int(cfg.get("keep_tail", 0)),
                    "blocks": None,
                    "done": False,
                }
                log.warning(
                    "TT_MTP_PROBE engaged req=%s N=%d keep_tail=%d",
                    request.request_id,
                    request.num_prompt_tokens,
                    int(cfg.get("keep_tail", 0)),
                )
            return 0, False
        n = int(p["n_tokens"])
        prefix = int(p.get("prefix_tokens", 0))
        N = request.num_prompt_tokens
        if p.get("visual_n1") is True and (
            n != N - 1 or prefix != 0 or num_computed_tokens != 0
        ):
            log.error(
                "TT_HANDOFF %s: visual import requires a cold N-1 prompt",
                request.request_id,
            )
            return 0, False
        if n > N - 1:
            log.error(
                "TT_HANDOFF %s: n_tokens %d > N-1 = %d violates the N-1 rule; prefilling locally",
                request.request_id,
                n,
                N - 1,
            )
            return 0, False
        if (
            num_computed_tokens < prefix
            and self._fill(request, p, num_computed_tokens, prefix) is None
        ):
            log.warning(
                "TT_HANDOFF %s: GPU holds %d tokens but TT shipped from %d; prefilling locally",
                request.request_id,
                num_computed_tokens,
                prefix,
            )
            return 0, False
        if n <= num_computed_tokens:
            return 0, False
        return n - num_computed_tokens, True

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ):
        p = self._params(request)
        if p is None or num_external_tokens <= 0:
            return
        n = int(p["n_tokens"])
        prefix = int(p.get("prefix_tokens", 0))
        t_lo = n - num_external_tokens
        fill = self._fills.pop(request.request_id, None)
        if fill is not None and t_lo >= prefix:
            self._drop_fill(
                fill
            )  # the hit reached TT's export start after all: no fill needed
            fill = None
        visual = p.get("visual_n1") is True
        features = (request.mm_features or ()) if visual else ()
        self._pending_loads.append(
            LoadSpec(
                req_id=request.request_id,
                handoff=str(p["tt_handoff"]),
                n_tokens=n,
                prefix_tokens=prefix,
                t_lo=t_lo,
                block_ids=tuple(list(b) for b in blocks.get_block_ids()),
                token_digest=_token_digest(request.prompt_token_ids[:n]),
                fill=fill["hid"] if fill else None,
                fill_lo=fill["lo"] if fill else 0,
                fill_digest=fill["digest"] if fill else "",
                visual_positions=(
                    [
                        [
                            f.modality,
                            int(f.mm_position.offset),
                            int(f.mm_position.length),
                        ]
                        for f in features
                    ]
                    if visual
                    else None
                ),
                visual_grids=(
                    [
                        f.data[f"{f.modality}_grid_thw"].data.tolist()
                        if f.data is not None and f"{f.modality}_grid_thw" in f.data
                        else None
                        for f in features
                    ]
                    if visual
                    else None
                ),
            )
        )
        st = self._probe.get(request.request_id)
        if st is not None and st["blocks"] is None:
            st["blocks"] = [list(b) for b in blocks.get_block_ids()]
        p["_tt_scheduled"] = True  # one load per request
        self._inflight.add(request.request_id)

    def build_connector_meta(self, scheduler_output) -> KVConnectorMetadata:
        meta = TTHandoffMetadata(
            loads=self._pending_loads, zeros=self._probe_zeros(scheduler_output)
        )
        self._pending_loads = []
        return meta

    def _probe_zeros(self, so) -> list:
        """tt_mtp_probe: follow each probed request's block list; at its first step past the prompt (the prompt fully
        computed, target and drafter), zero the MTP KV of [0, N-1-keep_tail)."""
        if not self._probe:
            return []
        out = []
        for nr in so.scheduled_new_reqs:
            st = self._probe.get(nr.req_id)
            if st is not None:
                st["blocks"] = [list(b) for b in nr.block_ids]
        c = so.scheduled_cached_reqs
        for i, rid in enumerate(c.req_ids):
            st = self._probe.get(rid)
            if st is None or st["blocks"] is None:
                continue
            nb = c.new_block_ids[i]
            if nb is not None:
                if rid in c.resumed_req_ids:
                    st["blocks"] = [list(b) for b in nb]
                else:
                    for g, b in enumerate(nb):
                        st["blocks"][g].extend(b)
            if not st["done"] and c.num_computed_tokens[i] >= st["N"]:
                hi = st["N"] - 1 - st["keep"]
                if hi > 0:
                    out.append(
                        ZeroSpec(
                            rid,
                            0,
                            hi,
                            tuple(tuple(b) for b in st["blocks"]),
                            st.get("dump"),
                        )
                    )
                st["done"] = True
        return out

    def update_connector_output(self, connector_output) -> None:
        # Aggregated over all ranks (lean_rpc aggregates whenever a load is in flight).
        for rid in connector_output.finished_recving or ():
            self._inflight.discard(rid)

    def needs_all_ranks(self) -> bool:
        """lean_rpc: the executor must collect every rank's output while any load is in flight."""
        return bool(self._inflight or self._pending_loads)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ):
        self._probe.pop(request.request_id, None)
        self._drop_fill(
            self._fills.pop(request.request_id, None)
        )  # finished/aborted before its load was set up
        if (request.kv_transfer_params or {}).get("tt_dump"):
            FINISHED_BLOCKS[request.request_id] = tuple(list(b) for b in block_ids)
        return False, None

    def request_finished(self, request: Request, block_ids: list[int]):
        return self.request_finished_all_groups(request, (block_ids,))

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        return self._kv_cache_config.transfer_group_ids

    # =========================================================================================================
    # Worker side
    # =========================================================================================================
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
        from vllm.model_executor.models.utils import extract_layer_index

        self.tp = get_tensor_model_parallel_world_size()
        self.rank = get_tensor_model_parallel_rank()
        self.conv_layout = get_conv_state_layout()
        ctx = self._vllm_config.compilation_config.static_forward_context
        cfg = self._kv_cache_config
        attn, gdn, mtp = [], [], []
        for gid, g in enumerate(cfg.kv_cache_groups):
            spec = g.kv_cache_spec
            for name in g.layer_names:
                # Per layer, not per group: with MTP speculative decoding the draft layer shares the attention
                # group with the 16 target layers, and that group is the eagle group, so a group-level test
                # classified every attention layer as MTP (pd-e2e boot 2026-10-31: "0 attn layers, 17 MTP").
                is_mtp = (
                    "mtp" in name or extract_layer_index(name) >= self.num_hidden_layers
                )
                if isinstance(spec, AttentionSpec) or (
                    hasattr(spec, "kv_cache_specs")
                    and isinstance(spec.kv_cache_specs.get(name), AttentionSpec)
                ):
                    (mtp if is_mtp else attn).append(
                        (extract_layer_index(name), name, gid)
                    )
                elif isinstance(spec, MambaSpec):
                    gdn.append(
                        (
                            extract_layer_index(name),
                            name,
                            gid,
                            spec.num_speculative_blocks,
                        )
                    )
        attn.sort()
        gdn.sort()
        self.attn_layers = []  # (tt_layer, name, gid, view [B,H,bs,2hd] uint8, k_scale, v_scale)
        base = None
        for tl_idx, (_, name, gid) in enumerate(attn):
            v = kv_caches[name]
            if base is None:
                base = v
            mod = ctx.get(name)
            ks = float(getattr(mod, "_k_scale_float", 1.0))
            vs = float(getattr(mod, "_v_scale_float", 1.0))
            self.attn_layers.append((tl_idx, name, gid, v, ks, vs))
        self.mtp_layers = [(name, gid, kv_caches[name]) for _, name, gid in mtp]
        if self.attn_layers:
            v0 = self.attn_layers[0][3]
            cdt = str(self._vllm_config.cache_config.cache_dtype)
            # k8b4: the int4_per_token_head views re-purposed by rtxopt/k8v4.py (RTXOPT_K8V4=bfp4): fp8 K + TT's
            # bfp4_b V per slot; the V import is a byte re-layout (bfp_unpack.launch_bfp_to_k8b4_paged)
            self.k8b4 = (
                cdt == "int4_per_token_head"
                and os.environ.get("RTXOPT_K8V4", "").strip().lower() == "bfp4"
            )
            if v0.element_size() != 1 or (
                cdt not in ("fp8", "fp8_e4m3") and not self.k8b4
            ):
                raise NotImplementedError(
                    f"TT_HANDOFF imports into fp8 e4m3 KV (or RTXOPT_K8V4=bfp4 on "
                    f"int4_per_token_head) only, cache is {cdt}/{v0.dtype}"
                )
            self._unpack = (
                bfp_unpack.launch_bfp_to_k8b4_paged
                if self.k8b4
                else bfp_unpack.launch_bfp_to_fp8_paged
            )
            self.kv_strides = tuple(v0.stride())
            for _, name, _, v, _, _ in self.attn_layers:
                if (
                    tuple(v.stride()) != self.kv_strides
                    or v.untyped_storage().data_ptr() != v0.untyped_storage().data_ptr()
                ):
                    raise NotImplementedError(
                        f"{name}: KV views do not share strides/storage"
                    )
            self.kv_base = torch.empty(0, dtype=torch.uint8, device=v0.device).set_(
                v0.untyped_storage(), 0, (v0.untyped_storage().nbytes(),), (1,)
            )
            self.gpu_heads = v0.shape[1]
            self.kernel_block = v0.shape[2]
            self.block_size = cfg.kv_cache_groups[
                self.attn_layers[0][2]
            ].kv_cache_spec.block_size  # manager block
            if self.block_size % self.kernel_block:
                raise NotImplementedError(
                    f"manager block {self.block_size} not a multiple of {self.kernel_block}"
                )
            want = (
                bfp_unpack.k8b4_content_bytes(self.layout.head_dim)
                if self.k8b4
                else 2 * self.layout.head_dim
            )
            if v0.shape[3] != want:
                raise NotImplementedError(
                    f"unexpected KV content dim {v0.shape[3]} (want {want}, cache {cdt})"
                )
            if self.k8b4:
                log.warning(
                    "TT_HANDOFF_K8B4 engaged rank %d: TT bfp8_b K -> e4m3, bfp4_b V re-laid out (no requant), "
                    "view %s strides %s",
                    self.rank,
                    tuple(v0.shape),
                    tuple(v0.stride()),
                )
            if self.gpu_heads != len(self.layout.gpu_kv_heads(self.tp, self.rank)):
                raise ValueError(
                    f"rank holds {self.gpu_heads} KV heads, layout expects "
                    f"{self.layout.gpu_kv_heads(self.tp, self.rank)}"
                )
        self.gdn_layers = []  # (tt_layer, name, gid, n_spec, conv, ssm)
        for tl_idx, (_, name, gid, nspec) in enumerate(gdn):
            conv, ssm = ctx[name].kv_cache[0], ctx[name].kv_cache[1]
            self.gdn_layers.append((tl_idx, name, gid, nspec, conv, ssm))
        self.device = (
            self.attn_layers[0][3].device
            if self.attn_layers
            else self.gdn_layers[0][4].device
        )
        # "compute" (default): the import runs on the engine's compute stream. Its scratch (packed blocks, GDN state
        # staging) then comes from the caching allocator's compute-stream pool, which holds the reserved-but-free
        # memory; a side stream has its own pool and must cudaMalloc, and the 10 GB 3080s at
        # gpu_memory_utilization 0.85 have ~1 MiB of that left (pd-e2e 2026-10-31: OOM on a 4k import with 608 MiB
        # reserved-unallocated). Same-stream order also lets the scratch be freed as soon as its kernels are queued.
        # "side": the original side-stream path (needs free device memory outside the pool).
        self.import_stream = str(self.extra.get("import_stream", "compute"))
        self._stream = (
            torch.cuda.current_stream(self.device)
            if self.import_stream == "compute"
            else torch.cuda.Stream(device=self.device)
        )
        # Bounded import (traffic-bench 2026-11-01: one buffer the size of the handoff OOMed every import >= 51k on
        # the frozen rtx-opt config, ~33 MiB free). Every packed frame byte goes through this fixed device buffer
        # in chunks (copy, unpack, reuse; stream order makes the reuse safe), so import scratch is O(1) in the prompt.
        # (`import_chunk_mb` is opus/rtx-opt dd69a905's name for the same knob, accepted as an alias; there is no
        # unbounded mode any more.)
        mib = float(
            self.extra.get("staging_mib", self.extra.get("import_chunk_mb", 8)) or 8
        )
        self.staging_bytes = int(mib * (1 << 20)) // 4 * 4
        self._staging = torch.empty(
            self.staging_bytes, dtype=torch.uint8, device=self.device
        )
        self.import_stats = {"flushes": 0, "bytes": 0}
        self._source = sources.make_source(
            self.extra.get("source", {"kind": "dir", "path": "."}), self.tp, self.rank
        )
        log.warning(
            "TT_HANDOFF_BOUNDED_IMPORT engaged rank %d: staging buffer %d bytes",
            self.rank,
            self.staging_bytes,
        )
        log.warning(
            "TT_HANDOFF worker rank %d/%d: %d attn layers (block %d, %d heads), %d GDN layers, %d MTP "
            "layers %s, conv layout %s, source %s; attn %s..%s",
            self.rank,
            self.tp,
            len(self.attn_layers),
            getattr(self, "block_size", -1),
            getattr(self, "gpu_heads", -1),
            len(self.gdn_layers),
            len(self.mtp_layers),
            [m[0] for m in self.mtp_layers],
            self.conv_layout,
            type(self._source).__name__,
            self.attn_layers[0][1] if self.attn_layers else None,
            self.attn_layers[-1][1] if self.attn_layers else None,
        )
        if self.mtp_window > 0:
            self._set_mtp_window(self.mtp_window)
        if self.mtp_layers:
            v0 = self.mtp_layers[0][2]
            if getattr(
                self, "k8b4", False
            ):  # the MTP view must carry the same k8b4 content (review 2026-11-09 LOW)
                for mname, _, mv in self.mtp_layers:
                    if (
                        mv.shape[3]
                        != bfp_unpack.k8b4_content_bytes(self.layout.head_dim)
                        or mv.element_size() != 1
                    ):
                        raise NotImplementedError(
                            f"{mname}: MTP KV view {tuple(mv.shape)} {mv.dtype} is not k8b4"
                        )
            log.warning(
                "TT_HANDOFF_MTP_KV engaged rank %d: import=%s, MTP layers %s view %s heads %s",
                self.rank,
                self.mtp_import,
                [m[0] for m in self.mtp_layers],
                tuple(v0.shape),
                self.layout.gpu_kv_heads(self.tp, self.rank),
            )

    def _set_mtp_window(self, W: int) -> None:
        """Verify the MTP draft layer is a W-key sliding-window layer (PD_MTP_SWA, set at import) and count, per
        drafter forward, the window its FlashInfer wrappers were planned with (all W-1 = every drafter pass, the
        draft prefill over each step's tokens included, sees only its last W keys)."""
        ctx = self._vllm_config.compilation_config.static_forward_context
        names = {m[0] for m in self.mtp_layers}
        for name in names:
            sw = getattr(ctx[name].impl, "sliding_window", None)
            if tuple(sw or ()) != (W - 1, 0):
                raise RuntimeError(
                    f"mtp_window {W}: {name} impl.sliding_window={sw}; the engine needs "
                    "tools/pd-split/rtx/swa on PYTHONPATH (decode-serve.sh does it when PD_MTP_SWA is set)"
                )
        stats = self.mtp_window_stats = {}
        for name in names:
            impl = ctx[name].impl
            orig = impl.forward

            def forward(
                layer, query, key, value, kv_cache, attn_metadata, *a, _orig=orig, **kw
            ):
                for part in ("prefill", "decode"):
                    w = getattr(getattr(attn_metadata, part, None), "wrapper", None)
                    x = getattr(w, "_window_left", None) if w is not None else None
                    if x is not None:
                        k = f"{part}:{'W' if x == W - 1 else x}"
                        stats[k] = stats.get(k, 0) + 1
                return _orig(
                    layer, query, key, value, kv_cache, attn_metadata, *a, **kw
                )

            impl.forward = forward
        log.warning(
            "TT_MTP_WINDOW engaged rank %d: MTP layers %s attend to their last %d keys (KV group %s)",
            self.rank,
            sorted(names),
            W,
            sorted({m[1] for m in self.mtp_layers}),
        )

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, TTHandoffMetadata)
        for spec in meta.loads:
            self._pending[spec.req_id] = _Pending(spec, time.monotonic())
        for z in meta.zeros:
            if z.dump is not None:
                try:
                    f = self._dump_kv(z.block_ids, z.t_hi, z.dump)
                    log.warning(
                        "TT_MTP_DUMP %s rank %d: wrote [0, %d) to %s",
                        z.req_id,
                        self.rank,
                        z.t_hi,
                        f,
                    )
                except Exception:  # noqa: BLE001 - a diagnostic never fails the step
                    log.exception("TT_MTP_DUMP %s: failed", z.req_id)
                continue
            self._zero_mtp(z.block_ids, z.t_lo, z.t_hi)
            if self.rank == 0:
                log.warning(
                    "TT_MTP_PROBE %s: zeroed MTP KV [%d, %d)", z.req_id, z.t_lo, z.t_hi
                )
        if self._pending:
            self._progress()

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        return

    def wait_for_save(self):
        return

    def get_finished(self, finished_req_ids: set[str]):
        r = self.get_transfer_results(finished_req_ids)
        return None, (r.finished_recving or None)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        ws = getattr(self, "mtp_window_stats", None)
        if ws and self.rank == 0:
            n = sum(ws.values())
            if n >= getattr(self, "_ws_next", 1):
                self._ws_next = n * 4
                log.warning("TT_MTP_WINDOW calls: %s", ws)
        if not self._pending and not self._done and not self._failed:
            return KVConnectorTransferResults(
                finished_recving=set(), failed_recving=set()
            )
        self._progress()
        done, failed = self._done, self._failed
        self._done, self._failed = set(), set()
        return KVConnectorTransferResults(
            finished_recving=done | failed, failed_recving=failed
        )

    # ---------------------------------------------------------------------------------------------------------
    def _progress(self) -> None:
        now = time.monotonic()
        for rid, pend in list(self._pending.items()):
            spec = pend.spec
            if pend.event is None and pend.failed is None:
                try:  # a source error (broker restarted, socket gone) fails this request, never the engine
                    if pend.ready is None:
                        pend.ready = self._source.poll(spec.handoff)
                    if spec.fill and pend.fill_ready is None:
                        pend.fill_ready = self._source.poll(spec.fill)
                except Exception as e:  # noqa: BLE001
                    log.exception("TT_HANDOFF %s: source poll failed", rid)
                    pend.failed = f"source poll: {e!r}"[:300]
                if (
                    pend.failed is None
                    and pend.ready is not None
                    and (not spec.fill or pend.fill_ready is not None)
                ):
                    try:
                        self._launch(pend, pend.ready, pend.fill_ready)
                    except Exception as e:  # noqa: BLE001 - a bad handoff fails this request, not the engine
                        log.exception("TT_HANDOFF %s: import failed", rid)
                        pend.failed = repr(e)
                elif (
                    pend.failed is None
                    and spec.fill
                    and pend.fill_ready is None
                    and (now - pend.t0 > self.fill_timeout or _fill_failed(spec.fill))
                ):
                    pend.failed = (
                        f"fill {spec.fill}: {_fill_failed(spec.fill) or 'not complete'} after "
                        f"{now - pend.t0:.1f}s"
                    )
                elif pend.failed is None and now - pend.t0 > self.load_timeout:
                    pend.failed = f"handoff {spec.handoff} not complete after {self.load_timeout}s"
            if pend.failed is not None:
                log.error("TT_HANDOFF %s: load failed: %s", rid, pend.failed)
                self._failed.add(rid)
                if self.report_failures or spec.visual_positions is not None:
                    self._report_failure(spec, pend.failed)
                self._release(spec)
                del self._pending[rid]
            elif pend.event is not None and pend.event.query():
                self._done.add(rid)
                self._release(spec)
                log.info(
                    "TT_HANDOFF %s: imported %d tokens in %.3f s (MTP KV from TT [%d, %d), zeroed [%d, %d)); "
                    "staging %d MiB, totals %s",
                    rid,
                    spec.n_tokens - spec.t_lo,
                    time.monotonic() - pend.t0,
                    _lo(pend),
                    spec.n_tokens,
                    spec.t_lo,
                    _lo(pend),
                    self.staging_bytes >> 20,
                    self.import_stats,
                )
                if spec.fill or spec.prefix_tokens:
                    log.info(
                        "TT_HANDOFF_DELTA %s: imported [%d, %d): wire from %d%s",
                        rid,
                        spec.t_lo,
                        spec.n_tokens,
                        spec.prefix_tokens,
                        f", fill {spec.fill} [{spec.fill_lo}, {spec.prefix_tokens})"
                        if spec.fill
                        else "",
                    )
                del self._pending[rid]

    def _report_failure(self, spec: LoadSpec, why: str) -> None:
        """report_failures: the load of spec failed; tell the broker under the request's main handoff id (the one the
        router watches). Best effort: never fails the step."""
        fn = getattr(self._source, "fail", None)
        if fn is None:
            return
        try:
            fn(
                spec.handoff,
                why,
                t_lo=int(spec.t_lo),
                n_tokens=int(spec.n_tokens),
                prefix_tokens=int(spec.prefix_tokens),
            )
        except Exception:  # noqa: BLE001
            log.exception("TT_HANDOFF %s: failure report failed", spec.handoff)

    def _release(self, spec: LoadSpec) -> None:
        for hid in (spec.handoff, spec.fill):
            if hid:
                try:
                    self._source.release(hid)
                except Exception:  # noqa: BLE001 - the broker reaps it after its TTL
                    log.exception("TT_HANDOFF %s: release failed", hid)

    def _gather_rows(
        self, view, gid: int, block_ids, t_hi: int, chunk: int = 2048
    ) -> torch.Tensor:
        """[t_hi, H, 2*hd] raw fp8 bytes (CPU uint8) of one layer view for request tokens [0, t_hi), gathered in
        chunks so the device scratch stays small (the 3080s have ~1 MiB outside vLLM's pool)."""
        bids = torch.tensor(list(block_ids[gid]), dtype=torch.int64, device=view.device)
        mbs = self._kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size
        kbs = view.shape[2]
        u8 = view.view(torch.uint8)
        out = []
        for lo in range(0, t_hi, chunk):
            t = torch.arange(lo, min(t_hi, lo + chunk), device=view.device)
            kb = bids[t // mbs] * (mbs // kbs) + (t % mbs) // kbs
            out.append(u8[kb, :, t % kbs].cpu())
        return torch.cat(out)

    def _dump_kv(self, block_ids, t_hi: int, cfg: dict) -> str:
        import numpy as np

        # The dump reinterprets each row as fp8 e4m3 [K | V]. A k8b4 row (400 B: e4m3 K | bfp4 V nibbles | exponents)
        # or an int4 row would come out as garbage V while still logging "wrote": refuse instead.
        if getattr(self, "k8b4", False) or getattr(self, "kv4", False):
            raise NotImplementedError(
                "tt_mtp_dump reads fp8 e4m3 KV; not supported on an int4_per_token_head "
                "(K8/V4 or K4/V4) cache"
            )

        ctx = self._vllm_config.compilation_config.static_forward_context
        out = {}
        layers = [("mtp", name, gid, view) for name, gid, view in self.mtp_layers]
        for o in cfg.get("attn") or []:
            tl_idx, name, gid, view, _, _ = self.attn_layers[int(o)]
            layers.append((f"attn{int(o)}", name, gid, view))
        hd = self.layout.head_dim
        for tag, name, gid, view in layers:
            mod = ctx.get(name)
            ks = float(getattr(mod, "_k_scale_float", 1.0))
            vs = float(getattr(mod, "_v_scale_float", 1.0))
            f = (
                self._gather_rows(view, gid, block_ids, t_hi)
                .view(torch.float8_e4m3fn)
                .float()
            )
            out[f"{tag}_k"] = (f[..., :hd] * ks).half().cpu().numpy()
            out[f"{tag}_v"] = (f[..., hd:] * vs).half().cpu().numpy()
        out["gpu_heads"] = np.array(self.layout.gpu_kv_heads(self.tp, self.rank))
        out["rank"], out["tp"] = np.array(self.rank), np.array(self.tp)
        d = Path(cfg.get("dir") or ".")
        d.mkdir(parents=True, exist_ok=True)
        fn = d / f"{cfg.get('tag', 'dump')}-rank{self.rank}.npz"
        np.savez(fn, **out)
        return str(fn)

    def _import_mtp(
        self, ready, spec: LoadSpec, m: dict, t_lo: int, t_hi: int, keep
    ) -> int:
        """Unpack the handoff's MTP_KV frames (wire v1.1) into the draft layer's KV for the contiguous run of blocks
        TT sent that ends at the last imported block; zero the imported positions below it. Returns the first
        position imported from TT (t_hi if none)."""
        lay = self.layout
        mk = m.get("mtp_kv") if self.mtp_import else None
        tt_block = int(m["tt_block"])
        lo_imp = t_hi
        if mk and self.mtp_layers and t_hi > t_lo:
            blocks = list(range(t_lo // tt_block, -(-t_hi // tt_block)))
            run = []
            for b in reversed(blocks):
                if all(
                    ready.has(f"mtp_kv/{b}/{c}/{w}")
                    for c in range(lay.tt_cards)
                    for w in ("k", "v")
                ):
                    run.append(b)
                else:
                    break
            run.sort()
            if run:
                lo_imp = max(t_lo, run[0] * tt_block)
                shift = int((lay.plant or {}).get("mtp_token_shift", 0))
                ctx = self._vllm_config.compilation_config.static_forward_context
                fmts = {"k": mk.get("k_fmt", "bfp8_b"), "v": mk.get("v_fmt", "bfp4_b")}
                for name, gid, view in self.mtp_layers:
                    mod = ctx.get(name)
                    scales = {
                        "k": float(getattr(mod, "_k_scale_float", 1.0)),
                        "v": float(getattr(mod, "_v_scale_float", 1.0)),
                    }
                    base = torch.empty(0, dtype=torch.uint8, device=view.device).set_(
                        view.untyped_storage(),
                        0,
                        (view.untyped_storage().nbytes(),),
                        (1,),
                    )
                    dst_off = view.data_ptr() - base.data_ptr()
                    mbs = self._kv_cache_config.kv_cache_groups[
                        gid
                    ].kv_cache_spec.block_size
                    table = torch.tensor(
                        spec.block_ids[gid], dtype=torch.int32, device=self.device
                    )
                    keep(table)
                    for which, kvsel in (("k", 0), ("v", 1)):
                        fmt = fmts[which]
                        rows_b = lay.head_dim // 32 * bfp_unpack.TILE_BYTES[fmt]

                        def entries(
                            fmt=fmt,
                            which=which,
                            kvsel=kvsel,
                            rows_b=rows_b,
                            dst_off=dst_off,
                        ):
                            for b in run:
                                for c in range(lay.tt_cards):
                                    heads = lay.kv_local_heads_for_card(
                                        c, self.tp, self.rank
                                    )
                                    if not heads:
                                        continue
                                    mv = ready.frame(f"mtp_kv/{b}/{c}/{which}")
                                    for off, nb, tok0, gh in bfp_unpack.frame_slices(
                                        fmt=fmt,
                                        tt_block=tt_block,
                                        block_id=b,
                                        head_dim=lay.head_dim,
                                        nkv_local=lay.nkv_local,
                                        local_heads=heads,
                                        t_lo=lo_imp,
                                        t_hi=t_hi,
                                    ):
                                        yield (
                                            mv,
                                            off,
                                            nb,
                                            (
                                                lambda src, nb=nb, tok0=tok0, gh=gh: (
                                                    0,
                                                    bfp_unpack.Slice(
                                                        src,
                                                        nb // rows_b,
                                                        tok0 + shift,
                                                        gh,
                                                        dst_off,
                                                        kvsel,
                                                    ),
                                                )
                                            ),
                                        )

                        def flush(
                            words,
                            groups,
                            fmt=fmt,
                            which=which,
                            table=table,
                            base=base,
                            view=view,
                            mbs=mbs,
                            scales=scales,
                        ):
                            self._unpack(
                                words,
                                groups[0],
                                fmt,
                                table,
                                base,
                                tuple(view.stride()),
                                mbs,
                                lay.head_dim,
                                lo_imp + shift,
                                t_hi + shift,
                                scales[which],
                                kernel_block=view.shape[2],
                            )

                        self._staged(entries(), flush)
        if lo_imp > t_lo:
            self._zero_mtp(spec.block_ids, t_lo, lo_imp)
        self.mtp_stats["imported_tokens"] += t_hi - lo_imp
        self.mtp_stats["zeroed_tokens"] += lo_imp - t_lo
        self.mtp_stats["loads_with_mtp" if lo_imp < t_hi else "loads_without_mtp"] += 1
        return lo_imp

    def _zero_mtp(self, block_ids, t_lo: int, t_hi: int) -> None:
        for name, gid, view in self.mtp_layers:
            bids = block_ids[gid]
            mbs = self._kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size
            kbs = view.shape[2]
            for t0 in range(t_lo - t_lo % kbs, t_hi, kbs):
                lo, hi = max(t0, t_lo) - t0, min(t0 + kbs, t_hi) - t0
                kb = bids[t0 // mbs] * (mbs // kbs) + (t0 % mbs) // kbs
                view[kb, :, lo:hi].view(torch.uint8).zero_()

    def _check_manifest(self, spec: LoadSpec, m: dict) -> None:
        if int(m["n_tokens"]) != spec.n_tokens:
            raise ValueError(
                f"manifest n_tokens {m['n_tokens']} != requested {spec.n_tokens}"
            )
        if int(m.get("prefix_tokens", 0)) != spec.prefix_tokens:
            raise ValueError("manifest prefix_tokens differs from the request's")
        if spec.visual_positions is not None and (
            not spec.visual_positions
            or m.get("visual_n1") is not True
            or m.get("visual_positions") != spec.visual_positions
            or not spec.visual_grids
            or any(grid is None for grid in spec.visual_grids)
            or m.get("visual_grids") != spec.visual_grids
            or m.get("token_ids") is None
            or spec.t_lo != 0
        ):
            raise ValueError(
                "visual handoff requires matching rendered media positions and full N-1 state"
            )
        gdn = m.get("gdn") or {}
        if gdn and int(gdn.get("state_pos", spec.n_tokens)) != spec.n_tokens:
            raise ValueError(
                f"GDN state at {gdn.get('state_pos')} but KV ends at {spec.n_tokens}"
            )
        if (
            m.get("token_ids") is not None
            and _token_digest(m["token_ids"][: spec.n_tokens]) != spec.token_digest
        ):
            raise ValueError("manifest token ids differ from the request's prompt")
        kv = m.get("kv") or {}
        if kv:
            if (
                int(kv["head_dim"]) != self.layout.head_dim
                or int(kv["nkv_per_card"]) != self.layout.nkv_local
            ):
                raise ValueError(f"manifest KV geometry {kv} != layout")
            if int(kv["layers"]) != len(self.attn_layers):
                raise ValueError(
                    f"manifest has {kv['layers']} attention layers, engine {len(self.attn_layers)}"
                )
        mk = m.get("mtp_kv") or {}
        if mk and (
            int(mk["head_dim"]) != self.layout.head_dim
            or int(mk["nkv_per_card"]) != self.layout.nkv_local
        ):
            raise ValueError(f"manifest MTP KV geometry {mk} != layout")
        if gdn and int(gdn["layers"]) != len(self.gdn_layers):
            raise ValueError(
                f"manifest has {gdn['layers']} GDN layers, engine {len(self.gdn_layers)}"
            )
        if int(m["cards"]) != self.layout.tt_cards:
            raise ValueError("manifest card count != layout.tt_cards")

    def _check_fill(self, spec: LoadSpec, m: dict) -> None:
        if (
            int(m["n_tokens"]) != spec.prefix_tokens
            or int(m.get("prefix_tokens", 0)) != spec.fill_lo
        ):
            raise ValueError(
                f"fill manifest [{m.get('prefix_tokens')}, {m['n_tokens']}) != requested "
                f"[{spec.fill_lo}, {spec.prefix_tokens})"
            )
        if (
            m.get("token_ids") is not None
            and _token_digest(m["token_ids"][: spec.prefix_tokens]) != spec.fill_digest
        ):
            raise ValueError("fill manifest token ids differ from the request's prompt")
        kv = m.get("kv") or {}
        if (
            int(kv.get("head_dim", -1)) != self.layout.head_dim
            or int(kv.get("nkv_per_card", -1)) != self.layout.nkv_local
            or int(kv.get("layers", -1)) != len(self.attn_layers)
        ):
            raise ValueError(f"fill manifest KV geometry {kv} != layout")
        if int(m["cards"]) != self.layout.tt_cards:
            raise ValueError("fill manifest card count != layout.tt_cards")

    def _staged(self, entries, flush) -> None:
        """Copy packed frame bytes through the fixed staging buffer and unpack them chunk by chunk.

        entries: iterable of (memoryview, byte_off, n_bytes, make), make(src_byte) -> (group_key, Slice).
        flush(words, {group_key: [Slice]}) launches the unpack kernels for one filled chunk. Copies and kernels are
        queued on the current (import) stream, so refilling the buffer is ordered after the kernels that read it."""
        buf, cap = self._staging, self.staging_bytes
        groups: dict = {}
        used = 0
        for mv, off, nb, make in entries:
            if nb > cap:
                raise ValueError(
                    f"a {nb}-byte frame slice exceeds the {cap}-byte staging buffer (raise staging_mib)"
                )
            if used + nb > cap:
                flush(buf.view(torch.int32), groups)
                self.import_stats["flushes"] += 1
                groups, used = {}, 0
            buf[used : used + nb].copy_(
                torch.frombuffer(mv, dtype=torch.uint8, count=nb, offset=off),
                non_blocking=True,
            )
            key, sl = make(used)
            groups.setdefault(key, []).append(sl)
            used += nb
            self.import_stats["bytes"] += nb
        if groups:
            flush(buf.view(torch.int32), groups)
            self.import_stats["flushes"] += 1

    def _launch(self, pend: _Pending, ready, fill=None) -> None:
        spec, m = pend.spec, ready.manifest
        self._check_manifest(spec, m)
        lay = self.layout
        plant = lay.plant or {}
        shift = int(plant.get("kv_token_shift", 0))
        tt_block = int(m["tt_block"])
        if (
            spec.t_lo < spec.prefix_tokens
        ):  # delta load short of TT's export start: the fill export covers the gap
            if fill is None:
                raise ValueError(
                    f"load from {spec.t_lo} but TT shipped from {spec.prefix_tokens} and no fill"
                )
            self._check_fill(spec, fill.manifest)
            if (
                int(fill.manifest["tt_block"]) != tt_block
                or spec.prefix_tokens % tt_block
            ):
                raise ValueError("fill and export block grids differ")
            kv_src = _Merged(ready, fill, spec.prefix_tokens // tt_block)
        else:
            kv_src = ready
        t_lo, t_hi = spec.t_lo, spec.n_tokens
        same = self.import_stream == "compute"
        stream = torch.cuda.current_stream(self.device) if same else self._stream
        if not same:
            stream.wait_stream(torch.cuda.current_stream(self.device))
        keep = (lambda *xs: None) if same else (lambda *xs: pend.keep.extend(xs))
        with torch.cuda.stream(stream):
            # ---------------- attention KV
            if self.attn_layers and t_hi > t_lo:
                fmts = {"k": m["kv"]["k_fmt"], "v": m["kv"]["v_fmt"]}
                tables = {}
                for _, _, gid, _, _, _ in self.attn_layers:
                    if gid not in tables:
                        tables[gid] = torch.tensor(
                            spec.block_ids[gid], dtype=torch.int32, device=self.device
                        )
                keep(*tables.values())
                for which, kvsel in (("k", 0), ("v", 1)):
                    fmt = fmts[which]
                    rows_b = lay.head_dim // 32 * bfp_unpack.TILE_BYTES[fmt]

                    def entries(fmt=fmt, which=which, kvsel=kvsel, rows_b=rows_b):
                        # block-major: one TT block of every layer per chunk, so a chunk covers whole blocks
                        for b in range(t_lo // tt_block, -(-t_hi // tt_block)):
                            for tl_idx, name, gid, view, ks, vs in self.attn_layers:
                                dst_off = view.data_ptr() - self.kv_base.data_ptr()
                                sc = ks if which == "k" else vs
                                for c in range(lay.tt_cards):
                                    heads = lay.kv_local_heads_for_card(
                                        c, self.tp, self.rank
                                    )
                                    if not heads:
                                        continue
                                    mv = kv_src.frame(f"kv/{b}/{c}/{tl_idx}/{which}")
                                    for off, nb, tok0, gh in bfp_unpack.frame_slices(
                                        fmt=fmt,
                                        tt_block=tt_block,
                                        block_id=b,
                                        head_dim=lay.head_dim,
                                        nkv_local=lay.nkv_local,
                                        local_heads=heads,
                                        t_lo=t_lo,
                                        t_hi=t_hi,
                                    ):
                                        yield (
                                            mv,
                                            off,
                                            nb,
                                            (
                                                lambda src,
                                                nb=nb,
                                                tok0=tok0,
                                                gh=gh,
                                                dst_off=dst_off,
                                                gid=gid,
                                                sc=sc: (
                                                    (gid, sc),
                                                    bfp_unpack.Slice(
                                                        src,
                                                        nb // rows_b,
                                                        tok0 + shift,
                                                        gh,
                                                        dst_off,
                                                        kvsel,
                                                    ),
                                                )
                                            ),
                                        )

                    def flush(words, groups, fmt=fmt):
                        for (gid, sc), items in groups.items():
                            self._unpack(
                                words,
                                items,
                                fmt,
                                tables[gid],
                                self.kv_base,
                                self.kv_strides,
                                self.block_size,
                                lay.head_dim,
                                t_lo + shift,
                                t_hi + shift,
                                sc,
                                kernel_block=self.kernel_block,
                            )

                    self._staged(entries(), flush)
            # ---------------- MTP draft-layer KV: TT's MTP_KV frames where sent (v1.1), zero below them
            pend.mtp_lo = self._import_mtp(ready, spec, m, t_lo, t_hi, keep)
            # ---------------- GDN state at n_tokens
            if self.gdn_layers and not plant.get("skip_state"):
                from vllm.distributed.kv_transfer.kv_connector.utils import (
                    clip_ssm_state_blocks,
                )

                nv_l = lay.nv_local
                qkv_tt = (
                    2 * lay.gdn_k_heads * lay.gdn_dk + lay.gdn_v_heads * lay.gdn_dv
                ) // lay.tt_cards
                for tl_idx, name, gid, nspec, conv, ssm in self.gdn_layers:
                    recs, convs = [], []
                    for c in range(lay.tt_cards):
                        rb = ready.frame(f"gdn/{c}/{tl_idx}/rec")
                        cb = ready.frame(f"gdn/{c}/{tl_idx}/conv")
                        r = torch.frombuffer(rb, dtype=torch.bfloat16).view(
                            nv_l, lay.gdn_dk, lay.gdn_dv
                        )
                        cv = torch.frombuffer(cb, dtype=torch.bfloat16).view(
                            lay.tt_conv_rows, 1, qkv_tt
                        )
                        recs.append(r.to(self.device, non_blocking=True))
                        convs.append(cv.to(self.device, non_blocking=True))
                    ssm_new = state_import.gpu_ssm_from_tt(
                        recs, lay, self.tp, self.rank
                    )
                    conv_new = state_import.gpu_conv_from_tt(
                        convs, lay, self.tp, self.rank
                    )
                    if "conv_row_shift" in plant:
                        conv_new = torch.roll(conv_new, int(plant["conv_row_shift"]), 0)
                    slot = clip_ssm_state_blocks(list(spec.block_ids[gid]), nspec)[-1]
                    state_import.write_state_slot(
                        ssm, conv, slot, ssm_new, conv_new, self.conv_layout
                    )
                    keep(*recs, *convs, ssm_new, conv_new)
            ev = torch.cuda.Event()
            ev.record(stream)
            pend.event = ev
        # No wait on the compute stream: the request's blocks are not read before get_finished reports the event.

    def shutdown(self):
        if self._source is not None:
            self._source.close()
