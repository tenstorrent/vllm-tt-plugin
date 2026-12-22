# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Where a raw handoff consumer finds complete handoffs.

``DirSource`` reads recorded wire streams (``<path>/<handoff id>.pdw``).
``BrokerSource`` reads the decode-host broker's shared ``memfd`` arena over its
abstract Unix socket; the arena is mapped and page-locked in this process so
H2D copies DMA from the bytes the NIC wrote. The broker daemon is part of the
TT prefill deployment, not of this plugin.
"""

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import socket
from pathlib import Path

from vllm_tt_plugin.kv import handoff as wire

log = logging.getLogger("vllm.tt_handoff")


class HandoffGone(RuntimeError):
    """The broker dropped or evicted this handoff: fail the load now."""


class Ready:
    """A complete handoff: manifest, END, and a frame-key -> bytes accessor."""

    def __init__(self, manifest: dict, getter, keys=None, end: dict | None = None):
        self.manifest = manifest
        self._get = getter
        self.keys = set(keys) if keys is not None else None
        self.end = end

    def frame(self, key: str) -> memoryview:
        return self._get(key)

    def has(self, key: str) -> bool:
        if self.keys is not None:
            return key in self.keys
        try:
            self._get(key)
            return True
        except KeyError:
            return False


class DirSource:
    """Recorded wire streams ``<path>/<handoff id>.pdw`` (fixtures and tests)."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._cache: dict[str, Ready] = {}

    def poll(self, hid: str) -> Ready | None:
        r = self._cache.get(hid)
        if r is not None:
            return r
        f = self.path / f"{hid}.pdw"
        if not f.exists():
            return None
        with open(f, "rb") as fh:
            m, frames, end = wire.read_stream_end(fh)
        miss = wire.expected_keys(m, end) - {
            wire.frame_key(k, h) for k, h, _ in frames
        }
        if miss:
            raise ValueError(f"{f}: incomplete stream, missing {sorted(miss)[:4]}")
        tab = {
            wire.frame_key(k, h): memoryview(bytearray(raw))
            for k, h, raw in frames
        }
        r = self._cache[hid] = Ready(m, tab.__getitem__, tab.keys(), end)
        return r

    def release(self, hid: str) -> None:
        self._cache.pop(hid, None)

    def close(self) -> None:
        self._cache.clear()


def _pin_with_cuda(buf: memoryview) -> bool:
    """Page-lock a mapped arena for CUDA, or return False without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        err = torch.cuda.cudart().cudaHostRegister(addr, buf.nbytes, 1)
        return int(err) == 0
    except Exception:  # noqa: BLE001 - a host-only test has no CUDA
        return False


class BrokerSource:
    """Read the decode host broker's ``memfd`` arena over its abstract socket."""

    def __init__(
        self,
        name: str = "pd-handoff",
        rank: int = 0,
        pin: bool = True,
    ):
        self.name = name
        self.rank = rank
        self.pin = pin
        self.reconnects = 0
        self._old: list = []
        self.mm = self.buf = None
        self.pinned = False
        self._connect()

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(30.0)
        sock.connect("\0" + self.name)
        msg, fds, _, _ = socket.recv_fds(sock, 4096, 1)
        sock.settimeout(None)
        info = json.loads(msg.split(b"\n")[0])
        self.size = int(info["arena_size"])
        self.mm = mmap.mmap(
            fds[0],
            self.size,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
        )
        os.close(fds[0])
        self.buf = memoryview(self.mm)
        self.pinned = _pin_with_cuda(self.buf) if self.pin else False
        self.sock = sock
        self.f = sock.makefile("rwb")

    def _drop_mapping(self) -> None:
        if self.mm is not None:
            if self.pinned:
                try:
                    import torch

                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
            self._old.append([self.mm, self.buf, self.pinned])
            self.mm = self.buf = None
            self.pinned = False
        keep = []
        for ent in self._old:
            mm, buf, pinned = ent
            try:
                if pinned:
                    import torch

                    torch.cuda.cudart().cudaHostUnregister(
                        ctypes.addressof(ctypes.c_char.from_buffer(mm))
                    )
                    ent[2] = False
                buf.release()
                mm.close()
            except Exception:  # noqa: BLE001 - still referenced: retry later
                keep.append(ent)
        self._old = keep

    def reconnect(self) -> None:
        for c in (getattr(self, "f", None), getattr(self, "sock", None)):
            try:
                if c is not None:
                    c.close()
            except OSError:
                pass
        self._drop_mapping()
        self._connect()
        self.reconnects += 1

    def _rpc(self, obj: dict) -> dict:
        line = json.dumps(obj).encode() + b"\n"
        for attempt in (0, 1):
            try:
                self.f.write(line)
                self.f.flush()
                r = self.f.readline()
                if not r:
                    raise ConnectionError("broker closed the connection")
                return json.loads(r)
            except (OSError, ValueError) as e:
                if attempt:
                    raise
                log.warning(
                    "TT_HANDOFF_BROKER_RECONNECT rank %d: %r; reconnecting to @%s",
                    self.rank,
                    e,
                    self.name,
                )
                self.reconnect()
        raise AssertionError("unreachable")

    def poll(self, hid: str) -> Ready | None:
        r = self._rpc({"op": "poll", "id": hid})
        if not r.get("ready"):
            if r.get("dropped"):
                raise HandoffGone(f"handoff {hid} was dropped or evicted by the broker")
            return None
        tab = r["frames"]
        buf = self.buf
        return Ready(
            r["manifest"],
            lambda k: buf[tab[k][0]: tab[k][0] + tab[k][1]],
            tab.keys(),
            r.get("end"),
        )

    def release(self, hid: str) -> None:
        self._rpc({"op": "release", "id": hid, "rank": self.rank})

    def fail(self, hid: str, reason: str, **info) -> None:
        """Tell the broker this rank's load failed (report_failures)."""
        self._rpc(
            {
                "op": "fail",
                "id": hid,
                "rank": self.rank,
                "reason": str(reason)[:300],
                **info,
            }
        )

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def make_source(cfg: dict, tp: int, rank: int):
    """Build a source from ``kv_connector_extra_config["source"]``."""
    kind = cfg.get("kind", "dir")
    if kind == "dir":
        return DirSource(cfg["path"])
    if kind == "broker":
        return BrokerSource(
            cfg.get("name", "pd-handoff"), rank, pin=cfg.get("pin", True)
        )
    raise ValueError(f"unknown handoff source kind {kind!r}")
