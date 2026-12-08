# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (comments and tables written at 120 columns, as the engine tree)

"""The KV tiers in what the server reports (``vllm_tt_plugin.hy4.tier_stats`` and ``Scheduler.stats()["tiers"]``):
an emulated run (the scheduler over ``EmulatedEngine``, every latency zero, the loop stepped here) with a host tier
and a disk tier small enough that conversations are parked, spilled, released, loaded and pulled back. No server,
no vLLM, no aiohttp:

    PYTHONPATH=src python -m pytest -q --noconftest -p no:cacheprovider tests/test_hy4_tier_stats.py
"""

import numpy as np

from vllm_tt_plugin.hy4 import tier_stats
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler
from vllm_tt_plugin.hy4.store import FRAME_TOKENS as F

TIER_KEYS = {
    "host": {"capacity_tokens", "used_tokens", "conversations", "clean_prefix_tokens", "overflow", "overflow_tokens"},
    "disk": {"capacity_tokens", "used_tokens", "conversations", "state", "jobs", "mode", "bytes_written", "bytes_read",
             "aborted", "full"},
    "moves": {"pushed_frames", "pulled_frames", "push_s", "pull_s", "jobs_queued", "jobs_urgent", "aborted",
              "walk_host_move"},
    "waits": {"tier", "io", "patience"},
}  # fmt: skip
HISTOGRAMS = ("tier_stall_ms", "tier_stall_prefill_ms", "restore_ms")
NAMES = (
    "host_used_tokens", "disk_used_tokens", "tier_jobs", "kv_host_parks_total", "kv_host_restores_total",
    "kv_disk_spills_total", "kv_disk_loads_total", "kv_reprefill_tokens_total", "kv_lost_tokens_total",
    "kv_host_overflow_total", "tier_move_seconds_total",
)  # fmt: skip


def emulated_run():
    """Pool 6 frames, host 6, disk 48; six conversations of two frames, then the first three again: they come back
    from the host tier or from disk. Returns the scheduler after every request has ended."""
    cfg = ServeConfig.load(
        time_scale=0.0,
        kv_tokens=6 * F,
        host_tokens=6 * F,
        disk_tokens=48 * F,
        host_slice_s=0.006,
        pool_clean_tokens=0,
    )
    eng = EmulatedEngine(cfg, filler_ids=list(range(1000, 1100)))
    sched = Scheduler(cfg, eng)
    done = {}

    def send(ids, max_new):
        req = Request(
            np.asarray(ids, dtype=np.int32),
            max_new,
            lambda t, fin: fin and done.setdefault(req.rid, fin),
        )
        sched.submit(req)
        for _ in range(20000):
            if req.rid in done:
                return req
            sched.turn()
        raise AssertionError(f"request {req.rid} did not end: {req.state}")

    rng = np.random.default_rng(5)
    prompts = [rng.integers(0, 120000, 2 * F - 300).astype(np.int32) for _ in range(6)]
    for p in prompts:
        send(p, 4)
    for p in prompts[:3]:
        send(np.concatenate([p, rng.integers(0, 120000, 100).astype(np.int32)]), 4)
    for _ in range(200):  # (the spills and loads still in flight end)
        if not sched._tickets and not sched.store.device_jobs():
            break
        sched.turn()
    assert sched.fatal is None, sched.fatal
    assert all(fin == "length" for fin in done.values()), done
    sched.store.check()
    return sched


def test_stats_and_metrics_carry_the_tiers():
    sched = emulated_run()
    stats = sched.stats()
    s = stats["store"]
    assert s["host_parks"] > 0 and s["host_restores"] > 0 and s["disk_spills"] > 0, s
    tiers = stats["tiers"]
    for block, keys in TIER_KEYS.items():
        assert keys <= set(tiers[block]), (block, keys - set(tiers[block]))
    for name in HISTOGRAMS:
        assert set(tiers[name]) == {"hist", "max"}, name
    assert set(tiers["return_gap_s"]) == {"pool", "host", "disk", "lost"}
    assert (
        tiers["host"]["capacity_tokens"] == 6 * F
        and tiers["disk"]["capacity_tokens"] == 48 * F
    )
    assert tiers["host"]["used_tokens"] == sched.store.host_used_tokens
    assert tiers["disk"]["state"] == "on" and tiers["disk"]["mode"] == "emulated"
    assert tiers["moves"]["pushed_frames"] > 0 and tiers["moves"]["pulled_frames"] > 0
    assert tiers["moves"]["push_s"] > 0 and tiers["moves"]["pull_s"] > 0
    assert sum(tiers["restore_ms"]["hist"].values()) > 0

    lines = tier_stats.metric_lines(stats)
    values = {}
    for i in range(0, len(lines), 2):
        kind, value = lines[i].split(), lines[i + 1].split()
        assert kind[:2] == ["#", "TYPE"] and kind[2] == value[0], (
            lines[i],
            lines[i + 1],
        )
        assert kind[3] == ("counter" if value[0].endswith("_total") else "gauge"), (
            lines[i]
        )
        values[value[0]] = float(value[1])
    assert set(values) == {f"hy4_serve_{n}" for n in NAMES}, set(values)
    want = {
        "host_used_tokens": tiers["host"]["used_tokens"],
        "disk_used_tokens": tiers["disk"]["used_tokens"],
        "tier_jobs": tiers["moves"]["jobs_queued"] + tiers["disk"]["jobs"],
        "kv_host_parks_total": s["host_parks"],
        "kv_host_restores_total": s["host_restores"],
        "kv_disk_spills_total": s["disk_spills"],
        "kv_disk_loads_total": s["disk_loads"],
        "kv_reprefill_tokens_total": s["reprefill_tokens"],
        "kv_lost_tokens_total": s["evicted_tokens"],
        "kv_host_overflow_total": s["host_overflow"],
        "tier_move_seconds_total": tiers["moves"]["push_s"] + tiers["moves"]["pull_s"],
    }
    for name, value in want.items():
        assert abs(values[f"hy4_serve_{name}"] - value) < 1e-5, (
            name,
            values[f"hy4_serve_{name}"],
            value,
        )

    text = tier_stats.paragraph(stats)
    assert (
        text.startswith("tiers: host tier")
        and f"{s['host_parks']} parks" in text
        and "spills" in text
    ), text
    assert tier_stats.summary(stats)["loads"] == s["disk_loads"]


def test_no_tier_reports_zeros_and_no_paragraph():
    cfg = ServeConfig.load(time_scale=0.0, kv_tokens=6 * F)
    sched = Scheduler(cfg, EmulatedEngine(cfg))
    stats = sched.stats()
    assert (
        stats["tiers"]["host"]["capacity_tokens"] == 0
        and stats["tiers"]["disk"]["state"] == "none"
    )
    lines = tier_stats.metric_lines(stats)
    assert len(lines) == 2 * len(NAMES) and all(
        float(line.split()[1]) == 0 for line in lines[1::2]
    ), lines
    assert tier_stats.paragraph(stats) is None and tier_stats.summary(stats) is None
    assert (
        tier_stats.metric_lines({})[1] == "hy4_serve_host_used_tokens 0"
    )  # (an older loop's stats: zeros)
