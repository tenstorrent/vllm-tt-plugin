# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The KV tiers in what the server reports: the Prometheus lines of ``/metrics`` and one paragraph a run for
``summarize.py`` / ``analyze_run.py``, both made from ``Scheduler.stats()`` (its ``tiers`` block and the store's
statistics under ``store``). No third-party import: the host tests reach it without aiohttp or vLLM.

    metric_lines(stats) -> ["# TYPE hy4_serve_host_used_tokens gauge", "hy4_serve_host_used_tokens 0", ...]
    summary(stats)      -> the run's tier figures as a dict (None: the server had no host tier)
    paragraph(stats)    -> the same as one paragraph of text (None: no host tier)
"""

from __future__ import annotations

# (name, kind, where in stats(): a path of keys; a tuple of paths is their sum)
METRICS = (
    ("host_used_tokens", "gauge", ("tiers", "host", "used_tokens")),
    ("disk_used_tokens", "gauge", ("tiers", "disk", "used_tokens")),
    ("tier_jobs", "gauge", (("tiers", "moves", "jobs_queued"), ("tiers", "disk", "jobs"))),
    ("kv_host_parks_total", "counter", ("store", "host_parks")),
    ("kv_host_restores_total", "counter", ("store", "host_restores")),
    ("kv_disk_spills_total", "counter", ("store", "disk_spills")),
    ("kv_disk_loads_total", "counter", ("store", "disk_loads")),
    ("kv_reprefill_tokens_total", "counter", ("store", "reprefill_tokens")),
    ("kv_lost_tokens_total", "counter", ("store", "evicted_tokens")),
    ("kv_host_overflow_total", "counter", ("store", "host_overflow")),
    ("tier_move_seconds_total", "counter", (("tiers", "moves", "push_s"), ("tiers", "moves", "pull_s"))),
)


def _get(stats: dict, path) -> float:
    if path and isinstance(path[0], tuple):
        return sum(_get(stats, p) for p in path)
    at = stats
    for key in path:
        if not isinstance(at, dict) or key not in at:
            return 0
        at = at[key]
    return at if isinstance(at, (int, float)) else 0


def metric_lines(stats: dict) -> list:
    """The tiers' gauges and counters in the Prometheus text format, two lines each (``# TYPE`` and the value), names
    prefixed ``hy4_serve_``. A statistic the stats do not have (no tier, an older loop) is 0."""
    lines = []
    for name, kind, path in METRICS:
        value = _get(stats, path)
        value = round(value, 6) if isinstance(value, float) else value
        lines += [f"# TYPE hy4_serve_{name} {kind}", f"hy4_serve_{name} {value}"]
    return lines


def _hist(h) -> str:
    """{"hist": {bound: count}, "max": m} -> "<=1:3 <=2:0 ... max 4.2" (bounds without a count left out)."""
    if not isinstance(h, dict) or not h.get("hist"):
        return "none"
    counts = [f"<={b}:{n}" for b, n in h["hist"].items() if n]
    return (" ".join(counts) or "none") + (f" (max {h.get('max', 0):g})" if counts else "")


def summary(stats: dict):
    """The tier figures of a run (a ``stats()`` snapshot, the counters since the server started), or None when the
    server had no host tier."""
    t = stats.get("tiers") or {}
    host = t.get("host") or {}
    if not host.get("capacity_tokens"):
        return None
    s, disk, moves, waits = stats.get("store") or {}, t.get("disk") or {}, t.get("moves") or {}, t.get("waits") or {}
    return {
        "host_capacity_tokens": host.get("capacity_tokens", 0),
        "disk_capacity_tokens": disk.get("capacity_tokens", 0),
        "disk_state": disk.get("state", "none"),
        "parks": s.get("host_parks", 0),
        "parked_frames": s.get("host_parked_frames", 0),
        "restores": s.get("host_restores", 0),
        "restored_tokens": s.get("host_restored_tokens", 0),
        "spills": s.get("disk_spills", 0),
        "loads": s.get("disk_loads", 0),
        "lost_tokens": s.get("evicted_tokens", 0),
        "reprefill_tokens": s.get("reprefill_tokens", 0),
        "host_drops": s.get("host_drops", 0),
        "disk_drops": s.get("disk_drops", 0),
        "overflow": host.get("overflow", 0),
        "overflow_tokens": host.get("overflow_tokens", 0),
        "disk_load_failures": s.get("disk_load_failures", 0),
        "pushed_frames": moves.get("pushed_frames", 0),
        "pulled_frames": moves.get("pulled_frames", 0),
        "move_s": moves.get("push_s", 0.0) + moves.get("pull_s", 0.0),
        "walk_host_move": moves.get("walk_host_move", 0),
        "waits": dict(waits),
        "tier_stall_ms": t.get("tier_stall_ms"),
        "tier_stall_prefill_ms": t.get("tier_stall_prefill_ms"),
        "restore_ms": t.get("restore_ms"),
    }


def paragraph(stats: dict):
    """One paragraph of the run's tiers (None: no host tier)."""
    f = summary(stats)
    if f is None:
        return None
    disk = (
        f"disk tier {f['disk_capacity_tokens'] / 1e6:.2f} M ({f['disk_state']}): {f['spills']} spills, {f['loads']} loads, "
        f"{f['disk_drops']} dropped, {f['disk_load_failures']} failed loads; "
        if f["disk_capacity_tokens"]
        else "no disk tier; "
    )
    w = f["waits"]
    return (
        f"tiers: host tier {f['host_capacity_tokens'] / 1e6:.2f} M positions: {f['parks']} parks ({f['parked_frames']} "
        f"frames), {f['restores']} restores ({f['restored_tokens']} positions found again), {f['host_drops']} dropped; "
        + disk
        + f"lost {f['lost_tokens']} positions, prefilled again {f['reprefill_tokens']}; overflow {f['overflow']} "
        f"({f['overflow_tokens']} positions); moves {f['pushed_frames']} frames pushed, {f['pulled_frames']} pulled, "
        f"{f['move_s']:.1f} s of device time, {f['walk_host_move']} passes written by the host for them; waits: tier "
        f"{w.get('tier', 0)}, io {w.get('io', 0)}, patience {w.get('patience', 0)}; stall before a decode pass ms "
        f"{_hist(f['tier_stall_ms'])}; before a prefill pass ms {_hist(f['tier_stall_prefill_ms'])}; restore ms "
        f"{_hist(f['restore_ms'])}"
    )
