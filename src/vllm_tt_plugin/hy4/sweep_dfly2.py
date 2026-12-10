# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""DFly2 layout and parking sweep on the Hy4 trace simulator (``sim_blocks.BlockSim``).

Calibrates ``BlockSim`` against a recorded GPQA run (``--gpqa-run``), then sweeps the
DFly2 row-dealing and short-answer parking grid on one or more recorded AgentX runs
(``--runs``) for the measured acceptance scenarios (``hy4_s4``, ``hy4_s123``), plus the
``8x1_always`` and ``serve_hy4_today`` baselines.

    python -m vllm_tt_plugin.hy4.sweep_dfly2 \
        --gpqa-run <gpqa_run_dir> \
        --runs <agentx_run_1> <agentx_run_2> \
        --out-json results.json --out-md results.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from vllm_tt_plugin.hy4.config import ACCEPT_HIST, ServeConfig, gains

FRAME_TOKENS = 8192

# Official Hy4 loop decode plane and draft-section price (design L2, from hy4_gpqa1):
# T(live, widest) = 27.2 + 0.5 * live + (3.1 if widest > 1 else 0) ms.
HY4_PASS_A_S = 0.0272
HY4_PASS_B_S = 0.0005
HY4_DFLY_D0_S = 0.0031
HY4_DFLY_STEP_S = 0.0

# Today's serve_hy4.sh dealing parameters (preview pass plane 41.6..46.5 ms, estimated
# section price 1.81 + 0.35 ms/step, geometric acceptance dfly2_mid).
TODAY_DFLY_D0_S = 0.00181
TODAY_DFLY_STEP_S = 0.00035
TODAY_ACCEPT = "dfly2_mid"

BLOCK_RULES = ("equal", "short", "young", "rate")
PARK_ROWS = (0, 5, 6, 7)
PARK_SHORTS = (256, 512)
PARK_MAX_S = (1.0, 2.0, 4.0)
SCENARIOS = ("hy4_s4", "hy4_s123")
E2E_FLOOR_RATIO = 0.98
MAX_WORKERS_CAP = 8


@dataclass(frozen=True)
class CellSpec:
    """One simulation configuration in the sweep (grid cell or named baseline)."""

    label: str
    kind: str  # "grid" | "baseline"
    block_max: int
    block_rule: str
    park_rows: int
    park_short: int
    park_max_s: float
    today_dealing: bool = False


class _DealExecConfig:
    """ServeConfig view that deals with one set of DFly2 cost terms and executes with another.

    Used only for the ``serve_hy4_today`` baseline so ``deal_rows`` sees today's estimated
    section cost while the simulated device bills Hy4's measured loop cost.
    """

    def __init__(self, deal_cfg: ServeConfig, exec_cfg: ServeConfig):
        self._deal = deal_cfg
        self._exec = exec_cfg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._deal, name)

    def dfly_cost(self, live_rows: int, widest: int) -> float:
        return self._exec.dfly_cost(live_rows, widest)


def build_grid() -> list[CellSpec]:
    """Return the two baselines plus the deduplicated L3 parameter grid."""
    cells = [
        CellSpec("baseline:8x1_always", "baseline", 1, "equal", 0, 0, 0.0),
        CellSpec("baseline:serve_hy4_today", "baseline", 7, "short", 5, 256, 2.0, today_dealing=True),
    ]
    for rule in BLOCK_RULES:
        for pr in PARK_ROWS:
            if pr == 0:
                cells.append(CellSpec(f"{rule}/park=0", "grid", 7, rule, 0, 0, 0.0))
                continue
            for ps in PARK_SHORTS:
                for pm in PARK_MAX_S:
                    label = f"{rule}/park={pr}/short={ps}/max={pm:g}s"
                    cells.append(CellSpec(label, "grid", 7, rule, pr, ps, pm))
    return cells


def _board_params_from_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """Extract Hy4 board non-decode latencies and KV capacity from ``stats_final.json``."""
    pf_passes = max(int(stats["prefill_passes"]), 1)
    tbl_writes = max(int(stats["engine_count"]["tables"]), 1)
    return {
        "kv_tokens": float(stats["kv_capacity_tokens"]),
        "grid": int(stats.get("prefill_grid", 512)),
        "prefill_pass_s": float(stats["engine_s"]["prefill"]) / pf_passes,
        "prefill_per_token_s": 0.0,
        "prefill_per_context_token_s": 0.0,
        "table_write_s": float(stats["engine_s"]["tables"]) / tbl_writes,
    }


def _hy4_base_config(board_params: dict[str, Any], server_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the shared ``ServeConfig`` field dictionary for Hy4 DFly2 simulation."""
    src = server_cfg or {}
    return {
        "rows": int(src.get("rows", 8)),
        "chunk": int(src.get("chunk", 4096)),
        "max_context": int(src.get("max_context", 1048576)),
        "policy": str(src.get("policy", "guard")),
        "policy_k": int(src.get("policy_k", 256)),
        "max_wait_s": float(src.get("max_wait_s", 7.0)),
        "prefill_cap": int(src.get("prefill_cap", 8)),
        "queue": str(src.get("queue", "sjf")),
        "trim": bool(src.get("trim", True)),
        "dfly2": True,
        "pass_rows": True,
        "pass_a_s": HY4_PASS_A_S,
        "pass_b_s": HY4_PASS_B_S,
        "pass_host_s": 0.0,
        "dfly_d0_s": HY4_DFLY_D0_S,
        "dfly_step_s": HY4_DFLY_STEP_S,
        "dfly_state_s": 0.0,
        "dfly_row_s": 0.0,
        **board_params,
    }


def load_gpqa_workload(
    requests_path: Path, concurrency: int = 8, open_loop: bool = False
) -> tuple[list[Any], list[Any], float]:
    """Build ``BlockSim`` requests and trees from a GPQA server ``requests.jsonl`` log.

    Returns ``(reqs, trees, request_span_s)`` where ``request_span_s`` is the elapsed time
    from the first request submission to the last request completion.
    """
    from vllm_tt_plugin.hy4.sim_policy import workload

    raw = [json.loads(line) for line in requests_path.open() if line.strip()]
    if not raw:
        raise ValueError(f"no requests found in {requests_path}")
    raw.sort(key=lambda r: float(r["t_submit"]))
    t0 = float(raw[0]["t_submit"])
    span_s = max(float(r["t_submit"]) + float(r["done"]) for r in raw) - t0

    if open_loop:
        reqs, trees = [], []
        for i, r in enumerate(raw):
            start = float(r["t_submit"]) - t0
            done = start + float(r["done"])
            first = float(r["first"]) if r.get("first") is not None else 0.0
            q = workload.Req(
                rid=i,
                stream=f"gpqa_{i}",
                tree=f"t_{i}",
                depth=0,
                turn=0,
                isl=int(r["prompt"]),
                osl=int(r["generated"]),
                lcp=0,
                prev_osl=0,
                rec_start=start,
                rec_end=done,
                rec_ttft=first,
                rec_decode_s=max(float(r["done"]) - first, 0.0),
                deps=[],
                gap=0.0,
            )
            reqs.append(q)
            trees.append(
                workload.Tree(tid=f"t_{i}", reqs=[i], rec_start=start, initial=True, offset=start, truncated=True)
            )
        return reqs, trees, span_s

    lane_end = [0.0] * concurrency
    lane_items: list[list[tuple[int, dict[str, Any], float]]] = [[] for _ in range(concurrency)]
    for i, r in enumerate(raw):
        t_sub = float(r["t_submit"])
        best = min(
            range(concurrency),
            key=lambda lane: (0 if lane_end[lane] <= t_sub + 1e-6 else 1, abs(t_sub - lane_end[lane])),
        )
        gap = max(0.0, t_sub - lane_end[best]) if lane_items[best] else (t_sub - t0)
        lane_items[best].append((i, r, gap))
        lane_end[best] = t_sub + float(r["done"])

    reqs, trees = [], []
    for lane, items in enumerate(lane_items):
        if not items:
            continue
        rids = []
        prev_rid = None
        for orig_i, r, gap in items:
            rid = len(reqs)
            start = float(r["t_submit"]) - t0
            first = float(r["first"]) if r.get("first") is not None else 0.0
            q = workload.Req(
                rid=rid,
                stream=f"gpqa_{orig_i}",
                tree=f"lane_{lane}",
                depth=0,
                turn=0,
                isl=int(r["prompt"]),
                osl=int(r["generated"]),
                lcp=0,
                prev_osl=0,
                rec_start=start,
                rec_end=start + float(r["done"]),
                rec_ttft=first,
                rec_decode_s=max(float(r["done"]) - first, 0.0),
                deps=[prev_rid] if prev_rid is not None else [],
                gap=gap,
            )
            reqs.append(q)
            rids.append(rid)
            prev_rid = rid
        trees.append(workload.Tree(tid=f"lane_{lane}", reqs=rids, rec_start=0.0, initial=True, offset=0.0, truncated=True))
    return reqs, trees, span_s


def calibrate_gpqa(gpqa_run: Path, scenarios: Sequence[str] = SCENARIOS) -> dict[str, Any]:
    """Calibrate ``BlockSim`` on a recorded GPQA run and return measured vs simulated figures."""
    from vllm_tt_plugin.hy4 import sim_blocks as SB

    server_dir = gpqa_run / "server"
    server_cfg = json.loads((server_dir / "config.json").read_text())
    stats = json.loads((server_dir / "stats_final.json").read_text())
    board_params = _board_params_from_stats(stats)
    base = _hy4_base_config(board_params, server_cfg)

    reqs_cl, trees_cl, actual_span_s = load_gpqa_workload(server_dir / "requests.jsonl", concurrency=8, open_loop=False)
    reqs_ol, trees_ol, _ = load_gpqa_workload(server_dir / "requests.jsonl", concurrency=8, open_loop=True)

    actual_passes = int(stats["decode_passes"])
    actual_stats_wall_s = float(stats["wall_s"])
    horizon_s = max(actual_stats_wall_s * 3.0, 2000.0)

    def _run_case(
        label: str,
        accept: str,
        *,
        open_loop: bool = False,
        today_dealing: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        fields = {
            **base,
            "block_max": int(server_cfg.get("block_max", 7)),
            "block_rule": str(server_cfg.get("block_rule", "short")),
            "park_rows": int(server_cfg.get("park_rows", 5)),
            "park_short": int(server_cfg.get("park_short", 256)),
            "park_max_s": float(server_cfg.get("park_max_s", 2.0)),
            "accept": accept,
            **(extra or {}),
        }
        exec_cfg = ServeConfig.load(**fields)
        cfg_obj: Any = exec_cfg
        if today_dealing:
            deal_cfg = ServeConfig.load(**{**fields, "dfly_d0_s": TODAY_DFLY_D0_S, "dfly_step_s": TODAY_DFLY_STEP_S})
            cfg_obj = _DealExecConfig(deal_cfg, exec_cfg)
        reqs, trees = (reqs_ol, trees_ol) if open_loop else (reqs_cl, trees_cl)
        conc = len(trees) if open_loop else 8
        sim = SB.BlockSim(reqs, trees, cfg_obj, conc, horizon_s, hold_truncated=True, verify=exec_cfg.block_max)
        if today_dealing:
            sim.deal_cost = ServeConfig(pass_rows=True, decode_pass_s=0.043).decode_cost
            sim._ge = gains(ACCEPT_HIST[TODAY_ACCEPT], max(3, exec_cfg.block_max - 1))
        r = sim.run()
        sim_wall_s = max(x.done for x in sim.runs if x.done is not None)
        sim_passes = int(r["decode_passes"])
        passes_err = sim_passes / actual_passes - 1.0
        span_err = sim_wall_s / actual_span_s - 1.0
        wall_err = sim_wall_s / actual_stats_wall_s - 1.0
        return {
            "label": label,
            "accept": accept,
            "completed": int(r["completed"]),
            "decode_passes": sim_passes,
            "decode_passes_err_pct": round(100.0 * passes_err, 3),
            "wall_s": round(sim_wall_s, 3),
            "wall_vs_span_err_pct": round(100.0 * span_err, 3),
            "wall_vs_stats_err_pct": round(100.0 * wall_err, 3),
            "within_5pct": abs(passes_err) <= 0.05 and abs(span_err) <= 0.05 and abs(wall_err) <= 0.05,
            "prefill_passes": int(r["prefill_passes"]),
            "table_writes": int(r["table_writes"]),
            "per_user_avg": round(float(r["per_user_avg"]), 3) if r.get("per_user_avg") is not None else None,
        }

    cases = [
        _run_case("closed_loop_hy4_s4", scenarios[0]),
        _run_case("closed_loop_hy4_s123", scenarios[-1]),
        _run_case("closed_loop_gpqa_today_deal", "dfly2_mid", today_dealing=True),
        _run_case("open_loop_hy4_s4", scenarios[0], open_loop=True),
        _run_case(
            "diagnostic_default_preview_prefill",
            scenarios[0],
            extra={
                "prefill_pass_s": ServeConfig.prefill_pass_s,
                "prefill_per_token_s": ServeConfig.prefill_per_token_s,
                "prefill_per_context_token_s": ServeConfig.prefill_per_context_token_s,
                "table_write_s": ServeConfig.table_write_s,
            },
        ),
    ]
    return {
        "run": gpqa_run.name,
        "board_params": board_params,
        "actual": {
            "requests": int(stats["done"]),
            "tokens": int(stats["tokens"]),
            "decode_passes": actual_passes,
            "prefill_passes": int(stats["prefill_passes"]),
            "table_writes": int(stats["table_writes"]),
            "request_span_s": round(actual_span_s, 3),
            "stats_wall_s": round(actual_stats_wall_s, 3),
            "engine_s": stats["engine_s"],
            "loop_s": round(float(stats["loop_s"]), 3),
            "idle_s": round(float(stats["idle_s"]), 3),
        },
        "cases": cases,
    }


def _agentx_run_params(run_dir: Path, default_concurrency: int = 8) -> tuple[int, float]:
    """Read concurrency and benchmark duration from an AgentX run's ``run.log`` or summary."""
    concurrency = default_concurrency
    duration = 900.0
    run_log = run_dir / "run.log"
    if run_log.exists():
        text = run_log.read_text()
        m_c = re.search(r"--concurrency\s+(\d+)", text)
        m_d = re.search(r"--benchmark-duration\s+([0-9.]+)", text)
        if m_c:
            concurrency = int(m_c.group(1))
        if m_d:
            duration = float(m_d.group(1))
        return concurrency, duration
    aiperf = run_dir / "agentx" / "profile_export_aiperf.json"
    if aiperf.exists():
        data = json.loads(aiperf.read_text())
        dur = data.get("benchmark_duration", {}).get("avg")
        if dur:
            duration = float(dur)
    return concurrency, duration


def _k_distribution(passes_by_users_rows: dict[str, int], decode_passes: int) -> tuple[dict[str, float], float, float]:
    """Aggregate ``passes_by_users_rows`` (``'<k>x<rows>' -> count``) into a distribution over k."""
    counts: dict[int, int] = {}
    for key, count in passes_by_users_rows.items():
        k = int(key.split("x", 1)[0])
        counts[k] = counts.get(k, 0) + int(count)
    denom = max(decode_passes, sum(counts.values()), 1)
    dist = {str(k): round(counts.get(k, 0) / denom, 5) for k in range(1, 9)}
    mean_k = sum(k * c for k, c in counts.items()) / denom
    k8_share = counts.get(8, 0) / denom
    return dist, round(mean_k, 4), round(k8_share, 5)


# Per-worker cache of loaded workloads so each worker parses each JSONL file at most once.
_WORKER_WORKLOADS: dict[str, tuple[list[Any], list[Any]]] = {}


def _load_agentx_cached(export_path: str) -> tuple[list[Any], list[Any]]:
    from vllm_tt_plugin.hy4 import summarize

    wl = _WORKER_WORKLOADS.get(export_path)
    if wl is None:
        wl = summarize.load_workload(export_path)
        _WORKER_WORKLOADS[export_path] = wl
    return wl


def _run_cell_task(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one ``BlockSim`` cell in a worker process and return its summary record."""
    from vllm_tt_plugin.hy4 import sim_blocks as SB

    reqs, trees = _load_agentx_cached(task["export_path"])
    spec = CellSpec(**task["spec"])
    duration = float(task["duration"])
    concurrency = int(task["concurrency"])
    scenario = str(task["scenario"])
    fields = {
        **task["base_cfg"],
        "block_max": spec.block_max,
        "block_rule": spec.block_rule,
        "park_rows": spec.park_rows,
        "park_short": spec.park_short,
        "park_max_s": spec.park_max_s,
        "accept": scenario,
    }
    exec_cfg = ServeConfig.load(**fields)
    cfg_obj: Any = exec_cfg
    if spec.today_dealing:
        deal_cfg = ServeConfig.load(**{**fields, "dfly_d0_s": TODAY_DFLY_D0_S, "dfly_step_s": TODAY_DFLY_STEP_S})
        cfg_obj = _DealExecConfig(deal_cfg, exec_cfg)
    sim = SB.BlockSim(
        reqs,
        trees,
        cfg_obj,
        concurrency,
        duration + 30.0,
        hold_truncated=True,
        stop_arrivals_at=duration,
        verify=spec.block_max,
    )
    if spec.today_dealing:
        sim.deal_cost = ServeConfig(pass_rows=True, decode_pass_s=0.043).decode_cost
        sim._ge = gains(ACCEPT_HIST[TODAY_ACCEPT], max(3, spec.block_max - 1))
    r = sim.run()
    decode_passes = int(r["decode_passes"])
    emitted = sum(n for _, n in sim.tokens_out_t)
    tok_per_pass = emitted / max(decode_passes, 1)
    k_dist, k_mean, k8_share = _k_distribution(r["passes_by_users_rows"], decode_passes)
    return {
        "run": task["run_name"],
        "scenario": scenario,
        "label": spec.label,
        "kind": spec.kind,
        "block_max": spec.block_max,
        "block_rule": spec.block_rule,
        "park_rows": spec.park_rows,
        "park_short": spec.park_short,
        "park_max_s": spec.park_max_s,
        "per_user_avg": round(float(r["per_user_avg"]), 3) if r.get("per_user_avg") is not None else None,
        "per_user_p50": round(float(r["per_user_p50"]), 3) if r.get("per_user_p50") is not None else None,
        "e2e_avg": round(float(r["e2e_avg"]), 3) if r.get("e2e_avg") is not None else None,
        "client_tokens_per_s": round(float(r["client_tokens_per_s"]), 2) if r.get("client_tokens_per_s") is not None else None,
        "ttft_mean": round(float(r["ttft_avg_counted"]), 3) if r.get("ttft_avg_counted") is not None else None,
        "ttft_p50": round(float(r["ttft_p50_counted"]), 3) if r.get("ttft_p50_counted") is not None else None,
        "tokens_per_pass": round(tok_per_pass, 3),
        "rows_per_pass": round(float(r["rows_per_pass"]), 3),
        "k_dist": k_dist,
        "k_mean": k_mean,
        "k8_share": k8_share,
        "parks": int(r["parks"]),
        "park_changes": int(r["park_changes"]),
        "parked_s": round(float(r["parked_s"]), 2),
        "decode_passes": decode_passes,
        "prefill_passes": int(r["prefill_passes"]),
        "client_requests": int(r["client_requests"]),
        "evictions": int(r["evictions"]),
        "passes_by_users_rows": r["passes_by_users_rows"],
    }


def select_best(
    rows: Sequence[dict[str, Any]],
    e2e_floor_ratio: float = E2E_FLOOR_RATIO,
    top_n: int = 3,
    ref_label: str = "equal/park=0",
) -> dict[str, Any]:
    """Rank grid cells for one (run, scenario) by per-user tokens/s subject to the E2E floor.

    The E2E floor is ``e2e_floor_ratio * ref['e2e_avg']`` where ``ref`` is the ``8 x 1 at 8``
    no-park reference cell (``equal/park=0``; falls back to ``baseline:8x1_always`` if absent).
    """
    by_label = {r["label"]: r for r in rows}
    ref = by_label.get(ref_label) or by_label.get("baseline:8x1_always")
    if ref is None or ref.get("e2e_avg") is None:
        raise ValueError(f"missing reference cell {ref_label!r} for E2E constraint")
    e2e_floor = e2e_floor_ratio * float(ref["e2e_avg"])
    grid_rows = [r for r in rows if r["kind"] == "grid" and r.get("per_user_avg") is not None]
    feasible = [r for r in grid_rows if r.get("e2e_avg") is not None and float(r["e2e_avg"]) >= e2e_floor]
    feasible.sort(key=lambda r: (float(r["per_user_avg"]), float(r["e2e_avg"])), reverse=True)
    return {
        "ref_label": ref["label"],
        "ref_e2e_avg": ref["e2e_avg"],
        "e2e_floor": round(e2e_floor, 3),
        "feasible_count": len(feasible),
        "total_grid_count": len(grid_rows),
        "top": feasible[:top_n],
    }


def select_combined_best(
    by_run: dict[str, list[dict[str, Any]]],
    e2e_floor_ratio: float = E2E_FLOOR_RATIO,
    top_n: int = 3,
    ref_label: str = "equal/park=0",
) -> dict[str, Any]:
    """Rank grid cells across all runs in a scenario by mean per-user tokens/s.

    A cell is feasible only if it meets the E2E floor on every run.
    """
    run_names = list(by_run.keys())
    floors: dict[str, float] = {}
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for name, rows in by_run.items():
        m = {r["label"]: r for r in rows}
        indexed[name] = m
        ref = m.get(ref_label) or m.get("baseline:8x1_always")
        if ref is None or ref.get("e2e_avg") is None:
            raise ValueError(f"missing reference cell {ref_label!r} in run {name!r}")
        floors[name] = e2e_floor_ratio * float(ref["e2e_avg"])

    labels = [r["label"] for r in by_run[run_names[0]] if r["kind"] == "grid"]
    scored = []
    for label in labels:
        recs = [indexed[name][label] for name in run_names if label in indexed[name]]
        if len(recs) != len(run_names):
            continue
        if not all(float(rec["e2e_avg"]) >= floors[name] for name, rec in zip(run_names, recs)):
            continue
        mean_pu = statistics.fmean(float(rec["per_user_avg"]) for rec in recs)
        mean_e2e = statistics.fmean(float(rec["e2e_avg"]) for rec in recs)
        mean_tot = statistics.fmean(float(rec["client_tokens_per_s"]) for rec in recs)
        scored.append(
            {
                "label": label,
                "block_rule": recs[0]["block_rule"],
                "park_rows": recs[0]["park_rows"],
                "park_short": recs[0]["park_short"],
                "park_max_s": recs[0]["park_max_s"],
                "mean_per_user_avg": round(mean_pu, 3),
                "mean_e2e_avg": round(mean_e2e, 3),
                "mean_client_tokens_per_s": round(mean_tot, 2),
                "by_run": {
                    name: {
                        "per_user_avg": rec["per_user_avg"],
                        "e2e_avg": rec["e2e_avg"],
                        "client_tokens_per_s": rec["client_tokens_per_s"],
                        "ttft_mean": rec["ttft_mean"],
                        "tokens_per_pass": rec["tokens_per_pass"],
                        "parks": rec["parks"],
                    }
                    for name, rec in zip(run_names, recs)
                },
            }
        )
    scored.sort(key=lambda x: (x["mean_per_user_avg"], x["mean_e2e_avg"]), reverse=True)
    return {
        "ref_label": ref_label,
        "e2e_floors": {k: round(v, 3) for k, v in floors.items()},
        "feasible_count": len(scored),
        "total_grid_count": len(labels),
        "top": scored[:top_n],
    }


def _fmt_k_dist(k_dist: dict[str, float]) -> str:
    return " ".join(f"{k}:{100 * k_dist.get(str(k), 0.0):.0f}%" for k in range(1, 9))


def render_markdown(results: dict[str, Any]) -> str:
    """Render calibration, baselines, top-3 summaries, and full sweep tables as Markdown."""
    lines = ["# Hy4 DFly2 Layout and Parking Sweep Results", ""]

    cal = results.get("calibration")
    if cal:
        act = cal["actual"]
        bp = cal["board_params"]
        lines += [
            f"## Calibration (`{cal['run']}`)",
            "",
            f"Actual run: {act['requests']} requests, {act['tokens']} tokens, "
            f"**{act['decode_passes']} decode passes**, request span **{act['request_span_s']:.2f} s** "
            f"(server `wall_s` {act['stats_wall_s']:.2f} s = {act['request_span_s']:.2f} s active + "
            f"{act['idle_s']:.2f} s idle; `loop_s` {act['loop_s']:.2f} s), "
            f"{act['prefill_passes']} prefill passes ({bp['prefill_pass_s'] * 1e3:.1f} ms/pass), "
            f"{act['table_writes']} table writes ({bp['table_write_s'] * 1e3:.2f} ms/write).",
            "",
            "| Case | Accept | Completed | Decode passes | Err % | Sim wall (s) | Err vs span % | Err vs stats wall % | <= 5% | Tables |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
        for c in cal["cases"]:
            ok = "YES" if c["within_5pct"] else "NO"
            lines.append(
                f"| `{c['label']}` | `{c['accept']}` | {c['completed']} | {c['decode_passes']} | "
                f"{c['decode_passes_err_pct']:+.2f}% | {c['wall_s']:.2f} | {c['wall_vs_span_err_pct']:+.2f}% | "
                f"{c['wall_vs_stats_err_pct']:+.2f}% | {ok} | {c['table_writes']} |"
            )
        lines.append("")

    for scenario in results["scenarios"]:
        lines += [f"## Scenario `{scenario}`", ""]
        comb = results["combined_best"][scenario]
        lines += [
            f"### Top 3 Cells Across Runs (`{scenario}`)",
            "",
            f"Objective: maximize per-user tokens/s (mean over requests) with E2E >= 98% of `{comb['ref_label']}` "
            f"on every run (floors: "
            + ", ".join(f"`{k}` >= {v:.2f}" for k, v in comb["e2e_floors"].items())
            + f"; {comb['feasible_count']}/{comb['total_grid_count']} feasible).",
            "",
            "| Rank | Cell | Mean per-user tok/s | Mean E2E tok/s | Mean total tok/s | Per-run per-user / E2E / total |",
            "|---:|---|---:|---:|---:|---|",
        ]
        for idx, item in enumerate(comb["top"], start=1):
            per_run = "; ".join(
                f"`{rn}`: {v['per_user_avg']:.2f} / {v['e2e_avg']:.2f} / {v['client_tokens_per_s']:.1f}"
                for rn, v in item["by_run"].items()
            )
            lines.append(
                f"| {idx} | `{item['label']}` | **{item['mean_per_user_avg']:.2f}** | "
                f"{item['mean_e2e_avg']:.2f} | {item['mean_client_tokens_per_s']:.1f} | {per_run} |"
            )
        lines.append("")

        for run_name in results["runs"]:
            rows = results["sweep"][scenario][run_name]
            best = results["best"][scenario][run_name]
            baselines = [r for r in rows if r["kind"] == "baseline"]
            lines += [
                f"### Run `{run_name}` (`{scenario}`)",
                "",
                f"Baselines and top 3 (E2E floor >= {best['e2e_floor']:.2f} tok/s from `{best['ref_label']}` = "
                f"{best['ref_e2e_avg']:.2f}):",
                "",
                "| Tag | Rule | Park K | Short | Max (s) | Per-user tok/s | E2E tok/s | Total tok/s | TTFT mean (s) | Tok/pass | Parks | k=8 | k distribution |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]

            def _row_md(tag: str, r: dict[str, Any]) -> str:
                ps = "-" if r["park_rows"] == 0 else str(r["park_short"])
                pm = "-" if r["park_rows"] == 0 else f"{r['park_max_s']:g}"
                return (
                    f"| {tag} | `{r['block_rule']}` | {r['park_rows']} | {ps} | {pm} | "
                    f"**{r['per_user_avg']:.2f}** | {r['e2e_avg']:.2f} | {r['client_tokens_per_s']:.1f} | "
                    f"{r['ttft_mean']:.2f} | {r['tokens_per_pass']:.2f} | {r['parks']} | "
                    f"{100 * r['k8_share']:.1f}% | `{_fmt_k_dist(r['k_dist'])}` |"
                )

            for b in baselines:
                lines.append(_row_md(f"`{b['label']}`", b))
            for idx, top_r in enumerate(best["top"], start=1):
                lines.append(_row_md(f"top-{idx}: `{top_r['label']}`", top_r))

            lines += [
                "",
                "<details>",
                f"<summary>Full grid ({len(rows)} cells) for {run_name} / {scenario}</summary>",
                "",
                "| Cell | Rule | Park K | Short | Max (s) | Per-user tok/s | E2E tok/s | Total tok/s | TTFT mean (s) | Tok/pass | Parks | k=8 | k distribution |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            ordered = sorted(
                rows,
                key=lambda r: (0 if r["kind"] == "baseline" else 1, -(r["per_user_avg"] or 0.0)),
            )
            for r in ordered:
                lines.append(_row_md(f"`{r['label']}`", r))
            lines += ["", "</details>", ""]

    return "\n".join(lines) + "\n"


def run_sweep(
    gpqa_run: Path | None,
    agentx_runs: Sequence[Path],
    scenarios: Sequence[str] = SCENARIOS,
    workers: int = 8,
) -> dict[str, Any]:
    """Run calibration (when ``gpqa_run`` is provided) and the full AgentX sweep."""
    calibration = calibrate_gpqa(gpqa_run, scenarios=scenarios) if gpqa_run is not None else None
    if calibration is not None:
        server_cfg = json.loads((gpqa_run / "server" / "config.json").read_text())
        base_cfg = _hy4_base_config(calibration["board_params"], server_cfg)
    else:
        base_cfg = _hy4_base_config({"kv_tokens": 382 * FRAME_TOKENS, "grid": 512})

    cells = build_grid()
    tasks = []
    run_meta = {}
    for run_dir in agentx_runs:
        export_path = run_dir / "agentx" / "profile_export.jsonl"
        if not export_path.exists():
            raise FileNotFoundError(f"missing AgentX export: {export_path}")
        conc, dur = _agentx_run_params(run_dir)
        run_meta[run_dir.name] = {"concurrency": conc, "duration_s": dur}
        for scenario in scenarios:
            if scenario not in ACCEPT_HIST:
                raise ValueError(f"unknown acceptance histogram {scenario!r}")
            for spec in cells:
                tasks.append(
                    {
                        "run_name": run_dir.name,
                        "export_path": str(export_path),
                        "concurrency": conc,
                        "duration": dur,
                        "scenario": scenario,
                        "base_cfg": base_cfg,
                        "spec": {
                            "label": spec.label,
                            "kind": spec.kind,
                            "block_max": spec.block_max,
                            "block_rule": spec.block_rule,
                            "park_rows": spec.park_rows,
                            "park_short": spec.park_short,
                            "park_max_s": spec.park_max_s,
                            "today_dealing": spec.today_dealing,
                        },
                    }
                )

    n_workers = max(1, min(int(workers), MAX_WORKERS_CAP, len(tasks) or 1))
    if n_workers == 1:
        records = [_run_cell_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            records = list(pool.map(_run_cell_task, tasks))

    sweep: dict[str, dict[str, list[dict[str, Any]]]] = {
        sc: {r.name: [] for r in agentx_runs} for sc in scenarios
    }
    for rec in records:
        sweep[rec["scenario"]][rec["run"]].append(rec)

    best: dict[str, dict[str, dict[str, Any]]] = {}
    combined_best: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        best[sc] = {}
        for r in agentx_runs:
            best[sc][r.name] = select_best(sweep[sc][r.name])
        combined_best[sc] = select_combined_best(sweep[sc])

    return {
        "decode_plane": {
            "pass_a_s": HY4_PASS_A_S,
            "pass_b_s": HY4_PASS_B_S,
            "dfly_d0_s": HY4_DFLY_D0_S,
            "dfly_step_s": HY4_DFLY_STEP_S,
        },
        "scenarios": list(scenarios),
        "runs": [r.name for r in agentx_runs],
        "run_meta": run_meta,
        "calibration": calibration,
        "sweep": sweep,
        "best": best,
        "combined_best": combined_best,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpqa-run", type=Path, help="recorded GPQA run directory for calibration")
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="recorded AgentX run directories to replay")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), help="acceptance histogram names")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS_CAP, help="worker processes (capped at 8)")
    ap.add_argument("--out-json", type=Path, help="output path for full JSON results")
    ap.add_argument("--out-md", type=Path, help="output path for Markdown summary and tables")
    args = ap.parse_args(argv)

    results = run_sweep(args.gpqa_run, args.runs, scenarios=args.scenarios, workers=args.workers)
    md = render_markdown(results)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=1))
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md)
    if not args.out_md:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
