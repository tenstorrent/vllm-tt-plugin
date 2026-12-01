# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The serving loop of tencent/Hy4-preview: every decision about what the device runs next.

    policy.py       which pass is next (guard / sjf / the cap), the rows of a pass (deal_rows), who is parked
    config.py       ServeConfig: the loop's settings and the measured costs the emulation and the row rule use
    store.py        the books of the paged KV store: frames, conversations, eviction, the prefix index
    scheduler.py    the loop itself: admission and prefix reuse on the prefill grid, the prefill queue, the rows,
                    verify blocks, the park rule, the pass queued ahead
    engine.py       what the loop asks of the device (``Engine``, ``Block``, ``BlockResult``) and an emulation of it
    prompt.py       the chat template and the incremental tokenising
    server.py       the standalone OpenAI-compatible server (the form of record of the measurements)
    vllm_loop.py    the same loop stepped by vLLM's engine (``model_scheduled.TTModelScheduledRunner``)
    vllm_renderer.py  ``--tokenizer-mode hy4_incremental`` in vLLM's API server
    sim_policy.py, sim_blocks.py, summarize.py, analyze_run.py, pass_shape.py, bench_host.py
                    the trace simulators and the tools that read a run

The model's side (the device steps themselves) is tt-metal's: docs/HY4_SERVING_INTERFACE.md is the line between
the two. Nothing here imports vLLM at module level (vllm_loop.py and vllm_renderer.py import the plugin's logger
and vLLM lazily), and every module keeps to Python 3.10 syntax: tt-metal's own environment imports this package
from a path (``<plugin checkout>/src``) for the standalone server, the simulators and its tests.
"""
